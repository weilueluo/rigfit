"""Gate part observations in calibrated pixel coordinates before registration."""

import base64
import hashlib
import io
import json
import os
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import expit

from rigfit.core.topology import unit
from rigfit.core.types import VisionResult
from rigfit.ports.registry import PluginUnavailable

from ._vision_dense import DenseFeatureVision

__all__ = [
    "BiRefNetMatting",
    "ConceptColorVision",
    "DenseFeatureVision",
    "FalSam3Vision",
    "GroundingDinoBoxes",
    "LocalModelVision",
    "NullVision",
    "PrecomputedMaskVision",
    "Sam3Masks",
    "calibrate_cardinal",
    "coordinate_observations",
    "gate",
    "project_roi",
]


def calibrate_cardinal(context, view, foreground):
    """Fit one isotropic pixels/metre scale and image translation, never a camera yaw."""
    up, fwd = context.up, context.forward
    side = unit(np.cross(fwd, up))
    ray = {"front": -fwd, "back": fwd, "left": side, "right": -side}[view.name]
    rows = np.stack((unit(np.cross(ray, up)), -up))
    pixel = np.column_stack(np.where(foreground))[:, ::-1]
    if not len(pixel) or np.any(np.ptp(pixel, axis=0) == 0):
        raise ValueError("empty or degenerate calibration silhouette")
    world = context.body.vertices @ rows.T
    extent = np.ptp(world, axis=0)
    if not extent.any():
        raise ValueError("base silhouette has no projected extent")
    scale = extent @ np.ptp(pixel, axis=0) / (extent @ extent)
    offset = (pixel.max(0) + pixel.min(0) - scale * (world.max(0) + world.min(0))) / 2
    return replace(view, projection=np.column_stack((scale * rows, offset)), direction=ray)


def project_roi(context, projection, shape, part=None):
    points = context.target.points
    if len(points) > 64:
        lo, hi = np.quantile(points, [0.01, 0.99], axis=0)
        points = points[((points >= lo) & (points <= hi)).all(axis=1)]
    p = np.vstack((points, context.target.center))
    if part is not None and part.mode in ("deformable", "drape", "wrap", "sleeved", "sleeveless"):
        width = np.ptp(p @ unit(np.cross(context.up, context.forward)))
        drop = min(0.20 * context.scale, 0.60 * width)
        p = np.vstack((p, p - drop * context.up))
    xy = np.unique(p @ projection[:, :3].T + projection[:, 3], axis=0)
    if len(xy) >= 3 and np.linalg.matrix_rank(xy - xy[0]) == 2:
        xy = xy[ConvexHull(xy).vertices]
    h, w = shape
    image = Image.new("1", (w, h))
    draw = ImageDraw.Draw(image)
    coords = list(map(tuple, xy))
    if len(coords) >= 3:
        draw.polygon(coords, fill=1)
    else:
        draw.line(coords * 2, fill=1)
    raw = np.asarray(image, dtype=bool)
    if not raw.any():
        return raw
    pad = min(0.1 * context.scale, 0.25 * np.ptp(p, axis=0).max())
    return distance_transform_edt(~raw) <= pad * np.linalg.norm(projection[:, :3], ord=2) + 1


def gate(mask, foreground, roi):
    m, fg, roi = (np.asarray(a, bool) for a in (mask, foreground, roi))
    if m.ndim != 2 or not (m.shape == fg.shape == roi.shape):
        raise ValueError("mask, foreground and ROI must share pixel coordinates")
    accepted = m & fg & roi
    area = int(m.sum())
    ratio = area / max(1, int(fg.sum()))
    overlap = int(accepted.sum()) / max(1, area)
    reason = (
        "empty foreground"
        if not fg.any()
        else "empty mask"
        if not area
        else "whole foreground"
        if ratio > 0.70
        else "insufficient ROI overlap"
        if overlap < 0.55 or accepted.sum() < max(12, 0.0001 * fg.sum())
        else None
    )
    return (np.zeros_like(m) if reason else accepted), {
        "status": "needs_hint" if reason else "accepted",
        "reason": reason,
        "foreground_fraction": ratio,
        "roi_overlap": overlap,
    }


class NullVision:
    def observe(self, context, part):
        return VisionResult(())


class PrecomputedMaskVision:
    def observe(self, context, part, *, clip_to_roi=False):
        views, reports = [], {}
        for view in part.views:
            if view.mask is None:
                reports[view.name] = {"status": "needs_hint", "reason": "missing mask"}
                continue
            fg = view.foreground if view.foreground is not None else np.ones_like(view.mask)
            if view.projection is None:
                calibration = (
                    view.base_foreground if view.base_foreground is not None else view.foreground
                )
                if calibration is None or not calibration.any():
                    reports[view.name] = {
                        "status": "needs_hint",
                        "reason": "missing calibration silhouette",
                    }
                    continue
                try:
                    view = calibrate_cardinal(context, view, calibration)
                except ValueError as exc:
                    reports[view.name] = {"status": "needs_hint", "reason": str(exc)}
                    continue
            roi = project_roi(context, view.projection, view.mask.shape, part)
            mask, reports[view.name] = gate(view.mask, fg, roi)
            if mask.any():
                if not clip_to_roi:
                    islands, count = label(view.mask & fg, structure=np.ones((3, 3), bool))
                    keep = np.zeros(count + 1, bool)
                    keep[islands[mask]] = True
                    mask = keep[islands]
                views.append(replace(view, mask=mask))
        return VisionResult(tuple(views), reports)


def _foreground(image):
    im = np.asarray(image, dtype=np.uint8)
    if im.shape[2] == 4 and im[..., 3].min() < 128:
        return im[..., 3] >= 128
    rgb = im[..., :3].astype(float)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    bg = np.median(border, axis=0)
    noise = np.linalg.norm(border - bg, axis=1)
    return np.linalg.norm(rgb - bg, axis=2) > max(4.0, 3 * np.median(noise))


def _image_url(image):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class FalSam3Vision:
    """Opt-in hosted segmentation; cache inference, not ROI-dependent selections."""

    endpoint = "https://fal.run/fal-ai/sam-3/image"

    def __init__(
        self,
        fal_api_key=None,
        *,
        prompts: dict[str, list[str]] | None = None,
        cache_dir=None,
        generate_prompts=False,
        openai_api_key=None,
    ):
        self.key = fal_api_key or os.environ.get("FAL_API_KEY")
        if not self.key:
            raise PluginUnavailable("fal_sam3 requires FAL_API_KEY")
        self.openai_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.generate_prompts = generate_prompts
        self.prompts = prompts or {}
        if not isinstance(self.prompts, dict) or any(
            not isinstance(words, list)
            or not words
            or not all(isinstance(w, str) and w.strip() for w in words)
            for words in self.prompts.values()
        ):
            raise ValueError("prompts must map part identifiers to lists of nonempty phrases")
        self.cache = Path(cache_dir) if cache_dir is not None else None

    def _request(self, url, payload, auth):
        body = json.dumps(payload, sort_keys=True).encode()
        cache = None
        if self.cache is not None:
            cache = self.cache / (hashlib.sha256(url.encode() + body).hexdigest() + ".json")
            if cache.exists():
                return json.loads(cache.read_bytes())
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        request.add_unredirected_header("Authorization", auth)
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
        if url == self.endpoint:
            for entry in result["masks"]:
                location = entry["url"]
                if location.startswith("https://"):
                    # Download public mask URLs without ever forwarding the API key.
                    with urllib.request.urlopen(location, timeout=60) as response:
                        data = base64.b64encode(response.read()).decode("ascii")
                    entry["url"] = "data:image/png;base64," + data
                elif not location.startswith("data:image/"):
                    raise ValueError("unexpected SAM 3 mask URL")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(result), encoding="utf-8")
        return result

    def _phrases(self, part):
        if part.name in self.prompts:
            return self.prompts[part.name]
        stem, sep, suffix = part.name.rpartition("_")
        phrase = (
            stem if sep and suffix.lower() in ("l", "r", "left", "right") else part.name
        ).replace("_", " ")
        if not self.generate_prompts or part.exemplar is None:
            return [phrase]
        if not self.openai_key:
            raise PluginUnavailable("generating exemplar prompts requires OPENAI_API_KEY")
        content = [
            {
                "type": "text",
                "text": f"Describe this isolated {phrase} in one short visual noun "
                "phrase for image segmentation. Return only the phrase.",
            },
            {"type": "image_url", "image_url": {"url": _image_url(part.exemplar)}},
        ]
        result = self._request(
            "https://api.openai.com/v1/chat/completions",
            {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": content}]},
            "Bearer " + self.openai_key,
        )
        return [result["choices"][0]["message"]["content"].strip() or phrase]

    def _candidates(self, image, phrases):
        url = _image_url(image)
        for phrase in phrases:
            response = self._request(
                self.endpoint,
                {
                    "image_url": url,
                    "prompt": phrase,
                    "return_multiple_masks": True,
                    "max_masks": 32,
                    "include_scores": True,
                    "apply_mask": False,
                    "sync_mode": True,
                },
                "Key " + self.key,
            )
            scores = response.get("scores") or []
            for i, entry in enumerate(response["masks"]):
                data = base64.b64decode(entry["url"].split(",", 1)[1], validate=True)
                with Image.open(io.BytesIO(data)) as im:
                    if im.size != image.shape[1::-1]:
                        raise ValueError("SAM 3 mask differs from input pixel coordinates")
                    band = im.getchannel("A") if "A" in im.getbands() else None
                    if band is None or band.getextrema() == (255, 255):
                        band = im.convert("L")
                    mask = np.asarray(band) >= 128
                yield mask, scores[i] if i < len(scores) and scores[i] is not None else 1.0

    def observe(self, context, part):
        side = unit(np.cross(context.forward, context.up))
        body = context.body.vertices @ side
        region = context.target.points @ side - (body.min() + body.max()) / 2
        flank = "right" if region.min() > 0 else "left" if region.max() < 0 else None
        views, reports = [], {}
        phrases = None
        for view in part.views:
            if flank and view.name in ("left", "right") and view.name != flank:
                reports[view.name] = {"status": "needs_hint", "reason": "contralateral view"}
                continue
            if view.mask is not None or view.image is None:
                views.append(view)
                continue
            fg = view.foreground if view.foreground is not None else _foreground(view.image)
            if view.projection is None:
                matte = fg if view.base_foreground is None else view.base_foreground
                try:
                    view = calibrate_cardinal(context, view, matte)
                except ValueError as exc:
                    reports[view.name] = {"status": "needs_hint", "reason": str(exc)}
                    continue
            roi = project_roi(context, view.projection, fg.shape, part)
            mask = np.zeros_like(fg)
            best = -1.0
            if phrases is None:
                phrases = self._phrases(part)
            for candidate, confidence in self._candidates(view.image, phrases):
                clipped, _ = gate(candidate, fg, roi)
                if not clipped.any():
                    continue
                if flank and view.name in ("front", "back"):
                    rank = confidence * clipped.sum() / np.count_nonzero(candidate | roi)
                    if rank > best:
                        mask, best = candidate, rank
                else:
                    mask |= candidate
            views.append(replace(view, foreground=fg, mask=mask, visible_only=True))
        result = PrecomputedMaskVision().observe(context, replace(part, views=tuple(views)))
        return VisionResult(result.views, {**reports, **result.diagnostics})


def _lab(rgb):
    """sRGB (bytes) to CIE L*a*b*, D65; Euclidean distances are ΔE76."""
    x = np.asarray(rgb, dtype=float)[..., :3] / 255
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = (
        x
        @ np.array(
            [
                [0.4124564, 0.2126729, 0.0193339],
                [0.3575761, 0.7151522, 0.1191920],
                [0.1804375, 0.0721750, 0.9503041],
            ]
        )
        / [0.95047, 1, 1.08883]
    )
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        (116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])),
        axis=-1,
    )


class ConceptColorVision:
    """Combine a foreground matte with supplied masks, isolated part colors or silhouette changes."""

    def observe(self, context, part):
        palette = None
        positive = None
        if part.exemplar is not None:
            colors = part.exemplar[_foreground(part.exemplar)]
            if len(colors):
                colors = _lab(colors[:: max(1, len(colors) // 2048)])
                palette = cKDTree(colors)
                positive = _density(_color_bins(colors))
        views, partial = [], set()
        for v in part.views:
            if v.image is not None:
                fg = _foreground(v.image) if v.foreground is None else v.foreground
                mask = v.mask
                if mask is None and palette is not None:
                    partial.add(v.name)
                    mask = np.zeros_like(fg)
                    if v.projection is None:
                        calibration = v.base_foreground if v.base_foreground is not None else fg
                        try:
                            v = calibrate_cardinal(context, v, calibration)
                        except ValueError:
                            views.append(replace(v, foreground=fg, mask=mask))
                            continue
                    lab = _lab(v.image[fg])
                    candidate = np.ones(len(lab), bool)
                    roi = project_roi(context, v.projection, fg.shape, part)
                    outside = ~roi[fg]
                    if outside.sum() >= 12:
                        bins = _color_bins(lab)
                        # Common material/shadow colors are not discriminative. Learn a
                        # background from off-target foreground, but classify the *whole*
                        # foreground: an off-target concept can still fail the ROI gate.
                        negative = _density(bins[outside])
                        candidate = positive[bins] > negative[bins]
                    candidate[candidate] = palette.query(lab[candidate])[0] <= 12
                    mask[fg] = candidate
                elif mask is None and v.base_foreground is not None:
                    partial.add(v.name)
                    mask = fg & ~v.base_foreground
                v = replace(v, foreground=fg, mask=mask, visible_only=True)
            views.append(v)
        result = PrecomputedMaskVision().observe(
            context, replace(part, views=tuple(views)), clip_to_roi=True
        )
        return VisionResult(
            result.views,
            {
                k: {**v, "evidence": "positive support" if k in partial else "silhouette"}
                for k, v in result.diagnostics.items()
            },
        )


def _color_bins(lab):
    indices = np.floor((lab + [0, 128, 128]) / 8).astype(int).T
    return np.ravel_multi_index(indices, (13, 32, 32), mode="clip")


def _density(bins):
    counts = np.bincount(bins, minlength=13 * 32 * 32).reshape(13, 32, 32)
    return gaussian_filter(counts / len(bins), sigma=1.0, mode="constant").ravel()


def _session(path):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise PluginUnavailable("local ONNX models require rigfit[vision]") from exc
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _rgb_tensor(image, size):
    rgb = (
        np.asarray(
            Image.fromarray(np.asarray(image, dtype=np.uint8))
            .convert("RGB")
            .resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255
    )
    rgb -= np.array([0.485, 0.456, 0.406], np.float32)
    rgb /= np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def coordinate_observations(parts, contexts, observations, *, duplicate_iou=0.80):
    """Resolve cross-part merged masks and attach higher-layer occluders automatically."""
    specs = {p.name: p for p in parts}
    full = {}
    for name, obs in observations.items():
        if name not in specs or name not in contexts:
            continue
        for view in obs.views:
            diag = obs.diagnostics.get(view.name, {})
            if (
                view.mask is not None
                and view.mask.any()
                and view.projection is not None
                and diag.get("evidence") != "positive support"
            ):
                full[(name, view.name)] = view

    def mask_iou(a, b):
        return float((a & b).sum()) / max(1, int((a | b).sum()))

    roi_cache = {}

    def roi_score(name, vn):
        key = (name, vn)
        if key not in roi_cache:
            view = full[key]
            roi = project_roi(contexts[name], view.projection, view.mask.shape, specs[name])
            roi_cache[key] = mask_iou(view.mask, roi)
        return roi_cache[key]

    dropped = {}
    view_names = sorted({vn for _, vn in full})
    for vn in view_names:
        present = [p.name for p in parts if (p.name, vn) in full]
        for i, a in enumerate(present):
            for b in present[i + 1 :]:
                ma, mb = full[(a, vn)].mask, full[(b, vn)].mask
                if ma.shape != mb.shape:
                    continue
                iou = mask_iou(ma, mb)
                if iou >= duplicate_iou:
                    winner, loser = (a, b) if roi_score(a, vn) >= roi_score(b, vn) else (b, a)
                    dropped.setdefault((loser, vn), f"merged with {winner} (IoU={iou:.2f})")

    higher = {p.name: set() for p in parts}
    for p in parts:
        for q in parts:
            if q.name != p.name and (p.name in q.over or q.layer > p.layer):
                higher[p.name].add(q.name)

    updated = {}
    for name, obs in observations.items():
        if name not in specs:
            updated[name] = obs
            continue
        diags = {k: (dict(v) if isinstance(v, dict) else v) for k, v in obs.diagnostics.items()}
        views = []
        for view in obs.views:
            key = (name, view.name)
            if key in dropped:
                diags[view.name] = {
                    **diags.get(view.name, {}),
                    "status": "needs_hint",
                    "reason": dropped[key],
                }
                continue
            if view.occluder is None and key in full:
                occ = np.zeros_like(view.mask, dtype=bool)
                for other in higher.get(name, ()):
                    okey = (other, view.name)
                    if okey in full and okey not in dropped:
                        om = full[okey].mask
                        if om.shape == view.mask.shape and mask_iou(view.mask, om) < duplicate_iou:
                            occ |= om
                occ &= ~view.mask
                if occ.any():
                    view = replace(view, occluder=occ)
            views.append(view)
        updated[name] = VisionResult(tuple(views), diags)
    return updated



class BiRefNetMatting:
    """Local BiRefNet ONNX export with a single RGB input and final foreground logits."""

    def __init__(self, path, size=1024, output=-1):
        self.session, self.size, self.output = _session(path), size, output

    def __call__(self, image):
        blob = _rgb_tensor(image, self.size)
        out = self.session.run(None, {self.session.get_inputs()[0].name: blob})[self.output]
        alpha = Image.fromarray(expit(out.squeeze()).astype("float32"))
        return np.asarray(alpha.resize(image.shape[1::-1], Image.Resampling.BILINEAR)) >= 0.5


class GroundingDinoBoxes:
    """Adapter for RGB + token ONNX exports returning logits and normalized cxcywh boxes."""

    def __init__(self, path, tokenizer, size=800, threshold=0.35):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise PluginUnavailable("grounding tokenization requires rigfit[vision]") from exc

        self.session = _session(path)
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.size, self.threshold = size, threshold

    def __call__(self, image, prompt):
        tok = self.tokenizer.encode(prompt.rstrip(".") + ".")
        inputs = {
            "pixel_values": _rgb_tensor(image, self.size),
            "input_ids": np.array([tok.ids], np.int64),
            "attention_mask": np.array([tok.attention_mask], np.int64),
            "token_type_ids": np.array([tok.type_ids], np.int64),
        }
        feed = {}
        for port in self.session.get_inputs():
            if port.name not in inputs:
                raise ValueError(f"unsupported detector input {port.name!r}")
            feed[port.name] = inputs[port.name]
        logits, boxes = self.session.run(["logits", "pred_boxes"], feed)
        h, w = image.shape[:2]
        mask = np.zeros((h, w), bool)
        for x, y, s, t in boxes[0][expit(logits[0]).max(-1) >= self.threshold]:
            left, top = np.floor([(x - s / 2) * w, (y - t / 2) * h]).astype(int)
            r, b = np.ceil([(x + s / 2) * w, (y + t / 2) * h]).astype(int)
            mask[max(0, top) : max(0, min(h, b)), max(0, left) : max(0, min(w, r))] = True
        return mask


class Sam3Masks:
    """Use a caller-supplied licensed SAM3 processor. No model is downloaded."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image, prompt):
        state = self.processor.set_image(Image.fromarray(image))
        masks = self.processor.set_text_prompt(state=state, prompt=prompt)["masks"]
        if hasattr(masks, "detach"):
            masks = masks.detach().cpu().numpy()
        return np.asarray(masks).reshape(-1, *image.shape[:2]).any(axis=0)


class LocalModelVision:
    def __init__(
        self,
        matting=None,
        segmenter=None,
        *,
        matting_model=None,
        detector_model=None,
        tokenizer=None,
    ):
        if matting_model is not None:
            matting = BiRefNetMatting(matting_model)
        if detector_model is not None:
            if tokenizer is None:
                raise ValueError("detector_model requires a local tokenizer JSON")
            segmenter = GroundingDinoBoxes(detector_model, tokenizer)
        self.matting, self.segmenter = matting, segmenter

    def observe(self, context, part):
        if self.matting is None or self.segmenter is None:
            raise PluginUnavailable(
                "configure LocalModelVision with matting and segmentation callables"
            )
        views = []
        for v in part.views:
            if v.image is not None:
                fg = self.matting(v.image)
                mask = self.segmenter(v.image, part.region or part.mode)
                views.append(replace(v, mask=mask, foreground=fg, visible_only=True))
            else:
                views.append(v)
        return PrecomputedMaskVision().observe(context, replace(part, views=tuple(views)))
