"""Gate part observations in calibrated pixel coordinates before registration."""

from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull
from scipy.special import expit

from rigfit.core.types import VisionResult
from rigfit.ports.registry import PluginUnavailable

__all__ = [
    "BiRefNetMatting",
    "GroundingDinoBoxes",
    "LocalModelVision",
    "NullVision",
    "PrecomputedMaskVision",
    "Sam3Masks",
    "gate",
    "project_roi",
]


def project_roi(context, projection, shape):
    p = np.vstack((context.target.points, context.target.center))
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
    return (
        distance_transform_edt(~raw)
        <= 0.1 * context.scale * np.linalg.norm(projection[:, :3], ord=2) + 1
    )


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
        if overlap < 0.24 or accepted.sum() < max(12, 0.0001 * fg.sum())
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
    def observe(self, context, part):
        views, reports = [], {}
        for view in part.views:
            if view.mask is None:
                reports[view.name] = {"status": "needs_hint", "reason": "missing mask"}
                continue
            fg = view.foreground if view.foreground is not None else np.ones_like(view.mask)
            roi = project_roi(context, view.projection, view.mask.shape)
            mask, reports[view.name] = gate(view.mask, fg, roi)
            if mask.any():
                views.append(replace(view, mask=mask))
        return VisionResult(tuple(views), reports)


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
