"""V5 Stage 2: Frontier Multi-View Visual Grounding (Gemini 3.1 Pro + SAM 3.1 on fal.ai).

100% ZERO filename / species / mode / layer hints!
1. Renders a clean visual catalog of the raw 3D parts labeled ONLY PART_1..PART_K (4 angles each).
2. Sends the 4 concept views + calibrated bare base + part catalog to Gemini 3.1 Pro (`gemini-3.1-pro-preview`)
   to visually identify each part's:
   - concise SAM 3.1 visual description
   - instance count (1 = single/already-paired, 2 = left+right mirrored pair)
   - wearing layer order (`layer_over`: outer over inner)
   - per-view 2D bounding boxes + positive/negative interior points for every visible instance
3. Runs `fal-ai/sam-3-1/image` in parallel across all (view, part, instance) pairs to produce
   1-pixel-accurate segmentation masks at 512x512.
4. Enforces multi-view epipolar Z-band consistency and compiles an exclusive composite label map
   L_v(u, v) in {-1: BG, 0: BASE, 1..K: PART_k} + per-instance masks for mirrored pairs!
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from rigfit.pipeline.calibrate import CalibratedConceptView
from rigfit.pipeline.common import (
    CARDINAL_VIEWS,
    GpuMesh,
    NvDiffRenderer,
    OrthoCamera,
    load_env,
    unit,
)


@dataclass
class PartGrounding:
    part_id: str                        # "PART_1" .. "PART_K"
    name: str                           # original file stem (kept purely for bookkeeping, NOT shown to Gemini!)
    sam_prompt: str
    instance_count: int                 # 1 or 2
    layer_over: list[str]               # list of original part names this part is worn OVER
    masks_union: dict[str, np.ndarray]  # view -> (S, S) bool union of all instances
    masks_inst: dict[str, list[tuple[str, np.ndarray]]]  # view -> list[(side, (S, S) bool)]
    boxes_raw: dict[str, list[dict]]    # raw Gemini boxes/points per view
    notes: str = ""
    view_weights: dict[str, float] = field(default_factory=dict)  # view -> reliability weight in [0.15, 1.0]
    kinematic_class: str = "rigid"      # "rigid" | "draped_shell"
    attachment_mode: str = "surface_contact"  # "surface_contact" | "socket_cantilever" | "detached_floating" | "enclosing_wrap"
    front_axis: str = ""                # optional local signed axis hint (e.g. "-y", "+z")
    up_axis: str = ""                   # optional local signed axis hint (e.g. "+z", "+y")
    visual_hull_coverage: float = 1.0   # mean 3D multi-view visual-hull consistency in [0, 1]


@dataclass
class GroundingResult:
    parts: dict[str, PartGrounding]     # name -> PartGrounding
    part_order: list[str]               # ordered names matching class IDs 1..K
    label_maps: dict[str, np.ndarray]   # view -> (S, S) int32 (-1=bg, 0=base, 1..K=part)
    layer_edges: list[tuple[str, str]]  # (outer_name, inner_name)
    raw_gemini_json: dict[str, Any]
    interlock_reversals: list[tuple[str, str, str]] = field(default_factory=list)  # (outer, inner, view_name)


def _img_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _img_to_data_uri(arr: np.ndarray) -> str:
    b64 = base64.b64encode(_img_to_png_bytes(arr)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_part_catalog_sheet(
    parts_gpu: dict[str, GpuMesh],
    part_order: list[str],
    ren: NvDiffRenderer,
    tile: int = 256,
) -> np.ndarray:
    """Render each raw 3D part from 4 angles labeled strictly PART_1 .. PART_K (ZERO filename hints!)."""
    # 4 clean viewpoints around raw part: front, 3/4, side, back
    view_dirs = [
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (unit(np.array([0.65, -0.70, 0.30])), np.array([0.0, 0.0, 1.0])),
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ]
    rows = []
    hdr_h = 34
    for idx, pname in enumerate(part_order):
        gm = parts_gpu[pname]
        # Compute part's raw bounding sphere / box around origin (verts_full are already centered!)
        v_np = gm.verts_full.detach().cpu().numpy()
        span = float(np.max(v_np.max(0) - v_np.min(0))) * 1.18
        ppm = float(tile) / max(span, 1e-4)
        cams = []
        for vi, (eye_dir, up_h) in enumerate(view_dirs):
            ray = -unit(eye_dir)
            u = unit(up_h - ray * float(np.dot(up_h, ray)))
            r = unit(np.cross(ray, u))
            cams.append(OrthoCamera(f"v{vi}", r, u, ray, np.zeros(3), ppm, tile))
        col, _, _ = ren.render_views_vcol(
            gm.verts_full, gm.faces_full, gm.vcol_full, gm.norms_full,
            cams, resolution=tile, shade=True, antialias=True, bg_color=0.94,
        )
        tiles = []
        for j in range(4):
            tile_im = (col[j].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            _draw_local_axis_triad(tile_im, cams[j])
            tiles.append(tile_im)
        strip = np.concatenate(tiles, axis=1)
        # Add clean banner labeled ONLY PART_{idx+1}
        banner = Image.new("RGB", (strip.shape[1], hdr_h), (28, 34, 46))
        draw = ImageDraw.Draw(banner)
        pid = f"PART_{idx + 1}"
        sym_min = min(gm.sym_axes.values())
        sym_hint = "bilaterally symmetric 3D mesh" if sym_min < 0.035 else "asymmetric / single-side 3D mesh"
        draw.text((12, 8), f"{pid}  (4 raw angles, RGB=XYZ local triad — {sym_hint})", fill=(255, 230, 120))
        row = np.concatenate([np.asarray(banner), strip], axis=0)
        rows.append(row)
    return np.concatenate(rows, axis=0)


def _draw_local_axis_triad(img: np.ndarray, cam: OrthoCamera) -> None:
    """Draw a compact RGB (+X red, +Y green, +Z blue) local-axis triad in the bottom-left corner."""
    h = img.shape[0]
    ox, oy = 26, h - 26
    arm = 18.0
    axes = [
        (np.array([1.0, 0.0, 0.0]), (220, 45, 45), "X"),
        (np.array([0.0, 1.0, 0.0]), (40, 185, 65), "Y"),
        (np.array([0.0, 0.0, 1.0]), (45, 110, 235), "Z"),
    ]
    # Painter's sort back-to-front by camera ray depth
    axes.sort(key=lambda a: -float(np.dot(a[0], cam.ray)))
    for vec, col, lbl in axes:
        du = float(np.dot(vec, cam.right)) * arm
        dv = -float(np.dot(vec, cam.up)) * arm
        ex, ey = int(round(ox + du)), int(round(oy + dv))
        cv2.arrowedLine(img, (ox, oy), (ex, ey), col, 2, tipLength=0.30)
        tx = int(round(ox + du * 1.28)) - 3
        ty = int(round(oy + dv * 1.28)) + 4
        cv2.putText(img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)


def _call_gemini_grounding(
    cal_views: dict[str, CalibratedConceptView],
    catalog_img: np.ndarray,
    part_ids: list[str],
    api_key: str,
    model_name: str = "gemini-3.1-pro-preview",
) -> dict[str, Any]:
    """Ask Gemini 3.1 Pro to visually match PART_1..K onto all 4 concept views with exact boxes & points."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]

    # Build 1-row bare base image so Gemini knows exactly what is BASE vs WEARABLE
    base_strip = np.concatenate([cal_views[vn].base_rgb for vn in vnames], axis=1)

    prompt = f"""You are an expert 3D technical artist and computer vision system.
I am giving you:
- Images 1..{len(vnames)}: The 4 orthographic concept views of a complete assembled 3D subject (character, creature, robot, vehicle, or furniture/prop), in order: {', '.join(v.upper() for v in vnames)}.
- Image {len(vnames)+1}: The bare (unassembled) 3D base model rendered from the exact same 4 views ({', '.join(v.upper() for v in vnames)}). Anything already present on this bare base model (skin, hair, wings, chassis, hull, bare frame, limbs, etc.) is BASE, NOT a separate attachable part!
- Image {len(vnames)+2}: A catalog of {len(part_ids)} separate 3D attachable/wearable parts ({', '.join(part_ids)}), each shown from 4 angles.

Your job is to visually locate EVERY part ({', '.join(part_ids)}) in the concept views with extreme precision!

CRITICAL RULES:
1. For `instance_count`:
   - Set `1` if the 3D part mesh represents a single assembly piece attached once (e.g. a hat, helmet, coat, robe, scarf, dress, apron, chest plate, saddle, canopy, roof rack, cushion, backrest drape, tail cuff, cloak, OR a mesh that ALREADY contains both left and right sides together!).
   - Set `2` ONLY if the 3D part mesh is ONE single side (e.g. ONE boot, ONE shoe, ONE pauldron, ONE thruster pod, ONE mirror, ONE side pouch) AND appears TWICE symmetrically on the subject's left and right sides in the concept art!
   - NEVER set `2` for a centered chest plate, helmet, canopy, roof rack, cushion, saddle, coat, or scarf!
2. Coordinates:
   - Every `box_2d` MUST be `[ymin, xmin, ymax, xmax]` in normalized integer coordinates `[0, 1000]` relative to that individual view image (`0` = top/left edge, `1000` = bottom/right edge).
   - Every point in `pos_points` and `neg_points` MUST ALSO use `[y, x]` order in `[0, 1000]` (matching `box_2d` — `y` = vertical top->bottom, `x` = horizontal left->right)!
   - `box_2d` should tightly enclose ALL visible pixels of that part instance in that view (including flared hems, wide scarf drape over shoulders, raised buckles, horn rims, floating halos, tail tips — do NOT shrink or cut off edges!).
   - `pos_points`: pick 3–4 points squarely INSIDE the visible colored pixels of that part (well away from borders).
   - `neg_points`: pick 2–3 points on IMMEDIATELY ADJACENT regions that do NOT belong to this part (e.g. neighboring parts, bare base body/hull/frame/hair/arms!).
3. If `instance_count == 2`:
   - In `front` and `back` views, return TWO separate instances in `views[view]` (`side: "left"` and `side: "right"`, where `"left"` is the subject's anatomical/structural left = viewer's right in front view, and `"right"` is viewer's left in front view — be consistent!).
   - In `left` and `right` profile views, return the visible side instance (`1` instance, or `2` only if both are clearly visible separately).
4. If a part is completely hidden in a view (e.g. a front bumper or chest plate in `back` view), return an empty list `[]` for that view!
5. `layer_over`: list the `part_id`s of other parts that THIS part sits ON TOP OF / outside of (e.g. if an apron sits over a dress, apron has `layer_over: ["PART_2"]`; if a scarf drapes over a coat, scarf has `layer_over: [...]`; if a saddle sits on a blanket, saddle has `layer_over: [...]`; if a seat cushion sits on a draped cloth, cushion has `layer_over: [...]`).
6. `sam_prompt`: short, super-specific visual noun phrase (3–8 words) describing ONLY this part's color, material, and shape in the concept art (e.g. `"white ruffled maid apron"`, `"red knitted shoulder scarf"`, `"glass fighter cockpit canopy"`, `"velvet seat cushion with gold trim"`).
7. Structured kinematics (using the RGB=+X/+Y/+Z local triad drawn on each catalog tile):
   - `kinematic_class`: `"draped_shell"` ONLY for flexible garments/cloth shells that wrap around the body/limbs (cloaks, coats, robes, dresses, skirts, aprons, scarves, hoods, cloth blankets/caparisons); `"rigid"` for hard-surface armor, footwear, helmets, hats, weapons, cannons, canopies, vehicle racks/bumpers, cushions, crowns, halos, tails, pauldrons, or props.
   - `attachment_mode`: `"enclosing_wrap"` (wraps around body/limbs), `"surface_contact"` (sits directly on base surface), `"socket_cantilever"` (attaches at a root and extends outward into air, e.g. tail, fin, thruster, roof rack, crown), or `"detached_floating"` (floats in empty space with an air gap, e.g. floating halo/orb).
   - `front_axis` / `up_axis`: local signed axis (`"+x"`, `"-x"`, `"+y"`, `"-y"`, `"+z"`, `"-z"`) pointing toward the part's natural front and top in the catalog RGB triad (or `""` if ambiguous).

Return ONLY valid JSON matching this exact structure:
{{
  "parts": {{
    "PART_1": {{
      "sam_prompt": "...",
      "instance_count": 1,
      "layer_over": [],
      "kinematic_class": "rigid",
      "attachment_mode": "surface_contact",
      "front_axis": "-y",
      "up_axis": "+z",
      "notes": "brief visual match note (e.g. front feature orientation, armholes/openings)",
      "views": {{
        "front": [{{"side": "center", "box_2d": [ymin, xmin, ymax, xmax], "pos_points": [[y, x], ...], "neg_points": [[y, x], ...]}}],
        "left": [...],
        "back": [...],
        "right": [...]
      }}
    }}
  }}
}}"""

    contents: list[Any] = []
    for vn in vnames:
        contents.append(f"Concept view: {vn.upper()}")
        src_rgb = cal_views[vn].raw_rgb if cal_views[vn].raw_rgb is not None else cal_views[vn].rgb
        contents.append(types.Part.from_bytes(data=_img_to_png_bytes(src_rgb), mime_type="image/png"))
    contents.append(f"Bare 3D base body ({', '.join(v.upper() for v in vnames)}):")
    contents.append(types.Part.from_bytes(data=_img_to_png_bytes(base_strip), mime_type="image/png"))
    contents.append("Input 3D wearable parts catalog:")
    contents.append(types.Part.from_bytes(data=_img_to_png_bytes(catalog_img), mime_type="image/png"))
    contents.append(prompt)

    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    txt = resp.text.strip()
    # Strip markdown code fences if present
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(txt)


def _download_mask_bool(url: str, target_hw: tuple[int, int]) -> np.ndarray:
    if url.startswith("data:"):
        b64 = url.split(",", 1)[1]
        raw = base64.b64decode(b64)
    else:
        with urllib.request.urlopen(url, timeout=30) as r:
            raw = r.read()
    im = Image.open(io.BytesIO(raw))
    if im.size != (target_hw[1], target_hw[0]):
        im = im.resize((target_hw[1], target_hw[0]), Image.Resampling.NEAREST)
    arr = np.asarray(im)
    if arr.ndim == 3 and arr.shape[2] == 4:
        # RGBA cutout: alpha channel is the exact mask
        if int((arr[..., 3] < 250).sum()) > 16:
            return arr[..., 3] > 127
        return arr[..., :3].max(axis=-1) > 8
    if arr.ndim == 3:
        # If binary RGB (0/255) or color cutout on black
        if int((arr.max(axis=-1) > 250).sum()) > int((arr.max(axis=-1) > 10).sum()) * 0.5:
            return arr.max(axis=-1) > 127
        return arr.max(axis=-1) > 8
    return arr > 127


def _score_sam_candidate(
    mask: np.ndarray,
    box_px: tuple[int, int, int, int],  # (xmin, ymin, xmax, ymax)
    pos_px: list[tuple[int, int]],
    neg_px: list[tuple[int, int]],
    fg: np.ndarray,
    model_score: float,
    base_same: np.ndarray | None = None,
    m_base_frame: np.ndarray | None = None,
) -> float:
    m = mask & fg
    area = int(m.sum())
    if area < 12:
        return -1e6
    xmin, ymin, xmax, ymax = box_px
    h, w = mask.shape
    box_m = np.zeros_like(mask)
    box_m[max(0, ymin) : min(h, ymax + 1), max(0, xmin) : min(w, xmax + 1)] = True
    box_fg = box_m & fg
    inter = int((m & box_fg).sum())
    union = int((m | box_fg).sum()) + 1e-6
    box_iou = inter / union
    # Fraction of mask lying inside padded box (+15% margin for loose edges)
    pad = max(12, int(0.15 * max(xmax - xmin, ymax - ymin)))
    pad_m = np.zeros_like(mask)
    pad_m[max(0, ymin - pad) : min(h, ymax + pad + 1), max(0, xmin - pad) : min(w, xmax + pad + 1)] = True
    in_pad = float((m & pad_m).sum()) / float(area)

    pos_hit = 0.0
    if pos_px:
        hits = 0
        for px, py in pos_px:
            # 3x3 neighborhood check
            y0, y1 = max(0, py - 2), min(h, py + 3)
            x0, x1 = max(0, px - 2), min(w, px + 3)
            if m[y0:y1, x0:x1].any():
                hits += 1
        pos_hit = hits / len(pos_px)

    neg_hit = 0.0
    if neg_px:
        hits = 0
        for px, py in neg_px:
            y0, y1 = max(0, py - 1), min(h, py + 2)
            x0, x1 = max(0, px - 1), min(w, px + 2)
            if m[y0:y1, x0:x1].any():
                hits += 1
        neg_hit = hits / len(neg_px)

    # Penalize leaking onto bare-base pixels whose RGB is virtually unchanged from bare base
    base_pen = 0.0
    if base_same is not None:
        m_chk = m_base_frame if m_base_frame is not None else m
        area_chk = max(int(m_chk.sum()), 1)
        base_pen = float((m_chk & base_same).sum()) / float(area_chk)

    # Penalize extreme speckle / dithering roughness (perimeter / area)
    trans = int((m[:, 1:] != m[:, :-1]).sum() + (m[1:, :] != m[:-1, :]).sum())
    rough_pen = max(0.0, (trans / float(area)) - 0.25)

    w_box = 0.18 if (pos_px or neg_px) else 0.40
    return (
        w_box * box_iou
        + 0.35 * in_pad
        + 0.45 * pos_hit
        - 0.65 * neg_hit
        + 0.35 * float(model_score)
        - 0.75 * base_pen
        - 0.50 * rough_pen
    )


def normalize_prompt_points_to_xy(
    points: list[list[int]] | None,
    hw: tuple[int, int],
    pts_are_yx: bool,
) -> list[tuple[int, int]]:
    """Convert normalized [0, 1000] Gemini points to pixel (x, y), respecting detected [y, x] vs [x, y] order."""
    h, w = hw
    out: list[tuple[int, int]] = []
    for p in (points or []):
        if len(p) != 2:
            continue
        if pts_are_yx:
            px = int(np.clip(round(float(p[1]) * w / 1000.0), 0, w - 1))
            py = int(np.clip(round(float(p[0]) * h / 1000.0), 0, h - 1))
        else:
            px = int(np.clip(round(float(p[0]) * w / 1000.0), 0, w - 1))
            py = int(np.clip(round(float(p[1]) * h / 1000.0), 0, h - 1))
        out.append((px, py))
    return out


def _segment_instance_sam31(
    image_uri: str,
    fg: np.ndarray,
    sam_prompt: str,
    box_2d: list[int],
    pos_points: list[list[int]],
    neg_points: list[list[int]],
    fal_key: str,
    pts_are_yx: bool = True,
) -> np.ndarray:
    """Segment one part instance using fal-ai/sam-3-1/image (with box + points + prompt & smart selection)."""
    import fal_client

    os.environ["FAL_KEY"] = fal_key
    h, w = fg.shape
    ymin = int(np.clip(round(box_2d[0] * h / 1000.0), 0, h - 1))
    xmin = int(np.clip(round(box_2d[1] * w / 1000.0), 0, w - 1))
    ymax = int(np.clip(round(box_2d[2] * h / 1000.0), ymin + 2, h))
    xmax = int(np.clip(round(box_2d[3] * w / 1000.0), xmin + 2, w))
    box_px = (xmin, ymin, xmax, ymax)

    pos_px = normalize_prompt_points_to_xy(pos_points, (h, w), pts_are_yx=pts_are_yx)
    neg_px = normalize_prompt_points_to_xy(neg_points, (h, w), pts_are_yx=pts_are_yx)

    # Run TWO clean SAM queries: (A) box + point prompts (SAM2/3 geometric), (B) text + box prompt (SAM 3.1 semantic)
    # and pick the mask with the highest combined geometric+semantic consistency score!
    candidates: list[tuple[float, np.ndarray]] = []

    pt_payload = [{"x": x, "y": y, "label": 1} for x, y in pos_px] + [{"x": x, "y": y, "label": 0} for x, y in neg_px]
    box_payload = [{"x_min": xmin, "y_min": ymin, "x_max": xmax, "y_max": ymax}]

    queries = [
        {
            "image_url": image_uri,
            "prompt": sam_prompt,
            "box_prompts": box_payload,
            "apply_mask": False,
            "return_multiple_masks": True,
            "max_masks": 4,
            "include_scores": True,
            "sync_mode": True,
        },
        {
            "image_url": image_uri,
            "box_prompts": box_payload,
            "point_prompts": pt_payload,
            "apply_mask": False,
            "return_multiple_masks": True,
            "max_masks": 4,
            "include_scores": True,
            "sync_mode": True,
        },
        {
            "image_url": image_uri,
            "prompt": sam_prompt,
            "apply_mask": False,
            "return_multiple_masks": True,
            "max_masks": 4,
            "include_scores": True,
            "sync_mode": True,
        },
    ]

    for q in queries:
        try:
            res = fal_client.run("fal-ai/sam-3-1/image", arguments=q)
            masks = res.get("masks") or []
            scores = res.get("scores") or [0.8] * len(masks)
            if not masks and res.get("image") and res["image"].get("url"):
                masks = [res["image"]]
                scores = [0.7]
            for m_obj, sc in zip(masks, scores):
                url = m_obj.get("url") if isinstance(m_obj, dict) else None
                if not url:
                    continue
                m_bool = _download_mask_bool(url, (h, w)) & fg
                val = _score_sam_candidate(m_bool, box_px, pos_px, neg_px, fg, float(sc or 0.5))
                candidates.append((val, m_bool))
        except Exception as e:
            print(f"    [SAM 3.1 warn] prompt='{sam_prompt}' err={e}", flush=True)

    # Fallback: if SAM 3.1 rejects combined box+points, try fal-ai/sam2/image with box+points
    if not candidates or max(c[0] for c in candidates) < 0.25:
        try:
            res2 = fal_client.run(
                "fal-ai/sam2/image",
                arguments={
                    "image_url": image_uri,
                    "box_prompts": box_payload,
                    "prompts": pt_payload,
                    "output_format": "png",
                    "sync_mode": True,
                },
            )
            img_obj = res2.get("image")
            if isinstance(img_obj, dict) and img_obj.get("url"):
                m_bool = _download_mask_bool(img_obj["url"], (h, w)) & fg
                val = _score_sam_candidate(m_bool, box_px, pos_px, neg_px, fg, 0.7)
                candidates.append((val, m_bool))
        except Exception as e:
            print(f"    [SAM2 fallback warn] prompt='{sam_prompt}' err={e}", flush=True)

    if candidates:
        candidates.sort(key=lambda x: -x[0])
        best_mask = candidates[0][1]
        # Clean stray far-away speckles outside 1.35x padded box
        pad = max(18, int(0.20 * max(xmax - xmin, ymax - ymin)))
        pad_m = np.zeros_like(best_mask)
        pad_m[max(0, ymin - pad) : min(h, ymax + pad + 1), max(0, xmin - pad) : min(w, xmax + pad + 1)] = True
        cleaned = best_mask & pad_m
        if cleaned.sum() >= 16:
            return cleaned
        return best_mask

    # Last-resort fallback: FG inside Gemini's box
    fb = np.zeros_like(fg)
    fb[ymin:ymax, xmin:xmax] = True
    return fb & fg


def _detect_points_are_yx(tasks: list[tuple]) -> bool:
    """Geometrically verify whether Gemini returned pos_points as [y, x] (native) vs [x, y]."""
    in_xy = 0
    in_yx = 0
    for _, _, _, _, _, box_2d, pos_points, _ in tasks:
        ymin, xmin, ymax, xmax = box_2d
        pad = 20
        for p in (pos_points or []):
            if len(p) != 2:
                continue
            a, b = float(p[0]), float(p[1])
            if (xmin - pad <= a <= xmax + pad) and (ymin - pad <= b <= ymax + pad):
                in_xy += 1
            if (xmin - pad <= b <= xmax + pad) and (ymin - pad <= a <= ymax + pad):
                in_yx += 1
    return in_yx > in_xy


def _segment_tasks_local_sam2(
    cal_views: dict[str, CalibratedConceptView],
    tasks: list[tuple[str, str, int, str, str, list[int], list[list[int]], list[list[int]]]],
    work_dir: Path,
) -> dict[tuple[str, str], list[tuple[int, str, np.ndarray]]] | None:
    """Run local Apache-2.0 CUDA SAM 2.1 in ONE batched call (~1.8s total, zero API cost)."""
    import subprocess
    import tempfile

    import cv2

    sam2_model = os.environ.get("RIGFIT_SAM2_MODEL_DIR", "facebook/sam2.1-hiera-large")
    vision_py_env = os.environ.get("RIGFIT_SAM2_PYTHON", "")
    vision_py = Path(vision_py_env) if vision_py_env else Path()
    worker_py = Path(__file__).resolve().parent / "sam2_local.py"
    if not worker_py.is_file():
        return None

    pts_yx = _detect_points_are_yx(tasks)
    if pts_yx:
        print("  [Stage 2B] Detected native [y, x] Gemini points -> converting cleanly to pixel (x, y)", flush=True)

    # Precompute unchanged bare-base mask per view (where bare base renders and matches concept RGB closely)
    base_same_by_view: dict[str, np.ndarray] = {}
    for vn, cv in cal_views.items():
        b_alpha = (cv.base_depth.detach().cpu().numpy() < 1e5)
        cdiff = np.abs(cv.rgb.astype(np.float32) - cv.base_rgb.astype(np.float32)).mean(axis=-1)
        base_same_by_view[vn] = b_alpha & (cdiff < 24.0)

    with tempfile.TemporaryDirectory(dir=str(work_dir)) as td:
        tdp = Path(td)
        images_map: dict[str, str] = {}
        for vn, cv in cal_views.items():
            ip = tdp / f"{vn}.png"
            src_rgb = cv.raw_rgb if cv.raw_rgb is not None else cv.rgb
            Image.fromarray(src_rgb).save(ip)
            images_map[vn] = str(ip)

        req_tasks = []
        meta_by_tid: dict[int, tuple] = {}
        for tid, (pname, vn, ii, side, sam_prompt, box_2d, pos_points, neg_points) in enumerate(tasks):
            src_fg = cal_views[vn].raw_fg if cal_views[vn].raw_fg is not None else cal_views[vn].fg
            h, w = src_fg.shape
            ymin = int(np.clip(round(box_2d[0] * h / 1000.0), 0, h - 1))
            xmin = int(np.clip(round(box_2d[1] * w / 1000.0), 0, w - 1))
            ymax = int(np.clip(round(box_2d[2] * h / 1000.0), ymin + 2, h))
            xmax = int(np.clip(round(box_2d[3] * w / 1000.0), xmin + 2, w))
            pos_px = [list(p) for p in normalize_prompt_points_to_xy(pos_points, (h, w), pts_are_yx=pts_yx)]
            neg_px = [list(p) for p in normalize_prompt_points_to_xy(neg_points, (h, w), pts_are_yx=pts_yx)]
            req_tasks.append({
                "id": tid, "view": vn,
                "box_px": [xmin, ymin, xmax, ymax],
                "pos_px": pos_px, "neg_px": neg_px,
            })
            meta_by_tid[tid] = (pname, vn, ii, side, (xmin, ymin, xmax, ymax), pos_px, neg_px)

        req_path = tdp / "req.json"
        out_path = tdp / "out.npz"
        req_path.write_text(json.dumps({"images": images_map, "tasks": req_tasks}), encoding="utf-8")

        # Try in-process if transformers has Sam2Model; otherwise run single fast subprocess in .venv-vision
        ran_ok = False
        try:
            import transformers  # type: ignore
            if hasattr(transformers, "Sam2Model"):
                from rigfit.pipeline.sam2_local import run_sam2_batch
                run_sam2_batch(req_path, out_path, model_dir=sam2_model)
                ran_ok = True
        except Exception:
            ran_ok = False

        if not ran_ok:
            if not vision_py.is_file():
                return None
            proc = subprocess.run(
                [str(vision_py), str(worker_py), str(req_path), str(out_path), str(sam2_model)],
                capture_output=True, text=True, timeout=180,
            )
            if proc.returncode != 0:
                print(f"    [Local SAM 2.1 warn] rc={proc.returncode} err={proc.stderr[-300:]}", flush=True)
                return None

        with np.load(str(out_path)) as data:
            inst_masks: dict[tuple[str, str], list[tuple[int, str, np.ndarray]]] = {}
            for tid, (pname, vn, ii, side, box_px, pos_px, neg_px) in meta_by_tid.items():
                cv_v = cal_views[vn]
                raw_fg = cv_v.raw_fg if cv_v.raw_fg is not None else cv_v.fg
                h, w = raw_fg.shape
                xmin, ymin, xmax, ymax = box_px
                ms = data[f"m_{tid}"]
                scs = data[f"s_{tid}"]
                bsame = base_same_by_view[vn]
                cands: list[tuple[float, np.ndarray]] = []
                for k in range(len(ms)):
                    m_bool = (ms[k] > 0) & raw_fg
                    m_rect = cv_v.warp_mask_to_base(m_bool)
                    val = _score_sam_candidate(
                        m_bool, box_px, pos_px, neg_px, raw_fg, float(scs[k]),
                        base_same=bsame, m_base_frame=m_rect,
                    )
                    cands.append((val, m_bool))
                if cands:
                    cands.sort(key=lambda x: -x[0])
                    best_mask = cands[0][1]
                    pad = max(18, int(0.20 * max(xmax - xmin, ymax - ymin)))
                    pad_m = np.zeros_like(best_mask)
                    pad_m[max(0, ymin - pad) : min(h, ymax + pad + 1), max(0, xmin - pad) : min(w, xmax + pad + 1)] = True
                    cleaned = best_mask & pad_m
                    # Remove tiny stray speckles (<16 px connected components) while keeping genuine multi-piece arches
                    if cleaned.sum() >= 16:
                        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=8)
                        if n_cc > 2:
                            keep = np.zeros_like(cleaned)
                            max_a = int(cc_st[1:, cv2.CC_STAT_AREA].max())
                            min_keep = max(16, int(0.015 * max_a))
                            for ci in range(1, n_cc):
                                if int(cc_st[ci, cv2.CC_STAT_AREA]) >= min_keep:
                                    keep |= (cc_lbl == ci)
                            if keep.sum() >= 16:
                                cleaned = keep
                        mask = cleaned
                    else:
                        mask = best_mask
                else:
                    fb = np.zeros_like(raw_fg)
                    fb[ymin:ymax, xmin:xmax] = True
                    mask = fb & raw_fg
                inst_masks.setdefault((pname, vn), []).append((ii, side, mask))
        return inst_masks


def _topological_layer_sort(part_order: list[str], layer_edges: list[tuple[str, str]]) -> list[str]:
    """Return parts sorted from INNERMOST to OUTERMOST (so outer overwrites inner on visible overlaps)."""
    # Edge (outer, inner) means outer comes AFTER inner in inner->outer order
    order = list(part_order)
    for _ in range(len(order) * 2):
        changed = False
        for outer, inner in layer_edges:
            if outer in order and inner in order:
                io, ii = order.index(outer), order.index(inner)
                if io < ii:
                    order.pop(io)
                    order.insert(order.index(inner) + 1, outer)
                    changed = True
        if not changed:
            break
    return order


def ground_parts_multiview(
    cal_views: dict[str, CalibratedConceptView],
    parts_gpu: dict[str, GpuMesh],
    ren: NvDiffRenderer,
    cache_dir: str | Path | None = None,
    save_proof: str | Path | None = None,
    gemini_model: str = "gemini-3.1-pro-preview",
    frozen_cache: bool = False,
) -> GroundingResult:
    """Run Gemini 3.1 Pro + SAM 2.1/3.1 multi-view grounding (with disk cache for fast iteration!)."""
    env = load_env()
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    part_order = sorted(parts_gpu.keys())
    pid_to_name = {f"PART_{i + 1}": name for i, name in enumerate(part_order)}
    part_ids = [f"PART_{i + 1}" for i in range(len(part_order))]

    cache_path = Path(cache_dir) if cache_dir is not None else None
    prior_raw_gemini: dict[str, Any] | None = None
    if cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)
        j_cache = cache_path / "stage2_grounding.json"
        m_cache = cache_path / "stage2_masks.npz"
        if j_cache.exists() and m_cache.exists():
            meta_chk = json.loads(j_cache.read_text(encoding="utf-8"))
            if frozen_cache or int(meta_chk.get("schema_version", 1)) >= 5:
                res = _load_grounding_cache(j_cache, m_cache, part_order, vnames, cal_views=cal_views)
                res = enforce_3d_visual_hull_consistency(res, cal_views)
                res = infer_part_kinematics_from_geometry(parts_gpu, res, cal_views)
                if save_proof is not None:
                    _save_grounding_proof(cal_views, res, Path(save_proof))
                return res
            prior_raw_gemini = meta_chk.get("raw_gemini_json")
            print("  [Stage 2] Upgrading grounding cache -> v5 (reusing Gemini JSON, re-running local SAM2 + chromaticity albedo prune)...", flush=True)

    # 1. Render purely visual part catalog (NO filenames!)
    catalog = _render_part_catalog_sheet(parts_gpu, part_order, ren, tile=256)
    if cache_path is not None:
        Image.fromarray(catalog).save(cache_path / "stage2_part_catalog.png")

    # 2. Gemini 3.1 Pro structured visual grounding across all 4 views (cached separately from SAM masks!)
    g_raw_cache = (cache_path / "stage2_gemini_raw.json") if cache_path is not None else None
    if g_raw_cache is not None and g_raw_cache.exists():
        print(f"  [Stage 2A] Reusing cached Gemini grounding from {g_raw_cache.name}", flush=True)
        g_json = json.loads(g_raw_cache.read_text(encoding="utf-8"))
    elif prior_raw_gemini is not None:
        print("  [Stage 2A] Reusing raw Gemini JSON from v1 grounding cache", flush=True)
        g_json = prior_raw_gemini
        if g_raw_cache is not None:
            g_raw_cache.write_text(json.dumps(g_json, indent=2), encoding="utf-8")
    else:
        print(f"  [Stage 2A] Calling {gemini_model} for {len(part_order)} parts across {len(vnames)} views...", flush=True)
        g_json = _call_gemini_grounding(
            cal_views, catalog, part_ids, api_key=env["GEMINI_API_KEY"], model_name=gemini_model
        )
        if g_raw_cache is not None:
            g_raw_cache.write_text(json.dumps(g_json, indent=2), encoding="utf-8")

    # 3. Pixel-exact segmentation across all (view, part, instance): prefer local CUDA SAM 2.1 (zero cost, 1.5s),
    # falling back to fal.ai SAM 3.1 only when local weights are unavailable.
    tasks = []
    parts_meta = g_json.get("parts", {})
    for pid, pname in pid_to_name.items():
        pinfo = parts_meta.get(pid, {})
        sam_prompt = str(pinfo.get("sam_prompt", "garment piece")).strip()
        views_d = pinfo.get("views", {})
        for vn in vnames:
            insts = views_d.get(vn, []) or []
            for ii, inst in enumerate(insts):
                box = inst.get("box_2d")
                if not box or len(box) != 4:
                    continue
                side = str(inst.get("side", "center"))
                pos = inst.get("pos_points") or []
                neg = inst.get("neg_points") or []
                tasks.append((pname, vn, ii, side, sam_prompt, box, pos, neg))

    work_dir = cache_path if cache_path is not None else Path.cwd()
    print(f"  [Stage 2B] Running local CUDA SAM 2.1 on {len(tasks)} (view, part, instance) regions...", flush=True)
    inst_masks = _segment_tasks_local_sam2(cal_views, tasks, work_dir=work_dir)
    if inst_masks is None:
        img_uris = {
            vn: _img_to_data_uri(cal_views[vn].raw_rgb if cal_views[vn].raw_rgb is not None else cal_views[vn].rgb)
            for vn in vnames
        }
        fal_key = env.get("FAL_API_KEY", "")
        pts_yx_sam31 = _detect_points_are_yx(tasks)
        print(f"  [Stage 2B] Falling back to fal.ai SAM 3.1 on {len(tasks)} regions in parallel...", flush=True)
        inst_masks = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            fut_map = {
                ex.submit(
                    _segment_instance_sam31,
                    img_uris[vn],
                    cal_views[vn].raw_fg if cal_views[vn].raw_fg is not None else cal_views[vn].fg,
                    sam_prompt, box, pos, neg, fal_key, pts_yx_sam31
                ): (pname, vn, ii, side)
                for (pname, vn, ii, side, sam_prompt, box, pos, neg) in tasks
            }
            for fut in as_completed(fut_map):
                pname, vn, ii, side = fut_map[fut]
                mask = fut.result()
                inst_masks.setdefault((pname, vn), []).append((ii, side, mask))

    # Rectify all raw concept-space SAM masks into the calibrated 3D-base orthographic frame
    # BEFORE albedo/base_same_map cleanup (so masks align pixel-for-pixel with base_rgb & base_alpha!).
    for (pname, vn), lst in list(inst_masks.items()):
        cv = cal_views[vn]
        inst_masks[(pname, vn)] = [(ii, side, cv.warp_mask_to_base(m)) for ii, side, m in lst]

    # Precompute 3D vertex-color palettes (256 samples per part, [0, 1] RGB) for universal albedo leak pruning
    part_palettes: dict[str, np.ndarray] = {}
    for pname in part_order:
        vc = parts_gpu[pname].vcol_proxy.detach().cpu().numpy().astype(np.float32)
        if len(vc) > 256:
            idx_s = np.linspace(0, len(vc) - 1, 256).astype(np.int64)
            vc = vc[idx_s]
        part_palettes[pname] = vc

    def _quantile_palette_dist(rgb_f: np.ndarray, pal: np.ndarray, q: float = 0.0) -> np.ndarray:
        """q-quantile L1 distance from (N, 3) pixels to (M, 3) part vertex palette (q=0.15 ignores 1% trim outliers)."""
        if len(rgb_f) == 0 or len(pal) == 0:
            return np.zeros(len(rgb_f), dtype=np.float32)
        out_d = np.empty(len(rgb_f), dtype=np.float32)
        k_idx = int(np.clip(round(q * (len(pal) - 1)), 0, len(pal) - 1))
        step_c = 4096
        for s0 in range(0, len(rgb_f), step_c):
            chunk = rgb_f[s0 : s0 + step_c]
            diff = np.abs(chunk[:, None, :] - pal[None, :, :]).mean(axis=-1)
            if k_idx == 0:
                out_d[s0 : s0 + step_c] = diff.min(axis=-1)
            else:
                out_d[s0 : s0 + step_c] = np.partition(diff, k_idx, axis=-1)[:, k_idx]
        return out_d

    def _min_palette_dist(rgb_f: np.ndarray, pal: np.ndarray) -> np.ndarray:
        return _quantile_palette_dist(rgb_f, pal, q=0.0)

    # 4. Assemble PartGrounding objects + validate 1-vs-2 multiplicity + build layer edges
    H, W = cal_views[vnames[0]].fg.shape
    parts_out: dict[str, PartGrounding] = {}
    layer_edges: list[tuple[str, str]] = []

    for pid, pname in pid_to_name.items():
        pinfo = parts_meta.get(pid, {})
        inst_cnt = int(pinfo.get("instance_count", 1))

        over_names = []
        for opid in pinfo.get("layer_over") or []:
            if opid in pid_to_name and pid_to_name[opid] != pname:
                over_names.append(pid_to_name[opid])
                layer_edges.append((pname, pid_to_name[opid]))

        m_union: dict[str, np.ndarray] = {}
        m_inst: dict[str, list[tuple[str, np.ndarray]]] = {}
        for vn in vnames:
            entries = sorted(inst_masks.get((pname, vn), []), key=lambda x: x[0])
            u = np.zeros((H, W), dtype=bool)
            lst = []
            for _, side, m in entries:
                u |= m
                lst.append((side, m))
            m_union[vn] = u
            m_inst[vn] = lst

        # Geometric safeguard (RC2): collapse instance_count 2 -> 1 ONLY on POSITIVE single-centered evidence
        # in front or back (never when front/back are empty, e.g. side steps/mirrors visible only on left/right!).
        if inst_cnt == 2:
            fb_max_entries = max(len(m_inst.get("front", [])), len(m_inst.get("back", [])))
            if fb_max_entries == 1:
                pos_single_centered = False
                for fbv in ("front", "back"):
                    if fbv not in m_union or int(m_union[fbv].sum()) < 60:
                        continue
                    fg_xs = np.where(cal_views[fbv].fg)[1]
                    if len(fg_xs) < 16:
                        continue
                    fg_mid = 0.5 * (float(fg_xs.min()) + float(fg_xs.max()))
                    fg_w = max(float(fg_xs.max() - fg_xs.min()), 20.0)
                    # Check connected components: two separated islands means it truly IS a pair!
                    n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(m_union[fbv].astype(np.uint8), connectivity=8)
                    tot_a = float(m_union[fbv].sum())
                    big_ccs = [ci for ci in range(1, n_cc) if int(st_cc[ci, cv2.CC_STAT_AREA]) >= 0.15 * tot_a]
                    m_xs = np.where(m_union[fbv])[1]
                    if len(big_ccs) == 1 and abs(float(m_xs.mean()) - fg_mid) < 0.08 * fg_w:
                        pos_single_centered = True
                if pos_single_centered:
                    inst_cnt = 1

        k_cls_raw = str(pinfo.get("kinematic_class", "")).strip().lower()
        k_cls = k_cls_raw if k_cls_raw in ("rigid", "draped_shell") else ""
        a_mode_raw = str(pinfo.get("attachment_mode", "")).strip().lower()
        a_mode = a_mode_raw if a_mode_raw in ("surface_contact", "socket_cantilever", "detached_floating", "enclosing_wrap") else ""

        parts_out[pname] = PartGrounding(
            part_id=pid,
            name=pname,
            sam_prompt=str(pinfo.get("sam_prompt", "")),
            instance_count=inst_cnt,
            layer_over=over_names,
            masks_union=m_union,
            masks_inst=m_inst,
            boxes_raw=pinfo.get("views", {}),
            notes=str(pinfo.get("notes", "")),
            view_weights={vn: 1.0 for vn in vnames},
            kinematic_class=k_cls or "rigid",
            attachment_mode=a_mode or "surface_contact",
            front_axis=str(pinfo.get("front_axis", "")).strip().lower(),
            up_axis=str(pinfo.get("up_axis", "")).strip().lower(),
        )

    # 5.0 Bare-base albedo leak pruning: strip SAM spill onto unchanged bare-base pixels whose RGB or
    #     lighting-invariant chromaticity matches the bare base far better than the part's bulk 3D palette
    #     (q=0.15 prevents 1-5% trim/tassel accents on a part from matching the entire bare base!).
    base_dist_map: dict[str, np.ndarray] = {}
    base_chroma_dist_map: dict[str, np.ndarray] = {}
    base_same_map: dict[str, np.ndarray] = {}
    rgb_f_map: dict[str, np.ndarray] = {}
    chroma_f_map: dict[str, np.ndarray] = {}
    for vn in vnames:
        cv = cal_views[vn]
        rf = cv.rgb.astype(np.float32) / 255.0
        bf = cv.base_rgb.astype(np.float32) / 255.0
        rgb_f_map[vn] = rf
        r_ch = rf / (rf.sum(axis=-1, keepdims=True) + 0.05)
        b_ch = bf / (bf.sum(axis=-1, keepdims=True) + 0.05)
        chroma_f_map[vn] = r_ch
        b_dist = np.abs(rf - bf).mean(axis=-1)
        c_b_dist = np.abs(r_ch - b_ch).mean(axis=-1)
        base_dist_map[vn] = b_dist
        base_chroma_dist_map[vn] = c_b_dist
        base_same_map[vn] = cv.base_alpha & ((b_dist < 0.125) | ((b_dist < 0.30) & (c_b_dist < 0.095)))

    part_chroma_palettes = {
        pn: pal / (pal.sum(axis=-1, keepdims=True) + 0.05) for pn, pal in part_palettes.items()
    }

    for pname, pg in parts_out.items():
        pal = part_palettes[pname]
        c_pal = part_chroma_palettes[pname]
        for vn in vnames:
            m = pg.masks_union[vn]
            a_orig = int(m.sum())
            if a_orig < 40:
                continue
            cand_leak = m & base_same_map[vn]
            if int(cand_leak.sum()) < 25:
                continue
            ys_l, xs_l = np.nonzero(cand_leak)
            p_dists = _quantile_palette_dist(rgb_f_map[vn][ys_l, xs_l], pal, q=0.25)
            b_dists = base_dist_map[vn][ys_l, xs_l]
            c_p_dists = _quantile_palette_dist(chroma_f_map[vn][ys_l, xs_l], c_pal, q=0.35)
            c_b_dists = base_chroma_dist_map[vn][ys_l, xs_l]
            bad_rgb = (b_dists < 0.125) & (p_dists > np.maximum(0.135, b_dists + 0.050))
            bad_chr = (c_b_dists < 0.075) & (c_p_dists > np.maximum(0.085, c_b_dists + 0.040))
            bad = bad_rgb | bad_chr
            n_bad = int(bad.sum())
            if n_bad >= 20:
                pruned = m.copy()
                pruned[ys_l[bad], xs_l[bad]] = False
                # Remove tiny dust CCs left along the leak boundary (and thin wisps inside base_alpha after heavy strip)
                n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(pruned.astype(np.uint8), connectivity=8)
                min_cc_a = 120 if n_bad > int(0.45 * a_orig) else 20
                for cid in range(1, n_cc):
                    cc_a = int(stats[cid, cv2.CC_STAT_AREA])
                    if cc_a < 20 or (cc_a < min_cc_a and float((cv.base_alpha & (lbl == cid)).sum()) > 0.85 * cc_a):
                        pruned[lbl == cid] = False
                rem = int(pruned.sum())
                if rem < 40:
                    pruned[:] = False
                    pg.masks_union[vn] = pruned
                    pg.masks_inst[vn] = []
                    print(
                        f"  [Stage 2] Bare-base albedo prune: cleared occluded leak view '{pname}' on {vn} ({n_bad}/{a_orig} px bare base)",
                        flush=True,
                    )
                else:
                    pg.masks_union[vn] = pruned
                    pg.masks_inst[vn] = [(s, mi & pruned) for s, mi in pg.masks_inst[vn]]
                    print(
                        f"  [Stage 2] Bare-base albedo prune: stripped {n_bad}/{a_orig} px from '{pname}' on {vn} ({rem} px kept)",
                        flush=True,
                    )

    # 5.1 Epipolar Z-band consistency across views (clips stray vertical mask leaks!)
    for pname, pg in parts_out.items():
        z_mins, z_maxs = [], []
        for vn in vnames:
            ys = np.where(pg.masks_union[vn])[0]
            if len(ys) >= 16:
                cam = cal_views[vn].cam
                z_hi = float(np.dot(cam.center_3d, cam.up)) + (0.5 * H - float(ys.min())) / cam.px_per_m
                z_lo = float(np.dot(cam.center_3d, cam.up)) + (0.5 * H - float(ys.max())) / cam.px_per_m
                z_mins.append(z_lo)
                z_maxs.append(z_hi)
        if len(z_mins) >= 3:
            med_lo = float(np.median(z_mins))
            med_hi = float(np.median(z_maxs))
            pad_z = max(0.08 * (med_hi - med_lo), 0.04)
            z_lo_ok, z_hi_ok = med_lo - pad_z, med_hi + pad_z
            for vn in vnames:
                cam = cal_views[vn].cam
                v_top = int(np.clip(round(0.5 * H - (z_hi_ok - float(np.dot(cam.center_3d, cam.up))) * cam.px_per_m), 0, H))
                v_bot = int(np.clip(round(0.5 * H - (z_lo_ok - float(np.dot(cam.center_3d, cam.up))) * cam.px_per_m), 0, H))
                band = np.zeros((H, W), dtype=bool)
                band[v_top:v_bot, :] = True
                if (pg.masks_union[vn] & band).sum() >= 16:
                    pg.masks_union[vn] &= band
                    pg.masks_inst[vn] = [(s, m & band) for s, m in pg.masks_inst[vn]]

    # 5.2 Universal Duplicate-View Occlusion Pruning (pure epipolar depth disambiguation!)
    #     When two non-layered parts claim >60% identical pixels in view vn (e.g. front collar cloned onto rear pack
    #     in back view), check perpendicular views to see which part lies strictly closer to camera vn; clear the
    #     occluded farther part's duplicate claim!
    layer_pair_set = set(layer_edges) | {(b, a) for a, b in layer_edges}
    for i_a in range(len(part_order)):
        for i_b in range(i_a + 1, len(part_order)):
            pa_n, pb_n = part_order[i_a], part_order[i_b]
            if (pa_n, pb_n) in layer_pair_set:
                continue
            pga, pgb = parts_out[pa_n], parts_out[pb_n]
            for vn in vnames:
                ma, mb = pga.masks_union[vn], pgb.masks_union[vn]
                aa, ab = int(ma.sum()), int(mb.sum())
                if min(aa, ab) < 150:
                    continue
                inter = int((ma & mb).sum())
                if inter / float(min(aa, ab)) < 0.60:
                    continue
                perp = ["left", "right"] if vn in ("front", "back") else ["front", "back"]
                dz_list = []
                for pv in perp:
                    if pv not in cal_views:
                        continue
                    mapv, mbpv = pga.masks_union[pv], pgb.masks_union[pv]
                    aap, abp = int(mapv.sum()), int(mbpv.sum())
                    if min(aap, abp) < 100:
                        continue
                    if int((mapv & mbpv).sum()) / float(min(aap, abp)) > 0.35:
                        continue
                    fg_xs_p = np.where(cal_views[pv].fg)[1]
                    fg_wp = max(float(fg_xs_p.max() - fg_xs_p.min()), 20.0) if len(fg_xs_p) else float(W)
                    sgn = float(np.sign(np.dot(cal_views[pv].cam.right, cal_views[vn].cam.ray)))
                    if abs(sgn) < 0.5:
                        continue
                    za = sgn * float(np.median(np.where(mapv)[1])) / fg_wp
                    zb = sgn * float(np.median(np.where(mbpv)[1])) / fg_wp
                    dz_list.append(za - zb)  # positive => A is FARTHER from camera vn than B
                if dz_list and abs(float(np.mean(dz_list))) >= 0.10:
                    dz_mean = float(np.mean(dz_list))
                    far_n, close_n = (pa_n, pb_n) if dz_mean > 0 else (pb_n, pa_n)
                    pg_far, pg_close = parts_out[far_n], parts_out[close_n]
                    rem = pg_far.masks_union[vn] & (~pg_close.masks_union[vn])
                    if int(rem.sum()) < int(0.25 * pg_close.masks_union[vn].sum()):
                        rem = np.zeros_like(rem)
                    pg_far.masks_union[vn] = rem
                    pg_far.masks_inst[vn] = [(s, m & rem) for s, m in pg_far.masks_inst[vn]]
                    print(
                        f"  [Stage 2] Epipolar occlusion prune: cleared occluded '{far_n}' behind '{close_n}' "
                        f"on {vn} (dz={abs(dz_mean):.2f}, rem={int(rem.sum())} px)",
                        flush=True,
                    )

    # 5.3 Non-layered Albedo Overlap Disambiguation (prevents giant garments from swallowing smaller accessories
    #     of a different color when no layer edge connects them, e.g. white robe vs blue whale tail!)
    for i_a in range(len(part_order)):
        for i_b in range(i_a + 1, len(part_order)):
            pa_n, pb_n = part_order[i_a], part_order[i_b]
            if (pa_n, pb_n) in layer_pair_set:
                continue
            pga, pgb = parts_out[pa_n], parts_out[pb_n]
            pal_a, pal_b = part_palettes[pa_n], part_palettes[pb_n]
            for vn in vnames:
                ov = pga.masks_union[vn] & pgb.masks_union[vn]
                ov_cnt = int(ov.sum())
                if ov_cnt < 40:
                    continue
                ys_o, xs_o = np.nonzero(ov)
                pix = rgb_f_map[vn][ys_o, xs_o]
                da = _min_palette_dist(pix, pal_a)
                db = _min_palette_dist(pix, pal_b)
                a_wins = (da + 0.06) < db
                b_wins = (db + 0.06) < da
                if int(a_wins.sum()) >= 20:
                    m_b_new = pgb.masks_union[vn].copy()
                    m_b_new[ys_o[a_wins], xs_o[a_wins]] = False
                    if int(m_b_new.sum()) >= 25 or int(pgb.masks_union[vn].sum()) < 200:
                        pgb.masks_union[vn] = m_b_new
                        pgb.masks_inst[vn] = [(s, m & m_b_new) for s, m in pgb.masks_inst[vn]]
                if int(b_wins.sum()) >= 20:
                    m_a_new = pga.masks_union[vn].copy()
                    m_a_new[ys_o[b_wins], xs_o[b_wins]] = False
                    if int(m_a_new.sum()) >= 25 or int(pga.masks_union[vn].sum()) < 200:
                        pga.masks_union[vn] = m_a_new
                        pga.masks_inst[vn] = [(s, m & m_a_new) for s, m in pga.masks_inst[vn]]

    # 5.4 Cross-View Geometric Leak Detector & Reliability Weighting (RC2)
    for pname, pg in parts_out.items():
        v_raw = parts_gpu[pname].mesh.vertices.astype(np.float32)
        ext3 = np.sort(np.maximum(v_raw.max(0) - v_raw.min(0), 1e-4))
        max_ar_3d = float(ext3[2] / ext3[0])
        vw_dict: dict[str, float] = {vn: 1.0 for vn in vnames}
        # First: tighten gross SAM box overflow (>1.45x Gemini box width) when box itself is well-localized
        for vn in vnames:
            m = pg.masks_union[vn]
            if int(m.sum()) < 80:
                continue
            raw_insts = pg.boxes_raw.get(vn, []) or []
            if len(raw_insts) == 1 and pg.instance_count == 1:
                b2d = raw_insts[0].get("box_2d")
                if b2d and len(b2d) == 4:
                    cv_v = cal_views[vn]
                    raw_h, raw_w = cv_v.raw_fg.shape if cv_v.raw_fg is not None else (H, W)
                    by0 = int(np.clip(round(b2d[0] * raw_h / 1000.0), 0, raw_h - 1))
                    bx0 = int(np.clip(round(b2d[1] * raw_w / 1000.0), 0, raw_w - 1))
                    by1 = int(np.clip(round(b2d[2] * raw_h / 1000.0), by0 + 2, raw_h))
                    bx1 = int(np.clip(round(b2d[3] * raw_w / 1000.0), bx0 + 2, raw_w))
                    raw_tight = np.zeros((raw_h, raw_w), dtype=bool)
                    raw_tight[by0:by1, bx0:bx1] = True
                    rect_tight = cv_v.warp_mask_to_base(raw_tight)
                    xs_b = np.where(rect_tight)[1]
                    bw = int(xs_b.max() - xs_b.min() + 1) if len(xs_b) > 0 else max(bx1 - bx0, 1)
                    xs_m = np.where(m)[1]
                    mw = int(xs_m.max() - xs_m.min() + 1)
                    if mw > int(1.45 * bw):
                        pad = max(8, int(0.10 * max(bx1 - bx0, by1 - by0)))
                        clip_raw = np.zeros((raw_h, raw_w), dtype=bool)
                        clip_raw[
                            max(0, by0 - pad) : min(raw_h, by1 + pad),
                            max(0, bx0 - pad) : min(raw_w, bx1 + pad),
                        ] = True
                        clip_m = cv_v.warp_mask_to_base(clip_raw)
                        m_clip = m & clip_m
                        if int(m_clip.sum()) >= int(0.30 * m.sum()):
                            pg.masks_union[vn] = m_clip
                            pg.masks_inst[vn] = [(s, mi & m_clip) for s, mi in pg.masks_inst[vn]]
                            print(
                                f"  [Stage 2] Box-overflow clip on '{pname}' {vn}: width {mw}->{int(np.ptp(np.where(m_clip)[1])+1)} px",
                                flush=True,
                            )

        # Second: flag views whose mask width contradicts 3D aspect ratio or opposite view (>1.85x)
        widths_v: dict[str, tuple[int, int, float]] = {}
        for vn in vnames:
            m = pg.masks_union[vn]
            if int(m.sum()) >= 60:
                ys_m, xs_m = np.nonzero(m)
                mw = int(xs_m.max() - xs_m.min() + 1)
                mh = int(ys_m.max() - ys_m.min() + 1)
                fg_xs = np.where(cal_views[vn].fg)[1]
                fg_w = max(float(fg_xs.max() - fg_xs.min()), 20.0) if len(fg_xs) else float(W)
                widths_v[vn] = (mw, mh, fg_w)
        for vn, (mw, mh, fg_w) in widths_v.items():
            is_leak = False
            reason = ""
            # Check aspect ratio violation on single-instance or side views
            if pg.instance_count == 1 or vn in ("left", "right"):
                ar_2d = max(float(mw) / max(float(mh), 1.0), float(mh) / max(float(mw), 1.0))
                if ar_2d > 1.65 * max_ar_3d and (mw / fg_w) > 0.72:
                    is_leak = True
                    reason = f"ar_2d={ar_2d:.2f} > 1.65*ar_3d({max_ar_3d:.2f}) & w_frac={mw/fg_w:.2f}"
            # Check extreme opposite-view width inflation (e.g. spare mount covering 96% truck width on back!)
            opp = {"front": "back", "back": "front", "left": "right", "right": "left"}.get(vn)
            if not is_leak and pg.instance_count == 1 and opp in widths_v:
                mw_o, mh_o, _ = widths_v[opp]
                if mw > 1.85 * mw_o and (mw / fg_w) > 0.75:
                    is_leak = True
                    reason = f"w={mw} > 1.85*opp({mw_o}) & w_frac={mw/fg_w:.2f}"
            # Check non-layered single-instance part covering >88% of full object width on one view when its 3D mesh is compact
            if not is_leak and pg.instance_count == 1 and (mw / fg_w) > 0.88:
                # Compare against perpendicular view width if available
                perps = [p for p in (("left", "right") if vn in ("front", "back") else ("front", "back")) if p in widths_v]
                if perps:
                    p_mw = float(np.median([widths_v[p][0] for p in perps]))
                    p_mh = float(np.median([widths_v[p][1] for p in perps]))
                    # If perp view is compact (much smaller than fg) AND max_ar_3d cannot explain mw/p_mh:
                    if (float(mw) / max(p_mh, 1.0)) > 1.45 * max_ar_3d and (p_mw / fg_w) < 0.55:
                        is_leak = True
                        reason = f"full-width leak w_frac={mw/fg_w:.2f}, mw/p_mh={mw/max(p_mh,1):.2f} vs ar_3d={max_ar_3d:.2f}"
            if is_leak:
                vw_dict[vn] = 0.20
                print(f"  [Stage 2] Leak flagged on '{pname}' {vn} (w=0.20): {reason}", flush=True)
        pg.view_weights = vw_dict

    # 5.5 Universal SAM enclosed-hole repair (prevents ring/harness masks from swallowing visible inner plates!)
    fg_by_view = {vn: cal_views[vn].fg for vn in vnames}
    reversals = _repair_enclosed_hole_masks(parts_out, layer_edges, vnames, fg_by_view=fg_by_view)

    # 6. Build exclusive per-view semantic label map L_v(u, v) in {-1: BG, 0: BASE, 1..K: part}
    #    Innermost painted first, outermost painted last; among non-layered parts, larger painted first so
    #    smaller accessories are never alphabetically erased!
    label_maps = _build_label_maps(parts_out, part_order, layer_edges, fg_by_view, vnames)

    res = GroundingResult(
        parts=parts_out,
        part_order=part_order,
        label_maps=label_maps,
        layer_edges=layer_edges,
        raw_gemini_json=g_json,
        interlock_reversals=reversals,
    )
    res = enforce_3d_visual_hull_consistency(res, cal_views)
    res = infer_part_kinematics_from_geometry(parts_gpu, res, cal_views)

    if cache_path is not None:
        _save_grounding_cache(res, cache_path / "stage2_grounding.json", cache_path / "stage2_masks.npz")
    if save_proof is not None:
        _save_grounding_proof(cal_views, res, Path(save_proof))

    return res


def _repair_enclosed_hole_masks(
    parts_out: dict[str, PartGrounding],
    layer_edges: list[tuple[str, str]],
    vnames: list[str],
    fg_by_view: dict[str, np.ndarray] | None = None,
) -> list[tuple[str, str, str]]:
    """Universal SAM enclosed-hole repair:
    When SAM fills the interior hole of a ring/harness/collar `outer` so completely that it swallows >70%
    of an inner part `inner` while being >1.20x larger on view `vn`, subtract `inner` from `outer` so `inner`
    remains visible in the semantic label map. ONLY record `(outer, inner, vn)` as an interlocking reversal
    when `inner` is topologically ENCLOSED inside `outer` (>=65% of `inner`'s exterior border surrounded by
    `outer` and <=15% touching background — rejecting silhouette-edge slivers!).
    """
    reversals: list[tuple[str, str, str]] = []
    k5 = np.ones((5, 5), np.uint8)
    for outer, inner in layer_edges:
        if outer not in parts_out or inner not in parts_out:
            continue
        po, pi = parts_out[outer], parts_out[inner]
        for vn in vnames:
            m_out = po.masks_union[vn]
            m_in = pi.masks_union[vn]
            a_in = int(m_in.sum())
            a_out = int(m_out.sum())
            if a_in < 100 or a_out <= int(1.20 * a_in):
                continue
            inter = int((m_in & m_out).sum())
            if (inter / float(a_in)) > 0.70:
                # Check true topological enclosure BEFORE subtracting
                b_in = (cv2.dilate(m_in.astype(np.uint8), k5) > 0) & (~m_in)
                b_tot = float(b_in.sum()) + 1e-6
                frac_surr = float((b_in & m_out).sum()) / b_tot
                if fg_by_view is not None and vn in fg_by_view:
                    frac_bg = float((b_in & (~fg_by_view[vn])).sum()) / b_tot
                else:
                    frac_bg = 0.0
                po.masks_union[vn] = m_out & (~m_in)
                po.masks_inst[vn] = [(s, m & (~m_in)) for s, m in po.masks_inst[vn]]
                if frac_surr >= 0.65 and frac_bg <= 0.15:
                    reversals.append((outer, inner, vn))
                    print(
                        f"  [Stage 2] Enclosed-hole REVERSAL: subtracted '{inner}' ({inter}/{a_in} px, "
                        f"surr={frac_surr:.2f}, bg={frac_bg:.2f}) from outer '{outer}' on {vn}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [Stage 2] Overlap carve (no reversal): subtracted '{inner}' ({inter}/{a_in} px, "
                        f"surr={frac_surr:.2f}, bg={frac_bg:.2f}) from outer '{outer}' on {vn}",
                        flush=True,
                    )
    return reversals


def _build_label_maps(
    parts_out: dict[str, PartGrounding],
    part_order: list[str],
    layer_edges: list[tuple[str, str]],
    fg_by_view: dict[str, np.ndarray],
    vnames: list[str],
) -> dict[str, np.ndarray]:
    # Sort non-layered ties by descending total mask area so larger garments paint first and
    # smaller distinct accessories are never alphabetically overwritten!
    area_sorted = sorted(
        part_order,
        key=lambda pn: -sum(int(parts_out[pn].masks_union[vn].sum()) for vn in vnames),
    )
    paint_order = _topological_layer_sort(area_sorted, layer_edges)
    name_to_cid = {name: i + 1 for i, name in enumerate(part_order)}
    label_maps: dict[str, np.ndarray] = {}
    for vn in vnames:
        lbl = np.where(fg_by_view[vn], 0, -1).astype(np.int32)
        for pname in paint_order:
            lbl[parts_out[pname].masks_union[vn]] = name_to_cid[pname]
        label_maps[vn] = lbl
    return label_maps


def rectify_grounding_to_base(
    res: GroundingResult,
    cal_views: dict[str, CalibratedConceptView],
) -> GroundingResult:
    """Warp raw concept-space Stage 2 masks into each view's calibrated 3D-base orthographic frame."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    if not any(cal_views[vn].warp_max_px >= 1e-4 for vn in vnames):
        return res
    for pg in res.parts.values():
        for vn in vnames:
            cv = cal_views[vn]
            if vn in pg.masks_union:
                pg.masks_union[vn] = cv.warp_mask_to_base(pg.masks_union[vn])
            if vn in pg.masks_inst:
                pg.masks_inst[vn] = [(s, cv.warp_mask_to_base(m)) for s, m in pg.masks_inst[vn]]
    fg_by_view = {vn: cal_views[vn].fg for vn in vnames}
    res.label_maps = _build_label_maps(res.parts, res.part_order, res.layer_edges, fg_by_view, vnames)
    return res


def enforce_3d_visual_hull_consistency(
    res: GroundingResult,
    cal_views: dict[str, CalibratedConceptView],
    n_grid: int = 72,
) -> GroundingResult:
    """Unified 3D visibility-aware multi-view visual-hull consistency filter.

    Carves a 3D voxel grid covering the calibrated camera frustum using exact `OrthoCamera.world_to_clip`
    projections across all views. A voxel is supported by view `v` if it projects inside the part's dilated
    mask, is occluded behind `base_depth`, or is occluded by another foreground part in `label_maps`.
    - Disconnected 2D leak islands with <15% reprojected 3D visual-hull support are pruned cleanly.
    - View reliability weights are softly modulated by 3D consistency (preserving hand-drawn artistic curves
      while preventing leaked views from fighting 3D-consistent views in Stages 3 & 4).
    """
    import torch

    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    V = len(vnames)
    if V < 2:
        return res
    S = int(cal_views[vnames[0]].fg.shape[0])
    dev = cal_views[vnames[0]].base_depth.device

    c_mid = np.mean([cal_views[vn].cam.center_3d for vn in vnames], axis=0)
    half_ext = 0.52 * max(float(S) / max(float(cal_views[vn].cam.px_per_m), 1e-4) for vn in vnames)
    axes = [torch.linspace(float(c_mid[i] - half_ext), float(c_mid[i] + half_ext), n_grid, device=dev) for i in range(3)]
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

    u_views: list[torch.Tensor] = []
    v_views: list[torch.Tensor] = []
    z_views: list[torch.Tensor] = []
    inb_views: list[torch.Tensor] = []
    base_d_views: list[torch.Tensor] = []
    for vn in vnames:
        cam = cal_views[vn].cam
        clip = cam.world_to_clip(pts)
        px = (clip[:, 0] + 1.0) * 0.5 * S - 0.5
        py = (clip[:, 1] + 1.0) * 0.5 * S - 0.5
        pz = clip[:, 2]
        ix = torch.round(px).long()
        iy = torch.round(py).long()
        inb = (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
        u_views.append(ix.clamp(0, S - 1))
        v_views.append(iy.clamp(0, S - 1))
        z_views.append(pz)
        inb_views.append(inb)
        base_d_views.append(cal_views[vn].base_depth.to(dev))

    vox_px = max(7, int(np.ceil(2.0 * half_ext / max(n_grid - 1, 1) * float(cal_views[vnames[0]].cam.px_per_m))) + 4)
    k_dil = np.ones((9, 9), np.uint8)
    k_oth = np.ones((7, 7), np.uint8)
    k_proj = np.ones((2 * vox_px + 1, 2 * vox_px + 1), np.uint8)

    any_pruned = False
    for cid, pname in enumerate(res.part_order, start=1):
        pg = res.parts[pname]
        pos_vs = [vi for vi, vn in enumerate(vnames) if int(pg.masks_union[vn].sum()) >= 40]
        if len(pos_vs) < 2:
            pg.visual_hull_coverage = 1.0
            continue

        in_mask_v: list[torch.Tensor] = []
        sup_v: list[torch.Tensor] = []
        for vi, vn in enumerate(vnames):
            m = pg.masks_union[vn]
            m_dil = cv2.dilate(m.astype(np.uint8), k_dil) > 0
            m_t = torch.from_numpy(m_dil).to(dev)
            im_x = inb_views[vi] & m_t[v_views[vi], u_views[vi]]
            in_mask_v.append(im_x)

            lm = res.label_maps[vn]
            other_m = (lm > 0) & (lm != cid)
            other_dil = cv2.dilate(other_m.astype(np.uint8), k_oth) > 0
            other_t = torch.from_numpy(other_dil).to(dev)
            bd = base_d_views[vi][v_views[vi], u_views[vi]]
            occ_other = inb_views[vi] & other_t[v_views[vi], u_views[vi]]
            occ_base = inb_views[vi] & (bd < 1e4) & (z_views[vi] > bd + 0.003)
            sup_v.append(im_x | occ_other | occ_base)

        n_in = torch.stack(in_mask_v, dim=0).sum(dim=0)
        n_sup = torch.stack(sup_v, dim=0).sum(dim=0)
        hull = (n_sup == V) & (n_in >= 2)
        if int(hull.sum().item()) < 8:
            hull = (n_sup >= V - 1) & (n_in >= 2)
        h_idx = torch.nonzero(hull, as_tuple=False).squeeze(-1)
        if h_idx.numel() == 0:
            pg.visual_hull_coverage = 0.0
            continue

        cons_scores: list[float] = []
        for vi in pos_vs:
            vn = vnames[vi]
            proj = np.zeros((S, S), dtype=np.uint8)
            ux = u_views[vi][h_idx].detach().cpu().numpy()
            vy = v_views[vi][h_idx].detach().cpu().numpy()
            proj[vy, ux] = 1
            proj_dil = cv2.dilate(proj, k_proj) > 0

            m = pg.masks_union[vn]
            a_orig = int(m.sum())
            # Prune disconnected 2D leak islands with <15% 3D visual-hull support (only if another island IS supported!)
            n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            if n_cc > 2:
                keep_m = np.zeros_like(m)
                dropped_px = 0
                for cc_id in range(1, n_cc):
                    cc_mask = cc_lbl == cc_id
                    cc_a = int(cc_st[cc_id, cv2.CC_STAT_AREA])
                    cc_sup = float((cc_mask & proj_dil).sum()) / max(float(cc_a), 1.0)
                    if cc_sup >= 0.15:
                        keep_m |= cc_mask
                    else:
                        dropped_px += cc_a
                if dropped_px >= 24 and int(keep_m.sum()) >= 40:
                    pg.masks_union[vn] = keep_m
                    pg.masks_inst[vn] = [(s, mi & keep_m) for s, mi in pg.masks_inst[vn]]
                    m = keep_m
                    a_orig = int(m.sum())
                    any_pruned = True
                    print(
                        f"  [Stage 2 VH] Pruned unsupported 2D leak island on '{pname}' {vn}: "
                        f"-{dropped_px} px ({a_orig} px kept)",
                        flush=True,
                    )

            c_ratio = float((m & proj_dil).sum()) / max(float(a_orig), 1.0)
            cons_scores.append(c_ratio)
            if c_ratio < 0.70:
                prev_w = float(pg.view_weights.get(vn, 1.0))
                vh_w = float(np.clip(0.25 + 0.75 * (c_ratio / 0.70), 0.25, 1.0))
                pg.view_weights[vn] = min(prev_w, vh_w)
        pg.visual_hull_coverage = float(np.mean(cons_scores)) if cons_scores else 1.0

    if any_pruned:
        fg_by_view = {vn: cal_views[vn].fg for vn in vnames}
        res.label_maps = _build_label_maps(res.parts, res.part_order, res.layer_edges, fg_by_view, vnames)
    return res


def classify_part_kinematics(
    instance_count: int,
    hull_fill: float,
    in_bbox_frac: float,
    overlap_base_frac: float,
    med_out: float,
    max_out: float,
    max_d05_px: float,
    max_base_area_frac: float,
    min_other_fg_dist_px: float = 0.0,
    n_vis_views: int = 4,
    vlm_kinematic_class: str = "",
    vlm_attachment_mode: str = "",
) -> tuple[str, str]:
    """Pure, filename-free classification of `(kinematic_class, attachment_mode)` from dimensionless 3D+2D geometry.

    - `kinematic_class` in `{"rigid", "draped_shell"}`
    - `attachment_mode` in `{"surface_contact", "socket_cantilever", "detached_floating", "enclosing_wrap"}`
    """
    # 1. Kinematic class: rigid (Sim(3), no cage deformation) vs draped_shell (bounded anisotropy + cage)
    if instance_count >= 2:
        k_cls = "rigid"
    elif med_out >= 0.70 and overlap_base_frac < 0.12:
        k_cls = "rigid"
    elif (
        (hull_fill < 0.22 and in_bbox_frac < 0.16 and overlap_base_frac >= 0.14)
        or (overlap_base_frac >= 0.18 and n_vis_views >= 4 and med_out < 0.65)
        or (hull_fill < 0.16 and max_base_area_frac >= 0.25 and max_d05_px < 1.5 and n_vis_views >= 3)
    ):
        k_cls = "draped_shell"
    elif vlm_kinematic_class in ("rigid", "draped_shell") and overlap_base_frac >= 0.10:
        k_cls = vlm_kinematic_class
    else:
        k_cls = "rigid"

    # 2. Attachment mode: distinguishes floating / cantilevered protrusions from surface-seated & wrapping parts
    if min_other_fg_dist_px >= 2.0 or (med_out >= 0.82 and overlap_base_frac < 0.025 and hull_fill < 0.15):
        a_mode = "detached_floating"
    elif k_cls == "draped_shell":
        a_mode = "enclosing_wrap"
    elif med_out >= 0.65 or (max_out >= 0.85 and max_d05_px >= 2.0):
        a_mode = "socket_cantilever"
    elif vlm_attachment_mode in ("surface_contact", "socket_cantilever", "detached_floating", "enclosing_wrap"):
        a_mode = vlm_attachment_mode
    else:
        a_mode = "surface_contact"

    return k_cls, a_mode


def compute_convex_hull_fill(
    verts: np.ndarray,
    bvh_local: Any,
    n_samples: int = 512,
    seed: int = 42,
    is_watertight: bool = True,
) -> float:
    """Topology-safe convex-hull volumetric fill ratio via generalized winding-number SDF occupancy.

    Unlike `trimesh.Trimesh.volume`, winding-number occupancy inside the exact Delaunay-tetrahedralized
    convex hull stays positive and accurate on holed or non-manifold AI meshes while distinguishing
    solid volumes (~0.65-1.0) from hollow double-walled shells (~0.02-0.25). Open zero-thickness sheets
    (`is_watertight=False`) have zero enclosed solid volume and return 0.0 directly.
    """
    import torch
    from scipy.spatial import ConvexHull, Delaunay

    if not is_watertight:
        return 0.0
    v_p = np.asarray(verts, dtype=np.float64)
    if len(v_p) < 4:
        return 0.25
    try:
        hull = ConvexHull(v_p)
        hull_verts = v_p[hull.vertices]
        tri = Delaunay(hull_verts)
        simplices = hull_verts[tri.simplices]  # (Ns, 4, 3)
        v0 = simplices[:, 0]
        vols = np.abs(np.linalg.det(simplices[:, 1:] - v0[:, None, :])) / 6.0
        tot_vol = float(vols.sum())
        if tot_vol < 1e-12:
            return 0.25
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(simplices), size=n_samples, p=vols / tot_vol)
        exp_u = rng.exponential(scale=1.0, size=(n_samples, 4))
        bary = exp_u / exp_u.sum(axis=1, keepdims=True)
        pts = np.einsum("ni,nij->nj", bary, simplices[pick]).astype(np.float32)
        sd, _, _ = bvh_local.query_sdf(torch.from_numpy(pts).to(bvh_local.device))
        return float(np.clip((sd < 0.0).float().mean().item(), 0.0, 1.0))
    except Exception:
        return 0.25


def robust_multiview_floating_gap(other_fg_dmins: list[float]) -> float:
    """Require genuine air gap in >= 2 views when multiple views observe the part.

    Eliminates false `detached_floating` triggers from a single noisy/eroded view mask while
    preserving genuine multi-view floating objects (e.g. halos, drones, hovering orbs).
    """
    if not other_fg_dmins:
        return 0.0
    if len(other_fg_dmins) == 1:
        return float(other_fg_dmins[0])
    return float(sorted(other_fg_dmins, reverse=True)[1])


def infer_part_kinematics_from_geometry(
    parts_gpu: dict[str, GpuMesh],
    res: GroundingResult,
    cal_views: dict[str, CalibratedConceptView],
) -> GroundingResult:
    """Populate `kinematic_class` and `attachment_mode` purely from 3D mesh & multi-view mask geometry.

    Runs on both fresh runs (validating VLM hints) and frozen Stage 2 caches (where VLM kinematic fields
    are absent), with zero filename or species priors.
    """
    import torch

    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    if not vnames:
        return res
    b_dt = {
        vn: cv2.distanceTransform((~cal_views[vn].base_alpha).astype(np.uint8), cv2.DIST_L2, 5)
        for vn in vnames
    }
    raw_parts_meta = (res.raw_gemini_json or {}).get("parts", {})
    rng = np.random.default_rng(42)

    for pname in res.part_order:
        pg = res.parts[pname]
        gm = parts_gpu[pname]
        v_p = gm.verts_proxy.detach().cpu().numpy()
        hull_fill = compute_convex_hull_fill(
            v_p, gm.bvh_local, n_samples=512, seed=42, is_watertight=gm.is_watertight
        )

        p_min, p_max = v_p.min(0), v_p.max(0)
        c_pts = p_min + (0.2 + 0.6 * rng.random((256, 3)).astype(np.float32)) * (p_max - p_min)
        sd_c, _, _ = gm.bvh_local.query_sdf(torch.from_numpy(c_pts).to(gm.verts_proxy.device))
        in_bbox_frac = float((sd_c < 0).float().mean().item())

        outs: list[float] = []
        d05s: list[float] = []
        ovl_base_fracs: list[float] = []
        base_a_fracs: list[float] = []
        other_fg_dmins: list[float] = []
        for vn in vnames:
            m = pg.masks_union[vn]
            a = int(m.sum())
            if a < 60:
                continue
            ba = cal_views[vn].base_alpha
            ba_sum = max(float(ba.sum()), 1.0)
            ovl_px = float((m & ba).sum())
            outs.append(1.0 - ovl_px / float(a))
            d05s.append(float(np.percentile(b_dt[vn][m], 5)))
            ovl_base_fracs.append(ovl_px / ba_sum)
            base_a_fracs.append(float(a) / ba_sum)
            # Distance to all OTHER foreground (base + other parts) for detached-floating detection
            other_fg = ba | (cal_views[vn].fg & (~m))
            if other_fg.any():
                dt_other = cv2.distanceTransform((~other_fg).astype(np.uint8), cv2.DIST_L2, 5)
                other_fg_dmins.append(float(dt_other[m].min()))

        med_out = float(np.median(outs)) if outs else 0.0
        max_out = float(max(outs)) if outs else 0.0
        max_d05 = float(max(d05s)) if d05s else 0.0
        ovl_base_frac = float(max(ovl_base_fracs)) if ovl_base_fracs else 0.0
        max_af = float(max(base_a_fracs)) if base_a_fracs else 0.0
        min_other_d = robust_multiview_floating_gap(other_fg_dmins)

        pinfo = raw_parts_meta.get(pg.part_id, {}) if isinstance(raw_parts_meta, dict) else {}
        vlm_k = str(pinfo.get("kinematic_class", "")).strip().lower()
        vlm_a = str(pinfo.get("attachment_mode", "")).strip().lower()

        pg.kinematic_class, pg.attachment_mode = classify_part_kinematics(
            instance_count=pg.instance_count,
            hull_fill=hull_fill,
            in_bbox_frac=in_bbox_frac,
            overlap_base_frac=ovl_base_frac,
            med_out=med_out,
            max_out=max_out,
            max_d05_px=max_d05,
            max_base_area_frac=max_af,
            min_other_fg_dist_px=min_other_d,
            n_vis_views=len(outs),
            vlm_kinematic_class=vlm_k,
            vlm_attachment_mode=vlm_a,
        )
    return res


def _save_grounding_cache(res: GroundingResult, j_path: Path, m_path: Path) -> None:
    meta = {
        "schema_version": 6,
        "mask_space": "base",
        "part_order": res.part_order,
        "layer_edges": res.layer_edges,
        "interlock_reversals": [list(x) for x in res.interlock_reversals],
        "raw_gemini_json": res.raw_gemini_json,
        "parts": {},
    }
    arrs: dict[str, np.ndarray] = {}
    for vn, lm in res.label_maps.items():
        arrs[f"label__{vn}"] = lm
    for pname, pg in res.parts.items():
        inst_sides = {}
        for vn, lst in pg.masks_inst.items():
            inst_sides[vn] = [s for s, _ in lst]
            for idx, (_, m) in enumerate(lst):
                arrs[f"inst__{pname}__{vn}__{idx}"] = m.astype(np.uint8)
        for vn, m in pg.masks_union.items():
            arrs[f"union__{pname}__{vn}"] = m.astype(np.uint8)
        meta["parts"][pname] = {
            "part_id": pg.part_id,
            "sam_prompt": pg.sam_prompt,
            "instance_count": pg.instance_count,
            "layer_over": pg.layer_over,
            "boxes_raw": pg.boxes_raw,
            "notes": pg.notes,
            "inst_sides": inst_sides,
            "view_weights": pg.view_weights,
            "kinematic_class": pg.kinematic_class,
            "attachment_mode": pg.attachment_mode,
            "front_axis": pg.front_axis,
            "up_axis": pg.up_axis,
            "visual_hull_coverage": pg.visual_hull_coverage,
        }
    j_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez_compressed(m_path, **arrs)


def _load_grounding_cache(
    j_path: Path,
    m_path: Path,
    part_order: list[str],
    vnames: list[str],
    cal_views: dict[str, CalibratedConceptView] | None = None,
) -> GroundingResult:
    meta = json.loads(j_path.read_text(encoding="utf-8"))
    npz = np.load(m_path)
    parts_out: dict[str, PartGrounding] = {}
    for pname in part_order:
        pm = meta["parts"][pname]
        m_u = {vn: npz[f"union__{pname}__{vn}"].astype(bool) for vn in vnames}
        m_i = {}
        for vn in vnames:
            sides = pm["inst_sides"].get(vn, [])
            m_i[vn] = [(s, npz[f"inst__{pname}__{vn}__{idx}"].astype(bool)) for idx, s in enumerate(sides)]
        vw = pm.get("view_weights") or {vn: 1.0 for vn in vnames}
        parts_out[pname] = PartGrounding(
            part_id=pm["part_id"],
            name=pname,
            sam_prompt=pm["sam_prompt"],
            instance_count=int(pm["instance_count"]),
            layer_over=list(pm["layer_over"]),
            masks_union=m_u,
            masks_inst=m_i,
            boxes_raw=pm["boxes_raw"],
            notes=pm.get("notes", ""),
            view_weights={vn: float(vw.get(vn, 1.0)) for vn in vnames},
            kinematic_class=str(pm.get("kinematic_class", "rigid")),
            attachment_mode=str(pm.get("attachment_mode", "surface_contact")),
            front_axis=str(pm.get("front_axis", "")),
            up_axis=str(pm.get("up_axis", "")),
            visual_hull_coverage=float(pm.get("visual_hull_coverage", 1.0)),
        )
    layer_edges = [tuple(e) for e in meta["layer_edges"]]
    raw_labels = {vn: npz[f"label__{vn}"].astype(np.int32) for vn in vnames}
    saved_rev = [tuple(x) for x in meta.get("interlock_reversals", [])]
    res = GroundingResult(
        parts=parts_out,
        part_order=part_order,
        label_maps=raw_labels,
        layer_edges=layer_edges,
        raw_gemini_json=meta["raw_gemini_json"],
        interlock_reversals=saved_rev,
    )
    if cal_views is not None and meta.get("mask_space", "raw") != "base":
        res = rectify_grounding_to_base(res, cal_views)
    return res


_PALETTE = [
    (230, 75, 75),    # 1: red
    (45, 195, 145),   # 2: teal
    (245, 195, 65),   # 3: gold
    (245, 130, 50),   # 4: orange
    (150, 95, 240),   # 5: purple
    (75, 165, 245),   # 6: sky blue
]


def _save_grounding_proof(
    cal_views: dict[str, CalibratedConceptView],
    res: GroundingResult,
    out_path: Path,
) -> None:
    """Save visual proof plate: Concept, Composite Label Overlay, and Individual Part Mask Cutouts."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    rows = []

    # Row 1: Composite semantic label overlay (BASE=white tint, each PART=distinct color)
    ov_tiles = []
    for vn in vnames:
        c = cal_views[vn].rgb.astype(np.float32)
        lm = res.label_maps[vn]
        ov = c.copy()
        # Subtle dark tint on BG
        ov[lm == -1] = 28.0
        for cid, pname in enumerate(res.part_order, start=1):
            col = np.array(_PALETTE[(cid - 1) % len(_PALETTE)], dtype=np.float32)
            m = lm == cid
            ov[m] = 0.45 * c[m] + 0.55 * col[None, :]
            # Crisp 2px contour
            e = cv2.Canny((m.astype(np.uint8) * 255), 50, 150) > 0
            ov[e] = col
        ov_tiles.append(ov.clip(0, 255).astype(np.uint8))
    rows.append(np.concatenate(ov_tiles, axis=1))

    # Rows 2..K+1: Each individual part's SAM 3.1 mask highlighted cleanly over dimmed concept
    for cid, pname in enumerate(res.part_order, start=1):
        pg = res.parts[pname]
        col = np.array(_PALETTE[(cid - 1) % len(_PALETTE)], dtype=np.uint8)
        ptiles = []
        for vn in vnames:
            c = cal_views[vn].rgb
            m = pg.masks_union[vn]
            tile = (c.astype(np.float32) * 0.28).astype(np.uint8)
            tile[m] = c[m]
            e = cv2.Canny((m.astype(np.uint8) * 255), 50, 150) > 0
            e = cv2.dilate(e.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            tile[e] = col
            ptiles.append(tile)
        strip = np.concatenate(ptiles, axis=1)
        banner = Image.new("RGB", (strip.shape[1], 30), (24, 28, 36))
        draw = ImageDraw.Draw(banner)
        draw.rectangle([10, 6, 28, 24], fill=tuple(int(x) for x in col))
        draw.text(
            (36, 7),
            f"{pg.part_id} [{pname}]  cnt={pg.instance_count}  over={pg.layer_over}  sam='{pg.sam_prompt}'",
            fill=(240, 244, 248),
        )
        rows.append(np.concatenate([np.asarray(banner), strip], axis=0))

    plate = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(plate).save(out_path)
