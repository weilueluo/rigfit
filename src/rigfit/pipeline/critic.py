"""V5 Stage 6: Gemini 3.1 Pro Visual QA Critic & Targeted Auto-Repair Loop.

Compares 4-view V5 Stage 5 Final Renders (Textured + By-Part color-coded) directly against
the 4-view Concept Art using Gemini 3.1 Pro Preview (v1beta, zero filename leakage).

For every part (identified anonymously by By-Part color swatch PART_1..PART_K), outputs:
  - score (1..10)
  - status: ok | wrong_rotation | flipped_chirality | too_small | too_large | misaligned_position | clipping
  - issue: concise factual description

If any part scores <= 6 with an actionable geometric defect (`wrong_rotation` or `flipped_chirality`),
proposes targeted Stage 3 overrides so the orchestrator can re-run and monotonically keep the better pass.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from rigfit.core.types import Mesh
from rigfit.pipeline.calibrate import CalibratedConceptView
from rigfit.pipeline.common import CARDINAL_VIEWS, NvDiffRenderer, build_gpu_mesh, load_env
from rigfit.pipeline.deform import _PART_COLORS

_COLOR_NAMES = ["RED", "GREEN", "YELLOW", "ORANGE", "PURPLE", "BLUE"]


@dataclass
class PartCritique:
    name: str
    score: int
    status: str
    issue: str


@dataclass
class CriticResult:
    overall_score: int
    parts: dict[str, PartCritique]
    summary: str
    raw_json: dict
    elapsed_s: float


def _render_critic_sheet(
    base_mesh: Mesh,
    part_meshes: list[Mesh],
    part_order: list[str],
    cal_views: dict[str, CalibratedConceptView],
    ren: NvDiffRenderer,
    device: str = "cuda",
    mirror_of: dict[str, str] | None = None,
) -> tuple[np.ndarray, dict[str, str]]:
    """Render 3-row visual critique sheet + return mapping {'PART_1': (pname, COLOR_NAME)}."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    cams = [cal_views[vn].cam for vn in vnames]
    RES = 384

    base_gpu = build_gpu_mesh(base_mesh, "base", center=False, proxy_faces=len(base_mesh.faces), bvh_faces=2000, device=device)
    part_gpus = [build_gpu_mesh(m, m.name, center=False, proxy_faces=len(m.faces), bvh_faces=2000, device=device) for m in part_meshes]

    v_list = [base_gpu.verts_full]
    f_list = [base_gpu.faces_full]
    n_list = [base_gpu.norms_full]
    c_tex = [base_gpu.vcol_full]
    c_bp = [torch.full_like(base_gpu.vcol_full, 0.86)]
    off = base_gpu.verts_full.shape[0]

    idx_map = {pn: i for i, pn in enumerate(part_order)}
    tag_to_name: dict[str, str] = {}
    legend_parts: list[str] = []
    for i, pn in enumerate(part_order):
        tag = f"PART_{i + 1}"
        cname = _COLOR_NAMES[i % len(_COLOR_NAMES)]
        tag_to_name[tag] = pn
        legend_parts.append(f"{tag}={cname}")

    ms = mirror_of if mirror_of is not None else {}
    for m, gm in zip(part_meshes, part_gpus):
        bn = ms.get(m.name, m.name[:-7] if (mirror_of is None and m.name.endswith("_mirror")) else m.name)
        ci = idx_map.get(bn, 0)
        col = _PART_COLORS[ci % len(_PART_COLORS)]
        v_list.append(gm.verts_full)
        f_list.append(gm.faces_full + off)
        n_list.append(gm.norms_full)
        c_tex.append(gm.vcol_full)
        c_bp.append(torch.tensor(col, device=device, dtype=torch.float32).view(1, 3).expand(gm.verts_full.shape[0], 3))
        off += gm.verts_full.shape[0]

    V_all = torch.cat(v_list, dim=0)
    F_all = torch.cat(f_list, dim=0)
    N_all = torch.cat(n_list, dim=0)
    rgb_tex, _, _ = ren.render_views_vcol(V_all, F_all, torch.cat(c_tex, dim=0), N_all, cams, resolution=RES, shade=True, bg_color=0.47)
    rgb_bp, _, _ = ren.render_views_vcol(V_all, F_all, torch.cat(c_bp, dim=0), N_all, cams, resolution=RES, shade=True, bg_color=0.47)

    r1 = np.concatenate([cv2.resize(cal_views[vn].rgb, (RES, RES)) for vn in vnames], axis=1)
    r2 = np.concatenate([(rgb_tex[vi].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8) for vi in range(len(vnames))], axis=1)
    r3 = np.concatenate([(rgb_bp[vi].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8) for vi in range(len(vnames))], axis=1)
    sheet = np.concatenate([r1, r2, r3], axis=0)

    # Subtle top bar labeling rows & color legend
    hdr = np.full((34, sheet.shape[1], 3), 38, dtype=np.uint8)
    txt = f"Row1: Concept | Row2: 3D Assembly | Row3 By-Part: {'  '.join(legend_parts)}"
    cv2.putText(hdr, txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
    return np.concatenate([hdr, sheet], axis=0), tag_to_name


def _call_gemini_critic(sheet_rgb: np.ndarray, part_tags: list[str], legend_str: str) -> dict:
    env = load_env()
    api_key = env.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(sheet_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode critic sheet")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = f"""You are a strict 3D character assembly QA critic.
The attached image shows a 3D character assembled from separate wearable parts across 4 views (Front, Left, Back, Right):
- Row 1: Target Concept Art (ground truth)
- Row 2: Our 3D Assembled Model (textured)
- Row 3: Our 3D Assembled Model (color-coded by part: {legend_str}; base character is white)

Carefully inspect EVERY part ({', '.join(part_tags)}) across all 4 views against Row 1 Concept Art:
- Is it in the right 3D location and scale?
- Is it facing the right direction (NOT rotated 90/180 deg, NOT mirrored left/right with buckles/asymmetric details on the wrong side)?
- Does it sit naturally without severe clipping or floating?
- Be honest and strict: only flag status="wrong_rotation" or "flipped_chirality" if you clearly see a 90/180 deg rotation or left/right mirror error. Minor texture differences from the 3D generator are NOT assembly errors.

Return ONLY valid JSON matching this schema:
{{
  "overall_score": <int 1-10>,
  "summary": "<1 concise sentence>",
  "parts": {{
    "PART_1": {{
      "score": <int 1-10>,
      "status": "<ok|wrong_rotation|flipped_chirality|too_small|too_large|misaligned_position|clipping>",
      "issue": "<concise description or none>"
    }}
  }}
}}"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-pro-preview:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(txt)


def critique_assembly_stage6(
    base_mesh: Mesh,
    part_meshes: list[Mesh],
    part_order: list[str],
    cal_views: dict[str, CalibratedConceptView],
    ren: NvDiffRenderer,
    cache_path: str | Path | None = None,
    device: str = "cuda",
    mirror_of: dict[str, str] | None = None,
) -> CriticResult:
    """Run Gemini 3.1 Pro visual QA critique across all 4 views."""
    t0 = time.perf_counter()
    sheet, tag_to_name = _render_critic_sheet(
        base_mesh, part_meshes, part_order, cal_views, ren, device=device, mirror_of=mirror_of
    )
    tags = [f"PART_{i + 1}" for i in range(len(part_order))]
    legend_str = ", ".join(f"PART_{i + 1}={_COLOR_NAMES[i % len(_COLOR_NAMES)]}" for i in range(len(part_order)))

    if cache_path is not None and Path(cache_path).exists():
        raw = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    else:
        raw = _call_gemini_critic(sheet, tags, legend_str)
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(json.dumps(raw, indent=2), encoding="utf-8")

    parts_out: dict[str, PartCritique] = {}
    for tag, pname in tag_to_name.items():
        info = raw.get("parts", {}).get(tag, {})
        parts_out[pname] = PartCritique(
            name=pname,
            score=int(info.get("score", 8)),
            status=str(info.get("status", "ok")),
            issue=str(info.get("issue", "none")),
        )

    dt = time.perf_counter() - t0
    res = CriticResult(
        overall_score=int(raw.get("overall_score", 8)),
        parts=parts_out,
        summary=str(raw.get("summary", "")),
        raw_json=raw,
        elapsed_s=dt,
    )
    print(f"  [Stage 6] Gemini 3.1 Pro Critic: overall={res.overall_score}/10 ({dt:.1f}s) — {res.summary}", flush=True)
    for pn, pc in res.parts.items():
        print(f"    {pn:18s}: {pc.score}/10 [{pc.status}] {pc.issue}", flush=True)
    return res
