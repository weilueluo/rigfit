"""Fast batched local Apache-2.0 SAM 2.1 segmentation worker (CUDA, zero API cost).

Invoked either directly in-process (when `transformers` >= 4.55 provides `Sam2Model`) or as a single
batched subprocess via `RIGFIT_SAM2_PYTHON` so Stage 2 encodes the 4 concept views once and generates
multi-prompt multi-mask proposals for every (view, part, instance).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_MODEL_ID = os.environ.get("RIGFIT_SAM2_MODEL_DIR", "facebook/sam2.1-hiera-large")


def run_sam2_batch(
    req_json_path: str | Path,
    out_npz_path: str | Path,
    model_dir: str | Path = DEFAULT_MODEL_ID,
    device: str = "cuda",
) -> None:
    import torch
    from transformers import Sam2Model, Sam2Processor

    req = json.loads(Path(req_json_path).read_text(encoding="utf-8"))
    images_map: dict[str, str] = req["images"]
    tasks: list[dict] = req["tasks"]

    model_path = str(model_dir)
    local_only = Path(model_path).exists()
    processor = Sam2Processor.from_pretrained(model_path, local_files_only=local_only)
    dtype = torch.float32
    model = Sam2Model.from_pretrained(model_path, local_files_only=local_only, dtype=dtype).to(device).eval()

    by_view: dict[str, list[dict]] = {}
    for t in tasks:
        by_view.setdefault(t["view"], []).append(t)

    arrays: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for vn, vtasks in by_view.items():
            img = Image.open(images_map[vn]).convert("RGB")
            w, h = img.size
            img_in = processor(images=img, return_tensors="pt").to(device)
            if device == "cuda":
                img_in["pixel_values"] = img_in["pixel_values"].to(dtype)
            img_emb = model.get_image_embeddings(img_in["pixel_values"])
            orig_sizes = img_in["original_sizes"]

            for t in vtasks:
                tid = str(t["id"])
                box = t["box_px"]
                pos = t.get("pos_px") or []
                neg = t.get("neg_px") or []
                pts = [[float(x), float(y)] for x, y in pos] + [[float(x), float(y)] for x, y in neg]
                lbls = [1] * len(pos) + [0] * len(neg)

                combos: list[tuple[list | None, list | None, list | None]] = [
                    ([[list(map(float, box))]], [[pts]] if pts else None, [[lbls]] if pts else None),
                    ([[list(map(float, box))]], None, None),
                ]
                if pos:
                    combos.append((None, [[pts]], [[lbls]]))

                cand_masks: list[np.ndarray] = []
                cand_scores: list[float] = []
                for bx, pt, lb in combos:
                    kw: dict = {"images": img, "return_tensors": "pt"}
                    if bx is not None:
                        kw["input_boxes"] = bx
                    if pt is not None:
                        kw["input_points"] = pt
                        kw["input_labels"] = lb
                    pin = processor(**kw).to(device)
                    call_kw: dict = {
                        "image_embeddings": img_emb,
                        "multimask_output": True,
                    }
                    if "input_boxes" in pin:
                        call_kw["input_boxes"] = pin["input_boxes"].to(dtype) if device == "cuda" else pin["input_boxes"]
                    if "input_points" in pin:
                        call_kw["input_points"] = pin["input_points"].to(dtype) if device == "cuda" else pin["input_points"]
                        call_kw["input_labels"] = pin["input_labels"]
                    out = model(**call_kw)
                    masks_pp = processor.post_process_masks(out.pred_masks.float().cpu(), orig_sizes)[0]
                    m_np = masks_pp[0].numpy() > 0.0
                    sc_np = out.iou_scores[0, 0].float().cpu().numpy()
                    for k in range(m_np.shape[0]):
                        cand_masks.append(m_np[k].astype(np.uint8))
                        cand_scores.append(float(sc_np[k]))

                arrays[f"m_{tid}"] = np.stack(cand_masks, axis=0) if cand_masks else np.zeros((0, h, w), dtype=np.uint8)
                arrays[f"s_{tid}"] = np.asarray(cand_scores, dtype=np.float32)

    np.savez_compressed(str(out_npz_path), **arrays)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: sam2_local.py <req.json> <out.npz> [model_dir]")
    mdir = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_MODEL_ID
    run_sam2_batch(sys.argv[1], sys.argv[2], model_dir=mdir)
