"""Hugging Face Gradio Space for RigFit — Concept-Guided 3D Assembly."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from rigfit.codecs.gltf import GltfCodec

try:
    import gradio as gr
except ImportError:  # pragma: no cover - allows headless unit tests without Gradio
    gr = None  # type: ignore[assignment]

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    spaces = None

CARDINAL_VIEWS: tuple[str, ...] = ("front", "left", "back", "right")
VALID_AXES: tuple[str, ...] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def _gpu_decorator(fn):
    if spaces is not None and hasattr(spaces, "GPU"):
        return spaces.GPU(duration=180)(fn)
    return fn


def _resolve_file_path(item: Any) -> Path | None:
    if item is None:
        return None
    if isinstance(item, (str, Path)):
        p = Path(item)
        return p if p.exists() else None
    name = getattr(item, "name", None)
    if name:
        p = Path(name)
        return p if p.exists() else None
    return None


def _runtime_status() -> tuple[bool, str]:
    """Check whether CUDA, nvdiffrast, and GEMINI_API_KEY are available for assembly."""
    if importlib.util.find_spec("torch") is None:
        return False, "PyTorch is not installed. Install with `pip install -e '.[gpu]'`."
    import torch

    if not torch.cuda.is_available():
        return (
            False,
            "CUDA GPU required for full 5-stage assembly. "
            "Run on a ZeroGPU / CUDA Space (or local NVIDIA GPU).",
        )
    if importlib.util.find_spec("nvdiffrast") is None:
        return (
            False,
            "`nvdiffrast` is not installed. Run:\n"
            "`pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git`",
        )
    if not os.environ.get("GEMINI_API_KEY"):
        return (
            False,
            "`GEMINI_API_KEY` environment variable is not set (required for Stage 2 semantic grounding).",
        )
    return True, f"CUDA GPU ready ({torch.cuda.get_device_name(0)})"


def inspect_glb(path: str | Path) -> dict[str, Any]:
    """Inspect a glTF/GLB file using RigFit's pure-Python codec."""
    asset = GltfCodec().read(Path(path))
    meshes = [
        {
            "name": m.name,
            "vertices": int(len(m.vertices)),
            "faces": int(len(m.faces)),
            "skinned": m.skin is not None,
        }
        for m in asset.meshes
    ]
    return {
        "file": str(Path(path).name),
        "mesh_count": len(meshes),
        "meshes": meshes,
        "joint_count": len(asset.skeleton.joint_names) if asset.skeleton is not None else 0,
        "animation_count": len(asset.animations),
    }


def _make_turnaround_placeholder(label: str, color: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (256, 256), (245, 247, 250))
    draw = ImageDraw.Draw(im)
    draw.ellipse((96, 24, 160, 88), fill=(160, 170, 185))
    draw.rounded_rectangle((76, 86, 180, 190), radius=18, fill=color)
    draw.rectangle((92, 188, 120, 240), fill=(130, 140, 155))
    draw.rectangle((136, 188, 164, 240), fill=(130, 140, 155))
    draw.polygon([(84, 34), (172, 34), (128, 4)], fill=(215, 165, 65))
    draw.text((10, 10), label.upper(), fill=(40, 45, 60))
    return im


def generate_synthetic_example(
    work_dir: Path | None = None,
) -> tuple[str, list[str], dict[str, str], str]:
    """Generate a synthetic base mesh, 2 unplaced parts, and 4 turnaround PNGs."""
    root = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="rigfit_demo_"))
    ex_dir = root / "synthetic_example"
    views_dir = ex_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    def _y_capsule(height: float, radius: float) -> trimesh.Trimesh:
        m = trimesh.creation.capsule(height=height, radius=radius, count=[12, 20])
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
        return m

    torso = _y_capsule(0.48, 0.16)
    torso.apply_scale([1.15, 1.0, 0.78])
    torso.apply_translation([0.0, 1.15, 0.0])

    head = trimesh.creation.icosphere(subdivisions=2, radius=0.11)
    head.apply_translation([0.0, 1.66, 0.0])

    body_parts = [torso, head]
    for sx in (-1.0, 1.0):
        leg = _y_capsule(0.66, 0.07)
        leg.apply_translation([sx * 0.10, 0.42, 0.0])
        body_parts.append(leg)
        arm = _y_capsule(0.44, 0.05)
        arm.apply_transform(trimesh.transformations.rotation_matrix(sx * 0.28, [0.0, 0.0, 1.0]))
        arm.apply_translation([sx * 0.30, 1.18, 0.0])
        body_parts.append(arm)

    base_mesh = trimesh.util.concatenate(body_parts)
    base_mesh.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[145, 155, 170, 255], metallicFactor=0.1, roughnessFactor=0.75
        )
    )
    base_path = ex_dir / "base.glb"
    base_mesh.export(base_path)

    hat = trimesh.creation.cone(radius=0.15, height=0.26, sections=24)
    hat.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0]))
    hat.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[215, 165, 65, 255], metallicFactor=0.15, roughnessFactor=0.6
        )
    )
    hat_path = ex_dir / "hat.glb"
    hat.export(hat_path)

    armor = trimesh.creation.box(extents=[0.24, 0.24, 0.06])
    armor.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[55, 130, 195, 255], metallicFactor=0.65, roughnessFactor=0.35
        )
    )
    armor_path = ex_dir / "chest_armor.glb"
    armor.export(armor_path)

    view_colors = {
        "front": (55, 130, 195),
        "left": (70, 140, 200),
        "back": (50, 115, 180),
        "right": (70, 140, 200),
    }
    view_paths: dict[str, str] = {}
    for name, color in view_colors.items():
        vp = views_dir / f"{name}.png"
        _make_turnaround_placeholder(name, color).save(vp)
        view_paths[name] = str(vp)

    info = inspect_glb(base_path)
    msg = (
        f"Loaded synthetic example (`base.glb`: {info['meshes'][0]['faces']:,} faces + "
        f"`hat.glb`, `chest_armor.glb`, and 4 turnaround views)."
    )
    return str(base_path), [str(hat_path), str(armor_path)], view_paths, msg


def stage_scene_directory(
    scene_dir: Path,
    base_path: Path,
    part_paths: list[Path],
    views: dict[str, Any],
    *,
    up_axis: str = "+Y",
    forward_axis: str = "+Z",
) -> Path:
    """Stage base.glb, parts_raw/, views/, and meta.json for RigFit assembly."""
    if up_axis not in VALID_AXES or forward_axis not in VALID_AXES or up_axis[1] == forward_axis[1]:
        raise ValueError(f"Invalid orthogonal axis pair: up={up_axis!r}, forward={forward_axis!r}")

    parts_dir = scene_dir / "parts_raw"
    views_dir = scene_dir / "views"
    parts_dir.mkdir(parents=True, exist_ok=True)
    views_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(base_path, scene_dir / "base.glb")
    for idx, part in enumerate(part_paths, start=1):
        stem = part.stem if part.stem.lower() != "base" else f"part_{idx}"
        shutil.copy2(part, parts_dir / f"{stem}.glb")

    saved_views = 0
    for name in CARDINAL_VIEWS:
        img = views.get(name)
        if img is None:
            continue
        dst = views_dir / f"{name}.png"
        if isinstance(img, (str, Path)):
            with Image.open(img) as im:
                im.convert("RGB").save(dst)
        elif isinstance(img, Image.Image):
            img.convert("RGB").save(dst)
        else:
            Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB").save(dst)
        saved_views += 1

    if saved_views == 0:
        raise ValueError("Provide at least one concept turnaround image (e.g., front.png).")

    (scene_dir / "meta.json").write_text(
        json.dumps({"up_axis": up_axis, "forward_axis": forward_axis}, indent=2) + "\n",
        encoding="utf-8",
    )
    return scene_dir


def _load_assemble_scene():
    from rigfit.pipeline.pipeline import assemble_scene

    return assemble_scene


@_gpu_decorator
def run_assembly(
    base_file: Any,
    part_files: list[Any] | None,
    front_img: Any,
    left_img: Any = None,
    back_img: Any = None,
    right_img: Any = None,
    *,
    up_axis: str = "+Y",
    forward_axis: str = "+Z",
    run_critic: bool = False,
    work_dir: Path | None = None,
) -> tuple[str | None, str | None, str, dict[str, Any]]:
    """Run RigFit's 5-stage neural assembly pipeline on uploaded assets."""
    ok, status_msg = _runtime_status()
    if not ok:
        return None, None, f"### GPU Runtime Unavailable\n\n{status_msg}", {
            "status": "unavailable",
            "available": False,
            "message": status_msg,
        }

    base_path = _resolve_file_path(base_file)
    resolved_parts = [p for p in (_resolve_file_path(f) for f in (part_files or [])) if p is not None]
    if base_path is None or not resolved_parts:
        return (
            None,
            None,
            "### Input Needed\n\nUpload a `base.glb`, at least one part `.glb`, and at least `front` concept art.",
            {"status": "error", "available": True, "message": "Missing base or part GLBs."},
        )

    root = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="rigfit_run_"))
    scene_dir = root / "scene"
    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        stage_scene_directory(
            scene_dir,
            base_path,
            resolved_parts,
            {"front": front_img, "left": left_img, "back": back_img, "right": right_img},
            up_axis=up_axis,
            forward_axis=forward_axis,
        )
    except ValueError as exc:
        return None, None, f"### Input Error\n\n{exc}", {
            "status": "error",
            "available": True,
            "message": str(exc),
        }

    assemble_scene = _load_assemble_scene()
    report = assemble_scene(
        scene_dir=scene_dir,
        out_dir=out_dir,
        run_critic=bool(run_critic),
        device="cuda",
    )

    glb_path = str(report.get("glb") or (out_dir / f"{scene_dir.name}_assembled.glb"))
    proof_candidate = out_dir / "stage5_final.png"
    proof_path = str(proof_candidate) if proof_candidate.is_file() else None

    before = report.get("crossings_before", "?")
    after = report.get("crossings_after", "?")
    total_s = report.get("total_s")
    timing = f"{total_s:.1f} s" if isinstance(total_s, (int, float)) else "n/a"

    md = (
        f"### Assembly Complete\n\n"
        f"| Metric | Value |\n"
        f"|---|---|\n"
        f"| Parts assembled | {len(resolved_parts)} |\n"
        f"| Triangle crossings (before → after) | `{before}` → `{after}` |\n"
        f"| Runtime | `{timing}` |\n"
    )
    return glb_path, proof_path, md, {"status": "assembled", "available": True, **report}


def build_demo():
    """Construct the Gradio Blocks app."""
    if gr is None:
        raise RuntimeError("Gradio is required to launch the RigFit Space UI (`pip install gradio`).")

    ok, runtime_msg = _runtime_status()
    badge = f"**Runtime:** {runtime_msg}" if ok else f"**Runtime notice:** {runtime_msg}"

    with gr.Blocks(title="RigFit — Concept-Guided 3D Assembly") as blocks:
        gr.Markdown(
            "# 🦾 RigFit — Concept-Guided 3D Assembly\n"
            "Assemble unplaced 3D parts onto any base mesh guided by turnaround concept art.\n\n"
            f"{badge}"
        )

        with gr.Row():
            with gr.Column(scale=1):
                load_btn = gr.Button("Load Synthetic Example", variant="secondary")
                base_in = gr.File(label="Base Mesh (base.glb)", file_types=[".glb", ".gltf"])
                parts_in = gr.File(
                    label="Part Meshes (*.glb)",
                    file_count="multiple",
                    file_types=[".glb", ".gltf"],
                )
                with gr.Row():
                    front_in = gr.Image(label="Front Concept View", type="filepath")
                    left_in = gr.Image(label="Left View (optional)", type="filepath")
                with gr.Row():
                    back_in = gr.Image(label="Back View (optional)", type="filepath")
                    right_in = gr.Image(label="Right View (optional)", type="filepath")
                with gr.Row():
                    up_in = gr.Dropdown(list(VALID_AXES), value="+Y", label="Up Axis")
                    fwd_in = gr.Dropdown(list(VALID_AXES), value="+Z", label="Forward Axis")
                    critic_in = gr.Checkbox(value=False, label="Run VLM Critic")
                run_btn = gr.Button("Assemble 3D Parts", variant="primary")
                status_box = gr.Markdown("")

            with gr.Column(scale=1):
                model_out = gr.Model3D(label="Assembled GLB")
                proof_out = gr.Image(label="Turnaround Proof (stage5_final.png)")
                summary_out = gr.Markdown("")
                report_out = gr.JSON(label="Assembly Report")

        def _load_example():
            base_p, part_ps, views, msg = generate_synthetic_example()
            return (
                base_p,
                part_ps,
                views["front"],
                views["left"],
                views["back"],
                views["right"],
                msg,
            )

        load_btn.click(
            _load_example,
            outputs=[base_in, parts_in, front_in, left_in, back_in, right_in, status_box],
        )
        run_btn.click(
            run_assembly,
            inputs=[base_in, parts_in, front_in, left_in, back_in, right_in, up_in, fwd_in, critic_in],
            outputs=[model_out, proof_out, summary_out, report_out],
        )

    return blocks


demo = build_demo() if gr is not None else None

if __name__ == "__main__":  # pragma: no cover
    if demo is None:
        raise RuntimeError("Install Gradio (`pip install gradio`) to run app.py.")
    demo.launch()
