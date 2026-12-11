"""RigFit interactive Gradio 5 demo for Hugging Face Spaces (CPU & ZeroGPU) and local use."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import spaces
except ImportError:

    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is None:
                return lambda f: f
            return fn

    spaces = _SpacesFallback()

try:
    import gradio as gr
except ImportError:
    gr = None  # type: ignore[assignment]

import numpy as np
import trimesh
from PIL import Image

import rigfit
from rigfit import AssemblySpec, FitConfig, PartSpec

REPO_URL = "https://github.com/weilueluo/rigfit"
DEFAULT_WORK_DIR = Path(
    os.environ.get("RIGFIT_DEMO_WORK_DIR", str(Path.cwd() / ".rigfit_demo_runs"))
)
PART_MODES = ("auto", "rigid", "drape", "wrap", "seat")
CONTACT_SOLVERS = ("S5", "S2", "S0")
WEIGHT_SOLVERS = ("W2", "W0")
CULLING_SOLVERS = ("C2", "C1", "C0")
PRESET_CHOICES = ("generic", "humanoid", "quadruped")
AXIS_CHOICES = ("+Y", "-Y", "+Z", "-Z", "+X", "-X")


def _resolve_work_dir(work_dir: Path | None) -> Path:
    root = Path(work_dir) if work_dir is not None else DEFAULT_WORK_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def _coerce_path(item: Any) -> Path | None:
    if item is None:
        return None
    if isinstance(item, Path):
        return item
    if isinstance(item, str):
        return Path(item) if item.strip() else None
    name = getattr(item, "name", None)
    if isinstance(name, str) and name.strip():
        return Path(name)
    return None


def _coerce_paths(items: Any) -> list[Path]:
    if items is None:
        return []
    if isinstance(items, (str, Path)):
        p = _coerce_path(items)
        return [p] if p is not None else []
    paths: list[Path] = []
    for entry in items:
        p = _coerce_path(entry)
        if p is not None:
            paths.append(p)
    return paths


def _y_capsule(height: float, radius: float, count: tuple[int, int] = (12, 24)) -> trimesh.Trimesh:
    mesh = trimesh.creation.capsule(height=height, radius=radius, count=list(count))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    return mesh


def _apply_pbr_color(
    mesh: trimesh.Trimesh,
    rgba: tuple[int, int, int, int],
    *,
    metallic: float = 0.1,
    roughness: float = 0.75,
) -> trimesh.Trimesh:
    mesh.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=list(rgba),
            metallicFactor=metallic,
            roughnessFactor=roughness,
        )
    )
    return mesh


def generate_synthetic_example(work_dir: Path | None = None) -> tuple[str, list[str], str]:
    """Generate a self-contained glTF Y-up humanoid base + overlapping tunic & rigid chest plate."""
    run_dir = _resolve_work_dir(work_dir) / f"synthetic_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Upright stylized mannequin base along glTF +Y
    torso = _y_capsule(0.48, 0.16, count=(16, 28))
    torso.apply_scale([1.15, 1.0, 0.78])
    torso.apply_translation([0.0, 1.16, 0.0])

    head = trimesh.creation.icosphere(subdivisions=2, radius=0.11)
    head.apply_translation([0.0, 1.68, 0.0])

    body_parts = [torso, head]
    for sx in (-1.0, 1.0):
        leg = _y_capsule(0.68, 0.072, count=(10, 16))
        leg.apply_translation([sx * 0.10, 0.42, 0.0])
        body_parts.append(leg)

        arm = _y_capsule(0.46, 0.052, count=(10, 16))
        arm.apply_transform(trimesh.transformations.rotation_matrix(sx * 0.30, [0.0, 0.0, 1.0]))
        arm.apply_translation([sx * 0.32, 1.18, 0.0])
        body_parts.append(arm)

    base = _apply_pbr_color(
        trimesh.util.concatenate(body_parts),
        (140, 150, 165, 255),
        metallic=0.1,
        roughness=0.75,
    )
    base_path = run_dir / "synthetic_base.glb"
    base.export(base_path)

    # Open cloth tunic sleeve pinched slightly inward at mid-chest so it clips the torso
    n_u, n_v = 32, 10
    thetas = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    ys = np.linspace(0.92, 1.40, n_v)
    verts = []
    for y in ys:
        t = (y - 0.92) / 0.48
        pinch = 1.0 - 0.11 * np.sin(np.pi * t)
        rx, rz = 0.194 * pinch, 0.134 * pinch
        for th in thetas:
            verts.append([rx * np.cos(th), y, rz * np.sin(th)])
    faces = []
    for j in range(n_v - 1):
        for i in range(n_u):
            i2 = (i + 1) % n_u
            a = j * n_u + i
            b = j * n_u + i2
            c = (j + 1) * n_u + i2
            d = (j + 1) * n_u + i
            faces.append([a, c, b])
            faces.append([a, d, c])
    tunic = _apply_pbr_color(
        trimesh.Trimesh(
            vertices=np.asarray(verts, dtype=np.float64),
            faces=np.asarray(faces, dtype=np.int32),
            process=False,
        ),
        (45, 130, 190, 255),
        metallic=0.05,
        roughness=0.80,
    )
    tunic_path = run_dir / "tunic.glb"
    tunic.export(tunic_path)

    # Rigid metallic chest plate overlapping the front of the tunic and torso
    plate = trimesh.creation.box(extents=[0.20, 0.20, 0.032]).subdivide()
    plate.apply_translation([0.0, 1.22, 0.136])
    plate = _apply_pbr_color(plate, (215, 170, 70, 255), metallic=0.85, roughness=0.30)
    plate_path = run_dir / "chest_plate.glb"
    plate.export(plate_path)

    msg = (
        "Loaded synthetic example: **`synthetic_base.glb`** + **`tunic.glb`** (open cloth shell) "
        "+ **`chest_plate.glb`** (rigid armor plate). Click **Run Contact Fit** to resolve "
        "all overlaps!"
    )
    return str(base_path), [str(tunic_path), str(plate_path)], msg


def infer_part_mode(mesh_path: str | Path) -> str:
    """Classify an uploaded part mesh as 'rigid' (closed solid) or 'drape' (open shell)."""
    try:
        loaded = trimesh.load(str(mesh_path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            geoms = list(loaded.geometry.values())
            if not geoms:
                return "seat"
            mesh = trimesh.util.concatenate(geoms)
        else:
            mesh = loaded
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            return "seat"
        vmin = verts.min(axis=0)
        ext = max(float(np.linalg.norm(verts.max(axis=0) - vmin)), 1e-8)
        quant = np.rint((verts - vmin) / (1e-5 * ext)).astype(np.int64)
        _, inv = np.unique(quant, axis=0, return_inverse=True)
        fw = inv[faces]
        valid = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 2] != fw[:, 0])
        fw = fw[valid]
        if len(fw) == 0:
            return "seat"
        edges = np.concatenate(
            [
                np.sort(fw[:, [0, 1]], axis=1),
                np.sort(fw[:, [1, 2]], axis=1),
                np.sort(fw[:, [2, 0]], axis=1),
            ],
            axis=0,
        )
        _, counts = np.unique(edges, axis=0, return_counts=True)
        open_frac = float((counts == 1).sum()) / float(max(len(counts), 1))
        return "rigid" if open_frac < 0.02 else "drape"
    except Exception:
        return "seat"


def _unique_part_name(path: Path, seen: set[str]) -> str:
    stem = path.stem.strip() or "part"
    if stem.lower() == "base":
        stem = "part_base"
    candidate = stem
    idx = 2
    while candidate in seen:
        candidate = f"{stem}_{idx}"
        idx += 1
    seen.add(candidate)
    return candidate


def format_cpu_report_markdown(report_dict: dict[str, Any]) -> str:
    """Format a concise Markdown table summarizing before/after intersections and shape QA."""
    before = report_dict["before"]
    after = report_dict["after"]
    b_cross = before["raw_crossings"]
    a_cross = after["raw_crossings"]
    reduction = report_dict["reduction_pct"]
    status = report_dict["status"]
    elapsed = report_dict["elapsed_s"]

    lines = [
        f"### Contact Fit Result (`{status}` · {elapsed:.2f}s)",
        "",
        "| Metric | Before (Placed) | After (Fitted) |",
        "|---|---:|---:|",
        f"| **Triangle Intersections** | {b_cross:,} | **{a_cross:,}** ({reduction:.1f}% reduction) |",
        f"| **P99 Penetration (mm)** | {before['p99_penetration_mm']:.2f} "
        f"| **{after['p99_penetration_mm']:.2f}** |",
        f"| **Penetrating Vertices** | {before['penetrating_vertices']:,} "
        f"| **{after['penetrating_vertices']:,}** |",
        f"| **Swallowed Components** | {before['swallowed_components']} "
        f"| **{after['swallowed_components']}** |",
        "",
    ]

    if report_dict.get("pairs"):
        lines.extend(
            [
                "#### Pairwise Intersections",
                "",
                "| Layer Pair | Before | After | P99 Pen Before (mm) | P99 Pen After (mm) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in report_dict["pairs"]:
            lines.append(
                f"| `{row['inner']}` ↔ `{row['outer']}` | {row['crossings_before']:,} "
                f"| **{row['crossings_after']:,}** | {row['pen_before_mm']:.2f} "
                f"| {row['pen_after_mm']:.2f} |"
            )
        lines.append("")

    culling = report_dict.get("culling", {})
    pose_stress = report_dict.get("pose_stress", {})
    modes_str = ", ".join(f"`{k}`={v}" for k, v in report_dict.get("resolved_modes", {}).items())
    lines.append(
        f"**Modes:** {modes_str} · "
        f"**Culled base faces:** {culling.get('removed_faces', 0):,} · "
        f"**Poses audited:** {pose_stress.get('pose_count', 1)}"
    )
    return "\n".join(lines)


def run_cpu_fit(
    base_file: Any,
    part_files: Any,
    part_mode: str = "auto",
    contact_solver: str = "S5",
    weight_solver: str = "W2",
    culling_solver: str = "C2",
    preset: str = "generic",
    preplaced: bool = True,
    gap_ratio: float = 0.0015,
    contact_iterations: int = 20,
    work_dir: Path | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    """Run deterministic CPU RigFit contact fitting, weight transfer, culling, and QA."""
    base_path = _coerce_path(base_file)
    parts_paths = _coerce_paths(part_files)
    if base_path is None or not base_path.exists():
        msg = "Please upload a base mesh (`base.glb`) or click **Load Synthetic Example**."
        return None, f"**Input needed:** {msg}", {"status": "error", "error": msg}
    if not parts_paths or any(not p.exists() for p in parts_paths):
        msg = "Please upload at least one part mesh (`.glb`) or click **Load Synthetic Example**."
        return None, f"**Input needed:** {msg}", {"status": "error", "error": msg}

    if part_mode not in PART_MODES:
        msg = f"Unsupported mode {part_mode!r}; expected one of {PART_MODES}."
        return None, f"**Error:** {msg}", {"status": "error", "error": msg}

    run_dir = _resolve_work_dir(work_dir) / f"cpu_fit_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_glb = run_dir / "fitted_assembly.glb"
    report_json = run_dir / "fit_report.json"

    seen_names: set[str] = set()
    resolved_entries: list[tuple[str, Path, str]] = []
    for p in parts_paths:
        name = _unique_part_name(p, seen_names)
        mode = infer_part_mode(p) if part_mode == "auto" else part_mode
        resolved_entries.append((name, p, mode))

    # Order deformable shells beneath rigid overlays in auto mode; sequential otherwise
    if part_mode == "auto":
        deformable = [entry for entry in resolved_entries if entry[2] != "rigid"]
        rigid = [entry for entry in resolved_entries if entry[2] == "rigid"]
        ordered_entries = [*deformable, *rigid]
    else:
        ordered_entries = resolved_entries

    part_specs: list[PartSpec] = []
    prior_names: list[str] = []
    for layer_idx, (name, path, mode) in enumerate(ordered_entries, start=1):
        over = tuple(prior_names) if prior_names else ()
        part_specs.append(
            PartSpec(
                name=name,
                mesh=path,
                mode=mode,
                over=over,
                preplaced=bool(preplaced),
                layer=layer_idx,
            )
        )
        prior_names.append(name)

    spec = AssemblySpec(base_path, tuple(part_specs), preset=preset)
    cfg = FitConfig(
        placement="P0",
        contact=contact_solver,
        weights=weight_solver,
        culling=culling_solver,
        preset=preset,
        gap_ratio=float(gap_ratio),
        contact_iterations=max(1, int(contact_iterations)),
        qa=True,
    )

    t0 = time.perf_counter()
    try:
        result = rigfit.fit(spec, config=cfg, output=output_glb, report=report_json)
    except Exception as exc:
        err = f"RigFit failed: {exc}"
        return None, f"**Error:** {err}", {"status": "error", "error": err}
    elapsed = time.perf_counter() - t0

    qa_placed = result.report.qa.get("placed", {})
    qa_fitted = result.report.qa.get("fitted", {})
    qa_pose = result.report.qa.get("pose_stress", {})

    b_cross = int(qa_placed.get("raw_crossings", 0))
    a_cross = int(qa_fitted.get("raw_crossings", 0))
    if b_cross > 0:
        reduction_pct = round(100.0 * (b_cross - a_cross) / b_cross, 2)
    else:
        reduction_pct = 0.0 if a_cross == 0 else -100.0

    placed_pairs = {
        (r["inner"], r["outer"]): r for r in qa_placed.get("pairs", [])
    }
    fitted_pairs = {
        (r["inner"], r["outer"]): r for r in qa_fitted.get("pairs", [])
    }
    pair_rows = []
    for key in sorted(set(placed_pairs) | set(fitted_pairs)):
        rb = placed_pairs.get(key, {})
        ra = fitted_pairs.get(key, {})
        pair_rows.append(
            {
                "inner": key[0],
                "outer": key[1],
                "crossings_before": int(rb.get("raw_crossings", 0)),
                "crossings_after": int(ra.get("raw_crossings", 0)),
                "pen_before_mm": round(float(rb.get("p99_penetration_mm", 0.0)), 3),
                "pen_after_mm": round(float(ra.get("p99_penetration_mm", 0.0)), 3),
            }
        )

    part_summaries: dict[str, Any] = {}
    for p in part_specs:
        pdata = result.report.parts.get(p.name, {})
        shape = pdata.get("shape", {})
        part_summaries[p.name] = {
            "mode": p.mode,
            "layer": p.layer,
            "placement": pdata.get("placement"),
            "contact_status": pdata.get("contact_status"),
            "contact_iterations": pdata.get("contact_iterations"),
            "edge_strain_p95": shape.get("edge_strain_p95"),
            "rigid_shear_p99": shape.get("rigid_shear_p99"),
            "displacement_p95_mm": shape.get("displacement_p95_mm"),
            "inverted_faces": shape.get("inverted_faces"),
        }

    ref_glb = output_glb.with_name(f"{output_glb.stem}.unculled.glb")
    report_dict: dict[str, Any] = {
        "status": result.report.status,
        "elapsed_s": round(elapsed, 3),
        "output_glb": str(output_glb) if output_glb.exists() else None,
        "reference_glb": str(ref_glb) if ref_glb.exists() else None,
        "config": {
            "placement": cfg.placement,
            "contact": cfg.contact,
            "weights": cfg.weights,
            "culling": cfg.culling,
            "preset": cfg.preset,
            "preplaced": bool(preplaced),
            "gap_ratio": cfg.gap_ratio,
            "contact_iterations": cfg.contact_iterations,
        },
        "resolved_modes": {p.name: p.mode for p in part_specs},
        "before": {
            "raw_crossings": b_cross,
            "perturbed_crossings": int(qa_placed.get("perturbed_crossings", 0)),
            "p99_penetration_mm": round(float(qa_placed.get("p99_penetration_mm", 0.0)), 3),
            "penetrating_vertices": int(qa_placed.get("penetrating_vertices", 0)),
            "swallowed_components": int(qa_placed.get("swallowed_components", 0)),
        },
        "after": {
            "raw_crossings": a_cross,
            "perturbed_crossings": int(qa_fitted.get("perturbed_crossings", 0)),
            "p99_penetration_mm": round(float(qa_fitted.get("p99_penetration_mm", 0.0)), 3),
            "penetrating_vertices": int(qa_fitted.get("penetrating_vertices", 0)),
            "swallowed_components": int(qa_fitted.get("swallowed_components", 0)),
            "clear_at_sample": bool(qa_fitted.get("clear_at_sample", False)),
        },
        "reduction_pct": reduction_pct,
        "pairs": pair_rows,
        "culling": dict(result.report.culling),
        "pose_stress": {
            "pose_count": qa_pose.get("pose_count", 0),
            "worst_raw_crossings": qa_pose.get("worst_raw_crossings"),
            "worst_p99_penetration_mm": qa_pose.get("worst_p99_penetration_mm"),
            "all_samples_clear": qa_pose.get("all_samples_clear"),
        },
        "parts": part_summaries,
    }
    md = format_cpu_report_markdown(report_dict)
    return report_dict["output_glb"], md, report_dict


def _neural_runtime_status() -> tuple[bool, str]:
    """Check whether CUDA, nvdiffrast, and rigfit-neural are available."""
    has_neural = importlib.util.find_spec("rigfit_neural") is not None
    has_nvdiffrast = importlib.util.find_spec("nvdiffrast") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    cuda_ok = False
    gpu_name = ""
    if has_torch:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)

    if cuda_ok and has_neural and has_nvdiffrast:
        return True, f"CUDA GPU ready ({gpu_name}) with `rigfit-neural` installed."

    missing = []
    if not cuda_ok:
        missing.append("CUDA GPU")
    if not has_neural:
        missing.append("`rigfit-neural` package")
    if not has_nvdiffrast:
        missing.append("`nvdiffrast`")
    detail = ", ".join(missing)
    return (
        False,
        f"Concept-guided neural assembly requires {detail}. "
        "This instance is running in CPU-only mode — use **Tab 1 (CPU Contact Fitting & Skinning)** "
        "right now, or duplicate this Space onto **ZeroGPU / CUDA GPU** hardware (or run our "
        f"[Google Colab notebook]({REPO_URL}/blob/main/demos/colab_rigfit.ipynb)) to enable Tab 2.",
    )


@spaces.GPU(duration=180)
def run_neural_assembly(
    base_file: Any,
    part_files: Any,
    front_img: Any,
    left_img: Any,
    back_img: Any,
    right_img: Any,
    up_axis: str = "+Y",
    forward_axis: str = "+Z",
    run_critic: bool = False,
    work_dir: Path | None = None,
) -> tuple[str | None, str | None, str, dict[str, Any]]:
    """Run concept-guided multi-view neural assembly via `rigfit-neural` on CUDA hardware."""
    ready, status_msg = _neural_runtime_status()
    if not ready:
        return (
            None,
            None,
            f"### GPU Hardware / `rigfit-neural` Not Available\n\n{status_msg}",
            {"available": False, "status": "unavailable", "message": status_msg},
        )

    base_path = _coerce_path(base_file)
    parts_paths = _coerce_paths(part_files)
    if base_path is None or not base_path.exists():
        msg = "Please upload a bare base mesh (`base.glb`)."
        return None, None, f"**Input needed:** {msg}", {"status": "error", "error": msg}
    if not parts_paths or any(not p.exists() for p in parts_paths):
        msg = "Please upload at least one unplaced part `.glb` mesh."
        return None, None, f"**Input needed:** {msg}", {"status": "error", "error": msg}

    view_inputs = {
        "front": _coerce_path(front_img),
        "left": _coerce_path(left_img),
        "back": _coerce_path(back_img),
        "right": _coerce_path(right_img),
    }
    provided_views = {k: p for k, p in view_inputs.items() if p is not None and p.exists()}
    if not provided_views:
        msg = "Please upload turnaround concept images (`front`, `left`, `back`, `right`)."
        return None, None, f"**Input needed:** {msg}", {"status": "error", "error": msg}

    if not os.environ.get("GEMINI_API_KEY"):
        msg = (
            "`GEMINI_API_KEY` environment variable / Space secret is not set. "
            "`rigfit-neural` Stage 2 visual grounding requires `GEMINI_API_KEY`."
        )
        return None, None, f"**Configuration needed:** {msg}", {"status": "error", "error": msg}

    run_dir = _resolve_work_dir(work_dir) / f"neural_{uuid4().hex[:8]}"
    scene_dir = run_dir / "scene"
    views_dir = scene_dir / "views"
    parts_dir = scene_dir / "parts_raw"
    out_dir = run_dir / "out"
    views_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    meta = {"up_axis": up_axis, "forward_axis": forward_axis}
    (scene_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copy2(base_path, scene_dir / "base.glb")

    seen_names: set[str] = set()
    for p in parts_paths:
        pname = _unique_part_name(p, seen_names)
        shutil.copy2(p, parts_dir / f"{pname}.glb")

    for vname, vpath in provided_views.items():
        with Image.open(vpath) as im:
            im.convert("RGB").save(views_dir / f"{vname}.png")

    try:
        from rigfit_neural.pipeline import assemble_scene

        report = assemble_scene(
            scene_dir,
            out_dir,
            run_critic=bool(run_critic),
            device="cuda",
        )
    except Exception as exc:
        err = f"`rigfit-neural` assembly failed: {exc}"
        return None, None, f"**Error:** {err}", {"status": "error", "error": err}

    glb_path = report.get("glb")
    proof_candidates = [out_dir / "stage5_final.png", out_dir / "stage2_masks.png"]
    proof_path = next((str(p) for p in proof_candidates if p.exists()), None)

    md = (
        f"### Neural Assembly Complete ({report.get('total_s', 0.0):.1f}s)\n\n"
        "| Stage / Metric | Value |\n"
        "|---|---:|\n"
        f"| **Crossings (Before → After)** | {report.get('crossings_before', 0):,} → "
        f"**{report.get('crossings_after', 0):,}** |\n"
        f"| **Stage 1 (Calibration)** | {report.get('stage1_s', 0.0):.2f}s |\n"
        f"| **Stage 2 (Grounding)** | {report.get('stage2_s', 0.0):.2f}s |\n"
        f"| **Stages 3–4 (Pose Opt)** | {report.get('stage3_4_s', 0.0):.2f}s |\n"
        f"| **Stage 5 (Contact Fit)** | {report.get('stage5_s', 0.0):.2f}s |\n"
    )
    return glb_path, proof_path, md, report


def build_demo():
    """Construct the Gradio 5 Blocks application."""
    if gr is None:
        raise RuntimeError(
            "Gradio is required to build the web interface. Install with `pip install gradio`."
        )

    neural_ok, neural_banner = _neural_runtime_status()
    hw_badge = "GPU + `rigfit-neural` Ready" if neural_ok else "CPU Mode (Tab 1 Ready)"

    with gr.Blocks(title="RigFit — Interactive 3D Assembly & Contact Fitting") as app:
        gr.Markdown(
            f"# 🦾 RigFit — Interactive 3D Assembly & Contact Fitting\n\n"
            f"Contact-preserving 3D part fitting, biharmonic skin weight transfer, occluded face "
            f"culling, and concept-guided neural assembly — for any rigged or static base mesh. "
            f"([GitHub]({REPO_URL}) · **{hw_badge}**)"
        )

        with gr.Tabs():
            with gr.Tab("CPU Contact Fitting & Skinning"):
                gr.Markdown(
                    "Works on **free CPU hardware**. Upload a base mesh and overlapping part "
                    "meshes, or click **Load Synthetic Example** to generate a test humanoid + "
                    "cloth tunic + rigid armor plate on the fly."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        synth_btn = gr.Button("Load Synthetic Example", variant="secondary")
                        synth_note = gr.Markdown("")
                        cpu_base = gr.File(
                            label="Base Mesh (.glb / .gltf / .obj / .stl)",
                            file_types=[".glb", ".gltf", ".obj", ".stl"],
                            type="filepath",
                        )
                        cpu_parts = gr.File(
                            label="Part Meshes (1 or more .glb / .obj / .stl)",
                            file_count="multiple",
                            file_types=[".glb", ".gltf", ".obj", ".stl"],
                            type="filepath",
                        )
                        cpu_mode = gr.Dropdown(
                            choices=list(PART_MODES),
                            value="auto",
                            label="Part Fitting Mode",
                            info="'auto' detects closed solids as rigid and open shells as drape.",
                        )
                        with gr.Accordion("Solver & Rig Presets", open=True):
                            with gr.Row():
                                cpu_contact = gr.Dropdown(
                                    choices=list(CONTACT_SOLVERS),
                                    value="S5",
                                    label="Contact Solver",
                                )
                                cpu_weights = gr.Dropdown(
                                    choices=list(WEIGHT_SOLVERS),
                                    value="W2",
                                    label="Weight Solver",
                                )
                                cpu_culling = gr.Dropdown(
                                    choices=list(CULLING_SOLVERS),
                                    value="C2",
                                    label="Culling Solver",
                                )
                            with gr.Row():
                                cpu_preset = gr.Dropdown(
                                    choices=list(PRESET_CHOICES),
                                    value="generic",
                                    label="Rig Preset",
                                )
                                cpu_preplaced = gr.Checkbox(
                                    value=True,
                                    label="Parts already roughly placed",
                                )
                            with gr.Row():
                                cpu_gap = gr.Slider(
                                    minimum=0.0,
                                    maximum=0.01,
                                    value=0.0015,
                                    step=0.0005,
                                    label="Gap Ratio",
                                )
                                cpu_iters = gr.Slider(
                                    minimum=5,
                                    maximum=40,
                                    value=20,
                                    step=1,
                                    label="Contact Iterations",
                                )
                        cpu_run_btn = gr.Button("Run Contact Fit", variant="primary")

                    with gr.Column(scale=1):
                        cpu_model = gr.Model3D(
                            label="Assembled 3D Output (GLB)",
                            clear_color=[0.95, 0.96, 0.98, 1.0],
                        )
                        cpu_summary = gr.Markdown(
                            "Click **Load Synthetic Example** then **Run Contact Fit** to inspect "
                            "before/after triangle intersections."
                        )
                        cpu_json = gr.JSON(label="Full QA Metrics")

                synth_btn.click(
                    fn=generate_synthetic_example,
                    inputs=[],
                    outputs=[cpu_base, cpu_parts, synth_note],
                )
                cpu_run_btn.click(
                    fn=run_cpu_fit,
                    inputs=[
                        cpu_base,
                        cpu_parts,
                        cpu_mode,
                        cpu_contact,
                        cpu_weights,
                        cpu_culling,
                        cpu_preset,
                        cpu_preplaced,
                        cpu_gap,
                        cpu_iters,
                    ],
                    outputs=[cpu_model, cpu_summary, cpu_json],
                )

            with gr.Tab("Concept-Guided Neural Assembly (GPU)"):
                gr.Markdown(
                    f"**Status:** {neural_banner}\n\n"
                    "Upload `front`, `left`, `back`, and `right` orthographic turnaround concept "
                    "images together with your bare `base.glb` and unplaced `parts/*.glb`."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            img_front = gr.Image(label="Front Concept", type="filepath")
                            img_left = gr.Image(label="Left Concept", type="filepath")
                        with gr.Row():
                            img_back = gr.Image(label="Back Concept", type="filepath")
                            img_right = gr.Image(label="Right Concept", type="filepath")
                        gpu_base = gr.File(
                            label="Bare Base Mesh (base.glb)",
                            file_types=[".glb", ".gltf"],
                            type="filepath",
                        )
                        gpu_parts = gr.File(
                            label="Unplaced Part Meshes (parts_raw/*.glb)",
                            file_count="multiple",
                            file_types=[".glb", ".gltf"],
                            type="filepath",
                        )
                        with gr.Accordion("Scene Orientation & Options", open=False):
                            with gr.Row():
                                gpu_up = gr.Dropdown(
                                    choices=list(AXIS_CHOICES),
                                    value="+Y",
                                    label="glTF Up Axis",
                                )
                                gpu_fwd = gr.Dropdown(
                                    choices=list(AXIS_CHOICES),
                                    value="+Z",
                                    label="glTF Forward Axis",
                                )
                            gpu_critic = gr.Checkbox(
                                value=False,
                                label="Run optional Stage 6 VLM critic",
                            )
                        gpu_run_btn = gr.Button("Run Neural Assembly (GPU)", variant="primary")

                    with gr.Column(scale=1):
                        gpu_model = gr.Model3D(
                            label="Assembled 3D Output (GLB)",
                            clear_color=[0.95, 0.96, 0.98, 1.0],
                        )
                        gpu_proof = gr.Image(label="Rendered Turnaround Proof")
                        gpu_summary = gr.Markdown("")
                        gpu_json = gr.JSON(label="Assembly Metrics")

                gpu_run_btn.click(
                    fn=run_neural_assembly,
                    inputs=[
                        gpu_base,
                        gpu_parts,
                        img_front,
                        img_left,
                        img_back,
                        img_right,
                        gpu_up,
                        gpu_fwd,
                        gpu_critic,
                    ],
                    outputs=[gpu_model, gpu_proof, gpu_summary, gpu_json],
                )

    return app


demo = build_demo() if gr is not None else None

if __name__ == "__main__":
    if demo is None:
        raise RuntimeError(
            "Gradio is required to launch the web UI. Install with `pip install gradio`."
        )
    DEFAULT_WORK_DIR.mkdir(parents=True, exist_ok=True)
    demo.launch(allowed_paths=[str(DEFAULT_WORK_DIR.resolve())])
