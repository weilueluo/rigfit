"""ComfyUI nodes bridging Tripo3D / Hunyuan3D / Meshy outputs with RigFit."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

CATEGORY = "RigFit"
CARDINAL_VIEWS = ("front", "left", "back", "right")
SCAN_EXTENSIONS = (".glb", ".obj")
MESH_EXTENSIONS = (".glb", ".gltf", ".obj", ".ply", ".stl")

PART_MODES = ["auto", "rigid", "drape", "wrap", "seat", "tube"]
CONTACT_SOLVERS = ["S5", "S2", "S0"]
WEIGHT_SOLVERS = ["W2", "W0"]
CULLING_SOLVERS = ["C2", "C0"]
DEVICES = ["cuda", "cpu"]
PRESETS = ["auto", "humanoid", "quadruped", "generic"]

_NEURAL_INSTALL_HINT = (
    "rigfit-neural is not installed or is missing optional CUDA dependencies "
    "(torch, nvdiffrast, warp-lang). Install it from the RigFit repository with:\n"
    "  pip install -e bridges/rigfit-neural\n"
    "For zero-GPU contact fitting and skinning, use the "
    "'RigFit: CPU Contact Fitting & Skinning' (RigFitFitCPU) node instead."
)


def _clean_path_str(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return text


def _sanitize_name(raw: str, fallback: str = "scene") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or fallback


def _default_output_root() -> Path:
    try:
        import folder_paths  # type: ignore[import-not-found]

        return Path(folder_paths.get_output_directory()) / "rigfit"
    except ImportError:
        return Path.cwd() / "rigfit_output"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def comfy_image_to_pil(image: Any) -> Image.Image:
    """Convert a ComfyUI IMAGE tensor ([B, H, W, C] float32 in [0, 1]) to an RGB PIL Image."""
    arr = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] == 0:
            raise ValueError("ComfyUI IMAGE batch is empty")
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected ComfyUI IMAGE with shape [B, H, W, C] or [H, W, C], got {arr.shape}")

    channels = arr.shape[2]
    arr = np.clip(arr, 0.0, 1.0)
    if channels == 1:
        rgb = np.repeat(arr, 3, axis=2)
    elif channels == 3:
        rgb = arr
    elif channels == 4:
        alpha = arr[:, :, 3:4]
        rgb = arr[:, :, :3] * alpha + (1.0 - alpha)
    else:
        raise ValueError(f"Unsupported ComfyUI IMAGE channel count: {channels}")

    u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def save_comfy_image(image: Any, path: str | Path) -> Path:
    """Write a ComfyUI IMAGE tensor to a PNG file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    comfy_image_to_pil(image).save(dst, format="PNG")
    return dst


def pil_to_comfy_image(image: Image.Image) -> Any:
    """Convert a PIL Image to a ComfyUI IMAGE tensor of shape [1, H, W, 3] float32 in [0, 1]."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    batch = np.ascontiguousarray(arr[None, ...], dtype=np.float32)
    try:
        import torch

        return torch.from_numpy(batch)
    except ImportError:
        return batch


def load_comfy_image(path: str | Path) -> Any:
    """Load an image file from disk into a ComfyUI [1, H, W, 3] float32 [0, 1] IMAGE tensor."""
    with Image.open(path) as im:
        return pil_to_comfy_image(im)


def _scan_directory_meshes(
    directory: Path,
    *,
    extensions: tuple[str, ...] = MESH_EXTENSIONS,
    exclude: Path | None = None,
) -> list[Path]:
    ext_set = {e.lower() for e in extensions}
    excluded = exclude.resolve() if exclude is not None else None
    seen: set[Path] = set()
    found: list[Path] = []

    search_dirs = [directory]
    for sub in ("parts_raw", "parts"):
        candidate_dir = directory / sub
        if candidate_dir.is_dir():
            search_dirs.append(candidate_dir)

    for folder in search_dirs:
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.suffix.lower() not in ext_set:
                continue
            resolved = entry.resolve()
            if excluded is not None and resolved == excluded:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append(entry)

    found.sort(key=lambda p: p.relative_to(directory).as_posix().lower())
    return found


def parse_part_paths(
    parts_dir_or_paths: str,
    *,
    exclude_path: Path | None = None,
    extensions: tuple[str, ...] = MESH_EXTENSIONS,
) -> list[Path]:
    """Parse either a directory of part meshes or newline-separated mesh file paths."""
    raw = (parts_dir_or_paths or "").strip()
    if not raw:
        raise ValueError("parts_dir_or_paths must specify a folder or one or more mesh file paths")

    lines = [
        _clean_path_str(line)
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        raise ValueError("parts_dir_or_paths contains no valid paths")

    excluded = exclude_path.resolve() if exclude_path is not None else None
    seen: set[Path] = set()
    parts: list[Path] = []

    for entry_str in lines:
        entry = Path(entry_str)
        if entry.is_dir():
            for mesh_file in _scan_directory_meshes(entry, extensions=extensions, exclude=exclude_path):
                resolved = mesh_file.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    parts.append(mesh_file)
        elif entry.is_file():
            resolved = entry.resolve()
            if excluded is not None and resolved == excluded:
                continue
            if resolved not in seen:
                seen.add(resolved)
                parts.append(entry)
        else:
            raise FileNotFoundError(f"Part mesh path does not exist: {entry}")

    if not parts:
        raise ValueError(f"No part meshes found in: {parts_dir_or_paths}")
    return parts


def _unique_part_name(stem: str, used: set[str]) -> str:
    base_name = _sanitize_name(stem, fallback="part")
    if base_name.lower() == "base":
        base_name = "part_base"
    name = base_name
    suffix = 2
    while name in used:
        name = f"{base_name}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def _stage_as_glb(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".glb":
        shutil.copy2(src, dst)
        return dst

    from rigfit.codecs.gltf import GltfCodec
    from rigfit.codecs.obj_stl import StaticMeshCodec

    gltf = GltfCodec()
    if src.suffix.lower() == ".gltf":
        asset = gltf.read(src)
    else:
        asset = StaticMeshCodec().read(src)
    gltf.write(dst, asset)
    return dst


def stage_neural_scene(
    scene_dir: Path,
    base_mesh_path: Path,
    part_paths: list[Path],
    views: dict[str, Any],
    *,
    preset: str = "auto",
) -> Path:
    """Populate a rigfit-neural scene directory (meta.json, base.glb, views/, parts_raw/)."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    views_dir = scene_dir / "views"
    parts_dir = scene_dir / "parts_raw"
    views_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Standard glTF 2.0 axes (+Y up, +Z forward) map via GltfCodec _C to solver (+Z up, -Y forward).
    meta: dict[str, Any] = {"up_axis": "+Y", "forward_axis": "+Z", "preset": preset}
    source_meta_path = base_mesh_path.parent / "meta.json"
    if source_meta_path.is_file():
        try:
            source_meta = json.loads(source_meta_path.read_text(encoding="utf-8"))
            if isinstance(source_meta, dict):
                if "up_axis" in source_meta:
                    meta["up_axis"] = source_meta["up_axis"]
                if "forward_axis" in source_meta:
                    meta["forward_axis"] = source_meta["forward_axis"]
        except (OSError, json.JSONDecodeError):
            pass
    (scene_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    _stage_as_glb(base_mesh_path, scene_dir / "base.glb")

    for view_name in CARDINAL_VIEWS:
        tensor = views.get(view_name)
        if tensor is not None:
            save_comfy_image(tensor, views_dir / f"{view_name}.png")

    used_names: set[str] = set()
    for part_path in part_paths:
        part_name = _unique_part_name(part_path.stem, used_names)
        _stage_as_glb(part_path, parts_dir / f"{part_name}.glb")

    return scene_dir


def _load_assemble_scene():
    try:
        from rigfit_neural.pipeline import assemble_scene
    except ImportError as exc:
        raise RuntimeError(f"{_NEURAL_INSTALL_HINT}\nOriginal import error: {exc}") from exc
    return assemble_scene


class RigFitAssembleNeural:
    """Concept-guided GPU multi-view 3D part placement and contact deformation via rigfit-neural."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("glb_path", "preview_image", "metrics_json")
    FUNCTION = "assemble"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "front_image": ("IMAGE",),
                "base_mesh_path": ("STRING", {"default": "", "multiline": False}),
                "parts_dir_or_paths": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "left_image": ("IMAGE",),
                "back_image": ("IMAGE",),
                "right_image": ("IMAGE",),
                "output_dir": ("STRING", {"default": "", "multiline": False}),
                "skip_deform": ("BOOLEAN", {"default": False}),
                "device": (DEVICES, {"default": "cuda"}),
                "preset": (PRESETS, {"default": "auto"}),
            },
        }

    def assemble(
        self,
        front_image: Any,
        base_mesh_path: str,
        parts_dir_or_paths: str,
        left_image: Any = None,
        back_image: Any = None,
        right_image: Any = None,
        output_dir: str = "",
        skip_deform: bool = False,
        device: str = "cuda",
        preset: str = "auto",
    ) -> tuple[str, Any, str]:
        base_str = _clean_path_str(base_mesh_path)
        if not base_str:
            raise ValueError("base_mesh_path must not be empty")
        base_path = Path(base_str)
        if not base_path.is_file():
            raise FileNotFoundError(f"Base mesh file not found: {base_path}")

        part_paths = parse_part_paths(parts_dir_or_paths, exclude_path=base_path)
        assemble_scene = _load_assemble_scene()

        scene_name = _sanitize_name(
            base_path.parent.name if base_path.stem.lower() == "base" else base_path.stem,
            fallback="rigfit_scene",
        )
        out_str = _clean_path_str(output_dir)
        out_root = (
            Path(out_str)
            if out_str
            else _default_output_root() / f"{scene_name}_{uuid4().hex[:8]}"
        )
        out_root.mkdir(parents=True, exist_ok=True)

        staging_root = out_root / f"_rigfit_scene_{uuid4().hex[:8]}"
        scene_dir = staging_root / scene_name
        views = {
            "front": front_image,
            "left": left_image,
            "back": back_image,
            "right": right_image,
        }

        try:
            stage_neural_scene(scene_dir, base_path, part_paths, views, preset=preset)
            report = assemble_scene(
                scene_dir=scene_dir,
                out_dir=out_root,
                n_stage5_steps=0 if skip_deform else 130,
                device=device,
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

        report_dict = dict(report) if isinstance(report, dict) else {}
        glb_path = str(report_dict.get("glb") or (out_root / f"{scene_name}_assembled.glb"))

        preview_candidates = [
            Path(report_dict["preview"]) if report_dict.get("preview") else None,
            out_root / "stage5_final.png",
            out_root / "stage2_masks.png",
        ]
        preview_file = next(
            (cand for cand in preview_candidates if cand is not None and cand.is_file()),
            None,
        )
        if preview_file is not None:
            preview_image = load_comfy_image(preview_file)
        else:
            preview_image = pil_to_comfy_image(comfy_image_to_pil(front_image))

        metrics_payload = {
            **report_dict,
            "glb": glb_path,
            "preset": preset,
            "skip_deform": bool(skip_deform),
            "device": device,
            "part_count": len(part_paths),
        }
        metrics_json = json.dumps(metrics_payload, indent=2, default=_json_default)
        return (glb_path, preview_image, metrics_json)


class RigFitFitCPU:
    """Zero-GPU contact fitting, skinning transfer, and hidden-face culling using core rigfit."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("glb_path", "report_json")
    FUNCTION = "fit_parts"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "base_mesh_path": ("STRING", {"default": "", "multiline": False}),
                "parts_dir_or_paths": ("STRING", {"default": "", "multiline": True}),
                "part_mode": (PART_MODES, {"default": "auto"}),
                "contact": (CONTACT_SOLVERS, {"default": "S5"}),
                "weights": (WEIGHT_SOLVERS, {"default": "W2"}),
                "culling": (CULLING_SOLVERS, {"default": "C2"}),
                "output_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def fit_parts(
        self,
        base_mesh_path: str,
        parts_dir_or_paths: str,
        part_mode: str = "auto",
        contact: str = "S5",
        weights: str = "W2",
        culling: str = "C2",
        output_path: str = "",
    ) -> tuple[str, str]:
        import rigfit

        base_str = _clean_path_str(base_mesh_path)
        if not base_str:
            raise ValueError("base_mesh_path must not be empty")
        base_path = Path(base_str)
        if not base_path.is_file():
            raise FileNotFoundError(f"Base mesh file not found: {base_path}")

        part_paths = parse_part_paths(parts_dir_or_paths, exclude_path=base_path)
        resolved_mode = "seat" if part_mode == "auto" else part_mode

        used_names: set[str] = set()
        part_specs = tuple(
            rigfit.PartSpec(
                name=_unique_part_name(path.stem, used_names),
                mesh=path,
                mode=resolved_mode,
            )
            for path in part_paths
        )

        config = rigfit.FitConfig(contact=contact, weights=weights, culling=culling)

        out_str = _clean_path_str(output_path)
        if out_str:
            out_file = Path(out_str)
            if out_file.is_dir() or not out_file.suffix:
                out_file = out_file / f"{_sanitize_name(base_path.stem, 'assembly')}_fitted.glb"
        else:
            base_stem = _sanitize_name(base_path.stem, fallback="assembly")
            out_file = _default_output_root() / f"{base_stem}_fitted_{uuid4().hex[:8]}.glb"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        result = rigfit.fit(base_path, part_specs, config=config, output=out_file)
        report_json = json.dumps(asdict(result.report), indent=2, default=_json_default)
        exported = str(out_file) if out_file.exists() else ""
        return (exported, report_json)


class RigFitScanMeshFolder:
    """Scan a Tripo3D / Hunyuan3D / Meshy output directory for base.glb and part meshes."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("base_mesh_path", "part_paths", "part_count")
    FUNCTION = "scan"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "folder_path": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "base_filename": ("STRING", {"default": "base.glb", "multiline": False}),
            },
        }

    def scan(
        self,
        folder_path: str,
        base_filename: str = "base.glb",
    ) -> tuple[str, str, int]:
        folder_str = _clean_path_str(folder_path)
        if not folder_str:
            raise ValueError("folder_path must not be empty")
        root = Path(folder_str)
        if not root.exists():
            raise FileNotFoundError(f"Mesh folder does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Expected a directory, got: {root}")

        top_meshes = sorted(
            (
                p
                for p in root.iterdir()
                if p.is_file() and p.suffix.lower() in SCAN_EXTENSIONS
            ),
            key=lambda p: p.name.lower(),
        )

        base_mesh = _find_base_mesh(root, top_meshes, base_filename)
        part_files = _scan_directory_meshes(root, extensions=SCAN_EXTENSIONS, exclude=base_mesh)

        base_out = str(base_mesh) if base_mesh is not None else ""
        parts_out = "\n".join(str(p) for p in part_files)
        return (base_out, parts_out, len(part_files))


def _find_base_mesh(root: Path, top_meshes: list[Path], base_filename: str) -> Path | None:
    target = _clean_path_str(base_filename)
    if target:
        exact = root / target
        if exact.is_file():
            return exact
        target_lower = target.lower()
        for mesh in top_meshes:
            if mesh.name.lower() == target_lower:
                return mesh

    for preferred in ("base.glb", "base.obj"):
        for mesh in top_meshes:
            if mesh.name.lower() == preferred:
                return mesh

    for ext in (".glb", ".obj"):
        for mesh in top_meshes:
            stem_lower = mesh.stem.lower()
            if mesh.suffix.lower() == ext and (
                stem_lower.startswith("base_") or stem_lower.startswith("base-")
            ):
                return mesh
    return None


NODE_CLASS_MAPPINGS = {
    "RigFitAssembleNeural": RigFitAssembleNeural,
    "RigFitFitCPU": RigFitFitCPU,
    "RigFitScanMeshFolder": RigFitScanMeshFolder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RigFitAssembleNeural": "RigFit: Concept-Guided 3D Assembly",
    "RigFitFitCPU": "RigFit: CPU Contact Fitting & Skinning",
    "RigFitScanMeshFolder": "RigFit: Scan Generated Parts Folder",
}
