# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python subprocess runner for the RigFit Blender add-on.

This module intentionally avoids importing ``bpy`` so it can be unit-tested in any
standard Python environment while keeping strict process and license isolation between
Blender (GPL-3.0-or-later) and RigFit (Apache-2.0).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CARDINAL_VIEWS: tuple[str, ...] = ("front", "left", "back", "right")
VALID_AXES: tuple[str, ...] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
VALID_OUTPUT_MODES: tuple[str, ...] = ("assembled", "parts", "both")
VALID_PART_FRAMES: tuple[str, ...] = ("local", "world")

_ENV_PROBE_SCRIPT = (
    "import importlib.util, json, platform\n"
    "has_torch = importlib.util.find_spec('torch') is not None\n"
    "has_dr = importlib.util.find_spec('nvdiffrast') is not None\n"
    "cuda_ok = False\n"
    "if has_torch:\n"
    "    import torch\n"
    "    cuda_ok = bool(torch.cuda.is_available())\n"
    "print(json.dumps({"
    "'python_version': platform.python_version(), "
    "'rigfit': importlib.util.find_spec('rigfit') is not None, "
    "'gpu_ready': bool(cuda_ok and has_dr)"
    "}))"
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class AssembleOptions:
    """CLI options for ``rigfit assemble`` runs."""

    device: str = "cuda"
    critic: bool = False
    up_axis: str = "+Y"
    forward_axis: str = "+Z"
    output_mode: str = "assembled"
    part_frame: str = "local"


@dataclass(frozen=True)
class EnvCheckResult:
    """Result of probing the configured Python environment."""

    python_executable: str
    python_version: str = ""
    rigfit_available: bool = False
    gpu_ready: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.rigfit_available

    @property
    def summary_text(self) -> str:
        if self.error:
            return f"Environment error: {self.error}"
        core = "OK" if self.rigfit_available else "missing"
        gpu = "CUDA + nvdiffrast OK" if self.gpu_ready else "GPU deps missing"
        return f"Python {self.python_version} | rigfit: {core} | {gpu}"


@dataclass(frozen=True)
class AssemblySummary:
    """Parsed metrics and output paths from ``rigfit assemble``."""

    status: str
    output_glb: Path | None = None
    output_mode: str = "assembled"
    assembly_manifest: Path | None = None
    report_path: Path | None = None
    crossings_before: int | None = None
    crossings_after: int | None = None
    part_count: int = 0
    duration_s: float | None = None
    summary_text: str = ""
    raw_report: dict[str, Any] = field(default_factory=dict)


SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


def sanitize_name(name: str, fallback: str = "part") -> str:
    """Convert an arbitrary Blender object name into a safe cross-platform identifier."""
    cleaned = _SAFE_NAME_RE.sub("_", str(name).strip()).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned.lower() == "base":
        cleaned = f"{cleaned}_part"
    return cleaned


def unique_part_names(names: Sequence[str]) -> list[str]:
    """Sanitize and deduplicate part names while preventing ``base`` collisions."""
    used: set[str] = set()
    result: list[str] = []
    for idx, raw in enumerate(names, start=1):
        base_name = sanitize_name(raw, fallback=f"part_{idx}")
        candidate = base_name
        suffix = 2
        while candidate in used:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def _resolve_python_candidate(
    raw_value: str,
    which: Callable[[str], str | None],
) -> Path | None:
    text = raw_value.strip().strip('"').strip("'")
    if not text:
        return None
    expanded = os.path.expandvars(os.path.expanduser(text))
    candidate = Path(expanded)

    if candidate.is_dir():
        for rel in (
            Path("Scripts") / "python.exe",
            Path("bin") / "python3",
            Path("bin") / "python",
            Path("python.exe"),
            Path("python"),
        ):
            nested = candidate / rel
            if nested.is_file():
                return nested.resolve()
        return None

    if candidate.is_file():
        return candidate.resolve()

    if os.sep not in text and "/" not in text:
        found = which(text)
        if found:
            resolved = Path(found).resolve()
            if resolved.is_file():
                return resolved
    return None


def resolve_python_executable(
    configured_path: str = "",
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> Path:
    """Resolve the Python executable used to launch ``rigfit``."""
    env_map = os.environ if env is None else env

    if configured_path and configured_path.strip():
        resolved = _resolve_python_candidate(configured_path, which)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(
            f"Configured Python executable not found: {configured_path!r}. "
            "Set a valid Python executable (or virtualenv folder) in RigFit Preferences."
        )

    env_python = env_map.get("RIGFIT_PYTHON", "")
    if env_python.strip():
        resolved = _resolve_python_candidate(env_python, which)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(
            f"RIGFIT_PYTHON points to a missing executable: {env_python!r}."
        )

    for cmd in ("python3", "python"):
        found = which(cmd)
        if found:
            path = Path(found).resolve()
            if path.is_file():
                return path

    raise FileNotFoundError(
        "Could not locate a Python executable. "
        "Configure Python Executable in RigFit Add-on Preferences or set RIGFIT_PYTHON."
    )


def _validate_axis_pair(up_axis: str, forward_axis: str) -> None:
    if up_axis not in VALID_AXES:
        raise ValueError(f"Invalid up_axis {up_axis!r}; expected one of {VALID_AXES}")
    if forward_axis not in VALID_AXES:
        raise ValueError(
            f"Invalid forward_axis {forward_axis!r}; expected one of {VALID_AXES}"
        )
    if up_axis[1] == forward_axis[1]:
        raise ValueError(
            f"up_axis ({up_axis}) and forward_axis ({forward_axis}) must be orthogonal"
        )


def find_concept_views(views_dir: str | Path) -> dict[str, Path]:
    """Locate cardinal turnaround PNGs in ``views_dir`` (or ``views_dir/views``)."""
    root = Path(views_dir).expanduser().resolve()
    if not root.exists():
        raise ValueError(f"Concept views folder does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Concept views path is not a directory: {root}")

    def _scan(directory: Path) -> dict[str, Path]:
        by_lower = {
            child.name.lower(): child
            for child in directory.iterdir()
            if child.is_file() and child.suffix.lower() == ".png"
        }
        return {
            view: by_lower[f"{view}.png"].resolve()
            for view in CARDINAL_VIEWS
            if f"{view}.png" in by_lower
        }

    found = _scan(root)
    if not found and (root / "views").is_dir():
        found = _scan(root / "views")

    if not found:
        expected = ", ".join(f"{view}.png" for view in CARDINAL_VIEWS)
        raise ValueError(
            f"No concept turnaround PNGs found in {root}. "
            f"Expected at least one of: {expected}"
        )
    return found


def validate_scene_dir(scene_dir: str | Path) -> dict[str, Any]:
    """Validate a complete ``rigfit assemble`` scene folder layout."""
    root = Path(scene_dir).resolve()
    errors: list[str] = []
    if not root.is_dir():
        raise ValueError(f"Scene directory does not exist: {root}")

    meta_path = root / "meta.json"
    meta: dict[str, Any] = {}
    if not meta_path.is_file():
        errors.append("missing meta.json")
    else:
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid meta.json ({exc})")
        else:
            if not isinstance(loaded, dict):
                errors.append("meta.json must be a JSON object")
            else:
                meta = loaded
                try:
                    _validate_axis_pair(str(meta.get("up_axis")), str(meta.get("forward_axis")))
                except ValueError as exc:
                    errors.append(str(exc))

    base_path = root / "base.glb"
    if not base_path.is_file() or base_path.stat().st_size == 0:
        errors.append("missing or empty base.glb")

    views_path = root / "views"
    views_found: list[str] = []
    if not views_path.is_dir():
        errors.append("missing views/ directory")
    else:
        views_found = [
            view for view in CARDINAL_VIEWS if (views_path / f"{view}.png").is_file()
        ]
        if not views_found:
            errors.append("views/ contains no cardinal PNGs (front/left/back/right.png)")

    parts_dir = root / "parts_raw"
    part_files: list[Path] = []
    if not parts_dir.is_dir():
        errors.append("missing parts_raw/ directory")
    else:
        part_files = sorted(p for p in parts_dir.glob("*.glb") if p.is_file())
        if not part_files:
            errors.append("parts_raw/ contains no .glb part files")

    if errors:
        raise ValueError(f"Invalid RigFit scene '{root}': " + "; ".join(errors))

    return {
        "scene_dir": root,
        "meta": meta,
        "base": base_path,
        "views": views_found,
        "parts": part_files,
    }


def _copy_if_distinct(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)


def prepare_scene(
    scene_dir: str | Path,
    base_glb: str | Path,
    part_glbs: Sequence[tuple[str, str | Path] | str | Path],
    views_dir: str | Path,
    *,
    up_axis: str = "+Y",
    forward_axis: str = "+Z",
) -> Path:
    """Stage ``meta.json``, ``base.glb``, ``views/``, and ``parts_raw/`` for ``rigfit assemble``."""
    _validate_axis_pair(up_axis, forward_axis)
    base_src = Path(base_glb).resolve()
    if not base_src.is_file() or base_src.stat().st_size == 0:
        raise ValueError(f"Base GLB does not exist or is empty: {base_src}")
    if not part_glbs:
        raise ValueError("At least one part GLB is required for assembly")

    concept_views = find_concept_views(views_dir)

    root = Path(scene_dir).resolve()
    views_dst = root / "views"
    parts_dst = root / "parts_raw"
    views_dst.mkdir(parents=True, exist_ok=True)
    parts_dst.mkdir(parents=True, exist_ok=True)

    _copy_if_distinct(base_src, root / "base.glb")

    raw_names: list[str] = []
    sources: list[Path] = []
    for item in part_glbs:
        if isinstance(item, tuple):
            raw_name, raw_path = item
            src = Path(raw_path).resolve()
            raw_names.append(raw_name)
        else:
            src = Path(item).resolve()
            raw_names.append(src.stem)
        if not src.is_file() or src.stat().st_size == 0:
            raise ValueError(f"Part GLB does not exist or is empty: {src}")
        sources.append(src)

    safe_names = unique_part_names(raw_names)
    for safe_name, src in zip(safe_names, sources, strict=True):
        _copy_if_distinct(src, parts_dst / f"{safe_name}.glb")

    for view_name, view_src in concept_views.items():
        _copy_if_distinct(view_src, views_dst / f"{view_name}.png")

    meta_doc = {"up_axis": up_axis, "forward_axis": forward_axis}
    (root / "meta.json").write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")

    validate_scene_dir(root)
    return root


def build_assemble_command(
    python_exe: str | Path,
    scene_dir: str | Path,
    out_root: str | Path,
    *,
    options: AssembleOptions | None = None,
) -> list[str]:
    """Construct the subprocess command vector for ``rigfit assemble``."""
    opts = options or AssembleOptions()
    device = opts.device.strip()
    if not device:
        raise ValueError("Device must be a non-empty string (e.g. 'cuda' or 'cpu')")
    if opts.output_mode not in VALID_OUTPUT_MODES:
        raise ValueError(
            f"Invalid output_mode {opts.output_mode!r}; expected one of {VALID_OUTPUT_MODES}"
        )
    if opts.part_frame not in VALID_PART_FRAMES:
        raise ValueError(
            f"Invalid part_frame {opts.part_frame!r}; expected one of {VALID_PART_FRAMES}"
        )

    cmd = [
        str(Path(python_exe)),
        "-m",
        "rigfit.cli",
        "assemble",
        str(Path(scene_dir).resolve()),
        "--out",
        str(Path(out_root).resolve()),
        "--device",
        device,
    ]
    if opts.output_mode != "assembled":
        cmd.extend(["--output-mode", opts.output_mode])
    if opts.part_frame != "local":
        cmd.extend(["--part-frame", opts.part_frame])
    if opts.critic:
        cmd.append("--critic")
    return cmd


def build_env_check_command(python_exe: str | Path) -> list[str]:
    """Construct a fast probe command checking ``rigfit`` and GPU runtime availability."""
    return [str(Path(python_exe)), "-c", _ENV_PROBE_SCRIPT]


def run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command capturing UTF-8 stdout/stderr."""
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


def check_environment(
    configured_python: str = "",
    *,
    timeout_s: float = 15.0,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    runner: SubprocessRunner = run_subprocess,
) -> EnvCheckResult:
    """Verify the configured Python interpreter and installed RigFit runtime."""
    try:
        py_exe = resolve_python_executable(configured_python, env=env, which=which)
    except (FileNotFoundError, ValueError) as exc:
        return EnvCheckResult(python_executable=configured_python, error=str(exc))

    cmd = build_env_check_command(py_exe)
    try:
        proc = runner(cmd, timeout_s=timeout_s)
    except (OSError, subprocess.SubprocessError) as exc:
        return EnvCheckResult(python_executable=str(py_exe), error=str(exc))

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return EnvCheckResult(python_executable=str(py_exe), error=detail)

    try:
        payload = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return EnvCheckResult(
            python_executable=str(py_exe),
            error=f"Unexpected probe output: {exc}",
        )

    return EnvCheckResult(
        python_executable=str(py_exe),
        python_version=str(payload.get("python_version", "")),
        rigfit_available=bool(payload.get("rigfit", False)),
        gpu_ready=bool(payload.get("gpu_ready", False)),
    )


def _count_parts(data: Mapping[str, Any]) -> int:
    critic_parts = data.get("critic_parts")
    if isinstance(critic_parts, Mapping) and critic_parts:
        return len(critic_parts)

    part_files = data.get("part_files")
    if isinstance(part_files, Mapping) and part_files:
        return len(part_files)

    by_pair = data.get("crossings_by_pair")
    if isinstance(by_pair, Mapping) and by_pair:
        names: set[str] = set()
        for key in by_pair:
            for token in str(key).split("<->"):
                cleaned = token.strip()
                if cleaned and cleaned != "base":
                    names.add(cleaned)
        return len(names)
    return 0


def parse_report(report_path: str | Path) -> AssemblySummary:
    """Parse ``report.json`` emitted by ``rigfit assemble``."""
    path = Path(report_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Assembly report not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "pair" not in data:
        raise ValueError(f"Malformed RigFit report: {path}")

    output_mode = str(data.get("output_mode") or "assembled")

    glb_path: Path | None
    if "glb" in data:
        glb_raw = data.get("glb")
        if glb_raw:
            glb_path = Path(glb_raw)
            if not glb_path.is_absolute():
                glb_path = (path.parent / glb_path).resolve()
        else:
            glb_path = None
    else:
        glb_path = (path.parent / f"{data['pair']}_assembled.glb").resolve()

    manifest_raw = data.get("assembly_manifest")
    if manifest_raw:
        manifest_path: Path | None = Path(manifest_raw)
        if not manifest_path.is_absolute():
            manifest_path = (path.parent / manifest_path).resolve()
    else:
        manifest_path = None

    crossings_before = data.get("crossings_before")
    crossings_after = data.get("crossings_after")
    duration_s = data.get("total_s")
    part_count = _count_parts(data)

    segments = ["completed"]
    if part_count:
        segments.append(f"parts: {part_count}")
    if crossings_before is not None and crossings_after is not None:
        segments.append(f"crossings: {crossings_before} -> {crossings_after}")
    if duration_s is not None:
        segments.append(f"time: {float(duration_s):.1f}s")
    if data.get("critic_overall") is not None:
        segments.append(f"critic: {data['critic_overall']}/10")

    return AssemblySummary(
        status="completed",
        output_glb=glb_path,
        output_mode=output_mode,
        assembly_manifest=manifest_path,
        report_path=path,
        crossings_before=int(crossings_before) if crossings_before is not None else None,
        crossings_after=int(crossings_after) if crossings_after is not None else None,
        part_count=part_count,
        duration_s=float(duration_s) if duration_s is not None else None,
        summary_text=" | ".join(segments),
        raw_report=data,
    )


def gltf_matrix_to_blender_matrix(
    m_gltf: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float, float], ...]:
    """Convert a row-major 4x4 glTF (+Y up, +Z fwd) transform to Blender (+Z up, -Y fwd).

    Blender's glTF importer maps ``(x, y, z)_gltf -> (x, -z, y)_blender``, i.e. ``C`` with
    ``C = [[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]``. Similarity conjugation
    ``C @ M_gltf @ C^T`` produces the exact Blender world matrix for an imported local GLB.
    """
    if len(m_gltf) != 4 or any(len(row) != 4 for row in m_gltf):
        raise ValueError("Expected a 4x4 row-major matrix")
    m = [[float(v) for v in row] for row in m_gltf]
    return (
        (m[0][0], -m[0][2], m[0][1], m[0][3]),
        (-m[2][0], m[2][2], -m[2][1], -m[2][3]),
        (m[1][0], -m[1][2], m[1][1], m[1][3]),
        (0.0, 0.0, 0.0, 1.0),
    )


def load_assembly_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and validate a RigFit ``assembly.json`` manifest without importing ``bpy``."""
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Assembly manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not str(data.get("schema_version", "")).startswith("1."):
        raise ValueError(f"Unsupported or malformed assembly manifest: {path}")

    root = path.parent
    base_entry = data.get("base")
    if not isinstance(base_entry, Mapping) or "file" not in base_entry:
        raise ValueError(f"Manifest missing 'base.file': {path}")
    base_file = (root / str(base_entry["file"])).resolve()
    if not base_file.is_file():
        raise FileNotFoundError(f"Manifest base GLB not found: {base_file}")

    parts_resolved: list[dict[str, Any]] = []
    for entry in data.get("parts", []):
        if not isinstance(entry, Mapping) or "file" not in entry:
            raise ValueError(f"Malformed part entry in manifest: {path}")
        part_file = (root / str(entry["file"])).resolve()
        if not part_file.is_file():
            raise FileNotFoundError(f"Manifest part GLB not found: {part_file}")
        mat_gltf = entry.get("matrix_4x4")
        if mat_gltf is None:
            raise ValueError(f"Manifest part {entry.get('name')!r} missing matrix_4x4")
        parts_resolved.append(
            {
                **dict(entry),
                "resolved_file": part_file,
                "blender_matrix": gltf_matrix_to_blender_matrix(mat_gltf),
            }
        )

    return {
        "manifest_path": path,
        "schema_version": data["schema_version"],
        "scene": data.get("scene", path.parent.name),
        "part_frame": data.get("part_frame", "local"),
        "coordinate_system": data.get("coordinate_system", {}),
        "base": {**dict(base_entry), "resolved_file": base_file},
        "parts": parts_resolved,
    }


def _format_failure(label: str, proc: subprocess.CompletedProcess[str]) -> str:
    lines = [line.strip() for line in (proc.stderr or proc.stdout or "").splitlines() if line.strip()]
    tail = lines[-1] if lines else f"exit code {proc.returncode}"
    return f"{label} failed (exit {proc.returncode}): {tail}"


def run_assemble(
    python_exe: str | Path,
    work_dir: str | Path,
    base_glb: str | Path,
    part_glbs: Sequence[tuple[str, str | Path] | str | Path],
    views_dir: str | Path,
    *,
    scene_name: str = "scene",
    options: AssembleOptions | None = None,
    timeout_s: float | None = 1800.0,
    runner: SubprocessRunner = run_subprocess,
) -> AssemblySummary:
    """Stage a scene folder, run ``rigfit assemble`` in a subprocess, and parse its report."""
    opts = options or AssembleOptions()
    work = Path(work_dir).resolve()
    safe_scene = sanitize_name(scene_name, fallback="scene")
    scene_dir = work / safe_scene
    out_root = work / "rigfit_out"

    prepare_scene(
        scene_dir,
        base_glb,
        part_glbs,
        views_dir,
        up_axis=opts.up_axis,
        forward_axis=opts.forward_axis,
    )
    cmd = build_assemble_command(python_exe, scene_dir, out_root, options=opts)
    proc = runner(cmd, cwd=work, timeout_s=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(_format_failure("rigfit assemble", proc))

    report_path = out_root / scene_dir.name / "report.json"
    return parse_report(report_path)
