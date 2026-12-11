# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python subprocess runner and manifest helpers for the RigFit Blender add-on.

This module intentionally avoids importing ``bpy`` so it can be unit-tested in any
standard Python environment while keeping strict process and license isolation between
Blender (GPL-3.0-or-later) and RigFit (Apache-2.0).
"""

from __future__ import annotations

import json
import math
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
VALID_PRESETS: tuple[str, ...] = ("generic", "humanoid", "quadruped")
VALID_CONTACT_SOLVERS: tuple[str, ...] = ("S5", "S2", "S0")
VALID_WEIGHT_SOLVERS: tuple[str, ...] = ("W2", "W3", "W0")
VALID_CULLING_SOLVERS: tuple[str, ...] = ("C2", "C1", "C0")
VALID_MODES: tuple[str, ...] = ("CPU_FIT", "NEURAL_CONCEPT")

_ENV_PROBE_SCRIPT = (
    "import importlib.util, json, platform; "
    "print(json.dumps({"
    "'python_version': platform.python_version(), "
    "'rigfit': importlib.util.find_spec('rigfit') is not None, "
    "'rigfit_neural': importlib.util.find_spec('rigfit_neural') is not None"
    "}))"
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class PartEntry:
    """One exported part mesh entry written into ``assembly.json``."""

    name: str
    mesh: Path
    mode: str = "seat"
    preplaced: bool = True
    layer: int = 0


@dataclass(frozen=True)
class CpuFitOptions:
    """CLI options for CPU ``rigfit fit`` runs."""

    preset: str = "generic"
    contact: str = "S5"
    weights: str = "W2"
    culling: str = "C2"
    preplaced: bool = True
    no_qa: bool = False


@dataclass(frozen=True)
class NeuralFitOptions:
    """CLI options for GPU ``rigfit-neural`` concept-guided assembly runs."""

    device: str = "cuda"
    critic: bool = False
    up_axis: str = "+Y"
    forward_axis: str = "+Z"


@dataclass(frozen=True)
class EnvCheckResult:
    """Result of probing the configured Python environment."""

    python_executable: str
    python_version: str = ""
    rigfit_available: bool = False
    rigfit_neural_available: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.rigfit_available

    @property
    def summary_text(self) -> str:
        if self.error:
            return f"Environment error: {self.error}"
        core = "OK" if self.rigfit_available else "missing"
        neural = "OK" if self.rigfit_neural_available else "not installed"
        return f"Python {self.python_version} | rigfit: {core} | rigfit-neural: {neural}"


@dataclass(frozen=True)
class AssemblySummary:
    """Parsed metrics and output paths from either CPU or neural assembly."""

    mode: str
    status: str
    output_glb: Path | None = None
    report_path: Path | None = None
    crossings_before: int | None = None
    crossings_after: int | None = None
    p99_penetration_mm: float | None = None
    removed_faces: int | None = None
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
    """Resolve the Python executable used to launch ``rigfit`` / ``rigfit-neural``."""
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


def _posix_relpath(target: Path, start: Path) -> str:
    try:
        rel = os.path.relpath(target.resolve(), start.resolve())
    except ValueError:
        rel = str(target.resolve())
    return rel.replace("\\", "/")


def _validate_axis_vec(label: str, vec: Sequence[float]) -> list[float]:
    if len(vec) != 3:
        raise ValueError(f"{label} must have exactly 3 numeric elements")
    out = [float(v) for v in vec]
    if any(not math.isfinite(v) for v in out) or sum(v * v for v in out) == 0.0:
        raise ValueError(f"{label} must be a finite nonzero 3D vector")
    return out


def write_assembly_manifest(
    manifest_path: str | Path,
    base_glb: str | Path,
    parts: Sequence[PartEntry | Mapping[str, Any] | str | Path],
    *,
    preset: str = "generic",
    preplaced: bool = True,
    up: Sequence[float] | None = None,
    forward: Sequence[float] | None = None,
) -> Path:
    """Write a schema-valid v1 ``assembly.json`` manifest for ``rigfit fit``."""
    manifest = Path(manifest_path).resolve()
    base_path = Path(base_glb).resolve()
    if not str(base_glb).strip():
        raise ValueError("base_glb must be a non-empty path")
    if not parts:
        raise ValueError("At least one part mesh is required to write assembly.json")
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")

    entries: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in parts:
        if isinstance(item, PartEntry):
            name = item.name.strip()
            mesh_path = Path(item.mesh)
            mode = item.mode
            item_preplaced = item.preplaced
            layer = item.layer
        elif isinstance(item, Mapping):
            name = str(item.get("name", "")).strip()
            mesh_raw = item.get("mesh")
            if not mesh_raw:
                raise ValueError("Each part mapping must include a 'mesh' path")
            mesh_path = Path(mesh_raw)
            mode = str(item.get("mode", "seat"))
            item_preplaced = bool(item.get("preplaced", preplaced))
            layer = int(item.get("layer", 0))
        else:
            mesh_path = Path(item)
            name = sanitize_name(mesh_path.stem)
            mode = "seat"
            item_preplaced = preplaced
            layer = 0

        if not name or name == "base":
            raise ValueError(f"Invalid part name {name!r}; must be non-empty and not 'base'")
        if name in seen_names:
            raise ValueError(f"Duplicate part name in manifest: {name!r}")
        if layer < 0:
            raise ValueError(f"Part {name!r} layer must be >= 0, got {layer}")
        seen_names.add(name)

        entries.append(
            {
                "name": name,
                "mesh": _posix_relpath(mesh_path, manifest.parent),
                "mode": mode,
                "preplaced": bool(item_preplaced),
                "layer": layer,
            }
        )

    doc: dict[str, Any] = {
        "version": 1,
        "base": _posix_relpath(base_path, manifest.parent),
        "preset": preset,
        "parts": entries,
    }
    if up is not None:
        doc["up"] = _validate_axis_vec("up", up)
    if forward is not None:
        doc["forward"] = _validate_axis_vec("forward", forward)

    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return manifest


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


def validate_neural_scene_dir(scene_dir: str | Path) -> dict[str, Any]:
    """Validate a complete ``rigfit-neural`` scene folder layout."""
    root = Path(scene_dir).resolve()
    errors: list[str] = []
    if not root.is_dir():
        raise ValueError(f"Neural scene directory does not exist: {root}")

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
                up_axis = meta.get("up_axis")
                forward_axis = meta.get("forward_axis")
                try:
                    _validate_axis_pair(str(up_axis), str(forward_axis))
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
        raise ValueError(f"Invalid rigfit-neural scene '{root}': " + "; ".join(errors))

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


def prepare_neural_scene(
    scene_dir: str | Path,
    base_glb: str | Path,
    part_glbs: Sequence[tuple[str, str | Path] | str | Path],
    views_dir: str | Path,
    *,
    up_axis: str = "+Y",
    forward_axis: str = "+Z",
) -> Path:
    """Stage ``meta.json``, ``base.glb``, ``views/``, and ``parts_raw/`` for ``rigfit-neural``."""
    _validate_axis_pair(up_axis, forward_axis)
    base_src = Path(base_glb).resolve()
    if not base_src.is_file() or base_src.stat().st_size == 0:
        raise ValueError(f"Base GLB does not exist or is empty: {base_src}")
    if not part_glbs:
        raise ValueError("At least one part GLB is required for neural assembly")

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

    validate_neural_scene_dir(root)
    return root


def build_cpu_fit_command(
    python_exe: str | Path,
    manifest_path: str | Path,
    output_glb: str | Path,
    report_path: str | Path,
    *,
    options: CpuFitOptions | None = None,
) -> list[str]:
    """Construct the subprocess command vector for ``rigfit fit``."""
    opts = options or CpuFitOptions()
    if opts.preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {opts.preset!r}")
    if opts.contact not in VALID_CONTACT_SOLVERS:
        raise ValueError(f"Unsupported contact solver {opts.contact!r}")
    if opts.weights not in VALID_WEIGHT_SOLVERS:
        raise ValueError(f"Unsupported weight solver {opts.weights!r}")
    if opts.culling not in VALID_CULLING_SOLVERS:
        raise ValueError(f"Unsupported culling solver {opts.culling!r}")

    manifest = Path(manifest_path).resolve()
    output = Path(output_glb).resolve()
    report = Path(report_path).resolve()
    if report.suffix.lower() != ".json":
        raise ValueError(f"Report path must end with .json, got: {report}")
    if len({manifest, output, report}) != 3:
        raise ValueError("manifest_path, output_glb, and report_path must be distinct paths")

    cmd = [
        str(Path(python_exe)),
        "-m",
        "rigfit.cli.main",
        "fit",
        str(manifest),
        "-o",
        str(output),
        "--report",
        str(report),
        "--preset",
        opts.preset,
        "--contact",
        opts.contact,
        "--weights",
        opts.weights,
        "--culling",
        opts.culling,
    ]
    if opts.no_qa:
        cmd.append("--no-qa")
    return cmd


def build_neural_command(
    python_exe: str | Path,
    scene_dir: str | Path,
    out_root: str | Path,
    *,
    options: NeuralFitOptions | None = None,
) -> list[str]:
    """Construct the subprocess command vector for ``rigfit-neural``."""
    opts = options or NeuralFitOptions()
    device = opts.device.strip()
    if not device:
        raise ValueError("Neural device must be a non-empty string (e.g. 'cuda' or 'cpu')")

    cmd = [
        str(Path(python_exe)),
        "-m",
        "rigfit_neural.cli",
        str(Path(scene_dir).resolve()),
        "--out",
        str(Path(out_root).resolve()),
        "--device",
        device,
    ]
    if opts.critic:
        cmd.append("--critic")
    return cmd


def build_env_check_command(python_exe: str | Path) -> list[str]:
    """Construct a fast, import-free probe command checking rigfit availability."""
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
    """Verify the configured Python interpreter and installed RigFit modules."""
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
        rigfit_neural_available=bool(payload.get("rigfit_neural", False)),
    )


def parse_cpu_report(
    report_path: str | Path,
    *,
    output_glb: str | Path | None = None,
) -> AssemblySummary:
    """Parse a JSON report emitted by ``rigfit fit --report``."""
    path = Path(report_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CPU fit report not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "status" not in data:
        raise ValueError(f"Malformed CPU fit report: {path}")

    status = str(data["status"])
    parts = data.get("parts") or {}
    qa = data.get("qa") or {}
    placed = qa.get("placed") or {}
    fitted = qa.get("fitted") or {}
    culling = data.get("culling") or {}

    crossings_before = placed.get("raw_crossings")
    crossings_after = fitted.get("raw_crossings")
    p99_pen = fitted.get("p99_penetration_mm")
    removed_faces = culling.get("removed_faces")

    segments = [status, f"parts: {len(parts)}"]
    if crossings_before is not None and crossings_after is not None:
        segments.append(f"crossings: {crossings_before} -> {crossings_after}")
    if p99_pen is not None:
        segments.append(f"p99 pen: {float(p99_pen):.2f} mm")
    if removed_faces is not None:
        segments.append(f"culled: {int(removed_faces)} faces")

    if status == "needs_hint":
        abstained = [
            name
            for name, info in parts.items()
            if isinstance(info, dict)
            and (
                info.get("status") == "needs_hint"
                or info.get("contact_status") == "needs_hint"
            )
        ]
        if abstained:
            segments.append("needs_hint: " + ", ".join(abstained))

    resolved_glb = Path(output_glb).resolve() if output_glb is not None else None
    return AssemblySummary(
        mode="CPU_FIT",
        status=status,
        output_glb=resolved_glb,
        report_path=path,
        crossings_before=int(crossings_before) if crossings_before is not None else None,
        crossings_after=int(crossings_after) if crossings_after is not None else None,
        p99_penetration_mm=float(p99_pen) if p99_pen is not None else None,
        removed_faces=int(removed_faces) if removed_faces is not None else None,
        part_count=len(parts),
        summary_text=" | ".join(segments),
        raw_report=data,
    )


def _count_neural_parts(data: Mapping[str, Any]) -> int:
    critic_parts = data.get("critic_parts")
    if isinstance(critic_parts, Mapping) and critic_parts:
        return len(critic_parts)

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


def parse_neural_report(report_path: str | Path) -> AssemblySummary:
    """Parse ``report.json`` emitted by ``rigfit-neural``."""
    path = Path(report_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Neural assembly report not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "pair" not in data:
        raise ValueError(f"Malformed rigfit-neural report: {path}")

    glb_raw = data.get("glb")
    if glb_raw:
        glb_path = Path(glb_raw)
        if not glb_path.is_absolute():
            glb_path = (path.parent / glb_path).resolve()
    else:
        glb_path = (path.parent / f"{data['pair']}_assembled.glb").resolve()

    crossings_before = data.get("crossings_before")
    crossings_after = data.get("crossings_after")
    duration_s = data.get("total_s")
    part_count = _count_neural_parts(data)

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
        mode="NEURAL_CONCEPT",
        status="completed",
        output_glb=glb_path,
        report_path=path,
        crossings_before=int(crossings_before) if crossings_before is not None else None,
        crossings_after=int(crossings_after) if crossings_after is not None else None,
        part_count=part_count,
        duration_s=float(duration_s) if duration_s is not None else None,
        summary_text=" | ".join(segments),
        raw_report=data,
    )


def _format_failure(label: str, proc: subprocess.CompletedProcess[str]) -> str:
    lines = [line.strip() for line in (proc.stderr or proc.stdout or "").splitlines() if line.strip()]
    tail = lines[-1] if lines else f"exit code {proc.returncode}"
    return f"{label} failed (exit {proc.returncode}): {tail}"


def run_cpu_fit(
    python_exe: str | Path,
    work_dir: str | Path,
    base_glb: str | Path,
    parts: Sequence[PartEntry | Mapping[str, Any] | str | Path],
    *,
    options: CpuFitOptions | None = None,
    timeout_s: float | None = 600.0,
    runner: SubprocessRunner = run_subprocess,
) -> AssemblySummary:
    """Write ``assembly.json``, invoke ``rigfit fit`` via subprocess, and parse its report."""
    opts = options or CpuFitOptions()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "assembly.json"
    output_glb = work / "fitted.glb"
    report_path = work / "fit_report.json"

    write_assembly_manifest(
        manifest,
        base_glb,
        parts,
        preset=opts.preset,
        preplaced=opts.preplaced,
    )
    cmd = build_cpu_fit_command(python_exe, manifest, output_glb, report_path, options=opts)
    proc = runner(cmd, cwd=work, timeout_s=timeout_s)

    if report_path.is_file():
        summary = parse_cpu_report(
            report_path,
            output_glb=output_glb if output_glb.is_file() else None,
        )
        if proc.returncode == 0 or summary.status == "needs_hint":
            return summary

    if proc.returncode != 0:
        raise RuntimeError(_format_failure("rigfit fit", proc))
    raise RuntimeError(f"rigfit fit succeeded but did not write expected report: {report_path}")


def run_neural_fit(
    python_exe: str | Path,
    work_dir: str | Path,
    base_glb: str | Path,
    part_glbs: Sequence[tuple[str, str | Path] | str | Path],
    views_dir: str | Path,
    *,
    scene_name: str = "scene",
    options: NeuralFitOptions | None = None,
    timeout_s: float | None = 1800.0,
    runner: SubprocessRunner = run_subprocess,
) -> AssemblySummary:
    """Stage a ``rigfit-neural`` scene folder, run subprocess assembly, and parse its report."""
    opts = options or NeuralFitOptions()
    work = Path(work_dir).resolve()
    safe_scene = sanitize_name(scene_name, fallback="scene")
    scene_dir = work / safe_scene
    out_root = work / "neural_out"

    prepare_neural_scene(
        scene_dir,
        base_glb,
        part_glbs,
        views_dir,
        up_axis=opts.up_axis,
        forward_axis=opts.forward_axis,
    )
    cmd = build_neural_command(python_exe, scene_dir, out_root, options=opts)
    proc = runner(cmd, cwd=work, timeout_s=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(_format_failure("rigfit-neural", proc))

    report_path = out_root / scene_dir.name / "report.json"
    return parse_neural_report(report_path)
