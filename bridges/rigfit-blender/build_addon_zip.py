# SPDX-License-Identifier: GPL-3.0-or-later
"""Build and verify a Blender-installable zip package for the RigFit add-on."""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parent
DEFAULT_ADDON_DIR = BRIDGE_DIR / "addon"
DEFAULT_OUTPUT_ZIP = BRIDGE_DIR / "dist" / "rigfit_blender_addon.zip"

REQUIRED_ADDON_FILES: tuple[str, ...] = (
    "blender_manifest.toml",
    "__init__.py",
    "runner.py",
    "operators.py",
    "ui.py",
)
LICENSE_FILES: tuple[str, ...] = ("LICENSE", "COPYING")
VALID_PERMISSION_KEYS: frozenset[str] = frozenset(
    {"files", "network", "clipboard", "camera", "microphone"}
)
_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_IGNORED_NAMES: frozenset[str] = frozenset({"__pycache__", ".DS_Store", "Thumbs.db"})
_IGNORED_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})


def _check_terse_description(field_name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Manifest field '{field_name}' must be a non-empty string")
    if len(value) > 64:
        raise ValueError(f"Manifest field '{field_name}' exceeds 64 characters ({len(value)})")
    if value.endswith("."):
        raise ValueError(f"Manifest field '{field_name}' must not end with a period")


def validate_manifest(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate Blender 4.2+ ``blender_manifest.toml`` schema and GPL-3.0-or-later license."""
    if not isinstance(data, Mapping):
        raise ValueError("Manifest must decode to a TOML table")

    if data.get("schema_version") != "1.0.0":
        raise ValueError(
            f"Expected schema_version = '1.0.0', got {data.get('schema_version')!r}"
        )

    addon_id = data.get("id")
    if not isinstance(addon_id, str) or not _ID_RE.match(addon_id):
        raise ValueError(f"Manifest 'id' must match ^[a-z][a-z0-9_]*$, got {addon_id!r}")

    for field in ("version", "blender_version_min"):
        val = data.get(field)
        if not isinstance(val, str) or not _SEMVER_RE.match(val):
            raise ValueError(f"Manifest '{field}' must be X.Y.Z, got {val!r}")

    for field in ("name", "maintainer"):
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Manifest '{field}' must be a non-empty string")

    _check_terse_description("tagline", data.get("tagline"))

    if data.get("type") != "add-on":
        raise ValueError(f"Manifest 'type' must be 'add-on', got {data.get('type')!r}")

    licenses = data.get("license")
    if not isinstance(licenses, list) or "SPDX:GPL-3.0-or-later" not in licenses:
        raise ValueError(
            f"Manifest 'license' must include 'SPDX:GPL-3.0-or-later', got {licenses!r}"
        )

    permissions = data.get("permissions")
    if permissions is not None:
        if not isinstance(permissions, Mapping):
            raise ValueError("Manifest '[permissions]' must be a TOML table")
        unknown = set(permissions.keys()) - VALID_PERMISSION_KEYS
        if unknown:
            raise ValueError(f"Unknown manifest permission keys: {sorted(unknown)}")
        for key, desc in permissions.items():
            _check_terse_description(f"permissions.{key}", desc)

    return dict(data)


def load_and_validate_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Read and validate a ``blender_manifest.toml`` file from disk."""
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return validate_manifest(data)


def _should_skip(rel_path: Path) -> bool:
    if rel_path.suffix.lower() in _IGNORED_SUFFIXES:
        return True
    for part in rel_path.parts:
        if part in _IGNORED_NAMES or part.startswith("."):
            return True
    return False


def _assert_no_bpy_import(source_text: str, label: str) -> None:
    tree = ast.parse(source_text, filename=label)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "bpy" or alias.name.startswith("bpy."):
                    raise ValueError(f"{label} must not import bpy")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "bpy" or mod.startswith("bpy."):
                raise ValueError(f"{label} must not import bpy")


def verify_addon_zip(zip_path: str | Path, *, expected_id: str | None = None) -> list[str]:
    """Verify zip integrity, single-root layout, manifest validity, and GPL license bundling."""
    archive = Path(zip_path).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Add-on zip not found: {archive}")

    with zipfile.ZipFile(archive, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt zip entry: {bad_member}")

        names = [info.filename for info in zf.infolist() if not info.is_dir()]
        if not names:
            raise ValueError("Add-on zip archive is empty")

        top_dirs: set[str] = set()
        for name in names:
            if name.startswith("/") or "\\" in name or ".." in Path(name).parts:
                raise ValueError(f"Unsafe zip member path: {name!r}")
            parts = name.split("/")
            if len(parts) < 2:
                raise ValueError(
                    f"Zip member must live inside a top-level package folder: {name!r}"
                )
            if any(p == "__pycache__" for p in parts) or name.endswith((".pyc", ".pyo")):
                raise ValueError(f"Zip archive contains Python cache artifact: {name!r}")
            top_dirs.add(parts[0])

        if len(top_dirs) != 1:
            raise ValueError(f"Expected a single top-level folder in zip, found: {sorted(top_dirs)}")

        root_dir = next(iter(top_dirs))
        if expected_id is not None and root_dir != expected_id:
            raise ValueError(f"Expected top-level folder {expected_id!r}, got {root_dir!r}")

        name_set = set(names)
        missing = [
            f"{root_dir}/{req}"
            for req in (*REQUIRED_ADDON_FILES, *LICENSE_FILES)
            if f"{root_dir}/{req}" not in name_set
        ]
        if missing:
            raise ValueError(f"Add-on zip is missing required files: {missing}")

        manifest_bytes = zf.read(f"{root_dir}/blender_manifest.toml")
        manifest = validate_manifest(tomllib.loads(manifest_bytes.decode("utf-8")))
        if manifest["id"] != root_dir:
            raise ValueError(
                f"Manifest id {manifest['id']!r} does not match zip root folder {root_dir!r}"
            )

        init_text = zf.read(f"{root_dir}/__init__.py").decode("utf-8")
        init_tree = ast.parse(init_text, filename=f"{root_dir}/__init__.py")
        has_bl_info = any(
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "bl_info" for t in node.targets)
            for node in init_tree.body
        )
        if not has_bl_info:
            raise ValueError(f"{root_dir}/__init__.py must define top-level bl_info")

        runner_text = zf.read(f"{root_dir}/runner.py").decode("utf-8")
        _assert_no_bpy_import(runner_text, f"{root_dir}/runner.py")

    return sorted(names)


def build_addon_zip(
    output_path: str | Path | None = None,
    *,
    addon_dir: str | Path | None = None,
    license_dir: str | Path | None = None,
) -> Path:
    """Package ``addon/`` and GPL-3.0 license files into a verified Blender-installable zip."""
    src_dir = Path(addon_dir).resolve() if addon_dir is not None else DEFAULT_ADDON_DIR
    lic_dir = Path(license_dir).resolve() if license_dir is not None else BRIDGE_DIR
    out_zip = Path(output_path).resolve() if output_path is not None else DEFAULT_OUTPUT_ZIP

    manifest = load_and_validate_manifest(src_dir / "blender_manifest.toml")
    package_id = manifest["id"]

    for req in REQUIRED_ADDON_FILES:
        if not (src_dir / req).is_file():
            raise FileNotFoundError(f"Missing required add-on source file: {src_dir / req}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack: list[tuple[Path, str]] = []
    for file_path in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(src_dir)
        if _should_skip(rel):
            continue
        arcname = f"{package_id}/{rel.as_posix()}"
        files_to_pack.append((file_path, arcname))

    existing_arcs = {arc for _, arc in files_to_pack}
    for lic_name in LICENSE_FILES:
        arcname = f"{package_id}/{lic_name}"
        if arcname in existing_arcs:
            continue
        lic_path = lic_dir / lic_name
        if not lic_path.is_file():
            raise FileNotFoundError(f"Missing GPL license file required for packaging: {lic_path}")
        files_to_pack.append((lic_path, arcname))

    files_to_pack.sort(key=lambda item: item[1])
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in files_to_pack:
            zf.write(file_path, arcname=arcname)

    verify_addon_zip(out_zip, expected_id=package_id)
    return out_zip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify a Blender-installable zip for the RigFit add-on."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help="Destination .zip path (default: bridges/rigfit-blender/dist/rigfit_blender_addon.zip).",
    )
    parser.add_argument(
        "--addon-dir",
        type=Path,
        default=DEFAULT_ADDON_DIR,
        help="Source addon/ directory containing blender_manifest.toml.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing zip at --output without rebuilding.",
    )
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            members = verify_addon_zip(args.output)
            print(f"Verified {args.output.resolve()} ({len(members)} files):")
        else:
            built = build_addon_zip(args.output, addon_dir=args.addon_dir)
            members = verify_addon_zip(built)
            print(f"Built & verified {built} ({len(members)} files):")
        for member in members:
            print(f"  - {member}")
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"build_addon_zip: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
