# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the pure-Python RigFit Blender add-on runner, manifest, and zip packager."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from addon import bl_info, runner  # noqa: E402
from build_addon_zip import (  # noqa: E402
    build_addon_zip,
    load_and_validate_manifest,
    validate_manifest,
    verify_addon_zip,
)


def _fake_completed(
    cmd: list[str],
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)


def test_runner_has_no_bpy_import():
    runner_path = BRIDGE_DIR / "addon" / "runner.py"
    tree = ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name == "bpy" or name.startswith("bpy.") for name in imported)


def test_resolve_python_executable_file_venv_env_and_fallback(tmp_path):
    direct = tmp_path / "custom_python.exe"
    direct.write_text("", encoding="utf-8")
    assert runner.resolve_python_executable(str(direct)) == direct.resolve()

    venv_dir = tmp_path / "my_venv"
    venv_py = venv_dir / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    assert runner.resolve_python_executable(str(venv_dir)) == venv_py.resolve()

    posix_venv = tmp_path / "posix_venv"
    posix_py = posix_venv / "bin" / "python3"
    posix_py.parent.mkdir(parents=True)
    posix_py.write_text("", encoding="utf-8")
    assert runner.resolve_python_executable(str(posix_venv)) == posix_py.resolve()

    assert (
        runner.resolve_python_executable("", env={"RIGFIT_PYTHON": str(direct)})
        == direct.resolve()
    )

    assert (
        runner.resolve_python_executable(
            "",
            env={},
            which=lambda name: str(direct) if name == "python3" else None,
        )
        == direct.resolve()
    )

    with pytest.raises(FileNotFoundError, match="Configured Python executable not found"):
        runner.resolve_python_executable(str(tmp_path / "does_not_exist.exe"))

    with pytest.raises(FileNotFoundError, match="Could not locate a Python executable"):
        runner.resolve_python_executable("", env={}, which=lambda _name: None)


def test_check_environment_live_and_error_cases(tmp_path):
    res = runner.check_environment(sys.executable)
    assert res.error == ""
    assert res.python_version
    assert res.rigfit_available is True
    assert "rigfit: OK" in res.summary_text

    missing = runner.check_environment(str(tmp_path / "missing_py.exe"))
    assert not missing.ok
    assert missing.error

    def _failing_runner(cmd, **_kwargs):
        return _fake_completed(list(cmd), returncode=1, stderr="boom")

    failed = runner.check_environment(sys.executable, runner=_failing_runner)
    assert not failed.ok
    assert "boom" in failed.error


def test_build_assemble_command_and_validation(tmp_path):
    py = tmp_path / "python.exe"
    scene = tmp_path / "hero_scene"
    out_root = tmp_path / "rigfit_out"

    cmd = runner.build_assemble_command(
        py,
        scene,
        out_root,
        options=runner.AssembleOptions(device="cuda:0", critic=True),
    )
    assert cmd == [
        str(py),
        "-m",
        "rigfit.cli",
        "assemble",
        str(scene.resolve()),
        "--out",
        str(out_root.resolve()),
        "--device",
        "cuda:0",
        "--critic",
    ]

    cmd_default = runner.build_assemble_command(py, scene, out_root)
    assert "--critic" not in cmd_default
    assert cmd_default[cmd_default.index("--device") + 1] == "cuda"

    cmd_parts = runner.build_assemble_command(
        py,
        scene,
        out_root,
        options=runner.AssembleOptions(
            device="cuda",
            output_mode="parts",
            part_frame="world",
        ),
    )
    assert "--output-mode" in cmd_parts
    assert cmd_parts[cmd_parts.index("--output-mode") + 1] == "parts"
    assert "--part-frame" in cmd_parts
    assert cmd_parts[cmd_parts.index("--part-frame") + 1] == "world"

    with pytest.raises(ValueError, match="Device"):
        runner.build_assemble_command(
            py,
            scene,
            out_root,
            options=runner.AssembleOptions(device="   "),
        )

    with pytest.raises(ValueError, match="output_mode"):
        runner.build_assemble_command(
            py,
            scene,
            out_root,
            options=runner.AssembleOptions(output_mode="invalid"),
        )


def test_parse_report_separated_parts_and_gltf_to_blender_matrix(tmp_path):
    out_dir = tmp_path / "rigfit_out" / "hero"
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True)
    (out_dir / "base.glb").write_bytes(b"glTF-base")
    (parts_dir / "helmet.glb").write_bytes(b"glTF-helmet")

    # 90 deg rotation around +Y in glTF (+Z -> +X) + translation (0.1, 1.5, -0.2)
    m_gltf = [
        [0.0, 0.0, 1.0, 0.1],
        [0.0, 1.0, 0.0, 1.5],
        [-1.0, 0.0, 0.0, -0.2],
        [0.0, 0.0, 0.0, 1.0],
    ]
    manifest = out_dir / "assembly.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "scene": "hero",
                "part_frame": "local",
                "base": {"file": "base.glb"},
                "parts": [
                    {
                        "name": "helmet",
                        "file": "parts/helmet.glb",
                        "matrix_4x4": m_gltf,
                        "kinematic_class": "rigid",
                        "deformed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = out_dir / "report.json"
    report.write_text(
        json.dumps(
            {
                "pair": "hero",
                "output_mode": "parts",
                "part_frame": "local",
                "glb": None,
                "assembly_manifest": str(manifest),
                "part_files": {"helmet": str(parts_dir / "helmet.glb")},
                "total_s": 8.0,
                "crossings_before": 5,
                "crossings_after": 0,
            }
        ),
        encoding="utf-8",
    )

    summary = runner.parse_report(report)
    assert summary.output_mode == "parts"
    assert summary.output_glb is None
    assert summary.assembly_manifest == manifest.resolve()
    assert summary.part_count == 1

    loaded = runner.load_assembly_manifest(manifest)
    assert loaded["base"]["resolved_file"] == (out_dir / "base.glb").resolve()
    assert len(loaded["parts"]) == 1
    m_b = loaded["parts"][0]["blender_matrix"]
    # Expected Blender matrix: +90 deg around +Z (-Y -> +X), translation (0.1, +0.2, 1.5)
    assert m_b[0] == pytest.approx((0.0, -1.0, 0.0, 0.1))
    assert m_b[1] == pytest.approx((1.0, 0.0, 0.0, 0.2))
    assert m_b[2] == pytest.approx((0.0, 0.0, 1.0, 1.5))
    assert m_b[3] == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_parse_report(tmp_path):
    out_dir = tmp_path / "rigfit_out" / "hero"
    out_dir.mkdir(parents=True)
    glb = out_dir / "hero_assembled.glb"
    glb.write_bytes(b"glTF")
    report = out_dir / "report.json"
    report.write_text(
        json.dumps(
            {
                "pair": "hero",
                "glb": str(glb),
                "total_s": 34.5,
                "crossings_before": 95,
                "crossings_after": 2,
                "crossings_by_pair": {
                    "base<->jacket": 1,
                    "base<->hat": 0,
                    "jacket<->hat": 1,
                },
                "critic_overall": 9,
            }
        ),
        encoding="utf-8",
    )
    summary = runner.parse_report(report)
    assert summary.status == "completed"
    assert summary.output_glb == glb.resolve()
    assert summary.crossings_before == 95
    assert summary.crossings_after == 2
    assert summary.part_count == 2
    assert summary.duration_s == pytest.approx(34.5)
    assert "critic: 9/10" in summary.summary_text


def test_scene_staging_and_validation(tmp_path):
    base_glb = tmp_path / "src_base.glb"
    part_a = tmp_path / "Armor.001.glb"
    part_b = tmp_path / "base.glb"
    base_glb.write_bytes(b"glTF-base")
    part_a.write_bytes(b"glTF-part-a")
    part_b.write_bytes(b"glTF-part-b")

    nested_views = tmp_path / "concepts_root" / "views"
    nested_views.mkdir(parents=True)
    (nested_views / "Front.PNG").write_bytes(b"\x89PNG")
    (nested_views / "back.png").write_bytes(b"\x89PNG")

    found = runner.find_concept_views(tmp_path / "concepts_root")
    assert list(found.keys()) == ["front", "back"]

    staged = runner.prepare_scene(
        tmp_path / "staged_scene",
        base_glb,
        [("Armor.001", part_a), ("base", part_b)],
        tmp_path / "concepts_root",
        up_axis="+Y",
        forward_axis="+Z",
    )
    info = runner.validate_scene_dir(staged)
    assert info["meta"] == {"up_axis": "+Y", "forward_axis": "+Z"}
    assert info["views"] == ["front", "back"]
    assert [p.name for p in info["parts"]] == ["Armor_001.glb", "base_part.glb"]

    bad_scene = tmp_path / "bad_scene"
    bad_scene.mkdir()
    (bad_scene / "meta.json").write_text(
        json.dumps({"up_axis": "+Z", "forward_axis": "-Z"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="orthogonal"):
        runner.validate_scene_dir(bad_scene)

    empty_views = tmp_path / "empty_views"
    empty_views.mkdir()
    with pytest.raises(ValueError, match="No concept turnaround PNGs"):
        runner.find_concept_views(empty_views)


def test_run_assemble_with_mocked_subprocess(tmp_path):
    py = tmp_path / "python.exe"
    py.write_text("", encoding="utf-8")
    base = tmp_path / "base.glb"
    part = tmp_path / "coat.glb"
    base.write_bytes(b"glTF-base")
    part.write_bytes(b"glTF-coat")

    views = tmp_path / "views"
    views.mkdir()
    (views / "front.png").write_bytes(b"\x89PNG")
    work = tmp_path / "work"

    def _mock_runner(cmd, **_kwargs):
        scene_path = Path(cmd[4])
        out_root = Path(cmd[cmd.index("--out") + 1])
        scene_out = out_root / scene_path.name
        scene_out.mkdir(parents=True, exist_ok=True)
        glb = scene_out / f"{scene_path.name}_assembled.glb"
        glb.write_bytes(b"glTF-assembled")
        (scene_out / "report.json").write_text(
            json.dumps(
                {
                    "pair": scene_path.name,
                    "glb": str(glb),
                    "total_s": 12.3,
                    "crossings_before": 20,
                    "crossings_after": 0,
                    "crossings_by_pair": {"base<->coat": 0},
                }
            ),
            encoding="utf-8",
        )
        return _fake_completed(list(cmd), returncode=0)

    res = runner.run_assemble(
        py,
        work,
        base,
        [("coat", part)],
        views,
        scene_name="Hero Rig",
        runner=_mock_runner,
    )
    assert res.status == "completed"
    assert res.output_glb is not None and res.output_glb.is_file()
    assert res.crossings_after == 0


def test_blender_manifest_and_bl_info():
    manifest = load_and_validate_manifest(BRIDGE_DIR / "addon" / "blender_manifest.toml")
    assert manifest["schema_version"] == "1.0.0"
    assert manifest["id"] == "rigfit_blender"
    assert manifest["type"] == "add-on"
    assert "SPDX:GPL-3.0-or-later" in manifest["license"]
    assert "files" in manifest["permissions"]

    assert bl_info["name"] == "RigFit"
    assert isinstance(bl_info["version"], tuple) and len(bl_info["version"]) == 3
    assert bl_info["blender"] <= (4, 2, 0)

    with pytest.raises(ValueError, match="SPDX:GPL-3.0-or-later"):
        bad = dict(manifest)
        bad["license"] = ["SPDX:Apache-2.0"]
        validate_manifest(bad)

    with pytest.raises(ValueError, match="Unknown manifest permission keys"):
        bad_perm = dict(manifest)
        bad_perm["permissions"] = {"subprocess": "Invalid key"}
        validate_manifest(bad_perm)


def test_build_addon_zip_and_layout(tmp_path):
    zip_out = tmp_path / "rigfit_blender_addon.zip"
    built = build_addon_zip(zip_out)
    assert built == zip_out.resolve()
    assert built.is_file()

    members = verify_addon_zip(built, expected_id="rigfit_blender")
    assert members == [
        "rigfit_blender/COPYING",
        "rigfit_blender/LICENSE",
        "rigfit_blender/__init__.py",
        "rigfit_blender/blender_manifest.toml",
        "rigfit_blender/operators.py",
        "rigfit_blender/runner.py",
        "rigfit_blender/ui.py",
    ]

    with zipfile.ZipFile(built, "r") as zf:
        parsed = tomllib.loads(zf.read("rigfit_blender/blender_manifest.toml").decode("utf-8"))
        assert parsed["schema_version"] == "1.0.0"
        assert "SPDX:GPL-3.0-or-later" in parsed["license"]
