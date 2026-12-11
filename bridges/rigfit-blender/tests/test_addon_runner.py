# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the pure-Python RigFit Blender add-on runner, manifest, and zip packager."""

from __future__ import annotations

import ast
import importlib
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


def test_build_cpu_fit_command_and_validation(tmp_path):
    py = tmp_path / "python.exe"
    manifest = tmp_path / "assembly.json"
    out_glb = tmp_path / "fitted.glb"
    report = tmp_path / "report.json"

    cmd = runner.build_cpu_fit_command(
        py,
        manifest,
        out_glb,
        report,
        options=runner.CpuFitOptions(
            preset="humanoid",
            contact="S2",
            weights="W3",
            culling="C1",
            no_qa=True,
        ),
    )
    assert cmd[:4] == [str(py), "-m", "rigfit.cli.main", "fit"]
    assert "-o" in cmd and str(out_glb.resolve()) in cmd
    assert "--report" in cmd and str(report.resolve()) in cmd
    assert cmd[cmd.index("--preset") + 1] == "humanoid"
    assert cmd[cmd.index("--contact") + 1] == "S2"
    assert cmd[cmd.index("--weights") + 1] == "W3"
    assert cmd[cmd.index("--culling") + 1] == "C1"
    assert "--no-qa" in cmd

    with pytest.raises(ValueError, match="Report path must end with .json"):
        runner.build_cpu_fit_command(py, manifest, out_glb, tmp_path / "report.txt")

    with pytest.raises(ValueError, match="distinct"):
        runner.build_cpu_fit_command(py, manifest, out_glb, manifest)

    with pytest.raises(ValueError, match="Unsupported contact solver"):
        runner.build_cpu_fit_command(
            py,
            manifest,
            out_glb,
            report,
            options=runner.CpuFitOptions(contact="S99"),
        )


def test_build_neural_command_and_validation(tmp_path):
    py = tmp_path / "python.exe"
    scene = tmp_path / "hero_scene"
    out_root = tmp_path / "neural_out"

    cmd = runner.build_neural_command(
        py,
        scene,
        out_root,
        options=runner.NeuralFitOptions(device="cuda:0", critic=True),
    )
    assert cmd == [
        str(py),
        "-m",
        "rigfit_neural.cli",
        str(scene.resolve()),
        "--out",
        str(out_root.resolve()),
        "--device",
        "cuda:0",
        "--critic",
    ]

    cmd_default = runner.build_neural_command(py, scene, out_root)
    assert "--critic" not in cmd_default
    assert cmd_default[cmd_default.index("--device") + 1] == "cuda"

    with pytest.raises(ValueError, match="device"):
        runner.build_neural_command(
            py,
            scene,
            out_root,
            options=runner.NeuralFitOptions(device="   "),
        )


def test_write_assembly_manifest_matches_rigfit_schema(tmp_path):
    base = tmp_path / "base.glb"
    helmet = tmp_path / "parts" / "helmet.glb"
    boots = tmp_path / "parts" / "boots.glb"
    manifest = tmp_path / "assembly.json"

    written = runner.write_assembly_manifest(
        manifest,
        base,
        [
            runner.PartEntry(name="helmet", mesh=helmet, mode="rigid", preplaced=True, layer=0),
            runner.PartEntry(name="boots", mesh=boots, mode="seat", preplaced=False, layer=1),
        ],
        preset="humanoid",
        up=(0, 0, 1),
        forward=(0, -1, 0),
    )
    doc = json.loads(written.read_text(encoding="utf-8"))
    assert doc == {
        "version": 1,
        "base": "base.glb",
        "preset": "humanoid",
        "up": [0.0, 0.0, 1.0],
        "forward": [0.0, -1.0, 0.0],
        "parts": [
            {
                "name": "helmet",
                "mesh": "parts/helmet.glb",
                "mode": "rigid",
                "preplaced": True,
                "layer": 0,
            },
            {
                "name": "boots",
                "mesh": "parts/boots.glb",
                "mode": "seat",
                "preplaced": False,
                "layer": 1,
            },
        ],
    }

    spec_io = importlib.import_module("rigfit.codecs.spec_io")
    spec_io.validate_spec(doc)

    assert runner.unique_part_names(["base", "Helmet.001", "Helmet.001", "Armor/Chest"]) == [
        "base_part",
        "Helmet_001",
        "Helmet_001_2",
        "Armor_Chest",
    ]

    with pytest.raises(ValueError, match="At least one part"):
        runner.write_assembly_manifest(manifest, base, [])

    with pytest.raises(ValueError, match="Duplicate part name"):
        runner.write_assembly_manifest(
            manifest,
            base,
            [
                runner.PartEntry(name="dup", mesh=helmet),
                runner.PartEntry(name="dup", mesh=boots),
            ],
        )


def test_parse_cpu_and_neural_reports(tmp_path):
    cpu_report_path = tmp_path / "fit_report.json"
    cpu_glb = tmp_path / "fitted.glb"
    cpu_glb.write_bytes(b"glTF")
    cpu_report_path.write_text(
        json.dumps(
            {
                "status": "fitted",
                "parts": {"helmet": {"status": "placed"}, "cape": {"status": "placed"}},
                "qa": {
                    "placed": {"raw_crossings": 42},
                    "fitted": {"raw_crossings": 0, "p99_penetration_mm": 0.12},
                },
                "culling": {"removed_faces": 128, "poses_sampled": 3, "export_only": True},
            }
        ),
        encoding="utf-8",
    )
    cpu_summary = runner.parse_cpu_report(cpu_report_path, output_glb=cpu_glb)
    assert cpu_summary.status == "fitted"
    assert cpu_summary.output_glb == cpu_glb.resolve()
    assert cpu_summary.crossings_before == 42
    assert cpu_summary.crossings_after == 0
    assert cpu_summary.p99_penetration_mm == pytest.approx(0.12)
    assert cpu_summary.removed_faces == 128
    assert cpu_summary.part_count == 2
    assert "crossings: 42 -> 0" in cpu_summary.summary_text

    hint_report = tmp_path / "hint_report.json"
    hint_report.write_text(
        json.dumps(
            {
                "status": "needs_hint",
                "parts": {"visor": {"contact_status": "needs_hint"}},
                "qa": {},
                "culling": {"removed_faces": 0},
            }
        ),
        encoding="utf-8",
    )
    hint_summary = runner.parse_cpu_report(hint_report)
    assert hint_summary.status == "needs_hint"
    assert "visor" in hint_summary.summary_text

    neural_dir = tmp_path / "neural_out" / "hero"
    neural_dir.mkdir(parents=True)
    neural_glb = neural_dir / "hero_assembled.glb"
    neural_glb.write_bytes(b"glTF")
    neural_report = neural_dir / "report.json"
    neural_report.write_text(
        json.dumps(
            {
                "pair": "hero",
                "glb": str(neural_glb),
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
    neural_summary = runner.parse_neural_report(neural_report)
    assert neural_summary.mode == "NEURAL_CONCEPT"
    assert neural_summary.status == "completed"
    assert neural_summary.output_glb == neural_glb.resolve()
    assert neural_summary.crossings_before == 95
    assert neural_summary.crossings_after == 2
    assert neural_summary.part_count == 2
    assert neural_summary.duration_s == pytest.approx(34.5)
    assert "critic: 9/10" in neural_summary.summary_text


def test_neural_scene_staging_and_validation(tmp_path):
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

    staged = runner.prepare_neural_scene(
        tmp_path / "staged_scene",
        base_glb,
        [("Armor.001", part_a), ("base", part_b)],
        tmp_path / "concepts_root",
        up_axis="+Y",
        forward_axis="+Z",
    )
    info = runner.validate_neural_scene_dir(staged)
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
        runner.validate_neural_scene_dir(bad_scene)

    empty_views = tmp_path / "empty_views"
    empty_views.mkdir()
    with pytest.raises(ValueError, match="No concept turnaround PNGs"):
        runner.find_concept_views(empty_views)


def test_run_cpu_fit_and_run_neural_fit_with_mocked_subprocess(tmp_path):
    py = tmp_path / "python.exe"
    py.write_text("", encoding="utf-8")
    base = tmp_path / "base.glb"
    part = tmp_path / "coat.glb"
    base.write_bytes(b"glTF-base")
    part.write_bytes(b"glTF-coat")

    cpu_work = tmp_path / "cpu_work"

    def _mock_cpu_runner(cmd, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        rep_path = Path(cmd[cmd.index("--report") + 1])
        out_path.write_bytes(b"glTF-fitted")
        rep_path.write_text(
            json.dumps(
                {
                    "status": "fitted",
                    "parts": {"coat": {"status": "placed"}},
                    "qa": {
                        "placed": {"raw_crossings": 12},
                        "fitted": {"raw_crossings": 0, "p99_penetration_mm": 0.0},
                    },
                    "culling": {"removed_faces": 10},
                }
            ),
            encoding="utf-8",
        )
        return _fake_completed(list(cmd), returncode=0)

    cpu_res = runner.run_cpu_fit(
        py,
        cpu_work,
        base,
        [runner.PartEntry(name="coat", mesh=part)],
        runner=_mock_cpu_runner,
    )
    assert cpu_res.status == "fitted"
    assert cpu_res.output_glb is not None and cpu_res.output_glb.is_file()
    assert (cpu_work / "assembly.json").is_file()

    def _mock_needs_hint(cmd, **_kwargs):
        rep_path = Path(cmd[cmd.index("--report") + 1])
        rep_path.write_text(
            json.dumps(
                {
                    "status": "needs_hint",
                    "parts": {"coat": {"contact_status": "needs_hint"}},
                    "qa": {},
                    "culling": {"removed_faces": 0},
                }
            ),
            encoding="utf-8",
        )
        return _fake_completed(list(cmd), returncode=2)

    hint_res = runner.run_cpu_fit(
        py,
        tmp_path / "cpu_hint",
        base,
        [runner.PartEntry(name="coat", mesh=part)],
        runner=_mock_needs_hint,
    )
    assert hint_res.status == "needs_hint"
    assert hint_res.output_glb is None

    views = tmp_path / "views"
    views.mkdir()
    (views / "front.png").write_bytes(b"\x89PNG")
    neural_work = tmp_path / "neural_work"

    def _mock_neural_runner(cmd, **_kwargs):
        scene_path = Path(cmd[3])
        out_root = Path(cmd[cmd.index("--out") + 1])
        scene_out = out_root / scene_path.name
        scene_out.mkdir(parents=True, exist_ok=True)
        glb = scene_out / f"{scene_path.name}_assembled.glb"
        glb.write_bytes(b"glTF-neural")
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

    neural_res = runner.run_neural_fit(
        py,
        neural_work,
        base,
        [("coat", part)],
        views,
        scene_name="Hero Rig",
        runner=_mock_neural_runner,
    )
    assert neural_res.status == "completed"
    assert neural_res.output_glb is not None and neural_res.output_glb.is_file()
    assert neural_res.crossings_after == 0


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
