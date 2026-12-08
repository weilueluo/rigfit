import json
import subprocess
import sys
from dataclasses import replace
from types import ModuleType

import pytest

import rigfit
from rigfit.cli.main import main
from rigfit.codecs.gltf import GltfCodec
from rigfit.core.types import ContactReport
from rigfit.stages.contact import S0


@pytest.mark.parametrize(
    "preset,bone", [("humanoid", "head"), ("quadruped", "spine"), ("generic", None)]
)
def test_end_to_end_presets(preset, bone, request, box, tmp_path):
    base = box() if preset == "generic" else request.getfixturevalue(preset)
    m = box(size=(0.12, 0.15, 0.13))
    spec = rigfit.AssemblySpec(base, (rigfit.PartSpec("clip", m, mode="rigid", bone=bone),), preset)
    out = tmp_path / "fitted.glb"
    result = rigfit.fit(spec, config=rigfit.FitConfig(sweep_degrees=5.0), output=out)
    assert result.report.status == "fitted"
    assert result.report.qa["pose_stress"]["pose_count"] >= (1 if preset == "generic" else 3)
    decoded = GltfCodec().read(out)
    assert decoded.meshes[-1].name == "clip"
    if preset != "generic":
        assert decoded.skeleton.names == base.skeleton.names
        assert (decoded.meshes[-1].skin.weights[:, 0] == 255).all()


def test_custom_stage_and_ordering(box):
    calls = []

    class Custom:
        def solve(self, ctx, part, placement):
            calls.append((part.name, len(ctx.colliders)))
            return ContactReport(placement.mesh, 0, 0.0)

    r = rigfit.Registry()
    r.register("contact_solvers", "S5", Custom())
    engine = rigfit.RigFitPipeline(registry=r)
    p = rigfit.PartSpec("a", box(), preplaced=True)
    q = replace(p, name="b", over=("a",))
    config = rigfit.FitConfig(contact="S5", qa=False, culling="C0")
    engine.fit(box(), (q, p), config=config)
    assert calls == [("a", 1), ("b", 2)]
    engine.fit(box(), [p], config=replace(config, contact=Custom()))
    assert calls[-1] == ("a", 1)
    with pytest.raises(ValueError, match="cycle"):
        engine.fit(box(), (replace(p, over=("b",)), q), config=config)


def test_joint_region_uses_skinned_geometry_on_mixed_base(humanoid, box):
    cfg = rigfit.FitConfig(gap_ratio=0, contact="S0", culling="C0", sweep_degrees=0, qa=False)
    mixed = replace(humanoid, meshes=(*humanoid.meshes, box((6, 0, 0))))
    part = rigfit.PartSpec("loop", box(), bone="Head", mode="wrap")
    expected = rigfit.fit(humanoid, [part], config=cfg)
    actual = rigfit.fit(mixed, [part], config=cfg)
    assert actual.placements["loop"].diagnostics == expected.placements["loop"].diagnostics
    assert actual.reference.base_mesh_count == 2


def test_s5_slot_propagates_contact_abstention_and_blocks_export(box, tmp_path, monkeypatch):
    class FrozenContact:
        def solve(self, ctx, part, placement):
            return ContactReport(
                placement.mesh,
                1,
                0.02,
                {"needs_hint": True, "crossing_status": "infeasible_rigid_pose"},
            )

    p = rigfit.PartSpec("socket", box(), preplaced=True)
    q = replace(p, name="nut", over=("socket",))
    module = ModuleType("rigfit.stages.contact_s5")
    module.S5 = FrozenContact
    monkeypatch.setitem(sys.modules, module.__name__, module)
    out, report = tmp_path / "partial.glb", tmp_path / "fit.json"
    result = rigfit.fit(
        box(), (q, p), config=rigfit.FitConfig(contact="S5"), output=out, report=report
    )
    data = json.loads(report.read_bytes())
    assert data["status"] == "needs_hint" and not out.exists() and not result.skins
    assert data["parts"]["socket"]["contact_diagnostics"] == result.contacts["socket"].diagnostics
    assert data["parts"]["socket"]["contact_status"] == "needs_hint"
    assert data["parts"]["nut"]["diagnostics"]["reason"] == "lower layer abstained"


def test_cli_commands_and_missing_observation(box, tmp_path, capsys):
    codec = GltfCodec()
    base, part, out, spec = (
        tmp_path / f for f in ("base.glb", "part.glb", "fitted.glb", "spec.json")
    )
    codec.write(base, rigfit.Asset((box(),)))
    codec.write(part, rigfit.Asset((box(size=(0.2, 0.2, 0.1)),)))
    spec.write_text(
        json.dumps({"base": "base.glb", "parts": [{"name": "plate", "mesh": "part.glb"}]})
    )
    args = [
        "fit",
        str(spec),
        "-o",
        str(out),
        "--contact",
        "S0",
        "--weights",
        "W0",
        "--culling",
        "C1",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "fitted"
    assert main(["inspect", str(out)]) == 0
    assert len(json.loads(capsys.readouterr().out)["meshes"]) == 2
    assert main(["qa", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["pose_count"] == 1
    assert main(args + ["--placement", "P1"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "needs_hint"
    assert main(["plugins", "weight_solvers"]) == 0
    assert "W2" in json.loads(capsys.readouterr().out)["weight_solvers"]
    cmd = subprocess.run(
        [sys.executable, "-m", "rigfit.cli.main", "presets"], capture_output=True, check=True
    )
    assert json.loads(cmd.stdout) == ["generic", "humanoid", "quadruped"]


def test_fit_protects_reference_and_input_files(box, tmp_path):
    codec = GltfCodec()
    path = tmp_path / "source.glb"
    codec.write(path, rigfit.Asset((box(),)))
    data = path.read_bytes()
    plate = rigfit.Mesh(
        [[-0.7, -0.7, 0.51], [0.7, -0.7, 0.51], [0.7, 0.7, 0.51], [-0.7, 0.7, 0.51]],
        [[0, 1, 2], [0, 2, 3]],
    )
    spec = rigfit.AssemblySpec(path, (rigfit.PartSpec("plate", plate, preplaced=True),))
    cfg = rigfit.FitConfig(contact=S0(), qa=False)
    with pytest.raises(ValueError, match="overwrite"):
        rigfit.fit(spec, config=cfg, output=path)
    out = tmp_path / "display.glb"
    result = rigfit.fit(spec, config=cfg, output=out)
    assert path.read_bytes() == data and result.report.culling["removed_faces"] == 2
    assert codec.read(out).culled
    ref = tmp_path / "display.unculled.glb"
    assert len(codec.read(ref).meshes[0].faces) == 12
    engine = rigfit.RigFitPipeline()
    with pytest.raises(ValueError, match="unculled"):
        engine.qa(out)
    assert engine.qa(out, reference=ref)["pose_count"] == 1
    with pytest.raises(ValueError, match="reference base vertices"):
        engine.qa(out, reference=box((2, 0, 0)))
    with pytest.raises(ValueError, match="report"):
        rigfit.fit(spec, config=cfg, report=path)


def test_cli_pose_files_drive_fitting_and_qa(humanoid, tmp_path, capsys):
    codec = GltfCodec()
    codec.write(tmp_path / "body.glb", humanoid)
    manifest = tmp_path / "spec.json"
    manifest.write_text(json.dumps({"base": "body.glb", "parts": []}))
    pose = humanoid.skeleton.rest_local.copy()
    pose[1, 0, 3] += 0.1
    fit_pose, samples, output = (tmp_path / f for f in ("fit.json", "samples.json", "scene.glb"))
    fit_pose.write_text(json.dumps(pose.tolist()))
    samples.write_text(json.dumps([pose.tolist()]))
    assert (
        main(
            [
                "fit",
                str(manifest),
                "-o",
                str(output),
                "--fit-pose",
                str(fit_pose),
                "--poses",
                str(samples),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["qa"]["pose_stress"]["pose_count"] == 2
    assert main(["qa", str(output), "--poses", str(samples)]) == 0
    assert json.loads(capsys.readouterr().out)["pose_count"] == 2
