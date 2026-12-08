import numpy as np
import pytest
from PIL import Image, ImageDraw

from rigfit.core.types import PartSpec, View, VisionResult
from rigfit.presets import HumanoidPreset
from rigfit.stages.contact import S0, S2
from rigfit.stages.placement import P0, P1, P2, P3
from rigfit.stages.vision import PrecomputedMaskVision, gate


def _views(mesh):
    results = []
    for name, row in (
        ("right", [0, -1, 0]),
        ("back", [-1, 0, 0]),
        ("left", [0, 1, 0]),
        ("front", [1, 0, 0]),
    ):
        p = np.column_stack((30 * np.array([row, [0, 0, -1]]), [48, 48]))
        xyz = mesh.vertices + [0.12, -0.64, 0.18]
        xy = xyz @ p[:, :3].T + p[:, 3]
        im = Image.new("1", (96, 96))
        draw = ImageDraw.Draw(im)
        for t in xy[mesh.faces].reshape(-1, 6).tolist():
            draw.polygon(t, fill=1)
        results.append(View(name, p, np.asarray(im)))
    return tuple(results)


@pytest.mark.parametrize("solver,count", [(P1, 1), (P2, 2), (P3, 4)])
def test_calibrated_recovery(context, box, solver, count):
    mesh = box(size=(0.45, 0.24, 0.31))
    part = PartSpec("part", mesh, anchor=(0, -0.55, 0), views=_views(mesh))
    ctx = context(box(), part)
    obs = PrecomputedMaskVision().observe(ctx, part)
    result = solver().place(ctx, part, mesh, obs)
    assert result.status == "placed", result.diagnostics
    c = result.mesh.vertices.mean(0)
    np.testing.assert_allclose(c[[0, 2]], [0.12, 0.18], atol=0.055)
    if count > 1:
        assert result.diagnostics["views"][:2] == ["front", "left"]
        assert c[1] == pytest.approx(-0.64, abs=0.055)
    else:
        assert "depth_shift_m" in result.diagnostics
        assert c[1] < -0.48


def test_enclosing_scale_and_mirrored_winding(context, humanoid, box):
    m = box(size=(0.1, 0.2, 0.1))
    p = PartSpec("part", m, mode="single_boot", bone="LeftFoot")
    ctx = context(humanoid, p, preset=HumanoidPreset())
    r = P0().place(ctx, p, m, VisionResult(()))
    assert np.cbrt(np.linalg.det(r.transform[:3, :3])) > 2
    assert len(r.mesh.vertices) == 2 * len(m.vertices)
    assert [i[-1] for i in r.instances] == [3, 4]
    np.testing.assert_equal(r.mesh.faces[len(m.faces) :] - len(m.vertices), m.faces[:, [0, 2, 1]])


def test_gate_abstains_and_contact_reduces_penetration(context, box):
    fg = np.ones((20, 20), bool)
    assert not gate(fg, fg, fg)[0].any()
    m = box(center=(0.54, 0, 0), size=(0.12, 0.12, 0.12))
    p = PartSpec("part", m, preplaced=True)
    ctx = context(box(), p)
    out = P0().place(ctx, p, m, VisionResult(()))
    assert S2().solve(ctx, p, out).max_violation_m < S0().solve(ctx, p, out).max_violation_m
    p = PartSpec("part", m)
    assert P2().place(ctx, p, m, VisionResult(())).status == "needs_hint"
