from dataclasses import replace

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
    part = PartSpec(
        "part", mesh, anchor=(0, -0.55, 0.17 if solver is P3 else 0), views=_views(mesh)
    )
    ctx = context(box(), part)
    ctx = replace(ctx, target=replace(ctx.target, points=mesh.vertices + part.anchor))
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


def test_p3_accepts_a_lift_supported_by_calibrated_observations(context, box):
    m = box(size=(0.45, 0.24, 0.31))
    part = PartSpec("panel", m, anchor=(0, -0.55, 0), views=_views(m))
    ctx = context(box(), part)
    ctx = replace(ctx, target=replace(ctx.target, points=m.vertices + part.anchor))
    prior = P0().place(ctx, part, m, VisionResult(()))
    result = P3().place(ctx, part, m, PrecomputedMaskVision().observe(ctx, part))
    assert "fallback" not in result.diagnostics
    assert (result.mesh.vertices - prior.mesh.vertices).mean(0) @ ctx.up > 0.025 * ctx.scale
    np.testing.assert_allclose(result.mesh.vertices.mean(0), [0.12, -0.64, 0.18], atol=0.055)


@pytest.mark.parametrize("factor", [0.60, 1.55])
def test_complete_concept_masks_cannot_override_anatomical_scale(context, box, factor):
    m = box(size=(0.45, 0.24, 0.31))
    p = PartSpec(
        "panel", m, anchor=(0, -0.55, 0), views=_views(m.with_vertices(factor * m.vertices))
    )
    c = context(box(), p)
    c = replace(c, target=replace(c.target, points=m.vertices + p.anchor))
    prior = P0().place(c, p, m, VisionResult(()))
    out = P3().place(c, p, m, PrecomputedMaskVision().observe(c, p))
    ratio = np.cbrt(np.linalg.det(out.transform[:3, :3]) / np.linalg.det(prior.transform[:3, :3]))
    assert 0.70 - 1e-9 <= ratio <= 1.38 + 1e-9
    if "fallback" in out.diagnostics:
        np.testing.assert_array_equal(out.transform, prior.transform)
    else:
        assert (ratio - 1) * (factor - 1) > 0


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


def test_anchor_yaw_and_units_are_independent_of_asset_label(context, box):
    from rigfit.core.types import Asset, FitConfig, Skeleton

    answers = []
    for scale, name in [(1e-3, "A"), (1e3, "B")]:
        r = np.stack((np.eye(4), np.eye(4)))
        r[1, 0, 3] = 2 * scale
        sk = Skeleton(("axis", "end"), [-1, 0], r)
        body = Asset((box(size=np.array([1.0, 2.0, 1.0]) * scale),), sk)
        m = box(size=np.array([1.0, 2.0, 1.0]) * scale)
        p = PartSpec(name, m, mode="wrap", bone="axis", source_forward=(0, -1, 0))
        ctx = context(body, p, config=FitConfig(sweep_degrees=0))
        out = P0().place(ctx, p, m, VisionResult(()))
        direction = out.transform[:3, :3] @ np.array([0, -1, 0])
        assert direction[0] > 0 and abs(direction[1]) < 1e-12
        answers.append(out.mesh.vertices / scale)
    np.testing.assert_allclose(*answers, atol=1e-10)


def test_visible_mask_uses_front_ray_depth(context, box):
    from dataclasses import replace

    mesh = box(size=(0.45, 0.24, 0.31))
    front = next(v for v in _views(mesh) if v.name == "front")
    p = PartSpec("panel", mesh, anchor=(0, -0.55, 0), views=(replace(front, visible_only=True),))
    ctx = context(box(), p)
    m = P1().place(ctx, p, mesh, PrecomputedMaskVision().observe(ctx, p))
    assert m.status == "placed" and m.mesh.vertices.mean(0)[1] < -0.48


def test_tube_sections_follow_a_bent_chain(context, cylinder, humanoid):
    from rigfit.core.transforms import so3_exp
    from rigfit.core.types import FitConfig

    m = cylinder(radius=0.05, height=0.7)
    p = PartSpec("socket", m, mode="tube", bone_chain=("Hips", "Spine", "Head"), enclose=False)
    pose = humanoid.skeleton.rest_local.copy()
    pose[1, :3, :3] = so3_exp([0, 0.6, 0])
    ctx = context(humanoid, p, config=FitConfig(fit_pose=pose))
    out = P0().place(ctx, p, m, VisionResult(()))
    low, high = out.mesh.vertices[-2:]
    np.testing.assert_allclose(low, ctx.skeleton.globals(pose)[0, :3, 3], atol=1e-8)
    np.testing.assert_allclose(high, ctx.skeleton.globals(pose)[2, :3, 3], atol=1e-8)
