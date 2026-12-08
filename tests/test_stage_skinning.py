import numpy as np
import pytest

from rigfit.core.transforms import lbs, so3_exp
from rigfit.core.types import ContactReport, FitConfig, Mesh, PartSpec, PlacementResult
from rigfit.stages.skinning import W0, W2, W3, quantize


def _transfer(solver, ctx, part, m):
    placement = PlacementResult(m, np.eye(4))
    return solver.transfer(ctx, part, placement, ContactReport(m, 0, 0))


def test_byte_budget_stable_ties_and_eight_influences():
    w = quantize(np.ones((3, 10)), 8)
    np.testing.assert_array_equal(w.joints[0], range(8))
    np.testing.assert_array_equal(w.weights[0], [32] * 7 + [31])
    assert (w.weights.sum(1) == 255).all()


@pytest.mark.parametrize("solver", [W0, W2])
def test_bind_unpose_35_degrees(context, humanoid, solver):
    sk = humanoid.skeleton
    pose = sk.rest_local.copy()
    pose[1, :3, :3] = so3_exp([0, np.deg2rad(35), 0])
    cfg = FitConfig(fit_pose=pose, sweep_degrees=0)
    body = humanoid.meshes[0]
    fitted = lbs(body.vertices, body.skin, sk.palette(pose))
    m = Mesh(fitted + 0.002, body.faces)
    p = PartSpec("part", m, mode="wrap")
    ctx = context(humanoid, p, config=cfg)
    res = _transfer(solver(), ctx, p, m)
    actual = lbs(res.mesh.vertices, res.mesh.skin, ctx.palette)
    assert np.linalg.norm(actual - m.vertices, axis=1).max() < ctx.scale * 4e-5
    assert not np.allclose(res.mesh.vertices, m.vertices)


def test_normal_gate_and_sparse_backend(context, humanoid, box):
    base = humanoid.meshes[0]
    # Reverse all faces: distance alone would accept these contacts.
    m = Mesh(base.vertices, base.faces[:, ::-1])
    p = PartSpec("liner", m, mode="tight")
    ctx = context(humanoid, p)
    result = _transfer(W2(), ctx, p, m)
    assert result.diagnostics["strict_matches"] == 0
    assert result.diagnostics["free_rows"] > 0
    assert result.diagnostics["backend"] == "splu"
    if __import__("importlib").util.find_spec("cholespy"):
        other = _transfer(W3(), ctx, p, m)
        np.testing.assert_array_equal(result.mesh.skin.weights, other.mesh.skin.weights)


def test_rigid_lock_and_chain_socket(context, humanoid, box):
    m = box((0.0, 0.0, 1.62), (0.22, 0.25, 0.25))
    p = PartSpec("part", m, mode="rigid", bone="Head")
    ctx = context(humanoid, p, config=FitConfig(sweep_degrees=0))
    w = _transfer(W2(), ctx, p, m).mesh.skin
    assert (w.joints[:, 0] == 2).all() and (w.weights[:, 0] == 255).all()
    m = Mesh([[0, 0, 1.1], [0.02, 0, 1.11], [0.02, 0, 2.4], [0, 0, 2.4]], [[0, 1, 2], [0, 2, 3]])
    p = PartSpec("part", m, mode="chain", bone="Hips", bone_chain=("Spine", "Head"))
    ctx = context(humanoid, p)
    w = _transfer(W2(), ctx, p, m).mesh.skin.dense(5)
    assert w[0, 0] == 1
    assert w[-1, 2] > 0.99


def test_normal_match_boundary_and_inner_wall_copy(context):
    from rigfit.core.types import Asset, Skeleton, SkinWeights

    vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float)
    joints = np.zeros((3, 4), int)
    joints[:, 0] = [0, 1, 1]
    weights = np.zeros((3, 4), float)
    weights[:, 0] = 1
    sk = Skeleton(("root", "tip"), [-1, 0], np.stack((np.eye(4), np.eye(4))))
    base = Asset((Mesh(vertices, [[0, 1, 2]], skin=SkinWeights(joints, weights)),), sk)
    for angle, expected in [(29, True), (31, False)]:
        outer = 0.001 * vertices @ so3_exp([np.deg2rad(angle), 0, 0]).T
        m = Mesh(np.vstack((outer, outer + [0, 0, 0.001])), [[0, 1, 2], [5, 4, 3]])
        p = PartSpec("lining", m, wall_pairs=((0, 3), (1, 4), (2, 5)))
        ctx = context(base, p, config=FitConfig(sweep_degrees=0))
        out = _transfer(W2(), ctx, p, m)
        assert bool(out.diagnostics["strict_matches"]) is expected
        np.testing.assert_array_equal(out.mesh.skin.weights[:3], out.mesh.skin.weights[3:])


def test_strap_blends_between_named_endpoints(context, humanoid):
    mesh = Mesh([[0, 0, 0.8], [0.1, 0, 1.2], [0, 0, 1.6]], [[0, 1, 2]])
    spec = PartSpec("support", mesh, mode="strap", bone_chain=("Hips", "Head"))
    weights = _transfer(W2(), context(humanoid, spec), spec, mesh).mesh.skin.dense(5)
    np.testing.assert_allclose(
        weights, [[1, 0, 0, 0, 0], [0.5, 0, 0.5, 0, 0], [0, 0, 1, 0, 0]], atol=1 / 255
    )


def test_pose_harmonization_translates_whole_plate(context, humanoid, box):
    p = humanoid.skeleton.rest_local.copy()
    p[2, 0, 3] += 0.118
    m = box((0.244, 0, 1.6), (0.04, 0.04, 0.04))
    part = PartSpec("plate", m, mode="rigid", bone="Hips")
    ctx = context(humanoid, part, config=FitConfig(poses=(p,)))
    res = _transfer(W2(), ctx, part, m)
    row = res.diagnostics["rigid_clearance"]["Hips"]
    assert row["after"] < row["before"]
    np.testing.assert_allclose(
        res.fitted.vertices - m.vertices,
        np.broadcast_to(row["shift_m"], m.vertices.shape),
        atol=1e-8,
    )


def test_sagittal_harmonization_never_pushes_a_seated_plate_sideways(context, humanoid, box):
    from dataclasses import replace

    from rigfit.stages.skinning import _harmonize

    pose = humanoid.skeleton.rest_local.copy()
    pose[2, 0, 3] += 0.08
    m = box((0, 0, 1.76), (0.5, 0.2, 0.04))
    spec = PartSpec("panel", m, bone="Hips", mode="rigid")
    ctx = context(humanoid, spec, config=FitConfig(poses=(pose,)))
    joints = np.zeros(len(m.vertices), int)
    bump = box((0.15, 0, 1.74), (0.18, 0.16, 0.03))
    y, _ = _harmonize(replace(ctx, posed_colliders=tuple((bump,) for _ in ctx.poses)), m, joints)
    np.testing.assert_array_equal(y[:, 0], m.vertices[:, 0])
    assert np.linalg.norm(y - m.vertices, axis=1).max() <= 0.006
    # Fitting-pose penetration alone is not a reason to translate anything.
    y, _ = _harmonize(
        replace(ctx, colliders=(bump,), posed_colliders=tuple((bump,) for _ in ctx.poses)),
        m,
        joints,
    )
    np.testing.assert_array_equal(y, m.vertices)


def test_branch_restricted_donor_follows_kinematics_not_the_nearest_arm(context, box):
    from conftest import _rig

    names = tuple(f"j{i}" for i in range(10))
    heads = [
        (0, 0, 0.4),
        (0, 0, 1),
        (0, 0, 1.02),
        (0.32, 0, 1),
        (0.62, 0, 0.95),
        (0, 0, 1.02),
        (-0.32, 0, 1),
        (-0.62, 0, 0.95),
        (0.19, 0, 0.39),
        (0.19, 0, 0.16),
    ]
    base = _rig(box, names, [-1, 0, 1, 2, 3, 1, 5, 6, 0, 8], heads)
    for xyz, pool, allowed, expected in (
        ((0.57, -0.16, 0.94), (1, 2, 5), (0, 1, 2, 5), (1, 2, 5)),
        ((0.19, -0.16, 0.39), (0, 1), (0, 1, 2, 5, 8), (8,)),
        ((0.62, -0.16, 0.95), (3, 4), (1, 2, 3, 4), (4,)),
    ):
        m = box(xyz, (0.12, 0.025, 0.10))
        p = PartSpec("panel", m, mode="drape", bones=tuple(names[i] for i in pool))
        rows = _transfer(W2(), context(base, p), p, m).mesh.skin.dense(len(names))
        assert not rows[:, np.setdiff1d(np.arange(len(names)), allowed)].any()
        assert rows[:, expected].sum() > 0


def test_bilateral_weight_field_matches_reflected_joints_not_indices(context, humanoid, box):
    from rigfit.stages.skinning import _bilateral_weights, _bones

    mesh = box((0, 0, 0.15), (0.55, 0.15, 0.25))
    ctx = context(humanoid, PartSpec("panel", mesh))
    v = mesh.vertices
    head, tail = _bones(ctx)
    w = np.zeros((len(v), len(head)))
    left = v[:, 0] > 0
    w[left, 3], w[~left, 4] = 0.8, 0.1
    w[:, 0] = 1 - w.sum(1)
    w = _bilateral_weights(ctx, mesh, head, tail, np.array([True, False, False, True, True]), w)
    np.testing.assert_allclose(w[left, 3], 0.45, atol=1e-6)
    np.testing.assert_allclose(w[~left, 4], 0.45, atol=1e-6)
