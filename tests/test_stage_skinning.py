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
