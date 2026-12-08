import sys
from dataclasses import replace

import numpy as np
import pytest

from rigfit import AssemblySpec, FitConfig, Mesh, PartSpec, fit
from rigfit.core.bvh import Surface
from rigfit.core.predicates import count_crossings
from rigfit.core.topology import edges, join_meshes
from rigfit.core.types import PlacementResult
from rigfit.stages.contact import S5
from rigfit.stages.qa import measure_shape, seam_tear


def _solve(context, base, part):
    p = PlacementResult(part.mesh, np.eye(4))
    return S5().solve(context(base, part), part, p)


@pytest.mark.parametrize("height", [0.47, 0.535])
def test_rigid_seats_at_gap_without_shear(context, box, height):
    pytest.importorskip("open3d")
    base = box()
    m = box((0.08, 0, height), (0.32, 0.24, 0.03))
    out = _solve(context, base, PartSpec("panel", m, mode="rigid", preplaced=True))
    report = out.diagnostics["instances"][0]
    ratio = np.linalg.norm(np.diff(out.mesh.vertices[edges(m.faces)], axis=1), axis=2)
    ratio /= np.linalg.norm(np.diff(m.vertices[edges(m.faces)], axis=1), axis=2)
    np.testing.assert_allclose(ratio, report["similarity_scale"], atol=1e-12)
    assert 0.95 <= ratio.min() <= ratio.max() <= 1.25
    assert out.diagnostics["rest_crossings"] == 0
    sd = Surface(base).signed_distance(out.mesh.vertices)
    assert min(sd) == pytest.approx(FitConfig().gap_ratio, abs=1e-5)
    shape = measure_shape(m, out.mesh, mode="rigid")
    assert shape["rigid_shear_p99"] < 1e-12
    assert shape["intra_instance_residual_p99_mm"] < 1e-9


def _patch(n, z):
    y, x = np.indices((n, n)) / (n - 1)
    v = np.stack((x - 0.5, y - 0.5, z(x, y)), axis=-1).reshape(-1, 3)
    j = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = np.vstack((np.c_[j, j + 1, j + n + 1], np.c_[j, j + n + 1, j + n]))
    return Mesh(v, faces)


def test_welded_clearance_and_inactive_band(context, box):
    pytest.importorskip("open3d")
    m = _patch(17, lambda x, y: 0.55 - 0.11 * np.exp(-30 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)))
    split = m.vertices[m.faces.ravel()].copy()
    split[::3, 0] += m.extent * 1e-7
    raw = Mesh(split, np.arange(m.faces.size).reshape(-1, 3))
    out = _solve(context, box(), PartSpec("sheet", raw, preplaced=True, mode="drape"))
    assert out.diagnostics["initial_crossings"] > 0 and out.diagnostics["rest_crossings"] == 0
    assert seam_tear(raw, out.mesh) == 0
    far = raw.vertices[:, 0] > 0.4
    assert np.abs(raw.vertices[far] - out.mesh.vertices[far]).max() < 1e-4


def test_off_center_edge_chord_and_opposed_walls(context, box):
    pytest.importorskip("open3d")
    base = box((0.74, 0, 0), (0.08, 0.12, 0.12))
    outer = Mesh([[0, 0, 0.03], [1, 0, 0.03], [0, 1, 0.03]], [[0, 1, 2]])
    inner = Mesh(outer.vertices - [0, 0, 0.002], [[2, 1, 0]])
    m = join_meshes((outer, inner))
    p = PartSpec("sheet", m, mode="wrap", wall_pairs=((0, 3), (1, 4), (2, 5)), preplaced=True)
    assert np.all(Surface(base).signed_distance(m.vertices) > 0)
    out = _solve(context, base, p)
    assert out.diagnostics["initial_crossings"] > 0
    assert count_crossings(out.mesh, base) == 0
    thickness = out.mesh.vertices[:3] - out.mesh.vertices[3:]
    np.testing.assert_allclose(np.linalg.norm(thickness, axis=1), 0.002, atol=1e-8)
    assert np.all(thickness[:, 2] > 0)


def test_dense_proxy_transports_fine_detail(context, box):
    pytest.importorskip("open3d")
    pytest.importorskip("fast_simplification")
    m = _patch(
        116,
        lambda x, y: (
            0.54
            + 0.001 * np.cos(x * 120) * np.sin(y * 100)
            - 0.065 * np.exp(-55 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
        ),
    )
    out = _solve(context, box(), PartSpec("cloth", m, mode="wrap", preplaced=True))
    assert out.diagnostics["used_proxy"] and out.diagnostics["proxy_faces"] <= 14_000
    assert out.diagnostics["rest_crossings"] == 0
    assert np.array_equal(out.mesh.faces, m.faces)
    far = m.vertices[:, 0] < -0.45
    np.testing.assert_allclose(out.mesh.vertices[far], m.vertices[far], atol=2e-6)


def test_rotating_proxy_frame_preserves_offsets(box):
    from rigfit.core.transforms import so3_exp
    from rigfit.stages._contact_geometry import lift

    proxy = box()
    detail = proxy.vertices[proxy.faces].mean(1) * 1.02
    r = so3_exp([0.3, -0.5, 0.17])
    solved = proxy.vertices @ r.T + [0.04, -0.03, 0.02]
    np.testing.assert_allclose(
        lift(proxy.vertices, solved, proxy.faces, detail),
        detail @ r.T + [0.04, -0.03, 0.02],
        atol=1e-12,
    )


def test_detail_lift_does_not_jump_to_a_spatially_closer_fold():
    from rigfit.stages._contact_geometry import lift

    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    rest = np.vstack((tri, tri + [0, 0, 0.02]))
    faces = np.arange(6).reshape(2, 3)
    detail = rest[[0, 3]] + [[0.1, 0.1, 0.011], [0.1, 0.1, -0.011]]
    solved = rest.copy()
    solved[3:, 1] += 0.3
    expected = detail.copy()
    expected[1, 1] += 0.3
    np.testing.assert_allclose(lift(rest, solved, faces, detail, np.array([0, 3])), expected)


def test_fixed_pivot_and_automatic_lining(context, box):
    pytest.importorskip("open3d")
    from rigfit.core.topology import weld
    from rigfit.stages._contact_geometry import wall_pairs

    m = box((0.15, 0, 0.51), (0.3, 0.2, 0.04))
    p = PartSpec("pivot", m, mode="hinge", anchor=(0, 0, 0.51), preplaced=True)
    report = _solve(context, box(), p).diagnostics["instances"][0]
    assert report["translation_m"] == [0, 0, 0] and report["rotation_deg"] <= 15 + 1e-9
    outer = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    lining = join_meshes((outer, Mesh(outer.vertices - [0, 0, 0.002], [[2, 1, 0]])))
    assert len(wall_pairs(weld(lining.vertices, lining.faces), ())) == 3


def test_layers_use_solved_geometry_in_layer_order(box):
    pytest.importorskip("open3d")
    base = box()
    blocks = [box((0, 0, z), (0.35, 0.29, 0.025)) for z in (0.502, 0.525, 0.549)]
    parts = tuple(
        PartSpec(
            str(i),
            m,
            mode="rigid" if i == 1 else "wrap",
            layer=i,
            over=(str(i - 1),) if i else (),
            preplaced=True,
        )
        for i, m in enumerate(blocks)
    )
    result = fit(AssemblySpec(base, parts[::-1]), config=FitConfig(qa=False, culling="C0"))
    assert list(result.contacts) == ["0", "1", "2"]
    stack = [base, *(r.mesh for r in result.contacts.values())]
    for i, m in enumerate(stack):
        assert all(count_crossings(m, other) == 0 for other in stack[:i])


def test_declared_outer_panel_cannot_seat_below_a_detached_inner_sheet(context, box):
    pytest.importorskip("open3d")
    base = box()
    lining = box((0, 0, 0.535), (0.6, 0.5, 0.006), "inner")
    m = box((0, 0, 0.517), (0.35, 0.25, 0.006))
    p = PartSpec("outer", m, mode="rigid", over=("inner",), preplaced=True)
    ctx = replace(context(base, p), colliders=(base, lining))
    assert count_crossings(m, lining) == 0  # volume intersections alone cannot see wrong order
    r = S5().solve(ctx, p, PlacementResult(m, np.eye(4)))
    assert r.mesh.vertices[:, 2].min() >= lining.vertices[:, 2].max() + ctx.config.gap_ratio - 1e-5
    assert r.diagnostics["rest_crossings"] == 0


def test_core_only_default_falls_back_and_keeps_split_vertices(context, box, monkeypatch):
    monkeypatch.setitem(sys.modules, "open3d", None)
    monkeypatch.setitem(sys.modules, "ipctk", None)
    m = box((0, 0, 0.495), (0.2, 0.2, 0.1))
    raw = Mesh(m.vertices[m.faces.ravel()], np.arange(m.faces.size).reshape(-1, 3))
    p = PartSpec("panel", raw, mode="rigid", preplaced=True)
    out = fit(box(), (p,), config=replace(FitConfig(), qa=False, culling="C0")).contacts[p.name]
    assert out.diagnostics["solver"] == "S2" and "open3d" in out.diagnostics["fallback"]
    assert seam_tear(raw, out.mesh) == 0


def test_rigid_manifold_finds_containment_and_coplanar_witnesses(context, box):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_support import RigidManifold

    outer = box()
    inner = box((0.3, -0.1, 0), (0.08, 0.1, 0.06))
    for obstacle in (inner, box((0.75, 0.1, 0.2), (0.5, 0.4, 0.4))):
        target = context(obstacle, PartSpec("moving", outer)).target
        field = Field((obstacle,), target)
        p, need, _, count = RigidManifold(
            field, outer.vertices, outer.faces, np.zeros(3), 0.005
        ).query(np.eye(3), np.zeros(3), 1.0)
        assert count == count_crossings(outer, obstacle)
        assert (count == 0) == (obstacle is inner)
        assert len(p) > len(outer.vertices)
        if obstacle is inner:
            assert np.all(need[: len(outer.vertices)] < 0)
            assert need.max() > 0.13
