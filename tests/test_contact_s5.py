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


@pytest.mark.parametrize("height", [0.511, 0.520])
def test_rigid_seats_at_gap_without_shear(context, box, height):
    pytest.importorskip("open3d")
    base = box()
    m = box((0.08, 0, height), (0.32, 0.24, 0.03))
    out = _solve(context, base, PartSpec("panel", m, mode="rigid", preplaced=True))
    report = out.diagnostics["instances"][0]
    ratio = np.linalg.norm(np.diff(out.mesh.vertices[edges(m.faces)], axis=1), axis=2)
    ratio /= np.linalg.norm(np.diff(m.vertices[edges(m.faces)], axis=1), axis=2)
    np.testing.assert_allclose(ratio, report["similarity_scale"], atol=1e-12)
    assert 0.95 <= report["similarity_scale"] <= 1.15
    assert out.diagnostics["rest_crossings"] == 0
    sd = Surface(base).signed_distance(out.mesh.vertices)
    assert 0.9 * FitConfig().gap_ratio <= min(sd) <= 2 * FitConfig().gap_ratio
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
    blocks = [box((0, 0, z), (0.35, 0.29, 0.025)) for z in (0.502, 0.536, 0.562)]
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
    lining = box((0, 0, 0.535), (0.6, 0.5, 0.001), "inner")
    m = box((0, 0, 0.533), (0.35, 0.25, 0.001))
    p = PartSpec("outer", m, mode="rigid", over=("inner",), preplaced=True)
    ctx = replace(context(base, p), colliders=(base, lining))
    assert count_crossings(m, lining) == 0  # volume intersections alone cannot see wrong order
    r = S5().solve(ctx, p, PlacementResult(m, np.eye(4)))
    assert r.mesh.vertices[:, 2].min() >= lining.vertices[:, 2].max() + 0.9 * ctx.config.gap_ratio
    assert r.diagnostics["rest_crossings"] == 0


def test_forward_support_does_not_jump_to_a_disconnected_wall(context, box):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_support import _support_height

    inner = box()
    remote = box((0, 0, 0.64), (1, 1, 0.06))
    body = join_meshes((inner, remote))
    target = context(body, PartSpec("panel", inner)).target
    field = Field((body,), target)
    p = np.array([[0, 0, 0.489], [0, 0, 0.51]])
    d = np.tile([0, 0, 1.0], (2, 1))
    np.testing.assert_allclose(_support_height(field, p, d, 0.22, 0.002), [0.013, 0], atol=1e-7)


def test_pinched_sleeve_warm_start_relieves_depth_without_splaying(context, cylinder):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_support import warm_start

    n = 36
    angle = 2 * np.pi * np.arange(n) / n
    z = np.linspace(-0.56, 0.56, 23)
    radius = 0.28 - 0.12 * np.exp(-((z / 0.17) ** 2))
    rings = radius[:, None, None] * np.c_[np.cos(angle), np.sin(angle)]
    v = np.c_[rings.reshape(-1, 2), np.repeat(z, n)]
    rows = np.arange(len(v)).reshape(-1, n)[:-1]
    a, b = rows.ravel(), np.roll(rows, -1, axis=1).ravel()
    f = np.vstack((np.c_[a, b, b + n], np.c_[a, b + n, a + n]))
    body = cylinder(radius=0.22, height=0.78, n=n)
    field = Field((body,), context(body, PartSpec("sheet", Mesh(v, f))).target)
    x = warm_start(field, v, f, np.full(len(v), 0.002))

    i, j = edges(f).T
    strain = np.linalg.norm(x[i] - x[j], axis=1) / np.linalg.norm(v[i] - v[j], axis=1) - 1
    assert field.sample(x)[0].min() > 0.4 * field.sample(v)[0].min()
    assert np.quantile(abs(strain), 0.95) < 0.35
    assert (np.ptp(x, axis=0) / np.ptp(v, axis=0)).max() < 1.12


def test_warm_start_is_local_to_each_connected_panel(context, box):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_support import warm_start

    body = box()
    panels = [
        box((x, 0, z), (0.19, 0.2, 0.13)) for x, z in [(-0.25, 0.46), (0, -0.51), (0.25, 0.68)]
    ]
    m = join_meshes(panels)
    field = Field((body,), context(body, PartSpec("part", m)).target)

    def escape(panel):
        return warm_start(field, panel.vertices, panel.faces, np.full(len(panel.vertices), 0.002))

    first, second, clear = np.split(escape(m), 3)
    for moved, panel in zip((first, second), panels):
        np.testing.assert_allclose(moved, escape(panel), atol=1e-12)
        assert not np.allclose(moved, panel.vertices)
    np.testing.assert_array_equal(clear, panels[-1].vertices)
    loose = np.array([[0, 0, 0.49], [0, 0, 0.7]])
    out = escape(Mesh(np.vstack((m.vertices, loose)), m.faces))[-2:]
    assert out[0, 2] >= 0.5
    np.testing.assert_array_equal(out[1], loose[1])


def test_rigid_enclosure_can_expand_without_raising_its_terminal_rim(context, cylinder):
    from rigfit import Asset, Skeleton

    pytest.importorskip("open3d")
    body = cylinder(radius=0.41, height=0.6)
    raw = cylinder(radius=0.4, height=0.74)
    v = raw.vertices[:-2] - [0, 0, 0.11]
    f = raw.faces[(raw.faces < len(v)).all(1)].copy()
    peak = len(v) // 2
    v[peak + 1 :, 2] -= 0.02
    # A seam at the highest corner changes the exported q98, but not the welded q98.
    i, j = np.where(f == peak)
    f[i[1:], j[1:]] = len(v) + np.arange(len(i) - 1)
    m = Mesh(np.vstack((v, np.repeat(v[[peak]], len(i) - 1, axis=0))), f)
    local = np.repeat(np.eye(4)[None], 2, axis=0)
    local[1, 2, 3] = 0.26
    p = PartSpec("part", m, mode="rigid", bone="a", enclose=True, preplaced=True)
    ctx = context(Asset((body,), Skeleton(("a", "b"), [-1, 0], local)), p)
    out = S5().solve(ctx, p, PlacementResult(m, np.eye(4)))
    assert out.diagnostics["instances"][0]["similarity_scale"] > 1
    assert np.quantile(out.mesh.vertices @ ctx.up, 0.98) <= 0.26 + 1e-12
    assert out.diagnostics["rest_crossings"] == 0 < out.diagnostics["initial_crossings"]


def test_collar_pinned_growth_can_clear_a_core_beyond_the_translation_limit(cylinder):
    from rigfit.core.types import Target
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_rigid import fit_rigid

    up = np.array([0.0, 0.0, 1.0])
    core = cylinder(radius=0.44, height=2.1)
    raw = cylinder(radius=0.4, height=1.4)
    v = raw.vertices[:-2]
    faces = raw.faces[(raw.faces < len(v)).all(1)]
    field = Field((core,), Target(np.zeros(3), core.vertices, up))
    cap = np.quantile(v @ up, 0.98)
    y, _, report = fit_rigid(field, v, faces, v.mean(0), 0.005, 6, False, True, ceiling=(up, cap))

    assert field.sample(v)[0].max() < 0 < field.sample(y)[0].min()
    assert report["similarity_scale"] > 1
    assert -np.dot(report["translation_m"], up) > 0.035
    assert np.quantile(y @ up, 0.98) == pytest.approx(cap, abs=1e-9)


def test_downward_travel_can_clear_a_rigid_core_without_lifting_the_tip(cylinder):
    from rigfit.core.types import Target
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_rigid import fit_rigid

    up = np.array([0.0, 0.0, 1.0])
    core = cylinder(0.4595, 0.44, n=48)
    raw = cylinder(0.4, 0.5, n=48)
    v = raw.vertices[:-2].copy()
    v[49:, 2] -= 0.02  # One tip protrudes above the ordinary rim.
    shell = Mesh(v, raw.faces[(raw.faces < len(v)).all(1)])
    field = Field((core,), Target(np.zeros(3), core.vertices, up))
    cap = 0.245
    y, _, report = fit_rigid(
        field, v, shell.faces, v.mean(0), 0.001, 6, False, True, ceiling=(up, cap)
    )
    assert field.count(shell.with_vertices(y)) == 0 < report["initial_crossings"]
    assert (y @ up).max() <= cap and np.mean((y - v) @ up) < 0
    assert np.linalg.norm(report["translation_m"]) <= 0.06 * shell.extent + 1e-12


def test_clearance_audit_finds_depth_between_clear_vertices(context, box):
    from rigfit.stages._contact_geometry import Field

    strip = Mesh([[-1, -0.07, 0], [1, -0.07, 0], [0, 0.9, 0]], [[0, 1, 2]])
    body = box((0.07, 0, 0), (0.25, 0.45, 0.3))
    field = Field((body,), context(body, PartSpec("sheet", strip)).target)
    e, x = edges(strip.faces), strip.vertices
    points = np.vstack((x, x[e].mean(1), x[strip.faces].mean(1)))
    assert field.sample(x)[0].min() > 0
    expected = 0.002 - field.ordered_sample(points)[0].min()
    assert expected > 0 and field.max_violation(x, e, strip.faces, 0.002) == pytest.approx(expected)


def test_local_polish_does_not_pull_cleared_cloth_back_inside(context, box):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages.contact_s5 import _polish

    cloth = _patch(31, lambda x, y: 0.47 + 0 * x)
    body = box(size=(2, 2, 1))
    field = Field((body,), context(body, PartSpec("sheet", cloth)).target)
    posed = cloth.vertices + [0, 0, 0.035]
    middle = len(posed) // 2
    posed[middle] += [0.13, 0, -0.02]
    far = cloth.vertices[:, 0] < -0.4
    stats = dict(polish_sweeps=0, ccd_tests=0, ccd_hits=0)
    out = _polish(field, cloth.vertices, posed, cloth.faces, 0.002, (), None, 1e-6, stats)
    assert (
        0 < stats["pre_polish_crossings"] and count_crossings(cloth.with_vertices(out), body) == 0
    )
    np.testing.assert_array_equal(out[far], posed[far])


def test_coherent_pressure_carries_a_saturated_edge_without_increasing_its_strain(context, box):
    from rigfit.core.topology import graph
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_support import press_witnesses

    cloth = _patch(21, lambda x, y: 0.53 - 0.05 * np.exp(-22 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)))
    body = box(size=(2, 2, 1))
    field = Field((body,), context(body, PartSpec("sheet", cloth)).target)
    rest, faces = cloth.vertices, cloth.faces
    posed = rest.copy()
    posed[len(posed) // 2, 0] += 0.09
    e = edges(faces)
    out = press_witnesses(field, rest, posed, faces, e, graph(faces, len(posed)), (), 0.002)
    assert count_crossings(cloth.with_vertices(out), body) < count_crossings(
        cloth.with_vertices(posed), body
    )
    a, b = e.T
    length, previous, final = (np.linalg.norm(v[a] - v[b], axis=1) for v in (rest, posed, out))
    assert np.all(final <= np.maximum(1.25 * length, previous) + 1e-12)
    assert np.all(final >= np.minimum(0.85 * length, previous) - 1e-12)
    motion = out - posed
    contrast = np.linalg.norm(motion[a] - motion[b], axis=1)
    assert contrast.max() > 0.002
    wall = e[[contrast.argmax()]]
    tied = press_witnesses(field, rest, posed, faces, e, graph(faces, len(posed)), wall, 0.002)
    np.testing.assert_allclose(
        tied[wall[0, 0]] - tied[wall[0, 1]], posed[wall[0, 0]] - posed[wall[0, 1]], atol=1e-12
    )


def test_unresolvable_rigid_contact_cannot_eject_an_attachment(context, box):
    pytest.importorskip("open3d")
    base = box()
    m = box((0.42, 0, 0), (0.14, 0.2, 0.3))
    p = PartSpec("fixture", m, mode="rigid", enclose=True, preplaced=True)
    ctx = context(base, p)
    r = S5().solve(ctx, p, PlacementResult(m, np.eye(4)))
    record = r.diagnostics["instances"][0]
    shift = np.array(record["translation_m"])
    axis = ctx.target.axis
    assert np.linalg.norm(shift - (shift @ axis) * axis) <= 0.02 * m.extent + 1e-12
    assert np.linalg.norm(shift) <= 0.035 * m.extent + 1e-12
    assert record["rotation_deg"] <= 6 + 1e-12
    assert r.max_violation_m > 0.01 and not r.diagnostics["converged"]


def test_core_only_default_falls_back_and_keeps_split_vertices(context, box, monkeypatch):
    monkeypatch.setitem(sys.modules, "open3d", None)
    monkeypatch.setitem(sys.modules, "ipctk", None)
    m = box((0, 0, 0.495), (0.2, 0.2, 0.1))
    raw = Mesh(m.vertices[m.faces.ravel()], np.arange(m.faces.size).reshape(-1, 3))
    p = PartSpec("panel", raw, mode="rigid", preplaced=True)
    out = fit(box(), (p,), config=replace(FitConfig(), qa=False, culling="C0")).contacts[p.name]
    assert out.diagnostics["solver"] == "S2" and "open3d" in out.diagnostics["fallback"]
    assert seam_tear(raw, out.mesh) == 0
    assert out.diagnostics["rest_crossings"] == count_crossings(out.mesh, box())
    assert out.diagnostics["rest_crossings"] <= out.diagnostics["initial_crossings"]


def test_rigid_manifold_finds_containment_and_coplanar_witnesses(context, box):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_rigid import _Simplices, material_patch

    outer = box()
    inner = box((0.3, -0.1, 0), (0.08, 0.1, 0.06))
    for obstacle in (inner, box((0.75, 0.1, 0.2), (0.5, 0.4, 0.4))):
        target = context(obstacle, PartSpec("moving", outer)).target
        field = Field((obstacle,), target)
        moving = _Simplices(Surface(outer), edges(outer.faces))
        p, reciprocal, count = material_patch(
            field, moving, [_Simplices(field.surfaces[0], field.edges[0])], 0.005
        )
        assert count == count_crossings(outer, obstacle)
        assert (count == 0) == (obstacle is inner)
        if obstacle is inner:
            assert field.sample(p)[0].min() > 0.005
            assert moving.surface.signed_distance(reciprocal).min() < -0.13
        else:
            assert len(p) > len(outer.vertices)


def test_contact_witnesses_do_not_depend_on_broad_phase_order(monkeypatch, context, box):
    from rigfit.stages import _contact_geometry as geo
    from rigfit.stages import _contact_rigid as rigid

    a, b = box(), box((0.3, 0.2, 0.15))
    field = geo.Field((b,), context(b, PartSpec("part", a)).target)

    def collect():
        moving = rigid._Simplices(Surface(a), edges(a.faces))
        obstacle = rigid._Simplices(field.surfaces[0], field.edges[0])
        return (
            *rigid.material_patch(field, moving, [obstacle], 0.002),
            *field.audit(a.vertices, a.faces, edges(a.faces)),
        )

    before = collect()
    native = rigid.crossing_pairs

    def reversed_pairs(*args):
        for i, j in reversed(list(native(*args))):
            yield i[::-1], j[::-1]

    monkeypatch.setattr(geo, "crossing_pairs", reversed_pairs)
    monkeypatch.setattr(rigid, "crossing_pairs", reversed_pairs)
    for left, right in zip(before, collect()):
        np.testing.assert_array_equal(left, right)


def test_sagittal_contact_and_reflected_instance_transforms(context, box):
    pytest.importorskip("open3d")
    base = box()
    lower = box((0.08, -0.09, 0.50), (0.25, 0.27, 0.045), "layer")
    panel = box((0, 0, 0.51), (0.5, 0.36, 0.045))
    for paired in (False, True):
        source = (
            join_meshes([box((s * 0.25, 0, 0.51), (0.2, 0.35, 0.05)) for s in (-1, 1)])
            if paired
            else panel
        )
        p = PartSpec(
            "panel",
            source,
            mode="paired_rigid" if paired else "rigid",
            over=("layer",),
            preplaced=True,
        )
        ctx = replace(context(base, p), colliders=(base, lower))
        out = S5().solve(ctx, p, PlacementResult(source, np.eye(4)))
        records = out.diagnostics["instances"]
        assert out.diagnostics["rest_crossings"] <= out.diagnostics["initial_crossings"]
        t, r = np.array(records[0]["translation_m"]), np.array(records[0]["rotation_vector"])
        if paired:
            np.testing.assert_allclose(records[1]["translation_m"], t * [-1, 1, 1], atol=1e-14)
            np.testing.assert_allclose(records[1]["rotation_vector"], r * [1, -1, -1], atol=1e-14)
            assert records[0]["similarity_scale"] == records[1]["similarity_scale"]
        else:
            np.testing.assert_array_equal([t[0], r[1], r[2]], 0)


def test_deep_local_contact_stays_oriented_and_bounded(context, box):
    pytest.importorskip("open3d")
    from rigfit.stages._contact_geometry import Field, _damp_inversions, _inverted_faces, lift
    from rigfit.stages._contact_support import warm_start
    from rigfit.stages.contact_s5 import _elastic

    cloth = _patch(17, lambda x, y: 0.53 - 0.14 * np.exp(-25 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)))
    body = box(size=(2, 2, 1))
    p = PartSpec("patch", cloth, preplaced=True, mode="wrap")
    ctx = context(body, p)
    field = Field((body,), ctx.target)
    x, f = cloth.vertices, cloth.faces
    folded = x.copy()
    folded[len(x) // 2, 0] += 0.18
    assert _inverted_faces(x, folded, f).any()
    assert not _inverted_faces(x, _damp_inversions(x, folded, x, f), f).any()
    g = np.full(len(x), 0.002)
    y = warm_start(field, x, f, g)
    elastic, _ = _elastic(field, x, f, g, 5, 1e-6)
    detail = x + [0.002, 0, 0.008]
    transported = lift(x, elastic, f, detail, fine_faces=f)
    assert not _inverted_faces(detail, transported, f).any()
    out = _solve(context, body, p)
    for state in (y, elastic, out.mesh.vertices):
        assert not _inverted_faces(x, state, f).any()
        assert np.linalg.norm(state - x, axis=1).max() < 0.18
    assert out.diagnostics["rest_crossings"] < out.diagnostics["initial_crossings"]


def test_continuous_lift_keeps_subtriangle_detail_oriented_across_a_broad_contact(context, box):
    from rigfit.stages._contact_continuation import continued_lift
    from rigfit.stages._contact_geometry import Field, _inverted_faces
    from rigfit.stages.contact_s5 import _Samples

    def height(x, y):
        return 0.53 - 0.08 * np.exp(-14 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))

    coarse, fine = _patch(9, height), _patch(23, height)
    body = box(size=(2, 2, 1))
    field = Field((body,), context(body, PartSpec("panel", fine)).target, gap=0.002)
    x = continued_lift(
        field,
        coarse.vertices,
        fine.vertices,
        fine.faces,
        _Samples(coarse.vertices, coarse.faces),
        np.full(len(coarse.vertices), 0.002),
        8,
    )
    assert field.count(fine.with_vertices(x)) < field.count(fine)
    assert not _inverted_faces(fine.vertices, x, fine.faces).any()


def test_local_order_sees_an_open_outer_sheet_without_reaching_the_far_wall(context, box):
    from rigfit.stages._contact_geometry import Field

    b = box()
    sheet = Mesh(
        [[-0.5, -0.5, 0.55], [0.5, -0.5, 0.55], [0.5, 0.5, 0.55], [-0.5, 0.5, 0.55]],
        [[0, 1, 2], [0, 2, 3]],
        "sheet",
    )
    field = Field((b, sheet), context(b, PartSpec("p", b)).target, ("sheet",), gap=0.002)
    q = np.array([[0, 0, 0.525], [0, 0, 0.499]])
    ordered, _ = field.order(q, np.ones(2), np.zeros_like(q))
    np.testing.assert_allclose(ordered, [-0.025, 1], atol=1e-7)


def test_rigid_audit_rejects_a_misleading_smooth_descent(context, box):
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages._contact_rigid import fit_rigid

    class BiasedProxy(Field):
        def ordered_sample(self, x):
            return 0.507 - x[:, 2], np.broadcast_to([0, 0, -1.0], x.shape)

    body = box()
    m = box((0, 0, 0.51), (0.50, 0.4, 0.018))
    field = BiasedProxy((body,), context(body, PartSpec("plate", m)).target)
    v, _, _ = fit_rigid(field, m.vertices, m.faces, m.vertices.mean(0), 0.002, 6, False, False)
    # The proxy requests a downward shift through the box top.
    assert field.count(m.with_vertices(m.vertices - [0, 0, 0.005])) > 0
    assert field.count(m.with_vertices(v)) == field.count(m) == 0


def test_separate_mirrored_parts_reuse_a_feasible_reflected_fit(context, box):
    pytest.importorskip("open3d")
    base = box()
    solve = S5()
    left = box((-0.32, 0, 0.509), (0.2, 0.25, 0.025), "left")
    right = box((0.32, 0, 0.509), (0.2, 0.25, 0.025), "right")
    p = PartSpec("left", left, mode="rigid", preplaced=True)
    ctx = context(base, p)
    a = solve.solve(ctx, p, PlacementResult(left, np.eye(4)))
    b = solve.solve(
        replace(ctx, colliders=(base, a.mesh)),
        replace(p, name="right", mesh=right),
        PlacementResult(right, np.eye(4)),
    )
    ra, rb = (r.diagnostics["instances"][0] for r in (a, b))
    assert rb["mirrored_attachment"]
    np.testing.assert_allclose(rb["translation_m"], np.array(ra["translation_m"]) * [-1, 1, 1])
    assert rb["similarity_scale"] == ra["similarity_scale"]


def test_radial_support_does_not_take_a_long_exit(context, box):
    from rigfit.stages._contact_geometry import Field

    b = box()
    ctx = context(b, PartSpec("part", b))
    field = Field((b,), replace(ctx.target, center=np.zeros(3), axis=np.array([0, 0, 1.0])))
    # A radial exit exists 0.12 m away and is shorter than twice the requested
    # displacement, but outside the body's geometric trust radius.
    push = np.array([[0, 0, 0.1]])
    np.testing.assert_array_equal(field.support(np.array([[0.38, 0, 0]]), push.copy(), 0.002), push)


def test_continuous_lift_clears_local_indent_without_ballooning_clear_wings(context, box):
    from rigfit.stages._contact_continuation import continued_lift
    from rigfit.stages._contact_geometry import Field
    from rigfit.stages.contact_s5 import _Samples

    # Sheet sits clear at the outer wings (z=0.58) with a localized central dent (z=0.44).
    def height(x, y):
        return 0.58 - 0.14 * np.exp(-32 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))

    coarse, fine = _patch(11, height), _patch(25, height)
    body = box(size=(2, 2, 1))
    field = Field((body,), context(body, PartSpec("drape", fine)).target, gap=0.002)
    out = continued_lift(
        field,
        coarse.vertices,
        fine.vertices,
        fine.faces,
        _Samples(coarse.vertices, coarse.faces),
        np.full(len(coarse.vertices), 0.002),
        8,
    )
    assert field.sample(out)[0].min() > field.sample(fine.vertices)[0].min() + 0.03
    wings = np.hypot(fine.vertices[:, 0], fine.vertices[:, 1]) > 0.35
    # Already-clear wings must stay pinned close to their original height rather than ballooning.
    assert np.median(np.abs(out[wings, 2] - fine.vertices[wings, 2])) < 0.015


def test_cavity_single_partial_slice_does_not_flip_rigid_shell_sizing(context, cylinder):
    from rigfit.stages._placement_geometry import _cavity_measure

    body = cylinder(radius=0.35, height=1.2, n=48)
    # Build an open-ended rigid cylinder with a notch in only the top ring (at most 1 cage ring).
    shell = cylinder(radius=0.45, height=0.8, n=48)
    v = shell.vertices[:-2].copy()
    f = shell.faces[(shell.faces < len(v)).all(1)].copy()
    # Open a narrow top-only asymmetric slot on one side so only 0 or 1 ring is partial.
    top_notch = (v[:, 2] > 0.15) & (v[:, 0] > 0.35) & (abs(v[:, 1]) < 0.18)
    keep = ~top_notch[f].any(1)
    notched = Mesh(v, f[keep])
    part = PartSpec("cuirass", notched, mode="rigid")
    ctx = context(body, part)
    surf_body = Surface(body)
    surf_shell = Surface(notched)
    enc0, floor0, _, cage0 = _cavity_measure(
        ctx, part, surf_shell, surf_body, np.zeros(3), np.eye(3), np.zeros(3)
    )
    rot180 = np.diag([-1.0, -1.0, 1.0])
    enc1, floor1, _, cage1 = _cavity_measure(
        ctx, part, surf_shell, surf_body, np.zeros(3), rot180, np.zeros(3)
    )
    assert enc0 and enc1
    assert not cage0 and not cage1
    assert abs(floor0 - floor1) / max(floor0, floor1) < 0.05

