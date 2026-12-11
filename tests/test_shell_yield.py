from dataclasses import replace

import numpy as np

from rigfit import AssemblySpec, FitConfig, Mesh, PartSpec, RigFitPipeline
from rigfit.core.bvh import Surface
from rigfit.core.predicates import count_crossings
from rigfit.core.topology import edges, unit
from rigfit.stages._contact_geometry import Field
from rigfit.stages._contact_lining import relax_lining
from rigfit.stages._contact_rigid import _upper_crossings
from rigfit.stages.placement import P0


def _rings(radius, heights, angle=2 * np.pi):
    a = np.linspace(0, angle, 48, endpoint=angle < 2 * np.pi)
    xy = radius * np.column_stack((np.cos(a), np.sin(a)))
    v = np.vstack([np.column_stack((xy, np.full(len(a), h))) for h in heights])
    i = np.arange(len(a) - int(angle < 2 * np.pi))
    j = (i + 1) % len(a)
    f = np.vstack([np.c_[i, j, j + len(a)], np.c_[i, j + len(a), i + len(a)]])
    return Mesh(v, np.vstack([f + k * len(a) for k in range(len(heights) - 1)]))


def test_shell_fits_the_body_and_refits_its_declared_soft_layer(cylinder, box):
    body = cylinder(radius=0.36, height=1)
    cloth = _rings(0.49, np.linspace(-0.65, 0.65, 53))
    # Split the render vertices at every triangle. All copies must stay stitched.
    split = Mesh(cloth.vertices[cloth.faces.ravel()], np.arange(cloth.faces.size).reshape(-1, 3))
    soft = PartSpec("lining", split, mode="sleeved", preplaced=True)
    solid = PartSpec("case", _rings(0.45, [-0.3, 0.3]), mode="rigid", over=("lining",))
    last = PartSpec("tab", box((2, 0, 0), (0.1,) * 3), preplaced=True, over=("case",))
    seen = {}

    class Observe(P0):
        def place(self, ctx, p, m, observations):
            if p is last:
                seen.update({s.name: s for s in ctx.colliders})
            return super().place(ctx, p, m, observations)

    cfg = FitConfig(placement=Observe(), contact_iterations=1, culling="C0", sweep_degrees=0)
    result = RigFitPipeline(cfg).fit(AssemblySpec(body, (soft, solid, last)))
    sheet, shell = (result.skins[n].fitted for n in ("lining", "case"))
    assert result.placements["case"].enclosed
    r = np.linalg.norm(shell.vertices[:, :2], axis=1)
    assert 0.36 < r.mean() < 0.42
    mid = abs(sheet.vertices[:, 2]) < 0.15
    xyz = sheet.vertices[mid]
    center = np.column_stack((np.zeros((len(xyz), 2)), xyz[:, 2]))
    radial = xyz - center
    radius = np.linalg.norm(radial, axis=1)
    assert np.all(radius < Surface(shell).rays(center, radial / radius[:, None]))
    gap = body.extent * cfg.gap_ratio
    assert Surface(body).signed_distance(sheet.vertices).min() >= gap - 1e-5
    assert count_crossings(sheet, shell) == 0
    ends = abs(split.vertices[:, 2]) > 0.5
    np.testing.assert_allclose(sheet.vertices[ends], split.vertices[ends], atol=1e-14, rtol=0)
    assert result.report.parts["lining"]["shape"]["raw_seam_tear_mm"] == 0
    np.testing.assert_allclose(
        seen["lining"].vertices, np.unique(sheet.vertices, axis=0), atol=1e-14
    )
    np.testing.assert_array_equal(result.reference.meshes[1].vertices, sheet.vertices)
    np.testing.assert_array_equal(result.contacts["lining"].mesh.vertices, sheet.vertices)


def test_open_rigid_seat_keeps_soft_support(cylinder):
    body = cylinder(radius=0.36, height=1)
    support = PartSpec(
        "cover", _rings(0.49, np.linspace(-0.65, 0.65, 15)), mode="drape", preplaced=True
    )
    seat = _rings(0.4, [-0.3, 0.3], np.pi)
    seat = seat.with_vertices(seat.vertices[:, [0, 2, 1]])
    p = PartSpec("seat", seat, mode="rigid", over=("cover",))
    pipe = RigFitPipeline(FitConfig(contact_iterations=1, culling="C0", qa=False))
    loose, tight = (
        pipe.fit(AssemblySpec(body, (replace(support, mode=m), p))) for m in ("drape", "wrap")
    )
    assert not loose.placements["seat"].enclosed
    for n in ("cover", "seat"):
        np.testing.assert_array_equal(
            loose.skins[n].fitted.vertices, tight.skins[n].fitted.vertices
        )
    assert "yielded_under" not in loose.contacts["cover"].diagnostics


def test_two_declared_linings_share_the_corridor_in_fit_order(cylinder):
    body = cylinder(radius=0.36, height=1.0)
    levels = np.linspace(-0.74, 0.74, 45)
    inner = PartSpec("first", _rings(0.47, levels), mode="drape", preplaced=True)
    outer = PartSpec(
        "second", _rings(0.50, levels), mode="sleeveless", preplaced=True, over=("first",)
    )
    shell = PartSpec(
        "cover",
        _rings(0.40, [-0.27, 0.27]),
        mode="rigid",
        preplaced=True,
        enclose=True,
        over=("second", "first"),
    )
    cfg = FitConfig(contact_iterations=1, culling="C0", qa=False)
    r = RigFitPipeline(cfg).fit(AssemblySpec(body, (shell, outer, inner)))
    angle = np.arange(53) * 2 * np.pi / 53
    dirs = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    layers = (body, *(r.skins[p.name].fitted for p in (inner, outer, shell)))
    radii = [Surface(m).rays(np.zeros_like(dirs), dirs) for m in layers]
    assert np.min(np.diff(radii, axis=0)) > 0
    assert all(r.contacts[p.name].diagnostics["yielded_under"] == ["cover"] for p in (inner, outer))


def test_material_can_slide_when_a_clear_vertices_only_fit_crosses_the_wearer(cylinder, context):
    body = cylinder(radius=0.36, height=1.0)
    sheet = Mesh(
        [[0.35, -0.13, -0.1], [0.35, 0.13, -0.1], [0.35, 0.13, 0.1], [0.35, -0.13, 0.1]],
        [[0, 1, 2], [0, 2, 3]],
    )
    shell = Surface(_rings(0.43, [-0.3, 0.3]))
    ctx = context(body, PartSpec("panel", sheet, mode="drape"))
    field = Field((body,), ctx.target)
    assert field.surfaces[0].signed_distance(sheet.vertices).min() > 0
    assert count_crossings(sheet, body) > 0

    def rays(x):
        axes = x * [0, 0, 1]
        return axes, unit(x - axes)

    free = np.ones(4, bool)
    trials = relax_lining(
        field,
        shell,
        ctx.target,
        sheet.vertices,
        sheet.vertices,
        sheet.faces,
        edges(sheet.faces),
        free,
        free,
        0.003,
        0,
        rays,
        lambda x, _: x,
    )
    for vertices in trials:
        slid = sheet.with_vertices(vertices)
        if count_crossings(slid, body) == count_crossings(slid, shell.mesh) == 0:
            assert np.ptp(vertices[:, 1]) >= 0.95 * np.ptp(sheet.vertices[:, 1])
            break
    else:
        raise AssertionError("cloth vertices cleared the wearer, but its triangles never did")


def test_tip_guard_counts_actual_crossings_not_faces_merely_spanning_the_cap(context):
    wall = Mesh([[-1, -1, -0.2], [1, -1, 0.4], [0, 1, 0.1]], [[0, 1, 2]])
    tip = Mesh([[0, -0.5, -0.3], [0, 0.5, -0.3], [0, 0, 0.6]], [[0, 1, 2]])
    ctx = context(wall, PartSpec("shell", tip, mode="rigid"))
    field = Field((wall,), ctx.target)
    assert _upper_crossings(tip, field, ctx.up, 0.0) > 0
    assert _upper_crossings(tip, field, ctx.up, 0.2) == 0


def test_yield_under_shell_guards_against_body_crossing_explosion(cylinder):
    body = cylinder(radius=0.36, height=1.0)
    levels = np.linspace(-0.6, 0.6, 33)
    # Soft lining already close to body; tight rigid shell sits barely outside body.
    soft = PartSpec("lining", _rings(0.375, levels), mode="drape", preplaced=True)
    tight_shell = PartSpec(
        "shell",
        _rings(0.365, [-0.25, 0.25]),
        mode="rigid",
        preplaced=True,
        enclose=True,
        over=("lining",),
    )
    cfg = FitConfig(contact_iterations=1, culling="C0", qa=False)
    res = RigFitPipeline(cfg).fit(AssemblySpec(body, (soft, tight_shell)))
    lining = res.skins["lining"].fitted
    # Body crossings must stay bounded rather than exploding inward under the tight shell.
    assert count_crossings(lining, body) <= 128

