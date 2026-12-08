from dataclasses import replace

import numpy as np
import pytest

from rigfit import Mesh, PartSpec, View
from rigfit.core.topology import join_meshes, unit
from rigfit.core.transforms import so3_exp, transform_mesh
from rigfit.core.types import Target, VisionResult
from rigfit.stages.placement import P0, P3
from rigfit.stages.vision import ConceptColorVision, calibrate_cardinal, project_roi


def _arch(angle):
    a = np.linspace(-angle / 2, angle / 2, 33, endpoint=angle != 2 * np.pi)
    v = np.concatenate(
        [np.c_[0.5 * np.sin(a), np.full(len(a), y), 0.5 * np.cos(a)] for y in (-0.6, 0.6)]
    )
    i = np.arange(len(a) - int(angle != 2 * np.pi))
    j = (i + 1) % len(a)
    return Mesh(v, np.vstack((np.c_[i, j, j + len(a)], np.c_[i, j + len(a), i + len(a)])))


def _tube(arc, radius):
    m = _arch(arc)
    return m.with_vertices(m.vertices[:, [0, 2, 1]] * [2 * radius, -2 * radius, 1])


def test_cardinal_calibration_and_concept_roi(context, box):
    body = box(size=(2, 1, 3))
    p = PartSpec("part", body)
    ctx = context(body, p)
    ctx = replace(ctx, target=Target(np.zeros(3), box(size=(0.5, 0.5, 0.6)).vertices, ctx.up))
    rays = {}
    views = []
    for name in ("front", "left", "right", "back"):
        fg = np.zeros((128, 128), bool)
        half = 30 if name in ("front", "back") else 15
        fg[19:110, 64 - half : 65 + half] = True
        v = calibrate_cardinal(ctx, View(name), fg)
        rays[name] = v.direction
        xy = body.vertices @ v.projection[:, :3].T + v.projection[:, 3]
        np.testing.assert_allclose(np.ptp(xy, axis=0), [2 * half, 90])
        image = np.full((128, 128, 3), 127, np.uint8)
        image[fg] = [40, 60, 140]
        y = 22 if name == "back" else 60
        image[y : y + 9, 60:69] = [190, 45, 20]
        views.append(View(name=name, image=image))
    np.testing.assert_allclose(rays["front"], -ctx.forward)
    np.testing.assert_allclose(rays["left"], -unit(np.cross(ctx.forward, ctx.up)))
    assert rays["front"] @ rays["left"] == 0
    np.testing.assert_allclose(rays["left"], -rays["right"])
    exemplar = np.zeros((15, 15, 4), np.uint8)
    exemplar[2:-2, 2:-2] = [190, 45, 20, 255]
    obs = ConceptColorVision().observe(ctx, replace(p, views=tuple(views), exemplar=exemplar))
    assert {v.name for v in obs.views} == {"front", "left", "right"}
    assert obs.diagnostics["back"]["status"] == "needs_hint"
    for view in obs.views:
        assert np.all(project_roi(ctx, view.projection, view.mask.shape)[view.mask])
    bad = replace(p, views=(views[-1],), exemplar=exemplar)
    result = P3().place(ctx, bad, body, ConceptColorVision().observe(ctx, bad))
    assert "fallback" in result.diagnostics
    np.testing.assert_allclose(
        result.transform, P0().place(ctx, p, body, VisionResult(())).transform
    )


def test_exemplar_shared_neutral_colors_do_not_label_the_entire_subject(context, box):
    body = box(size=(2, 1, 3))
    p = PartSpec("part", body)
    ctx = context(body, p)
    ctx = replace(ctx, target=Target(np.zeros(3), box(size=(0.6, 0.4, 0.7)).vertices, ctx.up))
    fg = np.zeros((128, 128), bool)
    fg[19:110, 34:95] = True
    image = np.full((128, 128, 3), 255, np.uint8)
    image[fg] = [70, 65, 60]
    image[59:69, 59:69] = [120, 30, 65]
    example = np.zeros((16, 16, 4), np.uint8)
    example[2:14, 2:14] = [120, 30, 65, 255]
    example[2:6, 2:14] = [70, 65, 60, 255]
    obs = ConceptColorVision().observe(
        ctx, replace(p, views=(View("front", image=image),), exemplar=example)
    )
    assert len(obs.views) == 1
    np.testing.assert_array_equal(obs.views[0].mask, image[:, :, 0] == 120)


@pytest.mark.parametrize("native_y_up", [False, True])
def test_open_arch_uses_local_region_and_not_remote_high_surface(context, box, native_y_up):
    from rigfit import Asset, Skeleton

    raw = _arch(np.pi)
    matrix = np.eye(4)
    matrix[:3, :3] = 8 * so3_exp([0, 0, np.pi / 2])
    if native_y_up:
        matrix[:3, :3] = so3_exp([-np.pi / 2, 0, 0]) @ matrix[:3, :3]
    raw = transform_mesh(raw, matrix)
    torso = box((0, 0, 0.4), (0.7, 1.1, 0.65))
    head = box((0, -0.8, 1.5), (0.38, 0.47, 0.45))
    mats = np.stack((np.eye(4), np.eye(4)))
    mats[0, :3, 3] = [0, 0.28, 0.4]
    mats[1, 1, 3] = -0.55
    body = Asset((join_meshes((torso, head)),), Skeleton(("a", "b"), [-1, 0], mats))
    part = PartSpec("part", raw, mode="rigid", bone_chain=("a", "b"), enclose=True)
    ctx = context(body, part)
    ctx = replace(ctx, target=replace(ctx.target, points=torso.vertices))
    result = P0().place(ctx, part, raw, VisionResult(()))
    v = result.mesh.vertices
    assert result.diagnostics["minimum_scale"] == 0
    assert 0.75 * torso.extent <= result.mesh.extent <= 1.35 * torso.extent
    assert abs(np.median(v[:, 1])) < 0.18
    assert torso.vertices[:, 2].max() - 0.25 <= v[:, 2].max() < head.vertices[:, 2].min()


def test_local_tube_aperture_not_widest_section(context, box):
    raw = _arch(2 * np.pi)
    narrow = box((0, 0, 0), (0.32, 0.6, 0.35))
    away = box((0, 1.5, 0), (2, 0.6, 1.8))
    p = PartSpec("shell", raw, mode="wrap", enclose=True)
    ctx = context(join_meshes((narrow, away)), p)
    # A horizontal enclosing axis in an otherwise arbitrary assembly frame.
    ctx = replace(
        ctx,
        up=np.array([0, 1.0, 0]),
        forward=np.array([0, 0, 1.0]),
        target=Target(np.zeros(3), narrow.vertices, np.array([0, 1.0, 0])),
    )
    res = P0().place(ctx, p, raw, VisionResult(()))
    assert 0.3 < res.diagnostics["minimum_scale"] < 0.7
    assert res.mesh.extent < 0.9


def test_paired_components_and_forward_reflection(context, humanoid, box):
    a = box((0, -0.4, 0), (0.18, 0.22, 0.25))
    raw = join_meshes((a, box((0, 0.4, 0), (0.18, 0.22, 0.25))))
    p = PartSpec("parts", raw, mode="paired_rigid", bones=("LeftFoot", "RightFoot"))
    out = P0().place(context(humanoid, p), p, raw, VisionResult(()))
    assert set(out.vertex_joints) == {3, 4}
    for j in (3, 4):
        x = out.mesh.vertices[out.vertex_joints == j].mean(0)
        assert x[0] == pytest.approx(humanoid.skeleton.globals()[j, 0, 3], abs=0.03)
    foot = join_meshes((box(size=(0.1, 0.12, 0.35)), box((0, -0.1, -0.12), (0.12, 0.22, 0.08))))
    p = PartSpec("one", foot, mode="single_boot", bone="LeftFoot")
    ctx = context(humanoid, p)
    out = P0().place(ctx, p, foot, VisionResult(()))
    for lo, hi, _ in out.instances:
        v = out.mesh.vertices[lo:hi]
        toe = v[len(a.vertices) :].mean(0) - v[: len(a.vertices)].mean(0)
        assert toe @ ctx.forward > 0 and toe @ ctx.up < 0


def test_unordered_region_does_not_invent_an_ik_path(context, humanoid, box):
    m = box(size=(0.12, 0.18, 0.35))
    p = PartSpec("part", m, mode="tube_ik", bones=("LeftFoot", "RightFoot"))
    placed = P0().place(context(humanoid, p), p, m, VisionResult(()))
    np.testing.assert_allclose(placed.mesh.vertices, transform_mesh(m, placed.transform).vertices)


def test_arch_is_supported_by_its_ceiling_not_its_flaps():
    from rigfit.core.bvh import Surface
    from rigfit.stages._placement_geometry import contact_level

    m = _arch(np.pi)
    center = (m.vertices.min(0) + m.vertices.max(0)) / 2
    h = contact_level(Surface(m), center, np.array([0, 0, 1.0]), m.vertices - center)
    assert center[2] + h == pytest.approx(0.5, abs=0.012)


@pytest.mark.parametrize("rotation_vector,hint", [([np.pi / 2, 0, 0], False), ([0.8, 1, 0], True)])
def test_arch_already_upright_in_assembly_frame(context, box, rotation_vector, hint):
    r = so3_exp(rotation_vector)
    up, fwd = r[:, 2], -r[:, 1]
    raw = _arch(np.pi)
    raw = Mesh(raw.vertices @ r.T, raw.faces[:, ::-1])
    body = box(size=(0.7, 1.2, 0.6))
    body = body.with_vertices(body.vertices @ r.T)
    p = PartSpec("part", raw, enclose=False, source_forward=fwd if hint else None)
    ctx = replace(
        context(body, p), up=up, forward=fwd, target=Target(np.zeros(3), body.vertices, fwd)
    )
    out = P0().place(ctx, p, raw, VisionResult(()))
    np.testing.assert_allclose(unit(out.transform[:3, :3] @ up), up, atol=1e-12)
    if hint:
        np.testing.assert_allclose(unit(out.transform[:3, :3] @ fwd), fwd, atol=1e-12)


@pytest.mark.parametrize(
    "width,body_width,expected",
    [(0.72, 0.3, "region"), (0.72, 0.82, "floor"), (0.92, 0.3, "width")],
)
def test_only_wide_enclosed_cloth_hangs_from_the_target_width(
    context, box, width, body_width, expected
):
    raw = _arch(2 * np.pi)
    raw = raw.with_vertices(raw.vertices[:, [0, 2, 1]] * [width, -0.78, 1 / 1.2])
    p = PartSpec("part", raw, mode="drape", enclose=True, source_forward=(0, -1, 0))
    ctx = context(box(size=(body_width, 0.34, 0.5)), p)
    pts = box(size=(0.84, 0.4, 0.52)).vertices
    ctx = replace(ctx, target=Target(np.zeros(3), pts, ctx.up))
    out = P0().place(ctx, p, raw, VisionResult(()))
    floor = out.diagnostics["minimum_scale"]
    assert floor > 0
    scale = np.cbrt(np.linalg.det(out.transform[:3, :3]))
    assert scale == pytest.approx(
        {"region": 0.75 * 0.84, "floor": floor, "width": 0.84 / np.ptp(raw.vertices[:, 0])}[
            expected
        ]
    )


@pytest.mark.parametrize(
    "angle,inner_radius,body_at_ring,expected_diameter",
    [
        (2 * np.pi, 0.28, True, 0.64),
        (np.pi, 0.28, True, 0.49),
        (2 * np.pi, 0.28, False, 0.64),
        (2 * np.pi, 0.22, True, 0.44),  # Thick wall: only the inner hit is within probe reach.
    ],
)
def test_enclosure_sizes_against_outermost_local_material_on_each_side(
    context, cylinder, angle, inner_radius, body_at_ring, expected_diameter
):
    raw = _tube(2 * np.pi, 0.5)
    part = PartSpec("shell", raw, mode="rigid", source_forward=(0, -1, 0))
    body = cylinder(0.17, 0.55, n=64)
    points = body.vertices
    if not body_at_ring:
        body = body.with_vertices(body.vertices + [0, 0, 1.4])
        points = np.array([[0, 0, -0.275], [0, 0, 0.275]])
    ctx = context(body, part)
    ctx = replace(ctx, target=Target(np.zeros(3), points, ctx.up))
    layer = join_meshes((_tube(angle, inner_radius), _tube(angle, 0.32)), "lining")
    remote = _tube(2 * np.pi, 1.0)
    above = _tube(2 * np.pi, 0.62)
    prior = join_meshes((remote, layer, above.with_vertices(above.vertices + ctx.up * 1.4)))
    result = P0().place(replace(ctx, colliders=(ctx.body, prior)), part, raw, VisionResult(()))
    gap = ctx.scale * ctx.config.gap_ratio
    assert result.diagnostics["minimum_scale"] == pytest.approx(
        expected_diameter + 2 * gap, abs=0.004
    )


def test_cavity_ignores_a_protruding_sleeve_beyond_a_double_wall(context, cylinder, box):
    from rigfit.core.bvh import Surface
    from rigfit.stages._placement_geometry import _cavity

    raw = _tube(2 * np.pi, 0.5)
    part = PartSpec("shell", raw, mode="rigid")
    body = cylinder(0.17, 0.55)
    ctx = context(body, part)
    center = np.zeros(3)
    ctx = replace(ctx, target=Target(center, body.vertices, ctx.up))
    # The cuff is inside the local radius, but separated from the torso's outer wall.
    cuff = box((0.44, 0, 0), (0.10, 0.54, 0.24))
    prior = join_meshes((_tube(2 * np.pi, 0.23), _tube(2 * np.pi, 0.27), cuff))
    enclosed, floor, _ = _cavity(
        ctx, part, Surface(raw), Surface(body), center, np.eye(3), center, (Surface(prior),)
    )
    assert enclosed
    assert floor == pytest.approx(0.54 + 2 * ctx.scale * ctx.config.gap_ratio, abs=0.004)


def test_axial_cap_requires_an_upper_terminal_column_and_bounds_the_rim(context, box):
    from rigfit import Asset, Skeleton
    from rigfit.stages._placement_geometry import upper_axial_cap

    parents = [-1, 0, 1, 1, 2, 3, 5]
    local = np.repeat(np.eye(4)[None], len(parents), axis=0)
    local[:, :3, 3] = [
        [0, 0, -0.3],
        [0, 0, 0.3],
        [0, 0, 0.24],
        [0, 0, 0.12],
        [0, 0.03, 0.13],
        [0, 0, 0.1],
        [0.3, 0, 0],
    ]
    names = tuple(map(str, range(len(parents))))
    # Pinning the rim requires the pivot to descend below the sampled body's lower edge.
    body = box((0, 0, 0.3), (0.54, 0.5, 0.95))
    sk = Skeleton(names, parents, local)
    raw = _arch(2 * np.pi)
    raw = raw.with_vertices(raw.vertices[:, [0, 2, 1]] * [0.56, -0.54, 0.7])
    p = PartSpec("part", raw, mode="rigid", bones=names[:2], source_forward=(0, -1, 0))
    ctx = context(Asset((body,), sk), p)
    ctx = replace(ctx, target=replace(ctx.target, points=body.vertices, axis=ctx.up))
    cap = upper_axial_cap(ctx)
    assert cap == pytest.approx(0.24)
    out = P0().place(ctx, p, raw, VisionResult(()))
    assert out.diagnostics["minimum_scale"] > 0
    assert np.quantile(out.mesh.vertices @ ctx.up, 0.98) == pytest.approx(cap)
    for t in (replace(ctx.target, chain=(0,)), replace(ctx.target, axis=ctx.forward)):
        assert upper_axial_cap(replace(ctx, target=t)) is None


def test_offset_joint_must_return_to_the_axial_column_not_continue_outward(context, box):
    from rigfit import Asset, Skeleton
    from rigfit.stages._placement_geometry import upper_axial_cap

    p = PartSpec("part", box(), bone="a")
    local = np.repeat(np.eye(4)[None], 3, axis=0)
    local[1, :3, 3] = [0, 0.12, 0.2]
    for forward, expected in ((-0.06, 0.2), (0.03, None)):
        local[2, :3, 3] = [0, forward, 0.2]
        ctx = context(Asset((box(),), Skeleton(("a", "b", "c"), [-1, 0, 1], local)), p)
        assert upper_axial_cap(ctx) == expected


def test_sparse_surround_is_a_cavity_but_not_a_unilateral_sheet(context, box):
    from rigfit.core.bvh import Surface
    from rigfit.stages._placement_geometry import _cavity

    strips = []
    for angle in np.arange(4) * np.pi / 2 + np.pi / 4:
        a = angle + np.array([-0.25, 0.25])
        xy = np.c_[0.52 * np.cos(a), 0.44 * np.sin(a)]
        v = np.vstack([np.c_[xy, np.full(2, z)] for z in (-0.55, 0.55)])
        strips.append(Mesh(v, [[0, 3, 1], [0, 2, 3]]))
    body = box(size=(0.8, 0.7, 1.15))
    cage = join_meshes(strips)
    p = PartSpec("shell", cage, mode="rigid")
    ctx = context(body, p)
    for mesh, expected in ((cage, True), (join_meshes(strips[:2]), False), (strips[0], False)):
        enclosed, scale, _ = _cavity(
            ctx, p, Surface(mesh), Surface(body), np.zeros(3), np.eye(3), np.zeros(3)
        )
        assert enclosed == expected and (scale > 0) == expected
    placed = P0().place(ctx, p, cage, VisionResult(()))
    assert unit(placed.transform[:3, 2]) @ ctx.up > 0.99
    staggered = []
    for i, strip in enumerate(strips):
        v = strip.vertices.copy()
        v[:, :2] += 0.75 * (v[:, :2] - v[:, :2].mean(0))
        v[:, 2] = 0.5 * v[:, 2] + (-1) ** i * 0.275
        staggered.append(strip.with_vertices(v))
    assert _cavity(
        ctx, p, Surface(join_meshes(staggered)), Surface(body), np.zeros(3), np.eye(3), np.zeros(3)
    )[0]
    nested = []
    for i, strip in enumerate(staggered):
        v = strip.vertices.copy()
        v[:, 2] = strips[i].vertices[:, 2] if i % 2 else 0.055 + 0.05 * strips[i].vertices[:, 2]
        nested.append(strip.with_vertices(v))
    assert not _cavity(
        ctx, p, Surface(join_meshes(nested)), Surface(body), np.zeros(3), np.eye(3), np.zeros(3)
    )[0]


def test_accidental_transverse_cavity_cannot_override_clear_symmetry(context, box, monkeypatch):
    from rigfit.stages import _placement_geometry as geometry

    mesh = join_meshes((box(size=(0.21, 0.2, 0.6)), box((0.23, 0, 0.2), (0.17, 0.3, 0.11))))
    part = PartSpec("part", mesh, mode="rigid", anchor=(0, 0, 0))
    ctx = context(box(), part)

    def transverse(ctx, part, surface, body, pivot, rotation, center, prior_surfaces, region):
        return abs((rotation.T @ ctx.up)[1]) > 0.99, 0.0, 0.0

    monkeypatch.setattr(geometry, "_cavity", transverse)
    mat, _, _ = geometry.prior(ctx, part, mesh)
    assert unit(mat[:3, 2]) @ ctx.up > 0.99


def test_boot_uses_distal_floor_and_upper_shaft_not_proximal_head(context, humanoid, box):
    from rigfit.stages.contact_s5 import S5

    raw = join_meshes((box(size=(0.2, 0.2, 0.75)), box((0, -0.25, -0.29), (0.25, 0.60, 0.18))))
    p = PartSpec("one", raw, mode="single_boot", bone="LeftFoot")
    ctx = context(humanoid, p)
    pts = raw.vertices * 0.75 + [0.2, 0.1, 0.29]
    ctx = replace(ctx, target=replace(ctx.target, points=pts, center=np.array([0.2, 0.1, 0.58])))
    res = P0().place(ctx, p, raw, VisionResult(()))
    v = res.mesh.vertices[: len(raw.vertices)]
    floor = np.quantile(pts @ ctx.up, 0.005) - 0.5 * ctx.scale * ctx.config.gap_ratio
    assert np.quantile(v @ ctx.up, 0.005) == pytest.approx(floor)
    solved = S5().solve(ctx, p, res).mesh
    assert np.quantile(solved.vertices[: len(v)] @ ctx.up, 0.005) == pytest.approx(floor)
    np.testing.assert_allclose(
        v[v[:, 2] > v[:, 2].max() - 0.05, :2].mean(0), [0.2, 0.1], atol=0.005
    )


def test_seated_plate_prefers_side_without_a_lower_layer(context, humanoid, box):
    body = box(size=(0.8, 0.5, 0.9))
    m = box(size=(0.5, 0.04, 0.6))
    p = PartSpec("plate", m, mode="rigid", bone="Spine", enclose=False, over=("lower",))
    ctx = context(humanoid, p)
    ctx = replace(
        ctx,
        body=body,
        target=replace(ctx.target, axis=ctx.up, center=np.zeros(3), points=body.vertices),
    )
    for s in (-1, 1):
        lining = box((0, s * 0.285, 0), (0.8, 0.055, 0.9), "lower")
        res = P0().place(replace(ctx, colliders=(body, lining)), p, m, VisionResult(()))
        assert res.mesh.vertices.mean(0)[1] * s < -0.25


def test_single_visible_side_flips_the_seat_not_just_its_rotation(context, humanoid, box):
    from rigfit.core.bvh import Surface
    from rigfit.stages.placement import _concept_pose

    m = box(size=(0.22, 0.04, 0.24))
    body = box(size=(0.5, 0.4, 0.5))
    part = PartSpec("seat", m, mode="rigid", bone="Spine", anchor=(0, 0, 0), enclose=False)
    ctx = context(humanoid, part)
    ctx = replace(
        ctx,
        body=body,
        colliders=(body,),
        target=replace(ctx.target, center=np.zeros(3), points=body.vertices, axis=ctx.up),
    )
    from rigfit.stages._placement_geometry import _region

    _, center, _ = _region(ctx, part)
    prior = np.eye(4)
    prior[:3, 3] = center - 0.23 * ctx.forward
    placed = transform_mesh(m, prior)
    offset = 0.025 * np.cross(ctx.up, ctx.forward)
    desired = placed.with_vertices(placed.vertices + 0.46 * ctx.forward + offset)
    ray = -ctx.forward
    rows = np.stack((unit(np.cross(ray, ctx.up)), -ctx.up))
    mat = np.column_stack((128 * rows, 31.5 - 128 * rows @ center))
    yy, xx = np.indices((64, 64))
    origins = center + np.column_stack((xx.ravel() - 31.5, yy.ravel() - 31.5)) @ rows / 128 - ray
    mask = np.isfinite(Surface(desired).rays(origins, ray)).reshape(64, 64)
    view = View("front", projection=mat, direction=ray, mask=mask, visible_only=True)
    result, info = _concept_pose(ctx, part, (placed, (), None), prior, np.zeros(3), [view], 0)
    assert abs(info["yaw_degrees"]) == 180 and info["registration"] == "refined"
    assert (result[:3, 3] - center) @ ctx.forward == pytest.approx(0.23)
    assert np.asarray(info["translation_m"]) @ ray == pytest.approx(0)


def test_hanging_attachment_uses_joint_ceiling_not_upper_skin(context, humanoid, box):
    raw = box(size=(0.55, 0.04, 1.1))
    part = PartSpec(
        "sheet", raw, mode="drape", bones=("Spine",), enclose=False, source_forward=(0, -1, 0)
    )
    ctx = context(humanoid, part)
    ceiling = humanoid.skeleton.globals()[1, 2, 3]
    points = box((0, 0, ceiling + 0.07), (0.6, 0.18, 0.08)).vertices
    ctx = replace(ctx, target=replace(ctx.target, points=points))
    result = P0().place(ctx, part, raw, VisionResult(()))
    assert np.quantile(result.mesh.vertices @ ctx.up, 0.92) == pytest.approx(ceiling)


def test_hanging_rim_is_aligned_at_the_scale_used_to_score_each_seat(
    context, humanoid, box, monkeypatch
):
    from rigfit.stages import _placement_geometry as geometry

    raw = box(size=(0.45, 0.06, 1.2))
    p = PartSpec(
        "panel",
        raw,
        mode="drape",
        bone="Spine",
        source_forward=(0, -1, 0),
        enclose=False,
        over=("inner",),
    )
    ctx = context(humanoid, p)
    inner = box((0, 0.2, 1), (0.66, 0.05, 0.18), "inner")
    pts = box((0, 0, 1), (0.66, 0.23, 0.25)).vertices
    ctx = replace(ctx, target=replace(ctx.target, points=pts), colliders=(ctx.body, inner))
    seat_rims, layer_rims = [], []
    monkeypatch.setattr(geometry, "_arch_scale", lambda *args: (1.3 * args[-2], 0.5))
    closest = geometry.Surface.closest

    def observe(surface, q):
        if surface.mesh is ctx.body:
            seat_rims.append(np.quantile(q @ ctx.up, 0.95))
        return closest(surface, q)

    def layer_score(lower, q, *args):
        layer_rims.append(np.quantile(q @ ctx.up, 0.92))
        return 0

    monkeypatch.setattr(geometry.Surface, "closest", observe)
    monkeypatch.setattr(geometry, "_layer_cost", layer_score)
    P0().place(ctx, p, raw, VisionResult(()))
    assert np.count_nonzero(np.isclose(seat_rims, np.quantile(pts @ ctx.up, 0.97))) >= 2
    assert len(layer_rims) == 2
    np.testing.assert_allclose(layer_rims, humanoid.skeleton.globals()[1, 2, 3])


def test_open_chain_follows_the_surface_of_a_taper_not_the_joint_centerline(context, box):
    from rigfit import Asset, Skeleton

    body = box(size=(0.3, 1.4, 0.3))
    v = body.vertices.copy()
    v[:, 2] *= 1 + 0.7 * v[:, 1]
    body = body.with_vertices(v)
    local = np.repeat(np.eye(4)[None], 3, axis=0)
    local[:, 1, 3] = [0.5, -0.5, -0.5]
    sk = Skeleton(("a", "b", "c"), [-1, 0, 1], local)
    raw = join_meshes(box((0, y, 0), (0.15, 0.2, 0.02)) for y in (-0.4, 0.4))
    p = PartSpec(
        "strip", raw, mode="chain", bone_chain=("a", "b"), source_forward=(0, -1, 0), enclose=False
    )
    ctx = context(Asset((body,), sk), p)
    ctx = replace(ctx, target=replace(ctx.target, points=body.vertices))
    x = P0().place(ctx, p, raw, VisionResult(())).mesh.vertices
    z = 0.15 * (1 + 0.7 * x[:, 1])
    underside = raw.vertices[:, 2] == raw.vertices[:, 2].min()
    np.testing.assert_allclose(
        x[underside, 2], z[underside] + ctx.scale * ctx.config.gap_ratio, atol=1e-7
    )
    assert np.all(x[~underside, 2] > z[~underside])


def test_long_enclosure_stays_coaxial_and_collar_remains_at_attachment(context, box):
    from rigfit import Asset, Skeleton

    target = box((0, 0, 0.6), (0.45, 0.38, 0.28))
    local = np.stack((np.eye(4), np.eye(4)))
    local[0, 2, 3], local[1, 2, 3] = 0.49, 0.22
    asset = Asset((target,), Skeleton(("joint", "tip"), [-1, 0], local))
    raw = transform_mesh(_arch(2 * np.pi), np.diag([1, 2.8, 1, 1]))
    p = PartSpec("part", raw, mode="drape", bones=("joint", "tip"))
    ctx = context(asset, p)
    out = P0().place(ctx, p, raw, VisionResult(()))
    v = out.mesh.vertices
    assert out.diagnostics["minimum_scale"] > 0
    np.testing.assert_allclose((v.min(0) + v.max(0))[:2], 0, atol=1e-8)
    assert np.ptp(v[:, 2]) > 2 * np.ptp(target.vertices[:, 2])
    assert np.quantile(v[:, 2], 0.90) == pytest.approx(target.vertices[:, 2].max(), abs=0.03)


@pytest.mark.parametrize("observed_yaw", [180, 90])
def test_positive_color_evidence_resolves_yaw_inside_its_anatomical_trust_region(
    context, box, observed_yaw
):
    from rigfit.core.bvh import Surface
    from rigfit.core.transforms import apply

    raw = join_meshes((box(size=(0.12, 0.12, 0.38)), box((0.12, 0, 0.14), (0.21, 0.1, 0.08))))
    anchor = (0, -0.35, 0.05)
    part = PartSpec("part", raw, mode="rigid", anchor=anchor, enclose=False)
    ctx = context(box(size=(0.65, 0.4, 0.6)), part)
    ctx = replace(
        ctx, target=Target(np.array(anchor), box(anchor, (0.4, 0.2, 0.4)).vertices, ctx.up)
    )
    old = P0().place(ctx, part, raw, VisionResult(()))
    pivot = (raw.vertices.max(0) + raw.vertices.min(0)) / 2
    center = apply(old.transform, pivot)
    yaw = so3_exp(np.deg2rad(observed_yaw) * ctx.up)
    expected = raw.with_vertices((old.mesh.vertices - center) @ yaw.T + center)
    body, surface = Surface(ctx.body), Surface(expected)
    yy, xx = np.indices((64, 64))
    views = []
    for name, ray in (("front", -ctx.forward), ("left", np.cross(ctx.up, ctx.forward))):
        rows = np.stack((unit(np.cross(ray, ctx.up)), -ctx.up))
        mat = np.column_stack((64 * rows, 31.5 - 64 * (rows @ center)))
        origins = center + np.column_stack((xx.ravel() - 31.5, yy.ravel() - 31.5)) @ rows / 64 - ray
        depth = surface.rays(origins, ray)
        mask = (np.isfinite(depth) & (depth < body.rays(origins, ray))).reshape(64, 64)
        mask[::3] = False  # The exemplar may cover only some material colors.
        views.append(View(name=name, projection=mat, direction=ray, mask=mask, visible_only=True))
    obs = VisionResult(tuple(views), {v.name: {"evidence": "positive support"} for v in views})
    result = P3().place(ctx, replace(part, views=tuple(views)), raw, obs)
    if observed_yaw == 180:
        assert result.diagnostics["registration"] == "refined"
        assert abs(result.diagnostics["yaw_degrees"]) == 180
        assert max(result.diagnostics["color_coverage"]) > 0.9
    else:
        # A partial mask which contradicts a clear material symmetry plane
        # must not turn a bilateral shell sideways.
        assert result.diagnostics.get("yaw_degrees", 0) % 180 == 0
    assert np.linalg.norm(apply(result.transform, pivot) - center) < 0.09
