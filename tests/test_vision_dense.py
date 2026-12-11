"""Offline unit tests for SAM-free dense feature vision and S5 visual standoff refinement."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from rigfit import AssemblySpec, FitConfig, Mesh, PartSpec, View, fit
from rigfit.core.types import Material, StageContext, Target
from rigfit.ports.registry import Registry
from rigfit.stages._contact_geometry import Field
from rigfit.stages._contact_standoff import refine_visual_profile, standoff_anchor_mask
from rigfit.stages._vision_dense import (
    DenseFeatureVision,
    OrthoRenderer,
    _grid_sample_2d,
    get_dense_scene,
)


def _box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    name: str = "box",
    rgb: tuple[float, float, float] = (0.7, 0.7, 0.7),
    subdiv: int = 2,
    open_z: bool = False,
) -> Mesh:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    xs = np.linspace(x0, x1, subdiv + 1)
    ys = np.linspace(y0, y1, subdiv + 1)
    zs = np.linspace(z0, z1, subdiv + 1)
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_grid(u_vals, v_vals, to_xyz, flip: bool):
        base = len(verts)
        nu, nv = len(u_vals), len(v_vals)
        for j in range(nv):
            for i in range(nu):
                verts.append(to_xyz(float(u_vals[i]), float(v_vals[j])))
        for j in range(nv - 1):
            for i in range(nu - 1):
                a = base + j * nu + i
                b = a + 1
                c = a + nu
                d = c + 1
                if flip:
                    faces.append([a, d, b])
                    faces.append([a, c, d])
                else:
                    faces.append([a, b, d])
                    faces.append([a, d, c])

    if not open_z:
        add_grid(xs, ys, lambda u, v: [u, v, z1], False)
        add_grid(xs, ys, lambda u, v: [u, v, z0], True)
    add_grid(xs, zs, lambda u, v: [u, y0, v], False)
    add_grid(xs, zs, lambda u, v: [u, y1, v], True)
    add_grid(ys, zs, lambda u, v: [x1, u, v], False)
    add_grid(ys, zs, lambda u, v: [x0, u, v], True)

    v_arr = np.asarray(verts, dtype=float)
    f_arr = np.asarray(faces, dtype=int)
    # Deduplicate shared corners/edges cleanly
    rounded = np.round(v_arr, 9)
    uniq, inv = np.unique(rounded, axis=0, return_inverse=True)
    f_clean = inv[f_arr]
    mat = Material(
        definition={"pbrMetallicRoughness": {"baseColorFactor": [rgb[0], rgb[1], rgb[2], 1.0]}}
    )
    return Mesh(uniq, f_clean, name=name, materials=(mat,))


class _ColorSpatialExtractor:
    """Fast deterministic mock extractor returning L2-normalized spatial+color features [B, 16, 37, 37]."""

    grid = 37

    def extract(self, imgs: list[np.ndarray]) -> np.ndarray:
        g = self.grid
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, g), np.linspace(-1.0, 1.0, g), indexing="ij")
        out = np.zeros((len(imgs), 16, g, g), dtype=np.float32)
        for i, im in enumerate(imgs):
            small = (
                np.asarray(
                    Image.fromarray(np.asarray(im, dtype=np.uint8)).resize(
                        (g, g), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
                / 255.0
            )
            r, gr, b = small[..., 0], small[..., 1], small[..., 2]
            fg = ((np.abs(r - 1.0) + np.abs(gr - 1.0) + np.abs(b - 1.0)) > 0.05).astype(np.float32)
            feats = np.stack(
                [
                    r * 2.0 - 1.0,
                    gr * 2.0 - 1.0,
                    b * 2.0 - 1.0,
                    (r - gr) * 2.0,
                    (gr - b) * 2.0,
                    (b - r) * 2.0,
                    r * gr,
                    gr * b,
                    b * r,
                    fg,
                    0.25 * xx * fg,
                    0.25 * yy * fg,
                    0.2 * np.sin(np.pi * r),
                    0.2 * np.cos(np.pi * gr),
                    0.2 * np.sin(np.pi * b),
                    0.15 * np.ones_like(r),
                ],
                axis=0,
            )
            nrm = np.linalg.norm(feats, axis=0, keepdims=True)
            out[i] = feats / np.maximum(nrm, 1e-6)
        return out


def test_grid_sample_2d_gradient_matches_finite_diff():
    rng = np.random.default_rng(7)
    feat = rng.normal(size=(9, 11, 5)).astype(np.float32)
    uv = np.array([[-0.65, -0.40], [-0.12, 0.05], [0.31, 0.52], [0.77, -0.71]], dtype=np.float32)
    val, du, dv = _grid_sample_2d(feat, uv, need_grad=True)
    eps = 1e-3
    val_u_hi = _grid_sample_2d(feat, uv + np.array([eps, 0.0], dtype=np.float32))
    val_u_lo = _grid_sample_2d(feat, uv - np.array([eps, 0.0], dtype=np.float32))
    val_v_hi = _grid_sample_2d(feat, uv + np.array([0.0, eps], dtype=np.float32))
    val_v_lo = _grid_sample_2d(feat, uv - np.array([0.0, eps], dtype=np.float32))
    fd_u = (val_u_hi - val_u_lo) / (2 * eps)
    fd_v = (val_v_hi - val_v_lo) / (2 * eps)
    assert val.shape == (4, 5)
    assert np.allclose(du, fd_u, atol=2e-3)
    assert np.allclose(dv, fd_v, atol=2e-3)


def test_dense_entry_point_registered():
    reg = Registry()
    assert "dense" in reg.names("vision_providers")
    prov = reg.resolve("vision_providers", "dense")
    assert isinstance(prov, DenseFeatureVision)


def test_dense_vision_end_to_end_offline():
    body = _box_mesh((-0.20, -0.12, 0.0), (0.20, 0.12, 1.40), name="body", rgb=(0.65, 0.60, 0.58), subdiv=4)
    # Bright red chest plate sleeve on upper torso with slight front/back clearance
    gt_plate = _box_mesh(
        (-0.24, -0.17, 0.80),
        (0.24, 0.17, 1.20),
        name="chest_plate",
        rgb=(0.85, 0.12, 0.12),
        subdiv=3,
        open_z=True,
    )

    # Render synthetic 4-view concept images (body + gt_plate) using OrthoRenderer
    ren = OrthoRenderer(size=256)
    h_body = ren.upload_mesh(body)
    h_plate = ren.upload_mesh(gt_plate)
    up = np.array([0.0, 0.0, 1.0])
    fwd = np.array([0.0, -1.0, 0.0])
    side = np.cross(fwd, up)
    rays = {"front": -fwd, "back": fwd, "left": side, "right": -side}
    all_v = np.vstack((body.vertices, gt_plate.vertices))
    center = 0.5 * (all_v.min(0) + all_v.max(0))
    span = float(np.ptp(all_v, axis=0).max()) * 1.25
    concept_views = []
    for vn, ray in rays.items():
        right = np.cross(ray, up)
        rgb, alpha, _, _ = ren.render_ortho(
            [h_body, h_plate], (right, up, ray), center, 0.5 * span, 0.5 * span, 2.0 * span
        )
        rgba = np.dstack((rgb, (alpha.astype(np.uint8) * 255)))
        concept_views.append(View(vn, image=rgba))
    ren.release_mesh(h_body)
    ren.release_mesh(h_plate)

    # Scramble the input plate (scaled 1.8x and shifted far away)
    raw_verts = (gt_plate.vertices - np.array([0.0, 0.0, 1.0])) * 1.8 + np.array([1.2, -0.8, 0.3])
    raw_plate = Mesh(raw_verts, gt_plate.faces, name="chest_plate", materials=gt_plate.materials)

    vision = DenseFeatureVision(extractor=_ColorSpatialExtractor(), renderer=ren)
    spec = AssemblySpec(
        base=body,
        parts=(PartSpec(name="chest_plate", mesh=raw_plate, mode="rigid", views=tuple(concept_views)),),
    )
    cfg = FitConfig(placement="P3", vision=vision, contact="S5", weights="W0", culling="C0", qa=False)
    result = fit(spec, config=cfg)

    part_diag = result.report.parts["chest_plate"]
    assert part_diag["placement"] == "placed"
    # Verify diagnostics are strictly JSON serializable
    json.dumps(part_diag, allow_nan=False)

    # Verify progressive explain-away registered the fitted part in the cached scene
    scene_id = part_diag["diagnostics"]["gates"]["dense_scene_id"]
    scene = get_dense_scene(scene_id)
    assert scene is not None
    assert len(scene.placed_handles) >= 2

    fitted = result.skins["chest_plate"].fitted
    gt_center = 0.5 * (gt_plate.vertices.min(0) + gt_plate.vertices.max(0))
    fit_center = 0.5 * (fitted.vertices.min(0) + fitted.vertices.max(0))
    # Should recover position within 15 cm and avoid gross oversizing
    assert np.linalg.norm(fit_center - gt_center) < 0.18
    assert float(fitted.extent) < 1.35 * float(gt_plate.extent)
    assert part_diag["contact_diagnostics"]["rest_crossings"] == 0


def test_standoff_preserve_and_silhouette_excess_pull():
    # Body box centered around origin; cloth/harness box wraps around it
    body = _box_mesh((-0.20, -0.15, 0.0), (0.20, 0.15, 1.0), name="body", subdiv=4)
    # Build orthographic left-view projection (+X ray, right = fwd = -Y, up = +Z)
    h, w = 256, 256
    px_per_m = 180.0
    # u = (-y) * px_per_m + 128, v = (-z + 0.5) * px_per_m + 128
    proj = np.array(
        [
            [0.0, -px_per_m, 0.0, 128.0],
            [0.0, 0.0, -px_per_m, 128.0 + 0.5 * px_per_m],
        ],
        dtype=float,
    )
    direction = np.array([1.0, 0.0, 0.0])

    def raster_box(lo, hi):
        m = np.zeros((h, w), dtype=bool)
        # x doesn't affect left-view projection; y maps to u, z maps to v
        u0 = int(round(-hi[1] * px_per_m + 128.0))
        u1 = int(round(-lo[1] * px_per_m + 128.0))
        v0 = int(round((0.5 - hi[2]) * px_per_m + 128.0))
        v1 = int(round((0.5 - lo[2]) * px_per_m + 128.0))
        m[max(0, v0) : min(h, v1 + 1), max(0, u0) : min(w, u1 + 1)] = True
        return m

    base_fg = raster_box((-0.20, -0.15, 0.0), (0.20, 0.15, 1.0))
    # Concept has a rear standoff (+Y side, y in [0.15, 0.25], z in [0.35, 0.70])
    # and a tight front (y >= -0.17)
    concept_fg = base_fg | raster_box((-0.20, 0.15, 0.35), (0.20, 0.25, 0.70))
    part_mask = raster_box((-0.22, -0.17, 0.30), (0.22, 0.25, 0.75))
    side_view = View(
        "left",
        projection=proj,
        direction=direction,
        foreground=concept_fg,
        base_foreground=base_fg,
        mask=part_mask,
    )

    # Current part mesh: open sleeve oversized in front (y = -0.25 -> sticks outside concept_fg!),
    # and slightly too close in back (y = +0.20 instead of +0.25)
    part_mesh = _box_mesh(
        (-0.23, -0.25, 0.32), (0.23, 0.20, 0.72), name="harness", subdiv=6, open_z=True
    )
    target = Target(np.array([0.0, 0.0, 0.5]), body.vertices, np.array([0.0, 0.0, 1.0]))
    field = Field((body,), target)
    gap = 0.004
    ctx = StageContext(
        body=body,
        bind_body=body,
        skeleton=None,
        palette=None,
        poses=(),
        colliders=(body,),
        posed_colliders=(),
        target=target,
        up=np.array([0.0, 0.0, 1.0]),
        forward=np.array([0.0, -1.0, 0.0]),
        config=FitConfig(),
    )

    # 1. Standoff vertices on the rear face (y ~ 0.20) must be identified by standoff_anchor_mask
    st_mask = standoff_anchor_mask(ctx, part_mesh.vertices, (side_view,), field, gap, grid_size=256)
    rear_verts = part_mesh.vertices[:, 1] > 0.18
    assert st_mask[rear_verts].any()

    # 2. refine_visual_profile pulls the oversized front inward AND lifts the rear outward (delta >= 0)
    info: dict = {}
    x_new = refine_visual_profile(
        ctx,
        PartSpec("harness", part_mesh, mode="wrap"),
        field,
        part_mesh.vertices.copy(),
        part_mesh.vertices.copy(),
        part_mesh.faces,
        gap,
        np.empty((0, 2), dtype=int),
        None,
        (side_view,),
        1e-4,
        info,
        grid_size=256,
    )
    front_verts = part_mesh.vertices[:, 1] < -0.22
    # Front excess pulled inward (y increased toward -0.17)
    assert float(x_new[front_verts, 1].mean()) > float(part_mesh.vertices[front_verts, 1].mean()) + 0.01
    # Rear overhang lifted outward (y increased toward +0.25)
    assert float(x_new[rear_verts, 1].mean()) > float(part_mesh.vertices[rear_verts, 1].mean()) + 0.005
    # Zero crossings maintained
    assert field.count(Mesh(x_new, part_mesh.faces)) == 0
    assert info["visual_excess_pulled"] > 0
    assert info["visual_standoff_lifted"] > 0
