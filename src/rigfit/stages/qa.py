"""Inter-layer contact, deformation and sampled-pose measurements on unculled surfaces."""

from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from rigfit.core.bvh import Surface
from rigfit.core.predicates import count_crossings
from rigfit.core.topology import components, edges, face_normals, join_meshes, unit, weld
from rigfit.core.transforms import evaluate
from rigfit.core.types import Mesh

__all__ = [
    "containment",
    "layer_stack",
    "measure_shape",
    "pose_stress",
    "seam_tear",
    "wall_coherence",
]

_RIGID = {"rigid", "single_boot", "paired_rigid", "hinge", "socket", "cap"}


def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else 0.0


def _used(m):
    used = np.unique(m.faces)
    if not len(used):
        raise ValueError("QA needs at least one referenced triangle")
    if len(used) == len(m.vertices):
        return m
    return Mesh(m.vertices[used], np.searchsorted(used, m.faces), m.name)


def _diameter(p):
    p = np.unique(p, axis=0)
    return max((float(cdist(p[i : i + 256], p).max()) for i in range(0, len(p), 256)), default=0.0)


def seam_tear(raw: Mesh, solved: Mesh) -> float:
    """Maximum split separation (mm), grouped from raw positions, not solved positions."""
    if raw.vertices.shape != solved.vertices.shape or not np.array_equal(raw.faces, solved.faces):
        raise ValueError("seam measurement requires matching split vertex and face indices")
    used = np.unique(raw.faces)
    w = weld(raw.vertices, raw.faces, tolerance=raw.extent * 1e-6)
    idx = used[np.argsort(w.inverse[used], kind="stable")]
    groups = np.split(idx, np.flatnonzero(np.diff(w.inverse[idx])) + 1)
    return 1000 * max((_diameter(solved.vertices[g]) for g in groups if len(g) > 1), default=0.0)


def _rotation(cov):
    u, s, vt = np.linalg.svd(cov)
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt, s


def wall_coherence(raw, solved, pairs):
    p = np.asarray(pairs, int).reshape(-1, 2)
    if not len(p):
        return {"wall_pairs": 0, "collapsed_walls": 0, "p99_wall_shear_mm": None}
    if np.any(p < 0) or np.any(p >= len(raw.vertices)):
        raise ValueError("wall pair outside mesh")
    a, b = raw.vertices, solved.vertices
    r, d = (x[p[:, 1]] - x[p[:, 0]] for x in (a, b))
    length = np.linalg.norm(r, axis=1)
    if np.any(length == 0):
        raise ValueError("zero reference wall thickness")
    e = edges(raw.faces)
    ea, eb = (v[e[:, 1]] - v[e[:, 0]] for v in (a, b))
    cov = np.zeros((len(a), 3, 3))
    prod = eb[:, :, None] * ea[:, None, :]
    for side in e.T:
        np.add.at(cov, side, prod)
    rot, s = _rotation(cov[p[:, 0]])
    rot[s[:, 1] <= s[:, 0] * 1e-14] = np.eye(3)
    axis = np.einsum("nij,nj->ni", rot, r / length[:, None])
    thick = np.einsum("ni,ni->n", axis, d)
    shear = np.linalg.norm(d - thick[:, None] * axis, axis=1)
    return {
        "wall_pairs": len(p),
        "collapsed_walls": int((thick < 0.3 * length).sum()),
        "p99_wall_shear_mm": 1000 * _pct(shear, 99),
    }


def _rigidity(raw, solved):
    w = weld(raw.vertices, raw.faces, tolerance=raw.extent * 1e-6)
    counts = np.bincount(w.inverse)
    a = w.vertices
    b = np.column_stack([np.bincount(w.inverse, col) / counts for col in solved.vertices.T])
    labels = components(Mesh(a, w.faces))
    count = np.bincount(labels)
    ca, cb = (np.column_stack([np.bincount(labels, col) / count for col in v.T]) for v in (a, b))
    rot, _ = _rotation((b - cb[labels]).T @ (a - ca[labels]))
    offsets = cb - ca @ rot.T
    delta = (b - b.mean(0)) - (a - a.mean(0)) @ rot.T
    return rot, 1000 * _diameter(offsets), 1000 * _pct(np.linalg.norm(delta, axis=1), 99)


def _similarity(raw, solved, labels):
    a, b = raw.vertices, solved.vertices
    e = edges(raw.faces)
    if labels is None:
        labels = np.zeros(len(a), int)
    shear, residual = [], []
    for label in np.unique(labels):
        ids = labels == label
        x, y = a[ids] - a[ids].mean(0), b[ids] - b[ids].mean(0)
        rot, _ = _rotation(y.T @ x)
        ref = x @ rot.T
        den = np.sum(ref**2)
        s = np.sum(ref * y) / den if den else 1.0
        residual.extend(np.linalg.norm(y - s * ref, axis=1))
        use = e[ids[e].all(1)]
        l0, l1 = (np.linalg.norm(v[use[:, 0]] - v[use[:, 1]], axis=1) for v in (a, b))
        valid = l0 * s > 0
        shear.extend(np.abs(l1[valid] / (s * l0[valid]) - 1))
    return _pct(shear, 99), 1000 * _pct(residual, 99)


def measure_shape(
    raw,
    solved,
    *,
    mode="wrap",
    wall_pairs=(),
    initial_penetration_mm=None,
    gap_m=0.0,
    scale=None,
    instance_labels=None,
):
    """Compare corresponding placed and solved vertices. Strains are ratios."""
    tear = seam_tear(raw, solved)
    walls = wall_coherence(raw, solved, wall_pairs)
    a, b = _used(raw), _used(solved)
    e = edges(a.faces)
    x, y = (np.linalg.norm(m.vertices[e[:, 1]] - m.vertices[e[:, 0]], axis=1) for m in (a, b))
    valid = x > 0
    strain = abs(y[valid] / x[valid] - 1)
    rigid = mode in _RIGID
    if mode == "paired_rigid" and instance_labels is None:
        instance_labels = components(raw, tolerance=raw.extent * 1e-6)
    shear, similarity_residual = (
        _similarity(raw, solved, instance_labels) if rigid else (None, None)
    )
    rot, coherence, residual = _rigidity(a, b) if rigid else (np.eye(3), None, None)
    na, nb = (face_normals(m.vertices, m.faces, normalize=False) for m in (a, b))
    flipped = np.einsum("ni,ni->n", na @ rot.T, nb) < 0
    l0, l1 = (np.ptp(m.vertices, axis=0) for m in (a, b))
    eps = max(l0.max(), l1.max()) * 1e-12
    growth = (
        None
        if np.any((l0 <= eps) & (l1 > eps))
        else float(100 * np.divide(l1 - l0, l0, out=np.zeros(3), where=l0 > eps).max(initial=0))
    )
    disp = 1000 * _pct(np.linalg.norm(b.vertices - a.vertices, axis=1), 95)
    span_mm = 1000 * (a.extent if scale is None else scale)
    limit = (
        max(initial_penetration_mm + 1000 * gap_m + 0.003 * span_mm, 0.006 * span_mm)
        if initial_penetration_mm is not None
        else None
    )
    return {
        "edge_strain_p95": _pct(strain, 95) if valid.any() else None,
        "edge_strain_p99": _pct(strain, 99) if valid.any() else None,
        "unmeasurable_edges": int((~valid).sum()),
        "raw_seam_tear_mm": tear,
        "rigid_edge_strain_p99": _pct(strain, 99) if rigid and valid.any() else None,
        "rigid_shear_p99": shear,
        "intra_instance_residual_p99_mm": similarity_residual,
        "rigid_residual_p99_mm": residual,
        "component_coherence_mm": coherence,
        "bbox_growth_pct": growth,
        "displacement_p95_mm": disp,
        "displacement_efficiency": disp / limit if limit else None,
        "displacement_limit_mm": limit,
        "inverted_faces": int(flipped.sum()),
        "collapsed_faces": int((~nb.any(1)).sum()),
        **walls,
    }


def _contain(surface, m):
    w = weld(m.vertices, m.faces, tolerance=m.extent * 1e-6)
    ids = components(Mesh(w.vertices, w.faces))
    count = np.bincount(ids)
    if surface.scene is not None and surface._sign_topology[1]:
        wn = surface.inside(w.vertices).astype(float)
    else:
        wn = surface.winding(w.vertices)
    mean, frac = (np.bincount(ids, weights=x) / count for x in (wn, wn > 0.5))
    return [
        {
            "component": i,
            "mean_winding": float(z),
            "fraction_inside": float(f),
            "swallowed": bool(z > 0.5 or f > 0.5),
        }
        for i, (z, f) in enumerate(zip(mean, frac))
    ]


def containment(inner, outer):
    return _contain(Surface.cached(_used(inner)), _used(outer))


def layer_stack(layers, *, reference_body=None, body_culled=False, perturb_ratio=1e-8):
    """Measure all unordered pairs in inner-to-outer insertion order."""
    if body_culled and reference_body is None:
        raise ValueError("QA of a culled display requires the unculled reference body")
    meshes = {k: _used(m) for k, m in layers.items()}
    if not meshes:
        raise ValueError("missing base layer")
    if reference_body is not None:
        meshes[next(iter(meshes))] = _used(reference_body)
    surfaces = {k: Surface.cached(m) for k, m in meshes.items()}
    rows, depths, swallowed = [], [], set()
    for a, b in combinations(meshes, 2):
        inner, outer = meshes[a], meshes[b]
        surface = surfaces[a]
        raw = count_crossings(inner, outer)
        delta = (
            max(inner.extent, outer.extent) * perturb_ratio * unit([1.0, np.sqrt(2), np.sqrt(3)])
        )
        pert = (
            count_crossings(inner, outer.with_vertices(outer.vertices + delta))
            if perturb_ratio
            else raw
        )
        inside = surface.inside(outer.vertices)
        p = outer.vertices[inside]
        d = np.linalg.norm(p - surface.closest(p).points, axis=1) * 1000 if len(p) else np.empty(0)
        d = d[d > 0]
        parts = _contain(surface, outer)
        swallowed.update((b, c["component"]) for c in parts if c["swallowed"])
        depths.append(d)
        rows.append(
            {
                "inner": a,
                "outer": b,
                "raw_crossings": raw,
                "perturbed_crossings": pert,
                "penetrating_vertices": len(d),
                "p99_penetration_mm": _pct(d, 99),
                "containment": parts,
            }
        )
    d = np.concatenate(depths) if depths else []
    raw = sum(r["raw_crossings"] for r in rows)
    return {
        "raw_crossings": raw,
        "perturbed_crossings": sum(r["perturbed_crossings"] for r in rows),
        "p99_penetration_mm": _pct(d, 99),
        "penetrating_vertices": len(d),
        "swallowed_components": len(swallowed),
        "pairs": rows,
        "zero_crossings_at_sample": bool(rows) and raw == 0,
        "clear_at_sample": bool(rows) and raw == 0 and not swallowed and not len(d),
    }


def _pose_flips(mesh, current, palette):
    f = mesh.faces
    na = face_normals(mesh.vertices, f, normalize=False)
    nb = face_normals(current.vertices, f, normalize=False)
    if mesh.skin is not None:
        linear = np.einsum("nk,nkij->nij", mesh.skin.values, palette[mesh.skin.joints, :3, :3])
        cols = linear.transpose(2, 0, 1)
        cofactor = np.stack(
            (np.cross(cols[1], cols[2]), np.cross(cols[2], cols[0]), np.cross(cols[0], cols[1])),
            axis=2,
        )
        na = np.einsum("nij,nj->ni", cofactor[f].mean(axis=1), na)
    return int((np.einsum("ni,ni->n", na, nb) < 0).sum())


def pose_stress(layers, palettes, *, raw_seams=None):
    """Audit supplied LBS samples only. This does not certify continuous motion."""
    groups = {k: (m,) if isinstance(m, Mesh) else tuple(m) for k, m in layers.items()}

    def geometry(meshes):
        return join_meshes([Mesh(m.vertices, m.faces) for m in meshes])

    raw = {k: geometry(ms) for k, ms in groups.items()}
    raw.update(raw_seams or {})
    rows = []
    for i, palette in enumerate(palettes):
        blocks = {k: [evaluate(m, palette) for m in ms] for k, ms in groups.items()}
        posed = {k: geometry(ms) for k, ms in blocks.items()}
        row = layer_stack(posed)
        row["sample"] = i
        row["inverted_faces"] = sum(
            _pose_flips(m, p, palette) for k, ms in groups.items() for m, p in zip(ms, blocks[k])
        )
        row["max_seam_tear_mm"] = max(seam_tear(raw[k], posed[k]) for k in groups)
        rows.append(row)
    return {
        "poses": rows,
        "pose_count": len(rows),
        "worst_sample": max(
            rows,
            key=lambda r: (
                r["raw_crossings"],
                r["swallowed_components"],
                r["p99_penetration_mm"],
                r["max_seam_tear_mm"],
            ),
        )["sample"]
        if rows
        else None,
        "worst_seam_tear_mm": max((r["max_seam_tear_mm"] for r in rows), default=None),
        "worst_inverted_faces": max((r["inverted_faces"] for r in rows), default=None),
        "worst_raw_crossings": max((r["raw_crossings"] for r in rows), default=None),
        "worst_p99_penetration_mm": max((r["p99_penetration_mm"] for r in rows), default=None),
        "all_samples_clear": bool(rows) and all(r["clear_at_sample"] for r in rows),
    }
