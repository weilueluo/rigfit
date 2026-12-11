"""Closed-set intersections on binary64 coordinates, with exact dyadic fallback."""

import os

import numpy as np
from scipy.spatial import cKDTree

from .topology import edges
from .types import Mesh

_IPCTK_THREADS = min(4, max(1, os.cpu_count() or 1))
_ipctk_configured = False

__all__ = [
    "coplanar_intersection",
    "count_crossings",
    "crossing_pairs",
    "edge_triangle_intersection",
    "orient3d",
]


def _integer_points(points):
    ratios = [float(x).as_integer_ratio() for x in np.ravel(points)]
    den = max(d for _, d in ratios)
    a = [n * (den // d) for n, d in ratios]
    return [tuple(a[i : i + 3]) for i in range(0, len(a), 3)]


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def orient3d(a, b, c, d):
    """Return sign(det(a-d, b-d, c-d)); supports broadcast batches."""
    data = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (a, b, c, d)))
    if data[0].shape[-1:] != (3,) or not all(np.isfinite(p).all() for p in data):
        raise ValueError("orient3d expects finite 3D points")
    a, b, c, d = (p.reshape(-1, 3) for p in data)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        x, y, z = (p - d for p in (a, b, c))
        u, v = y[:, [1, 2, 0]], z[:, [2, 0, 1]]
        w, h = y[:, [2, 0, 1]], z[:, [1, 2, 0]]
        p, q = u * v, w * h
        det = (x * (p - q)).sum(axis=1)
        bound = (abs(x) * (abs(p) + abs(q))).sum(axis=1)
        safe = (
            np.isfinite(bound) & (bound >= 1e-290) & (abs(det) > 16 * np.finfo(float).eps * bound)
        )
        tiny = np.any(
            ((abs(p) < 1e-290) & (u != 0) & (v != 0)) | ((abs(q) < 1e-290) & (w != 0) & (h != 0)),
            axis=1,
        )
    out = np.where(det > 0, 1, -1).astype(np.int8)
    for i in np.flatnonzero(~safe | tiny):
        s, t, u, v = _integer_points((a[i], b[i], c[i], d[i]))
        value = _dot(_sub(s, v), _cross(_sub(t, v), _sub(u, v)))
        out[i] = (value > 0) - (value < 0)
    return out.reshape(data[0].shape[:-1])


def _o2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _overlap(a, b, c, d):
    return all(
        max(min(x, y), min(u, v)) <= min(max(x, y), max(u, v)) for x, y, u, v in zip(a, b, c, d)
    )


def _seg2(a, b, c, d):
    return (
        _overlap(a, b, c, d)
        and _o2(a, b, c) * _o2(a, b, d) <= 0
        and _o2(c, d, a) * _o2(c, d, b) <= 0
    )


def _project(points, normal):
    k = max(range(3), key=lambda i: abs(normal[i]))
    return [p[:k] + p[k + 1 :] for p in points]


def _seg3(a, b, c, d):
    if not _overlap(a, b, c, d):
        return False
    ab, cd, ac = _sub(b, a), _sub(d, c), _sub(c, a)
    n = _cross(ab, cd)
    if any(n):
        return _dot(ac, n) == 0 and _seg2(*_project((a, b, c, d), n))
    return not any(_cross(ac, ab)) and not any(_cross(ac, cd))


def coplanar_intersection(edge, triangle):
    """Test a coplanar segment against a triangle, including collinear triangles."""
    p, q, a, b, c = _integer_points((*edge, *triangle))
    normal = _cross(_sub(b, a), _sub(c, a))
    if not any(normal):
        return any(_seg3(p, q, x, y) for x, y in ((a, b), (b, c), (c, a)))
    p, q, a, b, c = _project((p, q, a, b, c), normal)

    def inside(t):
        s = [_o2(a, b, t), _o2(b, c, t), _o2(c, a, t)]
        return min(s) >= 0 or max(s) <= 0

    return inside(p) or inside(q) or any(_seg2(p, q, x, y) for x, y in ((a, b), (b, c), (c, a)))


def edge_triangle_intersection(edge, triangle):
    """Return closed-set intersections for corresponding segment/triangle batches."""
    e, t = np.asarray(edge, float), np.asarray(triangle, float)
    shape = np.broadcast_shapes(e.shape[:-2], t.shape[:-2])
    e = np.broadcast_to(e, (*shape, 2, 3)).reshape(-1, 2, 3)
    t = np.broadcast_to(t, (*shape, 3, 3)).reshape(-1, 3, 3)
    p, q = e.transpose(1, 0, 2)
    a, b, c = t.transpose(1, 0, 2)
    s, u = orient3d(a, b, c, p), orient3d(a, b, c, q)
    both = (s == 0) & (u == 0)
    hit = np.zeros(len(e), bool)
    for i in np.flatnonzero(both):
        hit[i] = coplanar_intersection(e[i], t[i])
    mask = (s * u <= 0) & ~both
    if mask.any():
        p, q, a, b, c = (x[mask] for x in (p, q, a, b, c))
        side = np.array([orient3d(p, q, a, b), orient3d(p, q, b, c), orient3d(p, q, c, a)])
        hit[mask] = (side.min(0) >= 0) | (side.max(0) <= 0)
    return hit.reshape(shape)


def _box_pairs(segments, triangles):
    """Conservative Chebyshev balls, bucketed by size so one long triangle cannot flood a query."""
    el, eh = segments.min(1), segments.max(1)
    fl, fh = triangles.min(1), triangles.max(1)

    def boxes(lo, hi):
        centers = 0.5 * lo + 0.5 * hi
        radii = np.maximum(centers - lo, hi - centers).max(1)
        return centers, np.nextafter(radii, np.inf)

    ec, er = boxes(el, eh)
    fc, fr = boxes(fl, fh)
    exponents = np.frexp(fr)[1]
    for level in np.unique(exponents):
        face = np.flatnonzero(exponents == level)
        tree = cKDTree(fc[face])
        extra = fr[face].max()
        for start in range(0, len(el), 256):
            batch = slice(start, start + 256)
            matches = tree.query_ball_point(
                ec[batch], np.nextafter(er[batch] + extra, np.inf), p=np.inf
            )
            lengths = np.fromiter(map(len, matches), int)
            if lengths.sum():
                fi = face[np.concatenate(matches).astype(int)]
                ei = np.repeat(start + np.arange(len(matches)), lengths)
                ok = ((fl[fi] <= eh[ei]) & (el[ei] <= fh[fi])).all(1)
                if ok.any():
                    yield ei[ok], fi[ok]


def _candidates(v, e, w, f):
    global _ipctk_configured
    try:
        import ipctk
    except ImportError:
        yield from _box_pairs(v[e], w[f])
    else:
        if not _ipctk_configured:
            ipctk.set_num_threads(_IPCTK_THREADS)
            _ipctk_configured = True
        tree = ipctk.LBVH()
        tree.build(np.vstack((v, w)), e, f + len(v))
        pairs = tree.detect_edge_face_candidates()
        if not pairs:
            return
        ei = np.fromiter((c.edge_id for c in pairs), dtype=np.int64, count=len(pairs))
        fi = np.fromiter((c.face_id for c in pairs), dtype=np.int64, count=len(pairs))
        order = np.lexsort((fi, ei))
        ei, fi = ei[order], fi[order]
        for i in range(0, len(ei), 8192):
            yield ei[i : i + 8192], fi[i : i + 8192]


def crossing_pairs(a: Mesh, source_edges, b: Mesh):
    """Yield matching edge and opposite face indices, one direction, including touches."""
    if not len(source_edges) or not len(b.faces):
        return
    v, e, w, f = a.vertices, source_edges, b.vertices, b.faces
    v_lo, v_hi = v.min(0), v.max(0)
    w_lo, w_hi = w.min(0), w.max(0)
    if (v_hi < w_lo).any() or (w_hi < v_lo).any():
        return
    ev, fv = v[e], w[f]
    el, eh, fl, fh = ev.min(1), ev.max(1), fv.min(1), fv.max(1)
    ee = np.flatnonzero(((el <= fh.max(0)) & (eh >= fl.min(0))).all(1))
    ff = np.flatnonzero(((fl <= eh.max(0)) & (fh >= el.min(0))).all(1))
    if not len(ee) or not len(ff):
        return
    e, f = e[ee], f[ff]
    # A localized contact patch should not build a BVH over the whole scene.
    if e.size < len(v):
        ids, inv = np.unique(e, return_inverse=True)
        v, e = v[ids], inv.reshape(-1, 2)
    if f.size < len(w):
        ids, inv = np.unique(f, return_inverse=True)
        w, f = w[ids], inv.reshape(-1, 3)
    for ei, fi in _candidates(v, e, w, f):
        ei, fi = ee[ei], ff[fi]
        hit = edge_triangle_intersection(a.vertices[source_edges[ei]], b.vertices[b.faces[fi]])
        if hit.any():
            yield ei[hit], fi[hit]


def count_crossings(a: Mesh, b: Mesh) -> int:
    """Count indexed edge/opposite-face pairs in both directions. Touch counts."""
    return sum(
        len(ei)
        for source, target in ((a, b), (b, a))
        for ei, _ in crossing_pairs(source, edges(source.faces), target)
    )
