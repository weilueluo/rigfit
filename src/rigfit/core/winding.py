"""Oriented generalized winding numbers. All computation is NumPy/SciPy float64."""

import numpy as np
from scipy.ndimage import convolve1d, map_coordinates
from scipy.spatial import cKDTree

from .types import _indices

__all__ = ["FastWindingNumber", "exact_winding_number"]

_FOUR_PI = 4 * np.pi


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _angles(t, q):
    """Van Oosterom & Strackee (1983), in turns; broadcast triangle/query axes."""
    a, b, c = (t[..., i, :] - q for i in range(3))
    la, lb, lc = (np.sqrt(_dot(x, x)) for x in (a, b, c))
    # Use the actual edges for the determinant (important for distant queries).
    num = _dot(a, np.cross(t[..., 1, :] - t[..., 0, :], t[..., 2, :] - t[..., 0, :]))
    den = la * lb * lc + _dot(a, b) * lc + _dot(b, c) * la + _dot(c, a) * lb
    return np.where(num != 0, np.arctan2(num, den) / (2 * np.pi), 0.0)


def _direct(tri, q):
    value = np.zeros(len(q))
    for j in range(0, len(tri), 4096):
        tile = tri[j : j + 4096]
        batch = max(1, 32768 // len(tile))
        for i in range(0, len(q), batch):
            value[i : i + batch] += _angles(tile, q[i : i + batch, None]).sum(axis=1)
    return value


def exact_winding_number(v, f, points):
    """Independent of acceleration structures; direct sum of all triangle solid angles."""
    v, f = _surface(v, f)
    points = np.asarray(points, float).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError("nonfinite winding query")
    return _direct(v[f], points)


def _surface(v, f):
    v = np.asarray(v, float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("expected finite (n, 3) winding vertices")
    return v, _indices(f, 3, len(v))


class _DipoleTree:
    """Barill et al. Taylor expansion of the oriented area kernel on a centroid BVH."""

    def __init__(self, tri, beta):
        self.tri, self.beta = tri, beta
        centers = tri.mean(axis=1)
        normals = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / _FOUR_PI
        area = np.linalg.norm(normals, axis=1)
        tree = cKDTree(centers, leafsize=8, compact_nodes=True)

        def build(node):
            ix = node.indices
            area_sum = area[ix].sum()
            center = (
                np.average(centers[ix], axis=0, weights=area[ix])
                if area_sum
                else centers[ix].mean(0)
            )
            delta = tri[ix] - center
            radius = np.sqrt(_dot(delta, delta).max())
            m0 = normals[ix].sum(axis=0)
            m1 = normals[ix].T @ (centers[ix] - center)
            children = () if node.split_dim < 0 else (build(node.lesser), build(node.greater))
            return center, radius, m0, m1, ix, children

        self.root = build(tree.tree)
        self.area = area.sum()

    def __call__(self, q, tol=0.00025):
        out = np.zeros(len(q))

        def visit(node, ids):
            c, rad, normal, moment, faces, children = node
            r = c - q[ids]
            d2 = _dot(r, r)
            # Hessian remainder bound for n·r/|r|³, distributed by unsigned
            # area. beta is the geometric opening criterion, not an error bound.
            safe = max(self.beta * rad, rad + (12 * self.area * rad**2 / tol) ** 0.25)
            far = d2 > safe * safe
            if far.any():
                x, inv2 = r[far], 1 / d2[far]
                out[ids[far]] += (
                    inv2
                    * np.sqrt(inv2)
                    * (x @ normal + np.trace(moment) - 3 * _dot(x @ moment, x) * inv2)
                )
            near = ids[~far]
            if len(near):
                if children:
                    for child in children:
                        visit(child, near)
                else:
                    out[near] += _direct(self.tri[faces], q[near])

        visit(self.root, np.arange(len(q)))
        return out


def _boundary_caps(f, n):
    """Triangulate the oriented boundary 1-chain, including edge multiplicity."""
    a, b = f.ravel().astype(np.int64), f[:, [1, 2, 0]].ravel().astype(np.int64)
    keys, ids = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True)
    mult = np.bincount(ids, np.sign(b - a)).astype(int)
    keys, mult = keys[mult != 0], mult[mult != 0]
    outgoing = {}
    boundary = []
    for key, m in zip(keys.tolist(), mult.tolist()):
        i, j = divmod(key, n)
        if m < 0:
            i, j = j, i
        outgoing.setdefault(i, []).extend([j] * abs(m))
        boundary.extend([(i, j)] * abs(m))
    result = []
    while outgoing:
        start = i = next(iter(outgoing))
        loop = []
        while True:
            loop.append(i)
            old, i = i, outgoing[i].pop()
            if not outgoing[old]:
                del outgoing[old]
            if i == start:
                break
        ring = np.asarray(loop, dtype=np.int32)
        # A balanced triangulation keeps most correction triangles small.
        while len(ring) > 2:
            last = (len(ring) - 1) // 2 * 2
            result.append(np.column_stack((ring[:last:2], ring[1:last:2], ring[2 : last + 1 : 2])))
            ring = np.r_[ring[::2], ring[-1:]] if len(ring) % 2 == 0 else ring[::2]
    caps = np.concatenate(result) if result else np.empty((0, 3), dtype=np.int32)
    return caps, np.array(boundary, dtype=np.int32).reshape(-1, 2)


def _shear(v):
    return np.column_stack((v[:, 0] + 0.312731 * v[:, 2], v[:, 1] - 0.187193 * v[:, 2], v[:, 2]))


class _Degree:
    """Exact integer part of solid angle on a *closed oriented chain*, not parity.

    Count signed upward intersections with multiplicity; opposite faces cancel
    and nested outward sheets can have degree 2. A 2D spatial index batches rays.
    """

    def __init__(self, v, f):
        t = _shear(v)[f]
        a = t[:, 0]
        b, c = t[:, 1] - a, t[:, 2] - a
        det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        keep = det != 0
        a, b, c, t, det = (x[keep] for x in (a, b, c, t, det))
        self.a = a
        if not len(t):
            return
        self.sign = np.sign(det)
        self.bx, self.by = c[:, 1] / det, -c[:, 0] / det
        self.cx, self.cy = -b[:, 1] / det, b[:, 0] / det
        self.bz, self.cz = b[:, 2], c[:, 2]
        self.origin = t[:, :, :2].min(axis=(0, 1))
        self.span = np.maximum(t[:, :, :2].max(axis=(0, 1)) - self.origin, 1e-300)
        self.n = min(512, max(4, int(2 * np.sqrt(len(t)))))
        while True:
            lo, hi = (self._cell(op(t[:, :, :2], axis=1)) for op in (np.min, np.max))
            w, h = (hi - lo + 1).T
            count = w * h
            if count.sum() <= max(32 * len(t), 4096) or self.n <= 4:
                break
            self.n //= 2
        faces = np.repeat(np.arange(len(t), dtype=np.int32), count)
        offset = np.arange(len(faces)) - np.repeat(np.cumsum(count) - count, count)
        bins = lo[faces, 0] + offset % w[faces] + self.n * (lo[faces, 1] + offset // w[faces])
        self.faces = faces[np.argsort(bins, kind="stable")]
        self.starts = np.r_[0, np.cumsum(np.bincount(bins, minlength=self.n**2))]

    def _cell(self, xy):
        return np.clip(((xy - self.origin) * (self.n / self.span)).astype(np.int64), 0, self.n - 1)

    def __call__(self, points, *, both=False):
        out = np.zeros(len(points))
        total = np.zeros(len(points)) if both else None
        if not len(points) or not len(self.a):
            return (out, total) if both else out
        q = _shear(points)
        ids = np.flatnonzero(
            ((q[:, :2] >= self.origin) & (q[:, :2] <= self.origin + self.span)).all(axis=1)
        )
        ix, iy = self._cell(q[ids, :2]).T
        cell = iy * self.n + ix
        cumulative = np.r_[0, np.cumsum(self.starts[cell + 1] - self.starts[cell])]
        batch = 0
        while batch < len(ids):
            # Also bound memory for coincident sheets filling the same column.
            stop = min(
                batch + 8192,
                max(
                    batch + 1,
                    np.searchsorted(cumulative, cumulative[batch] + 262144, side="right") - 1,
                ),
            )
            ii, bins = ids[batch:stop], cell[batch:stop]
            batch = stop
            start = self.starts[bins]
            size = self.starts[bins + 1] - start
            ray = np.repeat(np.arange(len(ii)), size)
            fi = self.faces[np.arange(len(ray)) + np.repeat(start - np.cumsum(size) + size, size)]
            xyz = q[ii[ray]] - self.a[fi]
            u = xyz[:, 0] * self.bx[fi] + xyz[:, 1] * self.by[fi]
            w = xyz[:, 0] * self.cx[fi] + xyz[:, 1] * self.cy[fi]
            dz = u * self.bz[fi] + w * self.cz[fi] - xyz[:, 2]
            inside = (u >= 0) & (w >= 0) & (u + w <= 1)
            hits = inside & (dz > 0)
            out[ii] = np.bincount(ray[hits], self.sign[fi[hits]], minlength=len(ii))
            if both:
                total[ii] = np.bincount(ray[inside], self.sign[fi[inside]], minlength=len(ii))
            # Resolve rays through a shared edge/vertex and on-surface queries
            # with solid angles, not arbitrary double-count or epsilon jitter.
            eps = 2e-13
            edge = (
                (u >= -eps)
                & (w >= -eps)
                & (1 - u - w >= -eps)
                & ((abs(u) < eps) | (abs(w) < eps) | (abs(1 - u - w) < eps))
            )
            uncertain = (edge if both else (edge & (dz >= 0))) | (inside & (abs(dz) <= eps))
            out[ii[ray[uncertain]]] = np.nan
        return (out, total) if both else out


class _BoundaryField:
    """Local expansions of the *smooth* far-boundary field, never an occupancy grid.

    W(S) = oriented_hits(S) + W(cap) - oriented_hits(cap). The last two
    terms are smooth across cap interiors; only lines from the boundary to
    infinity are branch cuts. Two opposite charts avoid these lines. Near
    edges, or outside the chart, use triangle solid angles instead.
    """

    def __init__(self, v, f, boundary):
        self.degree = _Degree(v, f)
        direction = np.array([-0.312731, 0.187193, 1.0])
        direction /= np.linalg.norm(direction)
        right = np.cross([0, 1, 0], direction)
        right /= np.linalg.norm(right)
        self.basis = np.stack((right, np.cross(direction, right), direction), axis=1)
        sv = v @ self.basis
        used, edge_ids = np.unique(boundary, return_inverse=True)
        self.vertices = sv[used]
        self.a, self.b = edge_ids.reshape(-1, 2).T
        self.n, self.h = 64, 1.8 / 64
        self.lo = (sv.max(0) + sv.min(0)) / 2 - 0.9 + self.h * np.array([0.0371, -0.0227, 0.0153])
        shape = (self.n + 1,) * 3
        xy = self.lo[:2] + np.indices(shape[:2]).reshape(2, -1).T * self.h
        value = np.empty((len(xy), shape[2]))
        total = np.empty(len(xy))
        for i in range(0, len(xy), 256):
            x, y = (self.vertices[:, j, None] - xy[None, i : i + 256, j] for j in (0, 1))
            a, b = self.a, self.b
            cross = x[a] * y[b] - x[b] * y[a]
            dot = x[a] * x[b] + y[a] * y[b]
            rsq = x * x + y * y
            total[i : i + 256] = np.sum(
                ((y[a] <= 0) & (y[b] > 0) & (cross > 0)).astype(int)
                - ((y[b] <= 0) & (y[a] > 0) & (cross < 0)),
                axis=0,
            )
            for j in range(shape[2]):
                z = self.vertices[:, 2, None] - (self.lo[2] + j * self.h)
                h = np.sqrt(rsq + z * z) - z
                value[i : i + 256, j] = np.arctan2(-cross, h[a] * h[b] + dot).sum(axis=0) / (
                    2 * np.pi
                )

        def coefficients(vals):
            c = vals.reshape(shape)
            for axis in range(3):
                c = convolve1d(c, [-1 / 6, 4 / 3, -1 / 6], axis=axis, mode="nearest")
            return c

        self.fields = (coefficients(value), coefficients(value + total[:, None]))
        # Guard the entire interpolation stencil, not just its central ray.
        height_min = np.full((self.n, self.n), np.inf)
        height_max = np.full((self.n, self.n), -np.inf)
        # The gradient of solid angle is a boundary line integral. Near a
        # boundary do not interpolate at all (including across a tiny hole).
        err = np.full((self.n,) * 3, 0.0001)
        boundary_length = np.linalg.norm(sv[boundary[:, 1]] - sv[boundary[:, 0]], axis=1).sum()
        # grad W is the boundary Biot-Savart integral. Its third directional
        # derivative is bounded by 24 L/(4 pi d^5). The compact cubic weights
        # have norm <= 11/9 and fourth remainder <= 5/108. Including all three
        # axes gives a factor < 4.2. Reserve 1e-4 for all edges beyond cutoff.
        factor = 4.2 / (_FOUR_PI * self.h)
        cutoff = (factor * boundary_length / 0.0001) ** 0.2
        for edge in (sv[boundary] - self.lo) / self.h:
            low, high = edge.min(0), edge.max(0)

            def window(a, b):
                return tuple(
                    slice(max(0, int(np.floor(x))), min(self.n, max(0, int(np.floor(y)) + 1)))
                    for x, y in zip(a, b)
                )

            xy = window(low[:2] - 3, high[:2] + 3)
            height_min[xy] = np.minimum(height_min[xy], low[2] - 3)
            height_max[xy] = np.maximum(height_max[xy], high[2] + 3)
            box = window(low - cutoff - 3, high + cutoff + 3)
            delta = [
                np.maximum(
                    0,
                    np.maximum(
                        lo - np.arange(s.start, s.stop) - 3, np.arange(s.start, s.stop) - 2 - hi
                    ),
                )
                for s, lo, hi in zip(box, low, high)
            ]
            d2 = (
                delta[0][:, None, None] ** 2
                + delta[1][None, :, None] ** 2
                + delta[2][None, None, :] ** 2
            )
            err[box] += (
                factor * np.linalg.norm(edge[1] - edge[0]) * self.h / np.maximum(d2, 0.01) ** 2.5
            )
        self.near = err > 0.0008
        self.height_min, self.height_max = height_min, height_max

    def _exact_chart(self, q, pole):
        # Van Oosterom on each boundary edge completed to the point at
        # infinity in direction pole. Shared radial lengths are evaluated
        # just once per vertex. This equals W(cap) - signed_hits(cap).
        a, b = self.a, self.b
        out = np.zeros(len(q))
        for i in range(0, len(q), 256):
            x, y, z = (self.vertices[:, j, None] - q[None, i : i + 256, j] for j in range(3))
            h = np.sqrt(x * x + y * y + z * z) + pole[i : i + 256] * z
            num = pole[i : i + 256] * (x[a] * y[b] - x[b] * y[a])
            den = h[a] * h[b] + x[a] * x[b] + y[a] * y[b]
            out[i : i + 256] = np.arctan2(num, den).sum(axis=0) / (2 * np.pi)
        return out

    def __call__(self, q):
        winding, total = self.degree(q, both=True)
        xyz = q @ self.basis
        g = (xyz - self.lo) / self.h
        ix, iy, iz = np.clip(np.floor(g).astype(int), 0, self.n - 1).T
        ok = ((g >= 3) & (g < self.n - 3)).all(1) & ~self.near[ix, iy, iz]
        upper = ok & (g[:, 2] > self.height_max[ix, iy])
        lower = ok & ~upper & (g[:, 2] < self.height_min[ix, iy])
        for mask, field in zip((upper, lower), self.fields):
            winding[mask] += map_coordinates(field, g[mask].T, order=3, prefilter=False)
        winding[lower] -= total[lower]
        exact = ~(upper | lower)
        if exact.any():
            pole = np.where(xyz[exact, 2] > self.vertices[:, 2].mean(), -1.0, 1.0)
            winding[exact] += self._exact_chart(xyz[exact], pole) - np.where(
                pole > 0, total[exact], 0.0
            )
        return winding


class FastWindingNumber:
    """Reusable oriented FWN index; inputs/queries have the same world coordinate frame."""

    def __init__(self, v, f, beta=2.0):
        v, f = _surface(v, f)
        if not np.isfinite(beta) or beta < 1:
            raise ValueError("beta must be finite and >= 1")
        self.origin = v.min(axis=0)
        self.scale = np.ptp(v, axis=0).max() or 1.0
        v = (v - self.origin) / self.scale
        self.tri = v[f]
        self.degree = self.tree = self.local = None
        self._closed = self._alternate = None
        self.chart_args = None
        if len(f) <= 24:
            return
        arr = np.ascontiguousarray(v + 0.0, dtype=np.float64)
        _, first, inv = np.unique(
            arr.view(np.dtype((np.void, arr.shape[1] * arr.dtype.itemsize))).ravel(),
            return_index=True,
            return_inverse=True,
        )
        v = arr[first]
        f = inv.reshape(-1)[f]
        caps, boundary = _boundary_caps(f, len(v))
        if len(caps) < len(f) // 2:
            # W(S) = degree(S - cap) + W(cap). Exact algebraic cancellation
            # of interior solid angles is much faster than approximating smooth
            # tessellated bodies face-by-face. No manifold assumption.
            closed = np.vstack((f, caps[:, ::-1]))
            self.degree = _Degree(v, closed)
            self._closed = v, closed
            if len(caps):
                self.tree = _DipoleTree(v[caps], beta)
                if 16 <= len(caps) <= 512:
                    self.chart_args = v, f, boundary
        else:
            self.tree = _DipoleTree(self.tri, beta)

    def prepare(self):
        """Precompute reusable local expansions for high-throughput query batches."""
        if self.local is None and self.chart_args:
            self.local = _BoundaryField(*self.chart_args)
            self.chart_args = None
        return self

    def __call__(self, points):
        q = (np.asarray(points, float).reshape(-1, 3) - self.origin) / self.scale
        if not np.isfinite(q).all():
            raise ValueError("nonfinite winding query")
        if self.degree is None and self.tree is None:
            return _direct(self.tri, q)
        if len(q) >= 16000:
            self.prepare()
        if self.local:
            out = self.local(q)
        else:
            out = self.degree(q) if self.degree is not None else np.zeros(len(q))
            if self.tree is not None:
                out += self.tree(q)
        ambiguous = ~np.isfinite(out) | (abs(out - 0.5) <= (0.0008 if self.local else 0.00025))
        if self.degree is not None and ambiguous.any():
            # The correction near 1/2 only needs *boundary caps*, not every
            # triangle. Re-evaluate a degenerate projected ray in a second
            # right-handed chart without perturbing the query coordinates.
            ids = np.flatnonzero(ambiguous)
            degree = self.degree(q[ids])
            bad = ~np.isfinite(degree)
            if bad.any():
                if self._alternate is None:
                    vertices, closed = self._closed
                    self._alternate = _Degree(vertices[:, [1, 2, 0]], closed)
                degree[bad] = self._alternate(q[ids[bad]][:, [1, 2, 0]])
            good = np.isfinite(degree)
            use = ids[good]
            out[use] = degree[good]
            if self.tree is not None and len(use):
                out[use] += _direct(self.tree.tri, q[use])
            ambiguous[use] = False
        if ambiguous.any():
            out[ambiguous] = _direct(self.tri, q[ambiguous])
        return out
