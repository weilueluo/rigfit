"""Reusable closest-triangle, oriented distance and first-hit ray queries."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .topology import face_normals
from .types import Mesh
from .winding import FastWindingNumber, exact_winding_number

__all__ = ["Closest", "Surface"]


@dataclass(frozen=True, slots=True)
class Closest:
    points: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    barycentric: np.ndarray


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _nearest(tri, q):
    a, b, c = tri.transpose(1, 0, 2)
    ab, ac, aq = b - a, c - a, q - a
    normal = np.cross(ab, ac)
    den = _dot(normal, normal)
    v = _dot(np.cross(aq, ac), normal) / np.where(den, den, 1)
    w = _dot(np.cross(ab, aq), normal) / np.where(den, den, 1)
    bary = np.column_stack((1 - v - w, v, w))
    best = np.where(
        (den != 0) & (bary.min(1) >= 0),
        np.linalg.norm(q - (a + v[:, None] * ab + w[:, None] * ac), axis=1),
        np.inf,
    )
    for i, j in ((0, 1), (1, 2), (2, 0)):
        d = tri[:, j] - tri[:, i]
        dd = _dot(d, d)
        t = np.clip(_dot(q - tri[:, i], d) / np.where(dd, dd, 1), 0, 1)
        dist = np.linalg.norm(q - tri[:, i] - t[:, None] * d, axis=1)
        keep = dist < best
        bary[keep] = 0
        bary[keep, i], bary[keep, j] = 1 - t[keep], t[keep]
        best[keep] = dist[keep]
    return best, bary


class Surface:
    """CPU Open3D scene, or an exact triangle shortlist when Open3D is absent."""

    def __init__(self, mesh: Mesh, *, backend="auto"):
        if not len(mesh.faces):
            raise ValueError("surface needs triangles")
        self.mesh = mesh
        self.bounds = mesh.vertices.min(0), mesh.vertices.max(0)
        self.origin = (self.bounds[0] + self.bounds[1]) / 2
        self.scale = mesh.extent or 1.0
        self.xyz = (mesh.vertices - self.origin) / self.scale
        self.tri = self.xyz[mesh.faces]
        self.normals = face_normals(self.xyz, mesh.faces)
        self.scene = None
        if backend not in ("auto", "open3d", "scipy"):
            raise ValueError(f"unknown surface backend: {backend}")
        if backend != "scipy":
            try:
                import open3d as o3d
            except ImportError:
                if backend == "open3d":
                    raise
            else:
                self.tensor = o3d.core.Tensor
                self.scene = o3d.t.geometry.RaycastingScene(nthreads=1)
                self.scene.add_triangles(
                    self.tensor(self.xyz.astype("float32")),
                    self.tensor(mesh.faces.astype("uint32")),
                )

    @cached_property
    def winding(self):
        return FastWindingNumber(self.mesh.vertices, self.mesh.faces)

    @cached_property
    def _sign_topology(self):
        # UV and material splits are not boundaries. Do not repair holes or
        # merge merely nearby sheets when deciding whether parity is admissible.
        _, inv = np.unique(self.xyz, axis=0, return_inverse=True)
        f = inv.reshape(-1)[self.mesh.faces]
        a = f.ravel().astype(np.int64)
        b = f[:, [1, 2, 0]].ravel().astype(np.int64)
        n = int(f.max()) + 1
        keys, inverse, counts = np.unique(
            np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True, return_counts=True
        )
        oriented = np.bincount(inverse, np.sign(b - a))
        closed = bool((oriented == 0).all() and (counts != 1).all())
        manifold = closed and (counts == 2).all()
        parity = False
        if manifold:
            i, j = np.divmod(keys, n)
            g = sparse.csr_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n))
            _, labels = connected_components(g, directed=False)
            a, b, c = self.tri.transpose(1, 0, 2)
            parity = len(np.unique(labels[f[:, 0]])) == 1 and _dot(a, np.cross(b, c)).sum() > 0
        exceptional = (counts[inverse] > 2).reshape(-1, 3).any(1)
        return closed, parity, exceptional

    @property
    def is_watertight(self):
        """Whether the oriented triangle chain has zero boundary, after exact split welding."""
        return self._sign_topology[0]

    def inside(self, points):
        """Positive oriented degree, not even/odd occupancy in nested or reversed solids."""
        p = np.asarray(points, float).reshape(-1, 3)
        if not len(p):
            return np.empty(0, bool)
        if not np.isfinite(p).all():
            raise ValueError("nonfinite inside query")
        if self.scene is None or not self.is_watertight:
            return self.winding(p) > 0.5
        q = ((p - self.origin) / self.scale).astype("float32")
        if self._sign_topology[1]:
            return (
                self.scene.compute_occupancy(self.tensor(q), nthreads=1, nsamples=3).numpy() > 0.5
            )
        # A closed chain can have overlapping, inward, or nested components.
        # Sum signed crossings instead of losing multiplicity to ray parity.
        degree, check = self._closed_degree(q, [0.327311, -0.216837, 1.0])
        for direction in ([1.0, 0.371937, -0.246213], [-0.19813, 1.0, 0.49379]):
            if not len(check):
                break
            degree[check], again = self._closed_degree(q[check], direction)
            check = check[again]
        if len(check):
            # Do not build a whole-mesh hierarchy to resolve one exceptional
            # ray. Direct solid angles give the same oriented sign.
            if len(check) <= 8 and "winding" not in self.__dict__:
                degree[check] = exact_winding_number(
                    self.xyz, self.mesh.faces, (p[check] - self.origin) / self.scale
                )
            else:
                degree[check] = self.winding(p[check])
        return degree > 0.5

    def _closed_degree(self, q, direction):
        direction = np.asarray(direction, dtype="float32")
        rays = np.column_stack((q, np.broadcast_to(direction, q.shape)))
        hits = self.scene.list_intersections(self.tensor(rays), nthreads=1)
        ids = hits["ray_ids"].numpy().astype(int)
        faces = hits["primitive_ids"].numpy().astype(int)
        cosine = self.normals[faces] @ direction
        degree = np.bincount(ids, np.sign(cosine), minlength=len(q))
        u, v = hits["primitive_uvs"].numpy().T
        eps = 8 * np.finfo(np.float32).eps
        uncertain = (
            (np.minimum(np.minimum(u, v), 1 - u - v) <= eps)
            | (abs(cosine) <= eps)
            | self._sign_topology[2][faces]
        )
        return degree, np.unique(ids[uncertain])

    @cached_property
    def _index(self):
        c = self.tri.mean(1)
        return cKDTree(c), np.linalg.norm(self.tri - c[:, None], axis=2).max()

    def closest(self, points) -> Closest:
        q = (np.asarray(points, float).reshape(-1, 3) - self.origin) / self.scale
        if not np.isfinite(q).all():
            raise ValueError("nonfinite closest point query")
        if self.scene is not None and len(q):
            hit = self.scene.compute_closest_points(self.tensor(q.astype("float32")), nthreads=1)
            ids = hit["primitive_ids"].numpy().astype(int)
            uv = hit["primitive_uvs"].numpy().astype(float)
            bary = np.column_stack((1 - uv.sum(1), uv))
            invalid = (ids >= len(self.tri)) | ~np.isfinite(bary).all(1)
            if invalid.any():
                ids[invalid], bary[invalid] = self._scipy_closest(q[invalid])
        else:
            ids, bary = self._scipy_closest(q)
        xyz = np.einsum("ni,nij->nj", bary, self.mesh.vertices[self.mesh.faces[ids]])
        return Closest(xyz, self.normals[ids], ids, bary)

    def _scipy_closest(self, q):
        tree, radius = self._index
        upper = tree.query(q)[0]
        ids = np.empty(len(q), dtype=int)
        bary = np.empty((len(q), 3))
        for i, point in enumerate(q):
            candidates = tree.query_ball_point(point, np.nextafter(upper[i] + radius, np.inf))
            d, b = _nearest(self.tri[candidates], point)
            k = d.argmin()
            ids[i], bary[i] = candidates[k], b[k]
        return ids, bary

    def closest_incident(self, points, owners) -> Closest:
        """Nearest triangle in each owning vertex's star; preserve material-sheet identity."""
        p = np.asarray(points, float).reshape(-1, 3)
        owners = np.asarray(owners, int)
        if owners.shape != (len(p),) or np.any(owners < 0) or np.any(owners >= len(self.xyz)):
            raise ValueError("one valid material vertex is required per query")
        f = self.mesh.faces
        incident = sparse.csr_matrix(
            (np.ones(f.size, bool), (f.ravel(), np.repeat(np.arange(len(f)), 3))),
            shape=(len(self.xyz), len(f)),
        )
        starts = incident.indptr[owners]
        counts = incident.indptr[owners + 1] - starts
        if not counts.all():
            raise ValueError("material vertex has no incident triangle")
        q = (p - self.origin) / self.scale
        ids, bary = np.empty(len(p), int), np.empty((len(p), 3))
        for i in range(0, len(p), 8192):
            n = counts[i : i + 8192]
            row = np.repeat(np.arange(len(n)), n)
            ptr = np.r_[0, np.cumsum(n)]
            fi = incident.indices[np.arange(ptr[-1]) + (starts[i : i + len(n)] - ptr[:-1])[row]]
            dist, weights = _nearest(self.tri[fi], q[i + row])
            best = np.minimum.reduceat(dist, ptr[:-1])
            j = np.minimum.reduceat(
                np.where(dist == best[row], np.arange(len(fi)), len(fi)), ptr[:-1]
            )
            ids[i : i + len(n)], bary[i : i + len(n)] = fi[j], weights[j]
        xyz = np.einsum("ni,nij->nj", bary, self.mesh.vertices[f[ids]])
        return Closest(xyz, self.normals[ids], ids, bary)

    def signed_distance(self, points, *, closest=None, tolerance=0.0):
        """Negative iff oriented winding exceeds 1/2, including nested shells."""
        p = np.asarray(points, float).reshape(-1, 3)
        hit = self.closest(p) if closest is None else closest
        d = np.linalg.norm(p - hit.points, axis=1)
        precision = 4 * np.finfo(np.float32).eps if self.scene is not None else 1e-12
        off = d > max(self.scale * precision, tolerance)
        d[~off] = 0
        d[off] *= np.where(self.inside(p[off]), -1.0, 1.0)
        return d

    def rays(self, origins, directions):
        """Return first nonnegative ray parameters; misses have value +inf."""
        return self.raycast(origins, directions)[0]

    def raycast(self, origins, directions):
        """Return first-hit parameters and triangle indices. Misses have face index -1."""
        o = (np.asarray(origins, float).reshape(-1, 3) - self.origin) / self.scale
        d = np.broadcast_to(np.asarray(directions, float), o.shape)
        if not np.isfinite(o).all() or not np.isfinite(d).all() or np.any(~d.any(1)):
            raise ValueError("rays require finite origins and nonzero directions")
        if self.scene is not None and len(o):
            rays = self.tensor(np.column_stack((o, d)).astype("float32"))
            hit = self.scene.cast_rays(rays, nthreads=1)
            t = hit["t_hit"].numpy().astype(float) * self.scale
            return t, np.where(np.isfinite(t), hit["primitive_ids"].numpy().astype(np.int64), -1)
        a, b, c = self.tri.transpose(1, 0, 2)
        ab, ac = b - a, c - a
        out = np.full(len(o), np.inf)
        faces = np.full(len(o), -1, int)
        for i, (p, r) in enumerate(zip(o, d)):
            h = np.cross(r, ac)
            det = _dot(ab, h)
            den = np.where(det != 0, det, 1)
            q = np.cross(p - a, ab)
            u, v, t = _dot(p - a, h) / den, q @ r / den, _dot(ac, q) / den
            ok = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
            if ok.any():
                k = np.where(ok, t, np.inf).argmin()
                out[i], faces[i] = t[k] * self.scale, k
        return out, faces
