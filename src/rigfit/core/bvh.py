"""Reusable closest-triangle, oriented distance and first-hit ray queries."""

import ctypes
import sys
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from threading import Lock

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .topology import face_normals
from .types import Mesh
from .winding import FastWindingNumber, exact_winding_number

__all__ = ["Closest", "Surface", "embree_segment_hits"]


def _disable_windows_ecoqos() -> None:
    """Opt out of Windows 11 EcoQoS background E-core throttling for compute CLI runs."""
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        class _PowerThrottling(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=False)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        k32.SetProcessInformation.restype = wintypes.BOOL
        state = _PowerThrottling(Version=1, ControlMask=1, StateMask=0)
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
    except Exception:
        pass


_disable_windows_ecoqos()
_O3D_THREADS = 0
_SURFACE_CACHE_MAX = 64
_surface_cache: OrderedDict[tuple[int, int, str], "Surface"] = OrderedDict()
_surface_cache_lock = Lock()


def _unique_rows_exact(xyz: np.ndarray) -> np.ndarray:
    """Bit-exact equivalent of np.unique(xyz, axis=0, return_inverse=True)[1]."""
    arr = np.ascontiguousarray(xyz + 0.0, dtype=np.float64)
    flat = arr.view(np.dtype((np.void, arr.shape[1] * arr.dtype.itemsize))).ravel()
    _, inv = np.unique(flat, return_inverse=True)
    return inv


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


class StaticAABBHash:
    """Exact conservative vectorized spatial hash for static triangle/edge AABBs."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo = lo
        self.hi = hi
        if not len(lo):
            self.g_lo = np.zeros(3)
            self.g_hi = np.zeros(3)
            self.h = 1.0
            self.dims = np.ones(3, dtype=np.int64)
            self.sy = self.sz = 1
            self.ids_s = self.uk = self.first = self.counts = self.big = np.empty(0, np.int64)
            self.slot = None
            return
        self.g_lo = lo.min(0)
        self.g_hi = hi.max(0)
        ext = (hi - lo).max(1)
        h = float(max(np.quantile(ext, 0.90), 1e-6)) * 1.25
        span = np.maximum(self.g_hi - self.g_lo, h)
        self.h = max(h, float(span.max()) / 10000.0)
        dims = np.ceil(span / self.h).astype(np.int64) + 2
        self.sy, self.sz = int(dims[1]), int(dims[2])
        self.dims = dims
        keys, ids, self.big = self._expand(lo, hi, clip=False)
        if len(keys):
            order = np.argsort(keys)
            self.ids_s = ids[order]
            self.uk, self.first, self.counts = np.unique(
                keys[order], return_index=True, return_counts=True
            )
            total_cells = int(dims[0]) * int(dims[1]) * int(dims[2])
            if total_cells <= 16_000_000:
                slot = np.full(total_cells, -1, dtype=np.int32)
                slot[self.uk] = np.arange(len(self.uk), dtype=np.int32)
                self.slot = slot
            else:
                self.slot = None
        else:
            self.ids_s = self.uk = self.first = self.counts = np.empty(0, np.int64)
            self.slot = None

    def _expand(self, lo_x: np.ndarray, hi_x: np.ndarray, *, clip: bool):
        c0 = np.floor((lo_x - self.g_lo) / self.h).astype(np.int64)
        c1 = np.floor((hi_x - self.g_lo) / self.h).astype(np.int64)
        if clip:
            c0 = np.clip(c0, 0, self.dims - 1)
            c1 = np.clip(c1, 0, self.dims - 1)
        cnt = c1 - c0 + 1
        vol = cnt[:, 0] * cnt[:, 1] * cnt[:, 2]
        big = vol > 64
        small_idx = np.flatnonzero(~big)
        keys_list, ids_list = [], []
        sy, sz = self.sy, self.sz
        if len(small_idx):
            s0, sc = c0[small_idx], cnt[small_idx]
            v1 = (sc[:, 0] == 1) & (sc[:, 1] == 1) & (sc[:, 2] == 1)
            if v1.any():
                p = s0[v1]
                keys_list.append((p[:, 0] * sy + p[:, 1]) * sz + p[:, 2])
                ids_list.append(small_idx[v1])
            rest = np.flatnonzero(~v1)
            if len(rest):
                r_ids = small_idx[rest]
                r0, rc, rv = s0[rest], sc[rest], vol[r_ids]
                tot = int(rv.sum())
                rep = np.repeat(np.arange(len(rest)), rv)
                cum = np.cumsum(rv) - rv
                local = np.arange(tot, dtype=np.int64) - np.repeat(cum, rv)
                cyz = rc[:, 1] * rc[:, 2]
                dx = local // cyz[rep]
                rem = local - dx * cyz[rep]
                dy = rem // rc[rep, 2]
                dz = rem - dy * rc[rep, 2]
                keys_list.append(
                    ((r0[rep, 0] + dx) * sy + (r0[rep, 1] + dy)) * sz + (r0[rep, 2] + dz)
                )
                ids_list.append(r_ids[rep])
        keys = np.concatenate(keys_list) if keys_list else np.empty(0, np.int64)
        ids = np.concatenate(ids_list) if ids_list else np.empty(0, np.int64)
        return keys, ids, np.flatnonzero(big)

    def query(self, q_lo: np.ndarray, q_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not len(q_lo) or not len(self.lo):
            return np.empty(0, np.int64), np.empty(0, np.int64)
        qi = np.flatnonzero(((q_lo <= self.g_hi) & (q_hi >= self.g_lo)).all(1))
        if not len(qi):
            return np.empty(0, np.int64), np.empty(0, np.int64)
        qlo, qhi = q_lo[qi], q_hi[qi]
        ak, aid, abig = self._expand(qlo, qhi, clip=True)
        out_q, out_b = [], []
        if len(ak) and len(self.uk):
            if self.slot is not None:
                pos = self.slot[ak]
                valid = pos >= 0
            else:
                pos = np.searchsorted(self.uk, ak)
                valid = (pos < len(self.uk)) & (self.uk[np.minimum(pos, len(self.uk) - 1)] == ak)
            if valid.any():
                v_aid = aid[valid]
                v_pos = pos[valid]
                v_cnt = self.counts[v_pos]
                v_fst = self.first[v_pos]
                tot = int(v_cnt.sum())
                pq = np.repeat(v_aid, v_cnt)
                cum = np.cumsum(v_cnt) - v_cnt
                pb = self.ids_s[
                    np.arange(tot, dtype=np.int64)
                    - np.repeat(cum, v_cnt)
                    + np.repeat(v_fst, v_cnt)
                ]
                m = (qlo[pq, 0] <= self.hi[pb, 0]) & (qhi[pq, 0] >= self.lo[pb, 0])
                if m.any():
                    pq, pb = pq[m], pb[m]
                    m = (qlo[pq, 1] <= self.hi[pb, 1]) & (qhi[pq, 1] >= self.lo[pb, 1])
                    if m.any():
                        pq, pb = pq[m], pb[m]
                        m = (qlo[pq, 2] <= self.hi[pb, 2]) & (qhi[pq, 2] >= self.lo[pb, 2])
                        if m.any():
                            out_q.append(pq[m])
                            out_b.append(pb[m])
        for i in abig:
            m = ((qlo[i] <= self.hi) & (qhi[i] >= self.lo)).all(1)
            if m.any():
                j = np.flatnonzero(m)
                out_q.append(np.full(len(j), i, np.int64))
                out_b.append(j)
        if len(self.big):
            q_glo, q_ghi = qlo.min(0), qhi.max(0)
            b_cand = self.big[
                ((self.lo[self.big] <= q_ghi) & (self.hi[self.big] >= q_glo)).all(1)
            ]
            for j in b_cand:
                m = ((qlo <= self.hi[j]) & (qhi >= self.lo[j])).all(1)
                if m.any():
                    i = np.flatnonzero(m)
                    out_q.append(i)
                    out_b.append(np.full(len(i), j, np.int64))
        if not out_q:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        pq = np.concatenate(out_q)
        pb = np.concatenate(out_b)
        nb = len(self.lo)
        code = pq * nb + pb
        _, u = np.unique(code, return_index=True)
        return qi[pq[u]], pb[u]


def _ray_segment_hits(scene, tensor_cls, p0, p1, origin, scale, *, max_passes=32):
    """Find all (segment_idx, face_idx) intersections of segments (p0, p1) with an Embree scene."""
    if not len(p0):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    q0 = (p0 - origin) / scale
    q1 = (p1 - origin) / scale
    diff = q1 - q0
    seg_len = np.linalg.norm(diff, axis=1)
    valid = seg_len > 1e-12
    if not valid.any():
        return np.empty(0, np.int64), np.empty(0, np.int64)
    active = np.flatnonzero(valid)
    d = np.zeros_like(diff)
    d[valid] = diff[valid] / seg_len[valid, None]
    p0_f = q0.astype(np.float32)
    d_f = d.astype(np.float32)
    seg_len_f = seg_len.astype(np.float32)
    t_cur = np.zeros(len(p0), dtype=np.float32)
    step = np.maximum(1e-5 * seg_len_f, 1e-6).astype(np.float32)
    last_prim = np.full(len(p0), -1, dtype=np.int64)
    out_e, out_f = [], []
    for _ in range(max_passes):
        if not len(active):
            break
        rays = np.empty((len(active), 6), dtype=np.float32)
        rays[:, :3] = p0_f[active] + t_cur[active, None] * d_f[active]
        rays[:, 3:] = d_f[active]
        ans = scene.cast_rays(tensor_cls(rays), nthreads=_O3D_THREADS)
        t_hit = ans["t_hit"].numpy()
        prim = ans["primitive_ids"].numpy().astype(np.int64)
        rem = seg_len_f[active] - t_cur[active]
        hit = np.isfinite(t_hit) & (t_hit >= 0) & (t_hit <= rem + step[active])
        if not hit.any():
            break
        hit_act = active[hit]
        hit_prim = prim[hit]
        out_e.append(hit_act)
        out_f.append(hit_prim)
        same = hit_prim == last_prim[hit_act]
        advance = np.where(same, 4.0 * step[hit_act], step[hit_act])
        t_cur[hit_act] += np.maximum(t_hit[hit], 0.0) + advance
        last_prim[hit_act] = hit_prim
        active = hit_act[t_cur[hit_act] < seg_len_f[hit_act]]
    if not out_e:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    ei = np.concatenate(out_e)
    fi = np.concatenate(out_f)
    if len(out_e) > 1:
        order = np.lexsort((fi, ei))
        ei, fi = ei[order], fi[order]
        uniq = np.empty(len(ei), dtype=bool)
        uniq[0] = True
        uniq[1:] = (ei[1:] != ei[:-1]) | (fi[1:] != fi[:-1])
        ei, fi = ei[uniq], fi[uniq]
    return ei, fi


def embree_segment_hits(vertices, faces, p0, p1):
    """Build a temporary normalized Open3D Embree scene on (vertices, faces) and trace segments."""
    if not len(faces) or not len(p0):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    import open3d as o3d

    lo = vertices[faces].min((0, 1))
    hi = vertices[faces].max((0, 1))
    origin = 0.5 * (lo + hi)
    scale = max(float(np.linalg.norm(hi - lo)), 1e-6)
    xyz = ((vertices - origin) / scale).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene(nthreads=_O3D_THREADS)
    scene.add_triangles(o3d.core.Tensor(xyz), o3d.core.Tensor(faces.astype(np.uint32)))
    return _ray_segment_hits(scene, o3d.core.Tensor, p0, p1, origin, scale)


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
                self.scene = o3d.t.geometry.RaycastingScene(nthreads=_O3D_THREADS)
                self.scene.add_triangles(
                    self.tensor(self.xyz.astype("float32")),
                    self.tensor(mesh.faces.astype("uint32")),
                )

    def segment_hits(self, p0, p1):
        """Find all (segment_idx, face_idx) intersections against this surface's Embree scene."""
        if self.scene is None:
            raise RuntimeError("segment_hits requires Open3D scene")
        return _ray_segment_hits(self.scene, self.tensor, p0, p1, self.origin, self.scale)

    @classmethod
    def cached(cls, mesh: Mesh, *, backend="auto") -> "Surface":
        """Reuse a Surface for identical immutable Mesh vertex/face buffers."""
        key = (id(mesh.vertices), id(mesh.faces), backend)
        with _surface_cache_lock:
            entry = _surface_cache.get(key)
            if (
                entry is not None
                and entry.mesh.vertices is mesh.vertices
                and entry.mesh.faces is mesh.faces
            ):
                _surface_cache.move_to_end(key)
                return entry
        surface = cls(mesh, backend=backend)
        with _surface_cache_lock:
            _surface_cache[key] = surface
            _surface_cache.move_to_end(key)
            while len(_surface_cache) > _SURFACE_CACHE_MAX:
                _surface_cache.popitem(last=False)
        return surface

    @cached_property
    def tri(self):
        return self.xyz[self.mesh.faces]

    @cached_property
    def face_boxes(self):
        fv = self.mesh.vertices[self.mesh.faces]
        return fv.min(1), fv.max(1)

    @cached_property
    def edge_boxes(self):
        from .topology import edges as mesh_edges

        e = mesh_edges(self.mesh.faces)
        ev = self.mesh.vertices[e]
        return e, ev.min(1), ev.max(1)

    @cached_property
    def face_hash(self) -> StaticAABBHash:
        return StaticAABBHash(*self.face_boxes)

    @cached_property
    def edge_hash(self) -> StaticAABBHash:
        _, lo, hi = self.edge_boxes
        return StaticAABBHash(lo, hi)

    def unsigned_distance(self, points):
        """Fast unsigned distance to the surface using Open3D Embree when available."""
        p = np.asarray(points, float).reshape(-1, 3)
        if not len(p):
            return np.empty(0, float)
        if self.scene is not None:
            q = ((p - self.origin) / self.scale).astype("float32")
            return self.scene.compute_distance(
                self.tensor(q), nthreads=_O3D_THREADS
            ).numpy().astype(float) * self.scale
        hit = self.closest(p)
        return np.linalg.norm(p - hit.points, axis=1)

    @cached_property
    def winding(self):
        return FastWindingNumber(self.mesh.vertices, self.mesh.faces)

    @cached_property
    def _sign_topology(self):
        # UV and material splits are not boundaries. Do not repair holes or
        # merge merely nearby sheets when deciding whether parity is admissible.
        inv = _unique_rows_exact(self.xyz)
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
            if len(np.unique(labels[f[:, 0]])) == 1:
                mf = self.mesh.faces
                v0, v1, v2 = self.xyz[mf[:, 0]], self.xyz[mf[:, 1]], self.xyz[mf[:, 2]]
                parity = bool(_dot(v0, np.cross(v1, v2)).sum() > 0)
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
        lo, hi = self.bounds
        in_box = ((p >= lo) & (p <= hi)).all(1)
        if not in_box.any():
            return np.zeros(len(p), bool)
        out = np.zeros(len(p), bool)
        p_in = p[in_box]
        q = ((p_in - self.origin) / self.scale).astype("float32")
        if self._sign_topology[1]:
            out[in_box] = (
                self.scene.compute_occupancy(
                    self.tensor(q), nthreads=_O3D_THREADS, nsamples=3
                ).numpy()
                > 0.5
            )
            return out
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
                    self.xyz, self.mesh.faces, (p_in[check] - self.origin) / self.scale
                )
            else:
                degree[check] = self.winding(p_in[check])
        out[in_box] = degree > 0.5
        return out

    def _closed_degree(self, q, direction):
        direction = np.asarray(direction, dtype="float32")
        rays = np.column_stack((q, np.broadcast_to(direction, q.shape)))
        hits = self.scene.list_intersections(self.tensor(rays), nthreads=_O3D_THREADS)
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
        n_faces = len(self.mesh.faces)
        if self.scene is not None and len(q):
            hit = self.scene.compute_closest_points(
                self.tensor(q.astype("float32")), nthreads=_O3D_THREADS
            )
            ids = hit["primitive_ids"].numpy().astype(int)
            uv = hit["primitive_uvs"].numpy().astype(float)
            bary = np.column_stack((1 - uv.sum(1), uv))
            invalid = (ids >= n_faces) | ~np.isfinite(bary).all(1)
            if invalid.any():
                ids[invalid], bary[invalid] = self._scipy_closest(q[invalid])
        else:
            ids, bary = self._scipy_closest(q)
        f = self.mesh.faces[ids]
        mv = self.mesh.vertices
        xyz = bary[:, 0:1] * mv[f[:, 0]] + bary[:, 1:2] * mv[f[:, 1]] + bary[:, 2:3] * mv[f[:, 2]]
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
            hit = self.scene.cast_rays(rays, nthreads=_O3D_THREADS)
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
