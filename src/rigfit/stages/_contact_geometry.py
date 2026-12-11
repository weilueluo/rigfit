"""Contact fields, material witnesses and detail-preserving proxy correspondence."""

from collections import OrderedDict

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface, embree_segment_hits
from rigfit.core.predicates import crossing_pairs, edge_triangle_intersection
from rigfit.core.topology import edges, face_normals, graph, unit, vertex_normals
from rigfit.core.types import Mesh

from .contact import _rotations

_DAMP_CACHE_MAX = 8
_damp_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()


def _damp_topology(rest, faces):
    key = (id(rest), id(faces))
    entry = _damp_cache.get(key)
    if entry is not None and entry[0] is rest and entry[1] is faces:
        _damp_cache.move_to_end(key)
        return entry[2], entry[3], entry[4]
    normal = face_normals(rest, faces, normalize=False)
    flat_v = faces.ravel()
    order = np.argsort(flat_v, kind="mergesort")
    face_idx = order // 3
    v_counts = np.bincount(flat_v, minlength=len(rest))
    indptr = np.empty(len(rest) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(v_counts, out=indptr[1:])
    _damp_cache[key] = (rest, faces, normal, indptr, face_idx)
    _damp_cache.move_to_end(key)
    while len(_damp_cache) > _DAMP_CACHE_MAX:
        _damp_cache.popitem(last=False)
    return normal, indptr, face_idx


def _inverted_faces(rest, x, faces):
    n = face_normals(rest, faces, normalize=False)
    m = face_normals(x, faces, normalize=False)
    return n.any(1) & (np.einsum("ni,ni->n", n, m) <= 0)


def _damp_inversions(prev, trial, rest, faces, trust=None):
    """Local step backtracking; include incident faces affected by each new step."""
    normal, indptr, face_idx = _damp_topology(rest, faces)

    # Exact fast-path: untouched faces (trial[f] == prev[f]) cannot newly invert.
    diff = np.flatnonzero(np.any(trial != prev, axis=1))
    if not len(diff):
        return trial
    if len(diff) * 8 < len(trial):
        starts = indptr[diff]
        lens = indptr[diff + 1] - starts
        total = int(lens.sum())
        if not total:
            return trial
        if total * 4 < len(faces):
            cum = np.cumsum(lens)
            base = np.repeat(starts - (cum - lens), lens)
            raw = np.unique(face_idx[np.arange(total, dtype=np.int64) + base])
            ft = faces[raw]
            nt = normal[raw]
            a_t = trial[ft[:, 0]]
            ab_t, ac_t = trial[ft[:, 1]] - a_t, trial[ft[:, 2]] - a_t
            cur_sub = (
                nt[:, 0] * (ab_t[:, 1] * ac_t[:, 2] - ab_t[:, 2] * ac_t[:, 1])
                + nt[:, 1] * (ab_t[:, 2] * ac_t[:, 0] - ab_t[:, 0] * ac_t[:, 2])
                + nt[:, 2] * (ab_t[:, 0] * ac_t[:, 1] - ab_t[:, 1] * ac_t[:, 0])
            )
            if not ((cur_sub <= 0) & nt.any(1)).any():
                return trial
            a_p = prev[ft[:, 0]]
            ab_p, ac_p = prev[ft[:, 1]] - a_p, prev[ft[:, 2]] - a_p
            prev_sub = (
                nt[:, 0] * (ab_p[:, 1] * ac_p[:, 2] - ab_p[:, 2] * ac_p[:, 1])
                + nt[:, 1] * (ab_p[:, 2] * ac_p[:, 0] - ab_p[:, 0] * ac_p[:, 2])
                + nt[:, 2] * (ab_p[:, 0] * ac_p[:, 1] - ab_p[:, 1] * ac_p[:, 0])
            )
            if not ((cur_sub <= 0) & (prev_sub > 0)).any():
                return trial

    def area(x):
        a = x[faces[:, 0]]
        ab = x[faces[:, 1]] - a
        ac = x[faces[:, 2]] - a
        return (
            normal[:, 0] * (ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1])
            + normal[:, 1] * (ab[:, 2] * ac[:, 0] - ab[:, 0] * ac[:, 2])
            + normal[:, 2] * (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
        )

    cur_area = area(trial)
    inverted = (cur_area <= 0) & normal.any(1)
    if not inverted.any():
        return trial
    previous = area(prev)
    valid = previous > 0
    bad = inverted & valid
    bad_idx = np.flatnonzero(bad)
    if not len(bad_idx):
        return trial
    x = trial.copy()

    def refresh(ids):
        nonlocal bad_idx
        if not len(ids):
            return
        starts = indptr[ids]
        lens = indptr[ids + 1] - starts
        total = int(lens.sum())
        if not total:
            return
        if total * 4 >= len(faces):
            cur_area[:] = area(x)
            bad[:] = (cur_area <= 0) & valid
            bad_idx = np.flatnonzero(bad)
            return
        cum = np.cumsum(lens)
        base = np.repeat(starts - (cum - lens), lens)
        raw = face_idx[np.arange(total, dtype=np.int64) + base]
        ft = faces[raw]
        a = x[ft[:, 0]]
        ab = x[ft[:, 1]] - a
        ac = x[ft[:, 2]] - a
        nt = normal[raw]
        cur_area[raw] = (
            nt[:, 0] * (ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1])
            + nt[:, 1] * (ab[:, 2] * ac[:, 0] - ab[:, 0] * ac[:, 2])
            + nt[:, 2] * (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
        )
        bad[raw] = (cur_area[raw] <= 0) & valid[raw]
        keep_old = bad_idx[bad[bad_idx]]
        new_bad = raw[bad[raw]]
        if len(new_bad):
            bad_idx = np.unique(np.concatenate((keep_old, new_bad)))
        else:
            bad_idx = keep_old

    # First unfold in the tangent plane. Unlike scaling displacements from
    # rest, the signed-area gradient preserves a patch's coherent translation.
    for _ in range(8):
        tri = faces[bad_idx]
        a, b, c = x[tri].transpose(1, 0, 2)
        n = normal[bad_idx]
        g = np.stack((np.cross(b - c, n), np.cross(c - a, n), np.cross(a - b, n)), axis=1)
        residual = 0.1 * previous[bad_idx] - np.einsum("ni,ni->n", n, np.cross(b - a, c - a))
        denom = np.einsum("nij,nij->n", g, g)
        shift = np.divide(residual, denom, out=np.zeros_like(denom), where=denom > 0)
        ids, inv, degree = np.unique(tri.ravel(), return_inverse=True, return_counts=True)
        correction = np.zeros((len(ids), 3))
        np.add.at(correction, inv, (shift[:, None, None] * g).reshape(-1, 3))
        # A collapsed trial has no reliable area gradient.
        bound = np.max(np.linalg.norm(prev[tri] - prev[tri[:, [1, 2, 0]]], axis=2), axis=1)
        limit = np.full(len(ids), np.inf)
        np.minimum.at(limit, inv, np.repeat(bound / 4, 3))
        correction /= degree[:, None]
        correction *= np.minimum(1, limit / np.maximum(np.linalg.norm(correction, axis=1), 1e-30))[
            :, None
        ]
        x[ids] += correction
        if trust is not None:
            step = x[ids] - prev[ids]
            x[ids] = prev[ids] + step * np.minimum(
                1, trust[ids] / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-30)
            )
        refresh(ids)
        if not len(bad_idx):
            return x
    trial = x.copy()
    alpha = np.ones(len(x))
    for _ in range(16):
        ids = np.unique(faces[bad_idx])
        a = alpha[ids] * 0.5
        alpha[ids] = np.where(a >= 0.125, a, 0)
        x[ids] = prev[ids] + alpha[ids, None] * (trial[ids] - prev[ids])
        refresh(ids)
        if not len(bad_idx):
            return x
    # A chain of adjoining slivers can propagate beyond the bisection budget.
    # Each pass freezes at least one more vertex; unrelated material stays put.
    frozen = np.zeros(len(x), dtype=bool)
    while len(bad_idx):
        ids = np.unique(faces[bad_idx])
        new_ids = ids[~frozen[ids]]
        if not len(new_ids):
            x[ids] = prev[ids]
            refresh(ids)
            break
        frozen[new_ids] = True
        x[new_ids] = prev[new_ids]
        refresh(new_ids)
    return x


def _intercepts(seg, tri):
    """Coordinates on the material after an exact hit test (only witnesses are approximate)."""
    d = seg[:, 1] - seg[:, 0]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    den = np.einsum("ni,ni->n", d, n)
    num = np.einsum("ni,ni->n", tri[:, 0] - seg[:, 0], n)
    t = np.clip(np.divide(num, den, out=np.full_like(den, 0.5), where=den != 0), 0, 1)
    return seg[:, 0] + t[:, None] * d


def signed_at(surface, p, hit, tolerance=0.0):
    return surface.signed_distance(p, closest=hit, tolerance=tolerance)


def contact_sample(surface, p):
    hit = surface.closest(p)
    sd = signed_at(surface, p, hit)
    n = unit(p - hit.points) * np.where(sd < 0, -1.0, 1.0)[:, None]
    zero = sd == 0
    n[zero] = hit.normals[zero]
    return sd, n, hit.points


def _filtered_both_ways(v, ef, ff, surface, oe, *, vertex_dist=None):
    """Exact Embree (or StaticAABBHash fallback) crossing_pairs in both directions.

    Yields (reverse, ei_orig, fi_orig) where:
      - reverse=False: edge index in `ef`, face index in `surface.mesh.faces`
      - reverse=True:  edge index in `oe`, face index in `ff`
    """
    obs = surface.mesh
    use_embree = surface.scene is not None
    if len(obs.faces) < 500 or (not use_embree and len(ef) < 500 and len(ff) < 500):
        moving = Mesh(v, ff)
        if len(ef) and len(obs.faces):
            for ei, fi in crossing_pairs(moving, ef, obs):
                yield False, ei, fi
        if len(oe) and len(ff):
            for ei, fi in crossing_pairs(obs, oe, moving):
                yield True, ei, fi
        return
    blo, bhi = surface.bounds
    # Exact triangle-inequality vertex-distance prefilter when distances are already available,
    # or on large >25k-face meshes to avoid building a full-resolution temporary Embree BVH.
    dv = None
    eps = 16 * np.finfo(np.float32).eps * surface.scale + 1e-9
    if vertex_dist is not None:
        dv = vertex_dist
    elif surface.scene is not None and (
        (use_embree and len(ff) > 25_000) or (not use_embree and (len(ef) > 8_000 or len(ff) > 8_000))
    ):
        dv = surface.unsigned_distance(v)
    # Direction 1: moving edges (ef) vs obstacle faces (obs.faces)
    if len(ef) and len(obs.faces):
        a, b = v[ef[:, 0]], v[ef[:, 1]]
        elo, ehi = np.minimum(a, b), np.maximum(a, b)
        keep_e = (
            (ehi[:, 0] >= blo[0])
            & (elo[:, 0] <= bhi[0])
            & (ehi[:, 1] >= blo[1])
            & (elo[:, 1] <= bhi[1])
            & (ehi[:, 2] >= blo[2])
            & (elo[:, 2] <= bhi[2])
        )
        if dv is not None and keep_e.any():
            e_sub = np.flatnonzero(keep_e)
            elen = np.linalg.norm(b[e_sub] - a[e_sub], axis=1)
            ee_idx = e_sub[(dv[ef[e_sub, 0]] + dv[ef[e_sub, 1]]) <= (elen + eps)]
        else:
            ee_idx = np.flatnonzero(keep_e)
        if len(ee_idx):
            if use_embree:
                qi, fi = surface.segment_hits(a[ee_idx], b[ee_idx])
            else:
                qi, fi = surface.face_hash.query(elo[ee_idx], ehi[ee_idx])
            if len(qi):
                hit = edge_triangle_intersection(v[ef[ee_idx[qi]]], obs.vertices[obs.faces[fi]])
                if hit.any():
                    yield False, ee_idx[qi[hit]], fi[hit]
    # Direction 2: obstacle edges (oe) vs moving faces (ff)
    if len(oe) and len(ff):
        v0, v1, v2 = v[ff[:, 0]], v[ff[:, 1]], v[ff[:, 2]]
        flo = np.minimum(np.minimum(v0, v1), v2)
        fhi = np.maximum(np.maximum(v0, v1), v2)
        keep_f = (
            (fhi[:, 0] >= blo[0])
            & (flo[:, 0] <= bhi[0])
            & (fhi[:, 1] >= blo[1])
            & (flo[:, 1] <= bhi[1])
            & (fhi[:, 2] >= blo[2])
            & (flo[:, 2] <= bhi[2])
        )
        if dv is not None and keep_f.any():
            f_sub = np.flatnonzero(keep_f)
            l01 = np.linalg.norm(v1[f_sub] - v0[f_sub], axis=1)
            l12 = np.linalg.norm(v2[f_sub] - v1[f_sub], axis=1)
            l20 = np.linalg.norm(v0[f_sub] - v2[f_sub], axis=1)
            ff_idx = f_sub[
                (dv[ff[f_sub, 0]] <= np.maximum(l01, l20) + eps)
                & (dv[ff[f_sub, 1]] <= np.maximum(l01, l12) + eps)
                & (dv[ff[f_sub, 2]] <= np.maximum(l12, l20) + eps)
            ]
        else:
            ff_idx = np.flatnonzero(keep_f)
        if len(ff_idx):
            if use_embree:
                qlo = flo[ff_idx].min(0) - 1e-5
                qhi = fhi[ff_idx].max(0) + 1e-5
                e_cached, o_lo_c, o_hi_c = surface.edge_boxes
                if len(oe) == len(e_cached) and np.array_equal(oe, e_cached):
                    o_lo, o_hi = o_lo_c, o_hi_c
                else:
                    oa_tmp, ob_tmp = obs.vertices[oe[:, 0]], obs.vertices[oe[:, 1]]
                    o_lo, o_hi = np.minimum(oa_tmp, ob_tmp), np.maximum(oa_tmp, ob_tmp)
                oe_idx = np.flatnonzero(
                    (o_hi[:, 0] >= qlo[0])
                    & (o_lo[:, 0] <= qhi[0])
                    & (o_hi[:, 1] >= qlo[1])
                    & (o_lo[:, 1] <= qhi[1])
                    & (o_hi[:, 2] >= qlo[2])
                    & (o_lo[:, 2] <= qhi[2])
                )
                if len(oe_idx):
                    oa_sub = obs.vertices[oe[oe_idx, 0]]
                    ob_sub = obs.vertices[oe[oe_idx, 1]]
                    ei_loc, fi_loc = embree_segment_hits(v, ff[ff_idx], oa_sub, ob_sub)
                    if len(ei_loc):
                        ei_orig = oe_idx[ei_loc]
                        fi_orig = ff_idx[fi_loc]
                        hit = edge_triangle_intersection(
                            obs.vertices[oe[ei_orig]], v[ff[fi_orig]]
                        )
                        if hit.any():
                            yield True, ei_orig[hit], fi_orig[hit]
            else:
                e_cached = surface.edge_boxes[0]
                if len(oe) == len(e_cached) and np.array_equal(oe, e_cached):
                    qi, ei = surface.edge_hash.query(flo[ff_idx], fhi[ff_idx])
                    if len(qi):
                        hit = edge_triangle_intersection(obs.vertices[oe[ei]], v[ff[ff_idx[qi]]])
                        if hit.any():
                            yield True, ei[hit], ff_idx[qi[hit]]
                else:
                    sub_moving = Mesh(v, ff[ff_idx])
                    for ei, fi in crossing_pairs(obs, oe, sub_moving):
                        yield True, ei, ff_idx[fi]


class Field:
    def __init__(self, obstacles, target, over=(), prepared=None, gap=0.0):
        entries = (
            [(Surface.cached(m), edges(m.faces)) for m in obstacles]
            if prepared is None
            else prepared
        )
        self.surfaces, self.edges = map(tuple, zip(*entries))
        self.bounds = [s.bounds for s in self.surfaces]
        self.center = target.center
        self.axis = unit(target.axis)
        self.gap = gap
        self.over = [i for i, m in enumerate(obstacles) if i and m.name in over]
        self._dv_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def _vertex_dist(self, k, v):
        surface = self.surfaces[k]
        if surface.scene is None:
            return None
        key = (id(v), k)
        entry = self._dv_cache.get(key)
        if entry is not None and entry[0] is v:
            self._dv_cache.move_to_end(key)
            return entry[1]
        dv = surface.unsigned_distance(v)
        self._dv_cache[key] = (v, dv)
        self._dv_cache.move_to_end(key)
        while len(self._dv_cache) > 8:
            self._dv_cache.popitem(last=False)
        return dv

    def reach(self, i):
        return max(4 * self.gap, min(0.045 * self.surfaces[i].scale, 0.06))

    def count(self, mesh, e=None, *, vertex_dists=None):
        me = edges(mesh.faces) if e is None else e
        use_cache = len(mesh.faces) > 25_000
        total = 0
        for k, (surface, oe) in enumerate(zip(self.surfaces, self.edges)):
            dv = (
                vertex_dists[k]
                if vertex_dists is not None
                else (self._vertex_dist(k, mesh.vertices) if use_cache else None)
            )
            for _, ei, _ in _filtered_both_ways(
                mesh.vertices, me, mesh.faces, surface, oe, vertex_dist=dv
            ):
                total += len(ei)
        return total

    def count_unwelded(self, welded_v, unwelded_v, unwelded_faces, inverse, e=None):
        """Count crossings on split-UV vertices by reusing welded unsigned distances."""
        if len(unwelded_faces) > 25_000:
            dvs = [
                None if (d := self._vertex_dist(k, welded_v)) is None else d[inverse]
                for k in range(len(self.surfaces))
            ]
            return self.count(Mesh(unwelded_v, unwelded_faces), e, vertex_dists=dvs)
        return self.count(Mesh(unwelded_v, unwelded_faces), e)

    def count_rigid(self, part_surf, me, v_world, pivot, rot, scale, translation):
        """Exact crossing count for a rigid similarity T(x) = pivot + scale*(x-pivot)@rot.T + t.

        Reuses both the obstacle's and the rigid part's pre-built Embree scenes with zero
        per-candidate BVH rebuilds by tracing inverse-transformed obstacle edges in rest space.
        """
        if part_surf is None or part_surf.scene is None or len(part_surf.mesh.faces) < 500:
            return self.count(Mesh(v_world, part_surf.mesh.faces), me)
        pf = part_surf.mesh.faces
        v_lo = v_world.min(0) - 1e-5
        v_hi = v_world.max(0) + 1e-5
        inv_scale = 1.0 / scale
        shift = pivot + translation
        total = 0
        for surface, oe in zip(self.surfaces, self.edges):
            obs = surface.mesh
            if surface.scene is None or len(obs.faces) < 500:
                total += sum(
                    len(ei) for _, ei, _ in _filtered_both_ways(v_world, me, pf, surface, oe)
                )
                continue
            blo, bhi = surface.bounds
            if (v_hi < blo).any() or (v_lo > bhi).any():
                continue
            # Direction 1: moving edges vs obstacle Embree scene
            a, b = v_world[me[:, 0]], v_world[me[:, 1]]
            elo, ehi = np.minimum(a, b), np.maximum(a, b)
            ee_idx = np.flatnonzero(
                (ehi[:, 0] >= blo[0])
                & (elo[:, 0] <= bhi[0])
                & (ehi[:, 1] >= blo[1])
                & (elo[:, 1] <= bhi[1])
                & (ehi[:, 2] >= blo[2])
                & (elo[:, 2] <= bhi[2])
            )
            if len(ee_idx):
                qi, fi = surface.segment_hits(a[ee_idx], b[ee_idx])
                if len(qi):
                    hit = edge_triangle_intersection(
                        v_world[me[ee_idx[qi]]], obs.vertices[obs.faces[fi]]
                    )
                    total += int(hit.sum())
            # Direction 2: obstacle edges inverse-transformed into rigid part's rest Embree scene
            e_cached, o_lo_c, o_hi_c = surface.edge_boxes
            if len(oe) == len(e_cached) and np.array_equal(oe, e_cached):
                o_lo, o_hi = o_lo_c, o_hi_c
            else:
                oa_tmp, ob_tmp = obs.vertices[oe[:, 0]], obs.vertices[oe[:, 1]]
                o_lo, o_hi = np.minimum(oa_tmp, ob_tmp), np.maximum(oa_tmp, ob_tmp)
            oe_idx = np.flatnonzero(
                (o_hi[:, 0] >= v_lo[0])
                & (o_lo[:, 0] <= v_hi[0])
                & (o_hi[:, 1] >= v_lo[1])
                & (o_lo[:, 1] <= v_hi[1])
                & (o_hi[:, 2] >= v_lo[2])
                & (o_lo[:, 2] <= v_hi[2])
            )
            if len(oe_idx):
                oa_sub = obs.vertices[oe[oe_idx, 0]]
                ob_sub = obs.vertices[oe[oe_idx, 1]]
                inv_a = pivot + ((oa_sub - shift) * inv_scale) @ rot
                inv_b = pivot + ((ob_sub - shift) * inv_scale) @ rot
                ei_loc, fi_loc = part_surf.segment_hits(inv_a, inv_b)
                if len(ei_loc):
                    ei_orig = oe_idx[ei_loc]
                    hit = edge_triangle_intersection(
                        obs.vertices[oe[ei_orig]], v_world[pf[fi_loc]]
                    )
                    total += int(hit.sum())
        return total

    def sample(self, x, *, band=np.inf):
        """Signed minimum over obstacles. Beyond a finite working band only clearance matters."""
        sd, normal = np.full(len(x), band), np.zeros_like(x)
        for s, (low, high) in zip(self.surfaces, self.bounds):
            lower = np.linalg.norm(np.maximum(0, np.maximum(low - x, x - high)), axis=1)
            ids = np.flatnonzero((lower == 0) | (lower < sd))
            if not len(ids):
                continue
            p = x[ids]
            d, n, _ = contact_sample(s, p)
            keep = d < sd[ids]
            use = ids[keep]
            sd[use] = d[keep]
            normal[use] = n[keep]
        return sd, normal

    def ordered_sample(self, x):
        """A declared outer layer must not settle into the void *under* a thin lining."""
        return self.order(x, *self.sample(x))

    def max_violation(self, x, e, f, gap):
        """Maximum vertex, edge-midpoint and barycenter deficit, without sampling clear stencils."""
        sd = self.ordered_sample(x)[0]
        minimum = min(gap, sd.min())
        # Account for the native zero-distance band at *both* ends of a bound.
        eps = 16 * np.finfo(np.float32).eps * max(s.scale for s in self.surfaces)
        closed = all(s.is_watertight for s in self.surfaces)
        for cells in (e, f):
            for start in range(0, len(cells), 65536):
                ids = cells[start : start + 65536]
                vertices = x[ids]
                center = vertices.mean(1)
                keep = np.ones(len(ids), bool)
                if closed:
                    radius = np.linalg.norm(vertices - center[:, None], axis=2)
                    keep = np.max(sd[ids] - radius, axis=1) < minimum + eps
                    # Ordering a thin sheet is local and not a Lipschitz SDF.
                    for k in self.over:
                        reach = self.reach(k)
                        if minimum >= -reach:
                            lo, hi = self.bounds[k]
                            keep |= ((center >= lo - reach) & (center <= hi + reach)).all(1)
                if keep.any():
                    minimum = min(minimum, self.ordered_sample(center[keep])[0].min())
        return float(gap - minimum)

    def order(self, x, sd, normal):
        if not self.over or not len(x):
            return sd, normal
        base = self.surfaces[0]
        for i in self.over:
            reach = self.reach(i)
            low, high = self.bounds[i]
            ix = np.flatnonzero(((x >= low - reach) & (x <= high + reach)).all(1))
            if not len(ix):
                continue
            guide = base.closest(x[ix]).normals
            valid = guide.any(1)
            ix, guide = ix[valid], guide[valid]
            surf = self.surfaces[i]
            t, faces = surf.raycast(x[ix] + reach * guide, -guide)
            h = reach - t
            n = surf.normals[faces]
            cosine = np.einsum("ni,ni->n", n, guide)
            # Only a local, transverse superposed sheet supplies an ordering
            # constraint. Grazing hits and unrelated named layers are not walls.
            near = (h > 0) & (cosine > 0.2)
            if near.any():
                # The ray must meet the local sheet, not a farther wall of
                # the same hollow garment above a nearer material surface.
                hit = surf.closest(x[ix[near]])
                distance = np.linalg.norm(x[ix[near]] - hit.points, axis=1)
                near[near] = h[near] * cosine[near] <= distance + 2 * self.gap
            use = ix[near]
            ordered = -h[near] * abs(cosine[near])
            stronger = ordered < sd[use]
            sd[use[stronger]] = ordered[stronger]
            normal[use[stronger]] = (n[near] * np.sign(cosine[near, None]))[stronger]
        return sd, normal

    def support(self, p, move, gap):
        """Resolve medial-axis ambiguities using short exits away from the anatomical axis."""
        if not len(p):
            return move
        base = self.surfaces[0]
        length = np.linalg.norm(move, axis=1)
        relative = p - self.center
        radial = unit(relative - (relative @ self.axis)[:, None] * self.axis)
        conflict = (
            (length > 2 * gap) & radial.any(1) & (np.einsum("ni,ni->n", unit(move), radial) < 0.8)
        )
        if conflict.any():
            ids = np.flatnonzero(conflict)
            t, faces = base.raycast(p[ids], radial[ids])
            cosine = np.einsum("ni,ni->n", base.normals[faces], radial[ids])
            distance = t + gap / np.maximum(cosine, 0.25)
            good = (cosine > 0) & (distance <= np.minimum(2 * length[ids], 0.08 * base.scale))
            move[ids[good]] = radial[ids[good]] * distance[good, None]
        return move

    def audit(self, x, faces, e, active=None, *, vertex_dist=None):
        """Count exact pairs both ways; group intersections by moving material simplex."""
        ef = e if active is None else e[active[e].any(1)]
        ff = faces if active is None else faces[active[faces].any(1)]
        count, stencils, positions, obstacles = 0, [], [], []
        single_dv = vertex_dist if len(self.surfaces) == 1 else None
        use_cache = active is None and len(ff) > 25_000
        for k, (s, oe) in enumerate(zip(self.surfaces, self.edges)):
            obs = s.mesh
            rev_groups, rev_hits = [], []
            fwd_groups, fwd_hits = [], []
            dv = single_dv if single_dv is not None else (self._vertex_dist(k, x) if use_cache else None)
            for reverse, ei, fi in _filtered_both_ways(
                x, ef, ff, s, oe, vertex_dist=dv
            ):
                count += len(ei)
                if reverse:
                    rev_hits.append(_intercepts(obs.vertices[oe[ei]], x[ff[fi]]))
                    rev_groups.append(fi)
                else:
                    fwd_hits.append(_intercepts(x[ef[ei]], obs.vertices[obs.faces[fi]]))
                    fwd_groups.append(ei)
            for reverse, groups, hits in (
                (False, fwd_groups, fwd_hits),
                (True, rev_groups, rev_hits),
            ):
                if not groups:
                    continue
                group, hit = np.concatenate(groups), np.concatenate(hits)
                # Native broad phases need not enumerate witnesses in the same order.
                order = np.lexsort((*hit.T, group))
                ids, first, multiplicity = np.unique(
                    group[order], return_index=True, return_counts=True
                )
                pos = np.add.reduceat(hit[order], first, axis=0) / multiplicity[:, None]
                nodes = ff[ids] if reverse else ef[ids][:, [0, 1, 1]]
                stencils.append(nodes)
                positions.append(pos)
                obstacles.append(np.full(len(ids), k))
        if not count:
            return 0, np.empty((0, 3), int), np.empty((0, 3)), np.empty(0, int)
        return count, np.vstack(stencils), np.vstack(positions), np.concatenate(obstacles)


def wall_pairs(w, specified):
    if len(specified):
        pairs = np.unique(w.inverse[np.asarray(specified, int)], axis=0)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        if np.intersect1d(*pairs.T).size or len(np.unique(pairs[:, 1])) != len(pairs):
            raise ValueError("welded wall pairs must identify unambiguous outer and inner sheets")
        return pairs
    v, f = w.vertices, w.faces
    if len(v) < 2:
        return np.empty((0, 2), int)
    e = edges(f)
    ext = float(np.ptp(v, axis=0).max())
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    limit = min(0.02 * ext, np.median(length))
    distance, index = cKDTree(v).query(v, k=2)
    j = index[:, 1]
    i = np.arange(len(v))
    n = vertex_normals(v, f)
    d = unit(v - v[j])
    # Mutual nearest, close, opposed, face-to-face, and not a mesh edge.
    paired = (
        (i < j)
        & (j[j] == i)
        & (distance[:, 1] <= limit)
        & (np.sum(n * n[j], axis=1) < -0.85)
        & (np.sum(d * n, axis=1) > 0.8)
        & (np.sum(d * n[j], axis=1) < -0.8)
    )
    i, j = i[paired], j[paired]
    ok = ~np.isin(i.astype(np.int64) * len(v) + j, e[:, 0].astype(np.int64) * len(v) + e[:, 1])
    i, j = i[ok], j[ok]
    swap = np.sum((v[i] - v.mean(0)) * (v[i] - v[j]), axis=1) < 0
    return np.column_stack((np.where(swap, j, i), np.where(swap, i, j)))


def carrier(w, pairs):
    """Identify lining DOFs with the outer material without editing the exported topology."""
    m = np.arange(len(w.vertices))
    if len(pairs):
        m[pairs[:, 1]] = pairs[:, 0]
    used, inverse = np.unique(m, return_inverse=True)
    f = inverse[w.faces]
    valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f = f[valid]
    if len(pairs):
        _, ix = np.unique(np.sort(f, axis=1), return_index=True, axis=0)
        f = f[np.sort(ix)]
    thickness = np.zeros(len(used))
    np.maximum.at(
        thickness, inverse, np.linalg.norm(w.vertices - w.vertices[used][inverse], axis=1)
    )
    return w.vertices[used], f, inverse, thickness


def _coherent_reference(rest, trial, faces):
    """Best bounded affine stretch per island. An SPD stretch cannot reverse a face."""
    n, labels = connected_components(graph(faces, len(rest)), directed=False)
    order = np.argsort(labels, kind="stable")
    reference = rest.copy()
    for ids in np.split(order, np.cumsum(np.bincount(labels))[: n - 1]):
        v = rest[ids]
        move = trial[ids] - v
        if not move.any():
            continue
        center = v - v.mean(0)
        change = np.linalg.lstsq(center, move - move.mean(0), rcond=1e-8)[0]
        values, basis = np.linalg.eigh((change + change.T) / 2)
        fitted = move.mean(0) + center @ ((basis * np.clip(values, -0.15, 0.25)) @ basis.T)
        radius = np.linalg.norm(move, axis=1).max()
        reference[ids] += fitted * min(
            1.0, radius / max(np.linalg.norm(fitted, axis=1).max(), 1e-30)
        )
    return _damp_inversions(rest, reference, rest, faces)


def lift(rest, solved, faces, fine, owner=None, fine_faces=None):
    surface = Surface(Mesh(rest, faces))
    hit = surface.closest(fine)
    if owner is not None:
        # A nearby fold may be spatially closer than the same material sheet.
        bad = (owner >= 0) & ~(faces[hit.faces] == owner[:, None]).any(1)
        if bad.any():
            local = surface.closest_incident(fine[bad], owner[bad])
            hit.faces[bad], hit.barycentric[bad], hit.points[bad] = (
                local.faces,
                local.barycentric,
                local.points,
            )
    tri = faces[hit.faces]
    # Interpolate the rotating frame on the nearest material triangle so
    # that detail transport agrees on either side of a proxy edge.
    frames = _rotations(rest, solved, edges(faces))
    u, _, vt = np.linalg.svd(np.einsum("ni,nijk->njk", hit.barycentric, frames[tri]))
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    offset = fine - hit.points
    rotated = np.einsum("nij,nj->ni", u @ vt, offset)
    base = np.einsum("ni,nij->nj", hit.barycentric, solved[tri])
    lifted = base + rotated
    if fine_faces is not None:
        bad = _inverted_faces(fine, lifted, fine_faces)
        if bad.any():
            ids = np.unique(fine_faces[bad])
            plain = lifted.copy()
            plain[ids] = base[ids] + offset[ids]
            if _inverted_faces(fine, plain, fine_faces).sum() < bad.sum():
                lifted = plain
            # Damp frame residuals around the coherent solved motion rather
            # than erasing a whole translated panel to fix one fine sliver.
            ref = _coherent_reference(fine, lifted, fine_faces)
            lifted = _damp_inversions(ref, lifted, fine, fine_faces)
    return lifted
