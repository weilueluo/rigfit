"""Contact fields, material witnesses and detail-preserving proxy correspondence."""

import numpy as np
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.predicates import crossing_pairs
from rigfit.core.topology import edges, unit, vertex_normals
from rigfit.core.types import Mesh

from .contact import _rotations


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


class Field:
    def __init__(self, obstacles, target, over=(), prepared=None, gap=0.0):
        entries = (
            [(Surface(m), edges(m.faces)) for m in obstacles] if prepared is None else prepared
        )
        self.surfaces, self.edges = map(tuple, zip(*entries))
        self.bounds = [s.bounds for s in self.surfaces]
        self.center = target.center
        self.axis = unit(target.axis)
        self.gap = gap
        self.over = [i for i, m in enumerate(obstacles) if i and m.name in over]

    def count(self, mesh):
        e = edges(mesh.faces)
        return sum(
            len(ei)
            for surface, oe in zip(self.surfaces, self.edges)
            for a, ab, b in ((mesh, e, surface.mesh), (surface.mesh, oe, mesh))
            for ei, _ in crossing_pairs(a, ab, b)
        )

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
                    reach = 3 * self.gap
                    if minimum >= -reach:
                        for k in self.over:
                            lo, hi = self.bounds[k]
                            keep |= ((center >= lo - reach) & (center <= hi + reach)).all(1)
                if keep.any():
                    minimum = min(minimum, self.ordered_sample(center[keep])[0].min())
        return float(gap - minimum)

    def order(self, x, sd, normal):
        if not self.over or not len(x):
            return sd, normal
        base = self.surfaces[0]
        reach = 3 * self.gap
        for i in self.over:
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
            near = (h > 0) & (abs(cosine) > 0.25)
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
            good = (cosine > 0) & (distance < 2.2 * length[ids])
            move[ids[good]] = radial[ids[good]] * distance[good, None]
        return move

    def audit(self, x, faces, e, active=None):
        """Count exact pairs both ways; group intersections by moving material simplex."""
        moving = Mesh(x, faces)
        ef = e if active is None else e[active[e].any(1)]
        ff = faces if active is None else faces[active[faces].any(1)]
        patch = moving if active is None else Mesh(x, ff)
        count, stencils, positions, obstacles = 0, [], [], []
        for k, (s, oe) in enumerate(zip(self.surfaces, self.edges)):
            for reverse in (False, True):
                source, segs, target = (s.mesh, oe, patch) if reverse else (moving, ef, s.mesh)
                if not len(segs) or not len(target.faces):
                    continue
                groups, hits = [], []
                for ei, fi in crossing_pairs(source, segs, target):
                    count += len(ei)
                    hits.append(
                        _intercepts(source.vertices[segs[ei]], target.vertices[target.faces[fi]])
                    )
                    groups.append(fi if reverse else ei)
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
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    limit = min(0.02 * np.ptp(v, axis=0).max(), np.median(length))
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


def lift(rest, solved, faces, fine, owner=None):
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
    return np.einsum("ni,nij->nj", hit.barycentric, solved[tri]) + rotated
