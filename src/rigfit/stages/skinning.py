"""Transfer source joint indices and bind the fitted mesh with its exported weights."""

from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra, shortest_path
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.predicates import count_crossings
from rigfit.core.topology import components, cotangent, graph, unit, vertex_normals, weld
from rigfit.core.transforms import apply, evaluate, lbs
from rigfit.core.types import Mesh, SkinResult, SkinWeights
from rigfit.ports.registry import PluginUnavailable

from ._symmetry import Sagittal

__all__ = ["W0", "W2", "W3", "bind_unpose", "quantize"]

_RIGID = {"rigid", "single_boot", "paired_rigid", "hinge", "socket", "cap"}

_DONOR_CACHE_MAX = 4
_donor_cache: OrderedDict[tuple[int, int, bytes], tuple[Mesh, Mesh, Surface]] = OrderedDict()
_SUB_DONOR_CACHE_MAX = 16
_sub_donor_cache: OrderedDict[tuple[int, int, bytes], tuple[Mesh, Surface]] = OrderedDict()


def _posed_donor(bind_body: Mesh, palette: np.ndarray) -> tuple[Mesh, Surface]:
    key = (id(bind_body.vertices), id(bind_body.faces), palette.tobytes())
    entry = _donor_cache.get(key)
    if (
        entry is not None
        and entry[0].vertices is bind_body.vertices
        and entry[0].faces is bind_body.faces
    ):
        _donor_cache.move_to_end(key)
        return entry[1], entry[2]
    posed = evaluate(bind_body, palette)
    surf = Surface.cached(posed)
    _donor_cache[key] = (bind_body, posed, surf)
    _donor_cache.move_to_end(key)
    while len(_donor_cache) > _DONOR_CACHE_MAX:
        _donor_cache.popitem(last=False)
    return posed, surf


def _cached_sub_surface(posed: Mesh, ids: np.ndarray) -> Surface:
    key = (id(posed.vertices), id(posed.faces), ids.tobytes())
    entry = _sub_donor_cache.get(key)
    if (
        entry is not None
        and entry[0].vertices is posed.vertices
        and entry[0].faces is posed.faces
    ):
        _sub_donor_cache.move_to_end(key)
        return entry[1]
    surf = Surface(Mesh(posed.vertices, posed.faces[ids]))
    _sub_donor_cache[key] = (posed, surf)
    _sub_donor_cache.move_to_end(key)
    while len(_sub_donor_cache) > _SUB_DONOR_CACHE_MAX:
        _sub_donor_cache.popitem(last=False)
    return surf


def quantize(weights, width=4):
    """Keep the largest influences; distribute the last bytes by fractional remainder."""
    w = np.asarray(weights, float)
    if (
        w.ndim != 2
        or width not in (4, 8)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(w.sum(1) <= 0)
    ):
        raise ValueError("invalid dense weight rows or influence budget")
    j = np.argsort(-w, axis=1, kind="stable")[:, :width]
    top = np.take_along_axis(w, j, axis=1)
    pad = ((0, 0), (0, width - j.shape[1]))
    j, top = np.pad(j, pad), np.pad(top, pad)
    exact = 255 * top / top.sum(1, keepdims=True)
    result = np.floor(exact).astype(int)
    order = np.argsort(-(exact - result), axis=1, kind="stable")
    missing = 255 - result.sum(1)
    np.add.at(result, (np.arange(len(w))[:, None], order), np.arange(width) < missing[:, None])
    j[result == 0] = 0
    return SkinWeights(j, result.astype(np.uint8))


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _frame(t):
    a = unit(t[:, 1] - t[:, 0])
    n = unit(np.cross(a, t[:, 2] - t[:, 0]))
    return np.stack((a, np.cross(n, a), n), axis=2)


def bind_unpose(x, skin, palette, bind_triangles, posed_triangles, hit, scale):
    """Transport near-surface offsets, regularizing inverse LBS towards that attachment."""
    mats = np.einsum("nk,nkij->nij", skin.values, palette[skin.joints, :3])
    a, d = mats[:, :, :3], x - mats[:, :, 3]
    base = np.einsum("ni,nij->nj", hit.barycentric, bind_triangles)
    transport = _frame(bind_triangles) @ _frame(posed_triangles).transpose(0, 2, 1)
    attach = base + np.einsum("nij,nj->ni", transport, x - hit.points)
    at = a.transpose(0, 2, 1)
    sigma = np.linalg.svd(a, compute_uv=False)[:, -1]
    reg = np.maximum(1e-12, np.maximum(0.0, 0.002 - sigma) ** 2)[:, None, None]
    inverse = np.linalg.solve(
        at @ a + reg * np.eye(3), at @ d[:, :, None] + reg * attach[:, :, None]
    )[:, :, 0]
    t = _smooth((np.linalg.norm(x - hit.points, axis=1) / scale - 0.02) / 0.015)
    delta = (1 - t[:, None]) * (attach - inverse)
    # Cap forward error, not the bind-space displacement in a nearly singular direction.
    ratio = np.linalg.norm(np.einsum("nij,nj->ni", a, delta), axis=1) / (scale * 3e-5)
    limit = np.divide(np.tanh(ratio), ratio, out=np.ones_like(ratio), where=ratio > 0)
    return inverse + limit[:, None] * delta


def _bones(ctx):
    sk = ctx.skeleton
    head = (ctx.palette @ np.linalg.inv(sk.inverse_bind_matrices))[:, :3, 3]
    tail = head.copy()
    for j in range(len(head)):
        children = np.flatnonzero(sk.parents == j)
        if len(children):
            tail[j] = head[children].mean(0)
        elif sk.parents[j] >= 0:
            tail[j] += (head[j] - head[sk.parents[j]]) * 0.5
    return head, tail


def _nearest_bone(x, head, tail, pool):
    best, joint = np.full(len(x), np.inf), np.zeros(len(x), int)
    for j in pool:
        d = tail[j] - head[j]
        a = x - head[j]
        t = np.clip(a @ d / (d @ d if d.any() else 1.0), 0, 1)
        dist = np.square(a - t[:, None] * d).sum(1)
        better = dist < best
        joint[better], best[better] = j, dist[better]
    return joint


def _one_hot(j, n):
    w = np.zeros((len(j), n))
    w[np.arange(len(w)), j] = 1
    return w


def _chain(ctx, x, body_seed, head, tail, hit):
    chain = np.array(ctx.target.chain)
    if not len(chain):
        raise ValueError("chain mode requires bone_chain")
    if any(ctx.skeleton.parents[b] != a for a, b in zip(chain, chain[1:])):
        raise ValueError("bone_chain must follow parent-child edges")
    path = np.vstack((head[chain], tail[chain[-1]]))
    seg = np.diff(path, axis=0)
    length = np.linalg.norm(seg, axis=1)
    arc = np.r_[0.0, length.cumsum()]
    nearest = _nearest_bone(x, path[:-1], path[1:], range(len(seg)))
    d = seg[nearest]
    rel = x - path[nearest]
    dot = np.einsum("ij,ij->i", rel, d)
    u = np.clip(
        np.divide(dot, length[nearest] ** 2, out=np.zeros_like(dot), where=length[nearest] > 0),
        0,
        1,
    )
    radius = max(0.005 * ctx.scale, 0.7 * length[0])
    t = _smooth((arc[nearest] + u * length[nearest] - radius) / radius)
    t *= _smooth(np.linalg.norm(x - hit.points, axis=1) / radius)
    root = ctx.target.joint
    if root is None or root in chain:
        root = ctx.skeleton.parents[chain[0]]
    root = int(root) if root >= 0 else int(chain[0])
    body = body_seed.copy()
    body[:, chain] = 0
    # Restrict the socket to the attachment branch rather than an adjacent limb.
    allowed = np.flatnonzero(_joint_distances(ctx.skeleton)[root] <= 2)
    body[:, np.setdiff1d(np.arange(len(head)), allowed)] = 0
    body[body.sum(1) < 1e-12, root] = 1
    w = body / body.sum(1, keepdims=True) * (1 - t[:, None])
    s = np.clip(nearest + u - 0.5, 0, len(chain) - 1)
    i = np.floor(s).astype(int)
    np.add.at(w, (np.arange(len(w)), chain[i]), t * (1 - (s - i)))
    np.add.at(w, (np.arange(len(w)), chain[np.ceil(s).astype(int)]), t * (s - i))
    return w


def _joint_distances(sk):
    ids = np.flatnonzero(sk.parents >= 0)
    g = sparse.csr_matrix((np.ones(len(ids)), (ids, sk.parents[ids])), shape=(len(sk.names),) * 2)
    return shortest_path(g, directed=False, unweighted=True)


def _branch_pool(ctx, head, tail, pool):
    side = unit(np.cross(ctx.up, ctx.forward))
    parents = ctx.skeleton.parents
    origin = head[parents < 0].mean(0)
    # Girdle siblings may have exactly coincident heads on the spine. Their
    # outgoing segments, not their names or order, distinguish those branches.
    boundary = 0.035 * ctx.scale
    offset = abs((head - origin) @ side)
    lateral = offset > boundary
    for j in np.flatnonzero(~lateral & (abs((tail - origin) @ side) > boundary)):
        children = parents == j
        lateral[j] = children.any() and (offset[children] > boundary).all()
    allowed = set(pool)
    frontier = set(pool)
    for _ in range(2):
        reached = set()
        for j in sorted(frontier):
            if parents[j] >= 0:
                reached.add(parents[j])
            if not lateral[j]:
                reached.update(
                    np.flatnonzero((parents == j) & ((j in pool) | (offset <= boundary)))
                )
        frontier = reached - allowed
        allowed.update(reached)
    return np.isin(np.arange(len(head)), sorted(allowed))


def _restrict_donor(x, posed, donor, hit, tri, w, allowed):
    w[:, ~allowed] = 0
    weak = w.sum(1) < 0.25
    if not weak.any() or donor is None:
        return
    # Accumulate by corner (rather than allocating a dense faces x 3 x joints tensor).
    face_weights = sum(donor[posed.faces[:, i]] for i in range(3))
    ids = np.flatnonzero(allowed[face_weights.argmax(1)])
    if not len(ids):
        return
    sub = _cached_sub_surface(posed, ids)
    local = sub.closest(x[weak])
    hit.faces[weak] = ids[local.faces]
    tri[weak] = posed.faces[hit.faces[weak]]
    hit.points[weak], hit.barycentric[weak], hit.normals[weak] = (
        local.points,
        local.barycentric,
        local.normals,
    )
    w[weak] = np.maximum(0, np.einsum("ni,nij->nj", local.barycentric, donor[tri[weak]]))
    w[:, ~allowed] = 0


def _bilateral_weights(ctx, mesh, head, tail, allowed, w):
    """Average corresponding *fields*, not vertex totals on uneven tessellations."""
    plane = Sagittal(ctx)
    if not plane.centered(mesh):
        return w
    root = head[ctx.skeleton.parents < 0].mean(0)

    def mirror(p):
        return (p - root) @ plane.reflection + root

    err = np.maximum(
        np.linalg.norm(mirror(head)[:, None] - head, axis=2),
        np.linalg.norm(mirror(tail)[:, None] - tail, axis=2),
    )
    # Keep the correspondence inside the same generation, even for coincident joint heads.
    dist = _joint_distances(ctx.skeleton)
    generation = dist[:, ctx.skeleton.parents < 0].min(1)
    err[generation[:, None] != generation] = np.inf
    pair = err.argmin(1)
    ids = np.flatnonzero(allowed)
    parents = ctx.skeleton.parents
    same_branch = (parents[ids] < 0) | (parents[pair[ids]] == pair[np.maximum(0, parents[ids])])
    if (
        not np.array_equal(pair[pair[ids]], ids)
        or not allowed[pair[ids]].all()
        or not same_branch.all()
        or err[ids, pair[ids]].max() > 0.035 * ctx.scale
    ):
        return w
    v = mesh.vertices
    center = plane.pivot(mesh)
    q = (v - center) @ plane.reflection + center
    hit = Surface.cached(mesh).closest(q)
    near = np.linalg.norm(q - hit.points, axis=1) < 0.025 * mesh.extent
    locked = np.asarray(mesh.attributes.get("_HANG", np.zeros(len(v)))).reshape(-1) >= 1
    use = near & ~locked
    tri = mesh.faces[hit.faces[use]]
    reflected = np.einsum("ni,nij->nj", hit.barycentric[use], w[:, pair[ids]][tri])
    w[np.ix_(use, ids)] = 0.5 * (w[np.ix_(use, ids)] + np.maximum(0, reflected))
    return w


def _solve_cholespy(a, b):
    import cholespy

    # Independent connected blocks avoid a monolithic sparse ordering on split shells.
    n, labels = sparse.csgraph.connected_components(a, directed=False)
    result = np.zeros_like(b)
    for k in range(n):
        ids = np.flatnonzero(labels == k)
        block = a[ids][:, ids].tocoo()
        solver = cholespy.CholeskySolverD(
            len(ids),
            block.row.astype(np.int32),
            block.col.astype(np.int32),
            block.data.copy(),
            cholespy.MatrixType.COO,
        )
        rhs = np.ascontiguousarray(b[ids])
        out = np.zeros_like(rhs)
        solver.solve(rhs, out)
        result[ids] = out
    return result


def _solve(a, b, backend, *, x0=None):
    a = a.tocsc()
    a.sum_duplicates()
    a.sort_indices()
    if backend == "splu":
        if a.shape[0] > 2000:
            try:
                return _solve_cholespy(a, b)
            except Exception:
                pass
        return splu(a).solve(b)
    try:
        return _solve_cholespy(a, b)
    except ImportError as exc:
        raise PluginUnavailable("W3 requires rigfit[cholespy]") from exc


def _interpolate(x, f, weights, dist, normal, locked, fallback, backend):
    w = weld(x, f)
    valid = np.zeros(len(w.vertices), bool)
    valid[w.faces.ravel()] = True
    src = w.first
    ww = weights[src].copy()
    alignment = np.einsum("ij,ij->i", vertex_normals(w.vertices, w.faces), normal[src])
    matched = (
        valid
        & (dist[src] <= max(0.002, np.quantile(dist[src][valid], 0.22)))
        & (alignment >= np.cos(np.pi / 6))
    )
    fixed = matched | locked[src]
    seeds = np.flatnonzero(fixed)
    nearest = np.full(len(src), -1)
    if len(seeds):
        _, _, nearest = dijkstra(
            graph(w.faces, len(src)),
            directed=False,
            indices=seeds,
            min_only=True,
            return_predecessors=True,
            unweighted=True,
        )
    reachable = nearest >= 0
    ww[reachable] = ww[nearest[reachable]]
    ww[~reachable] = fallback[src[~reachable]]
    free = valid & ~fixed
    info = {
        "strict_matches": int(matched.sum()),
        "unmatched_vertices": int((valid & ~reachable).sum()),
        "free_rows": int(free.sum()),
        "backend": backend,
    }
    if free.any():
        lap, mass = cotangent(w.vertices, w.faces)
        inv_mass = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)
        energy = (lap.T @ sparse.diags(inv_mass) @ lap).tocsr()
        diag = energy.diagonal()[free]
        screen = 0.035 * np.minimum(diag, np.quantile(diag, 0.95)) + 1e-8
        a = energy[free][:, free] + sparse.diags(screen)
        cols = np.flatnonzero(ww.max(0) > 0)
        rhs = screen[:, None] * ww[free][:, cols] - energy[free][:, ~free] @ ww[~free][:, cols]
        ww[np.ix_(free, cols)] = np.maximum(
            0.0, _solve(a, rhs, backend, x0=ww[free][:, cols])
        )
        bad = ww.sum(1) < 1e-12
        ww[bad] = fallback[src[bad]]
        ww /= ww.sum(1, keepdims=True)
    return ww[w.inverse], info


def _rigid(ctx, part, m, instances, head, tail):
    if instances:
        j = np.zeros(len(m.vertices), int)
        for lo, hi, bone in instances:
            j[lo:hi] = bone
        return j
    if ctx.target.joint is not None and part.mode != "paired_rigid":
        return np.full(len(m.vertices), ctx.target.joint)
    labels = components(m) if part.mode == "paired_rigid" else np.zeros(len(m.vertices), int)
    centers = np.column_stack([np.bincount(labels, a) / np.bincount(labels) for a in m.vertices.T])
    pool = ctx.target.chain or tuple(range(len(head)))
    if (
        part.mode == "paired_rigid"
        and ctx.target.joint is not None
        and ctx.target.mirror_joint is not None
    ):
        pool = (ctx.target.joint, ctx.target.mirror_joint)
    return _nearest_bone(centers, head, tail, pool)[labels]


@dataclass
class _PosePatch:
    points: np.ndarray
    rotation: np.ndarray
    colliders: tuple
    search_points: np.ndarray | None = None

    def _active_surfaces(self, points: np.ndarray):
        p_lo = points.min(0)
        p_hi = points.max(0)
        out = []
        for mesh, lo, hi in self.colliders:
            if np.any(p_hi < lo) or np.any(p_lo > hi):
                continue
            out.append(Surface.cached(mesh))
        return out

    def depth(self, shift, *, full=False):
        pts = self.points if (full or self.search_points is None) else self.search_points
        points = pts + self.rotation @ shift
        worst = 0.0
        for surface in self._active_surfaces(points):
            lo, hi = surface.bounds
            near = ((points >= lo) & (points <= hi)).all(1)
            if not near.any():
                continue
            cand = points[near]
            inside = surface.inside(cand)
            if inside.any():
                p_in = cand[inside]
                d = np.linalg.norm(p_in - surface.closest(p_in).points, axis=1)
                if len(d):
                    worst = max(worst, float(d.max()))
        return worst

    def attached(self, mesh, delta, gap, tol):
        shift = self.rotation @ delta
        if self.depth(delta, full=True) > self.depth(np.zeros(3), full=True) + tol:
            return False
        original = mesh.with_vertices(self.points[: len(mesh.vertices)])
        trial = original.with_vertices(original.vertices + shift)
        surfaces = self._active_surfaces(
            np.vstack((original.vertices, trial.vertices))
        )
        if sum(count_crossings(trial, s.mesh) for s in surfaces) > sum(
            count_crossings(original, s.mesh) for s in surfaces
        ):
            return False
        pts = self.points if self.search_points is None else self.search_points
        for s in surfaces:
            ds = np.linalg.norm(pts - s.closest(pts).points, axis=1)
            near = ds <= 2 * gap + tol
            if near.any():
                q = pts[near] + shift
                if np.median(np.linalg.norm(q - s.closest(q).points, axis=1) - ds[near]) > tol:
                    return False
        return True


def _harmonize(ctx, mesh, joints, grounded=False):
    """Relieve pose-induced excess only, preserving the seated fitting-pose attachment."""
    budget = min(ctx.scale * min(ctx.config.harmonize_ratio, 0.004), 0.006)
    if not ctx.poses or not budget:
        return mesh.vertices, {}
    out, changes = mesh.vertices.copy(), {}
    def _box(colliders):
        return tuple((m, m.vertices.min(0), m.vertices.max(0)) for m in colliders if len(m.vertices))

    fit_stack = (ctx.palette, _box(ctx.colliders))
    rest_palette = ctx.skeleton.palette()
    stacks, reference = [], fit_stack
    for palette, colliders in zip(ctx.poses, ctx.posed_colliders):
        if np.array_equal(palette, ctx.palette):
            continue
        stack = palette, _box(colliders)
        if np.array_equal(palette, rest_palette):
            reference = stack
        else:
            stacks.append(stack)
    if reference is not fit_stack:
        stacks.append(fit_stack)
    if not stacks:
        return mesh.vertices, {}
    plane = Sagittal(ctx)
    meshes, subsets, bones, samples = [], [], [], []
    for j in np.unique(joints):
        ids = np.flatnonzero(joints == j)
        f = mesh.faces[np.all(joints[mesh.faces] == j, axis=1)]
        if not len(f):
            continue
        f = np.searchsorted(ids, f)
        x = out[ids]
        meshes.append(Mesh(x, f))
        subsets.append(ids)
        bones.append(j)
        fc = x[f[np.linspace(0, len(f) - 1, min(len(f), 1024), dtype=int)]].mean(1)
        p = np.vstack((x, fc))
        if len(x) > 2048:
            p_sub = np.vstack(
                (x[np.linspace(0, len(x) - 1, 2048, dtype=int)], fc[: min(len(fc), 512)])
            )
        else:
            p_sub = None

        def at(stack):
            palette, surfaces = stack
            if palette is ctx.palette:
                return _PosePatch(p, np.eye(3), surfaces, p_sub)
            mat = palette[j] @ np.linalg.pinv(ctx.palette[j])
            return _PosePatch(
                apply(mat, p),
                mat[:3, :3],
                surfaces,
                None if p_sub is None else apply(mat, p_sub),
            )

        anchors = [at(reference)]
        if reference is not fit_stack:
            anchors.append(_PosePatch(p, np.eye(3), fit_stack[1], p_sub))
        samples.append((anchors, [at(stack) for stack in stacks]))

    tol = max(1e-6, 0.25 * ctx.config.gap_ratio) * ctx.scale
    head, tail = _bones(ctx)
    sites = (head + tail) / 2
    offset = sites @ plane.side - plane.mid
    for group in plane.groups(meshes):
        j = bones[group[0]]
        if len(group) == 1 and abs(offset[j]) > 0.035 * ctx.scale:
            other = sites[j] - 2 * offset[j] * plane.side
            if np.any(
                (offset * offset[j] < 0)
                & (np.linalg.norm(sites - other, axis=1) < 0.035 * ctx.scale)
            ):
                # Its bilateral attachment exists, but is not in this call's
                # pose audit. Preserve S5 rather than independently shifting it.
                continue
        mats = (np.eye(3), plane.reflection)
        zero = np.zeros(3)
        rest_pen = [samples[i][0][0].depth(zero) for i in group]

        def loss(shift):
            return max(
                max(patch.depth(mat @ shift) for patch in samples[i][1]) - pen
                for i, mat, pen in zip(group, mats, rest_pen)
            )

        initial = value = loss(zero)
        if initial <= tol:
            continue
        best = zero
        dirs = [ctx.forward] if grounded else [ctx.forward, ctx.up]
        if len(group) > 1 or not plane.centered(meshes[group[0]]):
            off = meshes[group[0]].vertices.mean(0) @ plane.side - plane.mid
            dirs.append(plane.side if off >= 0 else -plane.side)
        for step in (0.65, 0.32, 0.15):
            origin = best
            for dr in np.vstack((dirs, -np.array(dirs))):
                trial = origin + dr * budget * step
                if np.linalg.norm(trial) > budget:
                    continue
                score = loss(trial)
                if score < value:
                    best, value = trial, score
        if value >= 0.9 * initial:
            continue
        value = max(
            max(patch.depth(mat @ best, full=True) for patch in samples[i][1])
            - samples[i][0][0].depth(mat @ best, full=True)
            for i, mat in zip(group, mats)
        )
        initial_full = max(
            max(patch.depth(zero, full=True) for patch in samples[i][1])
            - samples[i][0][0].depth(zero, full=True)
            for i, mat in zip(group, mats)
        )
        if value >= 0.9 * initial_full:
            continue
        if all(
            anchor.attached(meshes[i], mat @ best, ctx.scale * ctx.config.gap_ratio, tol)
            for i, mat in zip(group, mats)
            for anchor in samples[i][0]
        ):
            for i, mat in zip(group, mats):
                shift = mat @ best
                out[subsets[i]] += shift
                changes[ctx.skeleton.names[bones[i]]] = {
                    "shift_m": shift.tolist(),
                    "before": float(initial),
                    "after": float(value),
                }
    return out, changes


class W0:
    backend = None

    def transfer(self, ctx, part, placement, contact):
        mesh = contact.mesh
        if ctx.skeleton is None:
            return SkinResult(mesh, mesh, {"static": True})
        n = len(ctx.skeleton.names)
        head, tail = _bones(ctx)
        pool = ctx.target.chain or ((ctx.target.joint,) if ctx.target.joint is not None else ())
        nearest = _nearest_bone(mesh.vertices, head, tail, pool or range(n))
        fallback = _one_hot(nearest, n)
        posed_donor, surface = _posed_donor(ctx.bind_body, ctx.palette)
        x = mesh.vertices
        hit = surface.closest(x)
        tri = posed_donor.faces[hit.faces]
        donor = ctx.bind_body.skin.dense(n) if ctx.bind_body.skin is not None else None
        info = {}
        if self.backend is None:
            w = donor[cKDTree(posed_donor.vertices).query(x)[1]] if donor is not None else fallback
        elif part.mode in _RIGID:
            joints = placement.vertex_joints
            if joints is None:
                joints = _rigid(ctx, part, mesh, placement.instances, head, tail)
            w = _one_hot(joints, n)
            if part.mode not in ("hinge", "socket"):
                x, info["rigid_clearance"] = _harmonize(
                    ctx, mesh, joints, part.mode == "single_boot" and not part.preplaced
                )
            hit = surface.closest(x)
            tri = posed_donor.faces[hit.faces]
        else:
            w = (
                np.einsum("ni,nij->nj", hit.barycentric, donor[tri])
                if donor is not None
                else fallback.copy()
            )
            np.maximum(w, 0, out=w)
            if part.mode == "chain" and part.bone_chain:
                w = _chain(ctx, x, w, head, tail, hit)
            elif part.mode == "strap" and part.bone_chain and len(ctx.target.chain) >= 2:
                a, b = ctx.target.chain[0], ctx.target.chain[-1]
                axis = head[b] - head[a]
                if not axis.any():
                    raise ValueError("strap endpoints coincide")
                u = np.clip((x - head[a]) @ axis / (axis @ axis), 0, 1)
                w = np.zeros_like(w)
                w[:, a], w[:, b] = 1 - u, u
            else:
                isolate = pool and part.mode not in ("sleeved", "tube", "tube_ik", "chain")
                if isolate:
                    allowed = _branch_pool(ctx, head, tail, pool)
                    _restrict_donor(x, posed_donor, donor, hit, tri, w, allowed)
                else:
                    distances = _joint_distances(ctx.skeleton)
                    w[distances[nearest] > (2 if pool else 3)] = 0
                bad = w.sum(1) < 1e-12
                w[bad] = fallback[bad]
                w /= w.sum(1, keepdims=True)
                walls = np.asarray(part.wall_pairs, int).reshape(-1, 2)
                if np.any(walls < 0) or np.any(walls >= len(x)):
                    raise ValueError("wall pair outside part")
                outer = np.ones(len(x), bool)
                outer[walls[:, 1]] = False
                f = mesh.faces[outer[mesh.faces].all(1)]
                if len(f):
                    hang = np.asarray(mesh.attributes.get("_HANG", np.zeros(len(x)))).reshape(-1)
                    w, info = _interpolate(
                        (x - x.mean(0)) / ctx.scale,
                        f,
                        w,
                        np.linalg.norm(x - hit.points, axis=1) / ctx.scale,
                        hit.normals,
                        hang >= 1,
                        w if isolate else fallback,
                        self.backend,
                    )
                if isolate and len(pool) > 1:
                    w = _bilateral_weights(ctx, placement.mesh, head, tail, allowed, w)
                w[walls[:, 1]] = w[walls[:, 0]]
        skin = quantize(w, ctx.config.influences)
        y = None
        if self.backend is not None and part.mode in _RIGID:
            ids = np.unique(joints)
            if np.all(np.linalg.svd(ctx.palette[ids, :3, :3], compute_uv=False)[:, -1] >= 0.002):
                # A locked joint has an exact inverse. Blending its offsets with
                # unrelated donor triangles would shear a seated rigid plate.
                y = np.empty_like(x)
                for j in ids:
                    sel = joints == j
                    y[sel] = apply(np.linalg.inv(ctx.palette[j]), x[sel])
        if y is None:
            y = bind_unpose(
                x,
                skin,
                ctx.palette,
                ctx.bind_body.vertices[tri],
                posed_donor.vertices[tri],
                hit,
                ctx.scale,
            )
        if np.array_equal(y, mesh.vertices) or np.allclose(
            y, mesh.vertices, rtol=0, atol=ctx.scale * 1e-14
        ):
            bound = replace(mesh, skin=skin)
        else:
            bound = replace(mesh.with_vertices(y, normals=vertex_normals(y, mesh.faces)), skin=skin)
        actual = lbs(bound.vertices, skin, ctx.palette)
        info["roundtrip_p99_mm"] = float(
            1000 * np.percentile(np.linalg.norm(actual - x, axis=1), 99)
        )
        fitted = replace(mesh.with_vertices(actual), skin=skin)
        return SkinResult(bound, fitted, info)


class W2(W0):
    backend = "splu"


class W3(W0):
    backend = "cholespy"
