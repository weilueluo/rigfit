"""Transfer source joint indices and bind the fitted mesh with its exported weights."""

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra, shortest_path
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.topology import components, cotangent, edges, graph, unit, vertex_normals, weld
from rigfit.core.transforms import apply, evaluate, lbs
from rigfit.core.types import Mesh, SkinResult, SkinWeights
from rigfit.ports.registry import PluginUnavailable

__all__ = ["W0", "W2", "W3", "bind_unpose", "quantize"]

_RIGID = {"rigid", "single_boot", "paired_rigid", "hinge", "socket", "cap"}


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


def _solve(a, b, backend):
    a = a.tocsc()
    a.sum_duplicates()
    a.sort_indices()
    if backend == "splu":
        return splu(a).solve(b)
    try:
        import cholespy
    except ImportError as exc:
        raise PluginUnavailable("W3 requires rigfit[cholespy]") from exc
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
        ww[np.ix_(free, cols)] = np.maximum(0.0, _solve(a, rhs, backend))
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


def _harmonize(ctx, mesh, joints):
    """Search one bounded translation per locked joint against all sampled lower layers."""
    budget = ctx.scale * ctx.config.harmonize_ratio
    if not ctx.poses or not budget:
        return mesh.vertices, {}
    out, changes = mesh.vertices.copy(), {}
    stacks = [(ctx.palette, tuple(Surface(m) for m in ctx.colliders))]
    stacks.extend(
        (p, tuple(Surface(m) for m in colliders))
        for p, colliders in zip(ctx.poses, ctx.posed_colliders)
    )
    for j in np.unique(joints):
        ids = np.flatnonzero(joints == j)
        f = mesh.faces[np.all(joints[mesh.faces] == j, axis=1)]
        if not len(f):
            continue
        f = np.searchsorted(ids, f)
        e = edges(f)
        x = out[ids]
        local = Surface(Mesh(x, f))
        samples = []
        for palette, stack in stacks:
            mat = palette[j] @ np.linalg.pinv(ctx.palette[j])
            layers = []
            for s in stack:
                reverse = np.empty((0, 2, 3))
                if np.linalg.matrix_rank(mat[:3, :3]) == 3:
                    vertices = apply(np.linalg.inv(mat), s.mesh.vertices)
                    seg = vertices[edges(s.mesh.faces)]
                    intersects = (
                        (seg.min(1) <= x.max(0) + budget) & (seg.max(1) >= x.min(0) - budget)
                    ).all(1)
                    reverse = seg[intersects & np.any(seg[:, 1] != seg[:, 0], axis=1)]
                layers.append((s, reverse))
            samples.append((apply(mat, x), mat[:3, :3], layers))

        def loss(shift):
            worst = 0.0
            for xyz, r, stack in samples:
                v = xyz + shift @ r.T
                d = v[e[:, 1]] - v[e[:, 0]]
                valid = d.any(1)
                for s, reverse in stack:
                    if np.any(v.min(0) > s.mesh.vertices.max(0)) or np.any(
                        v.max(0) < s.mesh.vertices.min(0)
                    ):
                        continue
                    pen = np.maximum(-s.signed_distance(v), 0).max(initial=0) / ctx.scale
                    hits = s.rays(v[e[valid, 0]], d[valid]) <= 1
                    back = local.rays(reverse[:, 0] - shift, reverse[:, 1] - reverse[:, 0]) <= 1
                    worst = max(worst, pen + (hits.sum() + back.sum()) / max(1, len(e) + len(back)))
            return worst

        best = np.zeros(3)
        initial = value = loss(best)
        if initial == 0:
            continue
        for step in (0.65, 0.32, 0.15):
            origin = best
            for dr in np.vstack((np.eye(3), -np.eye(3))):
                trial = origin + dr * budget * step
                if np.linalg.norm(trial) > budget:
                    continue
                score = loss(trial)
                if score < value:
                    best, value = trial, score
        out[ids] += best
        changes[ctx.skeleton.names[j]] = {
            "shift_m": best.tolist(),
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
        posed_donor = evaluate(ctx.bind_body, ctx.palette)
        surface = Surface(posed_donor)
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
                x, info["rigid_clearance"] = _harmonize(ctx, mesh, joints)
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
                        fallback,
                        self.backend,
                    )
                w[walls[:, 1]] = w[walls[:, 0]]
        skin = quantize(w, ctx.config.influences)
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
