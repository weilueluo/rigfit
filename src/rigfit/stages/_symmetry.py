"""Sagittal constraints shared by contact and pose clearance."""

import numpy as np

from rigfit.core.bvh import Surface
from rigfit.core.topology import face_normals, unit


class Sagittal:
    def __init__(self, ctx):
        self.side = unit(np.cross(ctx.up, ctx.forward))
        lateral = ctx.body.vertices @ self.side
        self.mid = (lateral.max() + lateral.min()) / 2
        self.scale = ctx.scale
        self.reflection = np.eye(3) - 2 * np.outer(self.side, self.side)

    def center(self, mesh):
        area = np.linalg.norm(face_normals(mesh.vertices, mesh.faces, normalize=False), axis=1)
        return (
            np.average(mesh.vertices[mesh.faces].mean(1), weights=area, axis=0)
            if area.any()
            else mesh.vertices.mean(0)
        )

    def pivot(self, mesh):
        c = self.center(mesh)
        s = mesh.vertices @ self.side
        return c + ((s.min() + s.max()) / 2 - c @ self.side) * self.side

    def _error(self, src, dst):
        v = src.mesh.vertices
        p = v[np.linspace(0, len(v) - 1, min(768, len(v)), dtype=int)]
        p = (p - self.center(src.mesh)) @ self.reflection + self.center(dst.mesh)
        return np.quantile(np.linalg.norm(p - dst.closest(p).points, axis=1), 0.85) / dst.scale

    def centered(self, mesh):
        off = self.center(mesh) @ self.side - self.mid
        if abs(off) >= 0.08 * max(mesh.extent, 0.1 * self.scale):
            return False
        surf = Surface.cached(mesh)
        return self._error(surf, surf) < 0.025

    def groups(self, meshes):
        """Match opposite instances by position and reciprocal reflected geometry, not labels."""
        centers = [self.center(m) for m in meshes]
        left = set(range(len(meshes)))
        for i, c in enumerate(centers):
            if i not in left:
                continue
            left.remove(i)
            off = c @ self.side - self.mid
            target = c - 2 * off * self.side
            for j in sorted(left, key=lambda j: (np.linalg.norm(centers[j] - target), j)):
                reach = 0.12 * max(meshes[i].extent, meshes[j].extent, 0.1 * self.scale)
                if (centers[j] @ self.side - self.mid) * off >= 0 or np.linalg.norm(
                    centers[j] - target
                ) > reach:
                    continue
                a, b = Surface.cached(meshes[i]), Surface.cached(meshes[j])
                if max(self._error(a, b), self._error(b, a)) < 0.025:
                    left.remove(j)
                    yield (i, j)
                    break
            else:
                yield (i,)
