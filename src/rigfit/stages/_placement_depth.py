"""Orthographic pixel-center ray depths when no native raycasting backend is installed."""

import numpy as np


def pixel_depth(vertices, faces, projection, direction, near, lo, hi):
    """Interpolate ray parameters over projected triangles, clipped to a pixel rectangle."""
    w, h = hi - lo
    depth = np.full((h, w), np.inf)
    xy = vertices @ projection[:, :3].T + projection[:, 3]
    tri = xy[faces]
    start = np.maximum(np.ceil(tri.min(1) - 1e-8).astype(int), lo)
    stop = np.minimum(np.floor(tri.max(1) + 1e-8).astype(int) + 1, hi)
    a, b, c = tri.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    keep = (stop > start).all(1) & (det != 0)
    widths, heights = (stop[keep] - start[keep]).T
    start = start[keep]
    a, u, v, det = a[keep], u[keep], v[keep], det[keep]
    z0, z1, z2 = (vertices @ direction - near)[faces[keep]].T
    ends = np.cumsum(widths * heights)
    begins = ends - widths * heights
    # Bound memory even for many large overlapping triangles.
    for first in range(0, int(ends[-1]) if len(ends) else 0, 65536):
        i = np.arange(first, min(first + 65536, ends[-1]))
        face = np.searchsorted(ends, i, side="right")
        y, x = np.divmod(i - begins[face], widths[face])
        x += start[face, 0]
        y += start[face, 1]
        dx, dy = x - a[face, 0], y - a[face, 1]
        s = (dx * v[face, 1] - dy * v[face, 0]) / det[face]
        t = (dy * u[face, 0] - dx * u[face, 1]) / det[face]
        z = (1 - s - t) * z0[face] + s * z1[face] + t * z2[face]
        hit = (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10) & (z >= 0)
        np.minimum.at(depth, (y[hit] - lo[1], x[hit] - lo[0]), z[hit])
    return depth
