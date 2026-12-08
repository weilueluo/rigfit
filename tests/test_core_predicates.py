import sys

import numpy as np
import pytest

from rigfit.core.predicates import (
    count_crossings,
    crossing_pairs,
    edge_triangle_intersection,
    orient3d,
)
from rigfit.core.topology import edges


@pytest.mark.parametrize("z", [2.0**-1000, 1.0, 2.0**900])
def test_dyadic_orientation(z):
    points = np.eye(3) * z
    assert orient3d(*points, [0, 0, 0]) == 1
    assert orient3d(*points, points[0]) == 0


def test_coplanar_degenerate_and_touch():
    triangle = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert edge_triangle_intersection([[0, 0, -1], [0, 0, 0]], triangle)
    assert edge_triangle_intersection([[-1, 0.1, 0], [0.5, 0.1, 0]], triangle)
    assert not edge_triangle_intersection([[0.9, 0.9, 0], [1, 1, 0]], triangle)
    assert not edge_triangle_intersection([[0, 1, 0], [0, 2, 0]], [[0, 0, 0]] * 3)


def test_crossings_bidirectional(box):
    a, b = box(), box(center=(0.75, 0.15, 0.15))
    assert count_crossings(a, b) == count_crossings(b, a) > 0
    assert count_crossings(a, box(size=(0.5, 0.5, 0.5))) == 0


def test_scipy_broad_phase_keeps_long_edges_and_touches(monkeypatch, box):
    monkeypatch.setitem(sys.modules, "ipctk", None)
    a = box((10000, 0, 0), (20000, 0.2, 0.2))
    b = box((0, 0.1, 0))
    e = edges(a.faces)
    actual = {(int(i), int(j)) for ei, fi in crossing_pairs(a, e, b) for i, j in zip(ei, fi)}
    brute = edge_triangle_intersection(a.vertices[e][:, None], b.vertices[b.faces][None])
    assert actual and actual == set(zip(*np.where(brute)))
