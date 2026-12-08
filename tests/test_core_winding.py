import numpy as np
import pytest

from rigfit.core.bvh import Surface
from rigfit.core.types import Mesh
from rigfit.core.winding import FastWindingNumber, exact_winding_number


def test_closed_open_and_nested_degree(cylinder):
    m = cylinder()
    p = np.random.default_rng(42).uniform(-1.5, 1.5, (100, 3))
    for f in (m.faces, m.faces[:-20], np.vstack((m.faces, m.faces))):
        fast = FastWindingNumber(m.vertices, f)
        np.testing.assert_allclose(fast(p), exact_winding_number(m.vertices, f, p), atol=0.0008)
    assert FastWindingNumber(m.vertices, np.vstack((m.faces, m.faces)))([[0, 0, 0]])[0] == 2


def test_boundary_threshold_and_shared_projected_ray(cylinder):
    m = cylinder()
    # The boundary correction of an open disk approaches ±1/2 on its two sides.
    top = m.faces[(m.vertices[m.faces, 2] == m.vertices[:, 2].max()).all(1)]
    p = m.vertices[top[0]].mean(0) + [[0, 0, 1e-7], [0, 0, -1e-7]]
    np.testing.assert_allclose(
        FastWindingNumber(m.vertices, top)(p), exact_winding_number(m.vertices, top, p), atol=1e-10
    )
    direction = np.array([-0.312731, 0.187193, 1.0])
    q = m.vertices[::3] - 0.3 * direction
    np.testing.assert_allclose(
        FastWindingNumber(m.vertices, m.faces)(q),
        exact_winding_number(m.vertices, m.faces, q),
        atol=1e-10,
    )


@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_distance_rays_and_large_translation(box, backend):
    mesh = box(center=(1e8, -1e8, 1e8))
    s = Surface(mesh, backend=backend)
    p = mesh.vertices.mean(0) + [[0, 0, 0], [0, 0, 2]]
    np.testing.assert_allclose(s.signed_distance(p), [-0.5, 1.5])
    np.testing.assert_allclose(s.rays(p, [0, 0, -2]), [0.25, 0.75])
    flipped = Surface(Mesh(mesh.vertices, mesh.faces[:, ::-1]), backend=backend)
    assert flipped.signed_distance(p)[0] > 0


def test_inside_routes_split_closed_open_nested_and_reversed_shells(box):
    from rigfit.core.topology import join_meshes

    outside = box(size=(2, 2, 2))
    inner = box()
    split = Mesh(inner.vertices[inner.faces.ravel()], np.arange(inner.faces.size).reshape(-1, 3))
    queries = [[0.123, 0.234, 0.345], [0.83, 0.1, 0], [1.01, 0, 0]]
    for m in (
        split,
        join_meshes((outside, inner)),
        Mesh(inner.vertices, inner.faces[:, ::-1]),
        Mesh(inner.vertices, inner.faces[:-2]),
        join_meshes((inner, inner)),
    ):
        s = Surface(m)
        np.testing.assert_array_equal(
            s.inside(queries), exact_winding_number(m.vertices, m.faces, queries) > 0.5
        )
        assert s.is_watertight == (len(m.faces) != len(inner.faces) - 2)
    assert Surface(split).signed_distance([[0.5, 0.12, -0.1]])[0] == 0
