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


@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_distance_rays_and_large_translation(box, backend):
    mesh = box(center=(1e8, -1e8, 1e8))
    s = Surface(mesh, backend=backend)
    p = mesh.vertices.mean(0) + [[0, 0, 0], [0, 0, 2]]
    np.testing.assert_allclose(s.signed_distance(p), [-0.5, 1.5])
    np.testing.assert_allclose(s.rays(p, [0, 0, -2]), [0.25, 0.75])
    flipped = Surface(Mesh(mesh.vertices, mesh.faces[:, ::-1]), backend=backend)
    assert flipped.signed_distance(p)[0] > 0
