import numpy as np

from rigfit.core.topology import components, cotangent, edges, unweld, weld
from rigfit.core.transforms import se3_exp, se3_log


def test_weld_preserves_split_ids(seam):
    w = weld(seam.vertices, seam.faces)
    assert len(w.vertices) == 4
    np.testing.assert_array_equal(unweld(w.vertices, w), seam.vertices)
    assert len(np.unique(components(seam))) == 1
    lap, mass = cotangent(w.vertices, w.faces)
    np.testing.assert_allclose(lap @ np.ones(4), 0)
    assert np.isclose(mass.sum(), 1)


def test_edge_incidence_preserves_shared_edges_and_sparse_large_ids():
    f = np.array([[0, 1, 2], [2, 1, 3]])
    for offset in (0, 2**40):
        e, multiplicity = edges(f + offset, return_counts=True)
        np.testing.assert_array_equal(e - offset, [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]])
        np.testing.assert_array_equal(multiplicity, [1, 1, 2, 1, 1])


def test_twist_roundtrip_and_bind_pose(humanoid):
    twist = np.array([2.0, -3, 1, 0.4, 0.8, -0.3])
    np.testing.assert_allclose(se3_log(se3_exp(twist)), twist)
    np.testing.assert_allclose(humanoid.skeleton.palette(), np.array([np.eye(4)] * 5), atol=1e-14)
