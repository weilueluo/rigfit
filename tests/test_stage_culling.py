from dataclasses import replace

import numpy as np

from rigfit.core.types import FitConfig, Mesh, SkinWeights
from rigfit.stages.culling import C1, C2


def test_pose_sweep_retains_faces_exposed_in_motion(box):
    body = box()
    plate = Mesh(
        [[-0.7, -0.7, 0.51], [0.7, -0.7, 0.51], [0.7, 0.7, 0.51], [-0.7, 0.7, 0.51]],
        [[0, 1, 2], [0, 2, 3]],
    )
    j = np.zeros((4, 4), int)
    j[:, 0] = 1
    w = np.zeros((4, 4), float)
    w[:, 0] = 1
    plate = replace(plate, skin=SkinWeights(j, w))
    rest = np.stack((np.eye(4), np.eye(4)))
    posed = rest.copy()
    posed[1, 0, 3] = 3
    cfg = FitConfig()
    original = body.faces.copy()
    static = C1().cull(body, [plate], (rest, posed), cfg)
    assert static.removed.sum() == 2
    assert static.reference is body
    assert len(static.display.faces) == len(original) - 2
    swept = C2().cull(body, [plate], (rest, posed), cfg)
    assert not swept.removed.any()
    np.testing.assert_array_equal(body.faces, original)
