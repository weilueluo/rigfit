import numpy as np
import pytest

from rigfit.core.topology import join_meshes
from rigfit.core.transforms import so3_exp, transform_mesh
from rigfit.stages.qa import layer_stack, measure_shape, pose_stress


def test_nested_surfaces_have_no_crossings_but_fail_containment(box):
    base = box()
    inner = box(size=(0.5, 0.5, 0.5))
    r = layer_stack({"base": base, "insert": inner})
    assert r["raw_crossings"] == 0 and not r["clear_at_sample"]
    assert r["swallowed_components"] == 1
    assert r["p99_penetration_mm"] == pytest.approx(250)
    with pytest.raises(ValueError, match="unculled"):
        layer_stack({"base": base, "insert": inner}, body_culled=True)
    assert (
        layer_stack(
            {"base": box(center=(10, 0, 0)), "insert": inner}, body_culled=True, reference_body=base
        )["swallowed_components"]
        == 1
    )


def test_raw_reference_stitches_and_strain(seam):
    x = seam.vertices.copy()
    x[3] += [0.015, 0, 0]
    r = measure_shape(seam, seam.with_vertices(x), initial_penetration_mm=5)
    assert r["raw_seam_tear_mm"] == pytest.approx(15)
    assert r["edge_strain_p99"] > 0
    assert r["displacement_efficiency"] > 0


def test_rigid_rotation_and_relative_component_drift(box):
    m = join_meshes((box(), box(center=(2, 0, 0))))
    mat = np.eye(4)
    mat[:3, :3] = so3_exp([1.7, 0.3, 0.2])
    changed = transform_mesh(m, mat)
    quality = measure_shape(m, changed, mode="rigid")
    assert quality["component_coherence_mm"] < 1e-9 and quality["inverted_faces"] == 0
    x = changed.vertices.copy()
    x[8:] += [0, 0.03, 0]
    assert measure_shape(m, changed.with_vertices(x), mode="rigid")[
        "component_coherence_mm"
    ] == pytest.approx(30)


def test_pose_motion_uses_unculled_body_and_all_layers(box, humanoid):
    sk = humanoid.skeleton
    p = sk.rest_local.copy()
    p[2, 0, 3] += 1
    r = pose_stress(
        {"base": humanoid.meshes[0], "insert": box((1, 0, 1.6), (0.1, 0.1, 0.1))},
        (sk.palette(), sk.palette(p)),
    )
    assert r["poses"][0]["swallowed_components"] == 0
    assert r["poses"][1]["swallowed_components"] == 1
