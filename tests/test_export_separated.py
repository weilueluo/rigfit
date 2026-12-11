"""CPU unit tests for separated-part GLB export and assembly.json manifest."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rigfit import (
    GltfCodec,
    PartExportInfo,
    export_assembled_glb,
    export_separated_parts,
    load_separated_assembly,
)
from rigfit.core.transforms import transform_mesh
from rigfit.pipeline.export import (
    GLTF_TO_SOLVER,
    SOLVER_TO_GLTF,
    compute_layer_indices,
    mirror_proper_rotation,
    reconstruct_part_world_mesh,
    solver_se3_to_gltf,
)


def _se3_from_rot_t(rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t
    return mat


def _mirror_mesh_world(mesh, side_axis: np.ndarray, name: str):
    """Mirror a mesh in solver world space across the plane through origin normal to side_axis."""
    s = np.asarray(side_axis, dtype=np.float64)
    s = s / np.linalg.norm(s)
    m_ref = np.eye(3, dtype=np.float64) - 2.0 * np.outer(s, s)
    verts = mesh.vertices @ m_ref.T
    faces = mesh.faces[:, [0, 2, 1]].copy()  # flip winding to keep outward normals
    return replace(mesh, vertices=verts, faces=faces, name=name)


def _build_demo_parts(box):
    # 1. Rigid helmet rotated + scaled + placed at head height
    r_helmet = Rotation.from_euler("xyz", [12.0, -18.0, 35.0], degrees=True).as_matrix()
    m_helmet_local = box(size=(0.30, 0.26, 0.28), name="helmet")
    m_helmet_world = transform_mesh(
        m_helmet_local, _se3_from_rot_t(r_helmet, np.array([0.02, -0.01, 1.65]))
    )

    # 2. Draped cape with nonlinear vertex deformation baked in
    r_cape = Rotation.from_euler("xyz", [-8.0, 5.0, 15.0], degrees=True).as_matrix()
    m_cape_local = box(size=(0.55, 0.12, 0.85), name="cape")
    deformed_v = m_cape_local.vertices.copy()
    deformed_v[:, 1] += 0.04 * np.sin(deformed_v[:, 2] * 3.0)
    deformed_v[:, 0] *= 1.0 + 0.12 * (0.5 - deformed_v[:, 2])
    m_cape_world = transform_mesh(
        replace(m_cape_local, vertices=deformed_v),
        _se3_from_rot_t(r_cape, np.array([0.0, 0.22, 1.05])),
    )

    # 3. Bilateral rigid pauldron pair mirrored across +X sagittal plane
    side_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    r_pauldron = Rotation.from_euler("xyz", [20.0, 30.0, -25.0], degrees=True).as_matrix()
    m_pauldron_local = box(size=(0.22, 0.24, 0.18), name="pauldron")
    m_pauldron_world = transform_mesh(
        m_pauldron_local, _se3_from_rot_t(r_pauldron, np.array([0.34, 0.02, 1.38]))
    )
    m_pauldron_mir_world = _mirror_mesh_world(m_pauldron_world, side_axis, name="pauldron_mirror")
    r_pauldron_mir = mirror_proper_rotation(r_pauldron, side_axis)

    parts = [m_helmet_world, m_cape_world, m_pauldron_world, m_pauldron_mir_world]
    part_info = {
        "helmet": PartExportInfo(
            source_part="helmet.glb",
            kinematic_class="rigid",
            attachment_mode="rigid_mounted",
            deformed=False,
            rotation_solver=r_helmet,
            stage4_scale=(1.05, 1.02, 1.04),
            stage5r_scale=1.03,
            stage5r_shift_solver_m=(0.01, -0.005, 0.002),
        ),
        "cape": PartExportInfo(
            source_part="cape.glb",
            kinematic_class="draped_shell",
            attachment_mode="surface_contact",
            deformed=True,
            rotation_solver=r_cape,
            stage4_scale=(1.0, 1.0, 1.0),
        ),
        "pauldron": PartExportInfo(
            source_part="pauldron.glb",
            kinematic_class="rigid",
            attachment_mode="surface_contact",
            deformed=False,
            rotation_solver=r_pauldron,
            stage4_scale=(0.95, 0.95, 0.95),
            split_bilateral=True,
        ),
        "pauldron_mirror": PartExportInfo(
            source_part="pauldron.glb",
            mirror_of="pauldron",
            kinematic_class="rigid",
            attachment_mode="surface_contact",
            deformed=False,
            rotation_solver=r_pauldron_mir,
            stage4_scale=(0.95, 0.95, 0.95),
            split_bilateral=True,
        ),
    }
    # layer_edges use RigFit's (outer, inner) convention: pauldron is worn over cape
    layer_edges = [("pauldron", "cape")]
    return parts, part_info, layer_edges, side_axis


def test_mirror_proper_rotation_preserves_so3() -> None:
    rng = np.random.default_rng(7)
    axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, -0.5]),
    ]
    special_rots = [
        np.eye(3),
        Rotation.from_euler("z", 90.0, degrees=True).as_matrix(),
        Rotation.from_euler("y", 90.0, degrees=True).as_matrix(),
        *[Rotation.random(random_state=rng).as_matrix() for _ in range(8)],
    ]
    for side in axes:
        for rot in special_rots:
            r_mir = mirror_proper_rotation(rot, side)
            assert np.allclose(r_mir.T @ r_mir, np.eye(3), atol=1e-7)
            assert np.isclose(np.linalg.det(r_mir), 1.0, atol=1e-7)


def test_compute_layer_indices_dag_mirror_and_cycle() -> None:
    # (outer, inner): vest over shirt, coat over vest, pauldron over coat
    idx, over = compute_layer_indices(
        ["shirt", "vest", "coat", "pauldron", "pauldron_mirror"],
        layer_edges=[("vest", "shirt"), ("coat", "vest"), ("pauldron", "coat")],
        mirror_of={"pauldron_mirror": "pauldron"},
    )
    assert idx == {
        "shirt": 0,
        "vest": 1,
        "coat": 2,
        "pauldron": 3,
        "pauldron_mirror": 3,
    }
    assert over["pauldron"] == ["coat"]
    assert over["pauldron_mirror"] == ["coat"]

    # Cycle resilience: must terminate cleanly and return valid non-negative integers
    cyc, _ = compute_layer_indices(["a", "b"], layer_edges=[("a", "b"), ("b", "a")])
    assert set(cyc.keys()) == {"a", "b"}
    assert all(v >= 0 for v in cyc.values())


def test_export_separated_local_roundtrip_and_gltf_math(humanoid, box, tmp_path: Path) -> None:
    base_mesh = humanoid.meshes[0]
    parts, part_info, layer_edges, side_axis = _build_demo_parts(box)

    out_dir = tmp_path / "hero_out"
    res = export_separated_parts(
        base_mesh,
        parts,
        out_dir,
        scene_name="hero",
        part_frame="local",
        skeleton=humanoid.skeleton,
        base_asset=humanoid,
        part_info=part_info,
        layer_edges=layer_edges,
        side_axis=side_axis,
    )

    manifest_path = res["manifest_path"]
    assert manifest_path == out_dir / "assembly.json"
    assert manifest_path.is_file()
    assert res["base_glb"].is_file()
    assert len(res["part_files"]) == 4

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    assert manifest["scene"] == "hero"
    assert manifest["part_frame"] == "local"
    assert manifest["coordinate_system"] == {
        "handedness": "right",
        "up_axis": "+Y",
        "forward_axis": "+Z",
        "units": "meters",
        "quaternion_order": "xyzw",
        "matrix_order": "row_major",
    }
    assert manifest["base"]["file"] == "base.glb"
    assert manifest["base"]["skinned"] is True
    assert manifest["base"]["joints"] == len(humanoid.skeleton.names)

    # Also export merged assembled GLB to compare world vertices directly
    assembled_glb = export_assembled_glb(
        base_mesh, parts, tmp_path / "hero_assembled.glb", skeleton=humanoid.skeleton
    )
    assembled_asset = GltfCodec().read(assembled_glb)
    assembled_by_name = {m.name: m for m in assembled_asset.meshes[1:]}

    # Load back via load_separated_assembly and check exact vertex + skeleton reconstruction
    loaded_asset, loaded_manifest = load_separated_assembly(manifest_path)
    assert loaded_manifest["scene"] == "hero"
    assert loaded_asset.skeleton is not None
    assert loaded_asset.skeleton.names == humanoid.skeleton.names
    assert loaded_asset.base_mesh_count == 1
    assert np.allclose(loaded_asset.meshes[0].vertices, base_mesh.vertices, atol=1e-5)

    by_name_in = {m.name: m for m in parts}
    by_name_out = {m.name: m for m in loaded_asset.meshes[loaded_asset.base_mesh_count :]}
    by_name_manifest = {p["name"]: p for p in manifest["parts"]}

    for name, orig_mesh in by_name_in.items():
        entry = by_name_manifest[name]

        # Pure SE(3) in glTF space
        assert entry["scale"] == [1.0, 1.0, 1.0]
        mat_g = np.asarray(entry["matrix_4x4"], dtype=np.float64)
        rot_g = mat_g[:3, :3]
        assert np.allclose(rot_g.T @ rot_g, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(rot_g), 1.0, atol=1e-6)

        q_xyzw = np.asarray(entry["rotation_quat_xyzw"], dtype=np.float64)
        assert np.isclose(np.linalg.norm(q_xyzw), 1.0, atol=1e-6)
        assert q_xyzw[3] >= -1e-9
        assert np.allclose(Rotation.from_quat(q_xyzw).as_matrix(), rot_g, atol=1e-6)

        # Local GLB must be centered around (0, 0, 0)
        local_asset = GltfCodec().read(out_dir / entry["file"])
        local_v_sol = local_asset.meshes[0].vertices
        local_mid = 0.5 * (local_v_sol.min(axis=0) + local_v_sol.max(axis=0))
        assert np.allclose(local_mid, 0.0, atol=1e-5)

        # Direct glTF-space matrix multiply matches assembled world vertices in glTF space!
        local_v_gltf = local_v_sol @ SOLVER_TO_GLTF[:3, :3].T
        placed_v_gltf = local_v_gltf @ rot_g.T + np.asarray(entry["position"], dtype=np.float64)
        expected_v_gltf = orig_mesh.vertices @ SOLVER_TO_GLTF[:3, :3].T
        assert np.allclose(placed_v_gltf, expected_v_gltf, atol=1e-5)

        # Reconstructed solver-space mesh matches both input mesh and assembled GLB mesh
        assert np.allclose(by_name_out[name].vertices, orig_mesh.vertices, atol=1e-5)
        assert np.allclose(by_name_out[name].vertices, assembled_by_name[name].vertices, atol=1e-5)

        # World bbox in manifest matches actual glTF vertices
        assert np.allclose(entry["bounds_world"]["min"], expected_v_gltf.min(axis=0), atol=1e-5)
        assert np.allclose(entry["bounds_world"]["max"], expected_v_gltf.max(axis=0), atol=1e-5)

    # Check semantic & provenance metadata
    assert by_name_manifest["helmet"]["kinematic_class"] == "rigid"
    assert by_name_manifest["helmet"]["attachment_mode"] == "rigid_mounted"
    assert by_name_manifest["helmet"]["deformed"] is False
    assert by_name_manifest["helmet"]["raw_transform"]["stage5r_scale"] == pytest.approx(1.03)
    assert by_name_manifest["cape"]["kinematic_class"] == "draped_shell"
    assert by_name_manifest["cape"]["deformed"] is True
    assert by_name_manifest["cape"]["layer_index"] == 0
    assert by_name_manifest["pauldron"]["layer_index"] == 1
    assert by_name_manifest["pauldron"]["layer_over"] == ["cape"]
    assert by_name_manifest["pauldron_mirror"]["mirror_of"] == "pauldron"
    assert by_name_manifest["pauldron_mirror"]["layer_index"] == 1
    assert by_name_manifest["pauldron_mirror"]["raw_transform"]["split_bilateral"] is True


def test_export_separated_world_frame_has_identity_transforms(box, tmp_path: Path) -> None:
    base_mesh = box(size=(0.6, 0.4, 1.8), center=(0.0, 0.0, 0.9), name="base")
    parts, part_info, layer_edges, side_axis = _build_demo_parts(box)

    out_dir = tmp_path / "world_out"
    res = export_separated_parts(
        base_mesh,
        parts,
        out_dir,
        scene_name="world_scene",
        part_frame="world",
        part_info=part_info,
        layer_edges=layer_edges,
        side_axis=side_axis,
    )
    manifest = res["manifest"]
    assert manifest["part_frame"] == "world"

    for entry in manifest["parts"]:
        assert entry["position"] == [0.0, 0.0, 0.0]
        assert entry["rotation_quat_xyzw"] == [0.0, 0.0, 0.0, 1.0]
        assert entry["scale"] == [1.0, 1.0, 1.0]
        assert np.allclose(entry["matrix_4x4"], np.eye(4), atol=1e-9)
        # world_pivot still records the true world center for downstream gizmos/physics
        assert len(entry["world_pivot"]) == 3
        assert len(entry["world_orientation_quat_xyzw"]) == 4

    loaded_asset, _ = load_separated_assembly(res["manifest_path"])
    by_name_out = {m.name: m for m in loaded_asset.meshes[loaded_asset.base_mesh_count :]}
    for orig in parts:
        assert np.allclose(by_name_out[orig.name].vertices, orig.vertices, atol=1e-5)


def test_base_source_verbatim_copy_and_filename_sanitization(box, tmp_path: Path) -> None:
    base_src = tmp_path / "src_base.glb"
    base_mesh = box(size=(0.5, 0.5, 1.0), name="base")
    GltfCodec().write(
        base_src, GltfCodec().read(export_assembled_glb(base_mesh, [], tmp_path / "tmp.glb"))
    )
    orig_bytes = base_src.read_bytes()

    p1 = box(center=(0.3, 0.0, 0.5), size=(0.1, 0.1, 0.1), name="Armor.001")
    p2 = box(center=(-0.3, 0.0, 0.5), size=(0.1, 0.1, 0.1), name="Armor/001")
    p3 = box(center=(0.0, 0.2, 0.5), size=(0.1, 0.1, 0.1), name="Armor\\001")

    out_dir = tmp_path / "sanitized_out"
    res = export_separated_parts(
        base_mesh,
        [p1, p2, p3],
        out_dir,
        scene_name="sanitized",
        base_source_path=base_src,
    )

    assert res["base_glb"].read_bytes() == orig_bytes
    files = [entry["file"] for entry in res["manifest"]["parts"]]
    assert len(set(files)) == 3
    assert all(f.startswith("parts/") and f.endswith(".glb") for f in files)
    assert all(".." not in f and "\\" not in f for f in files)

    # Reconstruction round-trips cleanly even with sanitized filenames
    loaded_asset, _ = load_separated_assembly(res["manifest_path"])
    assert len(loaded_asset.meshes) == 4


def test_solver_se3_to_gltf_conjugation_and_validation(box, tmp_path: Path) -> None:
    rot = Rotation.from_euler("xyz", [25.0, -40.0, 70.0], degrees=True).as_matrix()
    t = np.array([0.4, -0.7, 1.25], dtype=np.float64)
    tf = solver_se3_to_gltf(rot, t)

    m_sol = _se3_from_rot_t(rot, t)
    m_gltf = np.asarray(tf["matrix_4x4"], dtype=np.float64)
    assert np.allclose(GLTF_TO_SOLVER @ m_gltf @ SOLVER_TO_GLTF, m_sol, atol=1e-7)

    local_m = box(size=(0.2, 0.3, 0.4), name="p")
    reconstructed = reconstruct_part_world_mesh(local_m, tf)
    expected = transform_mesh(local_m, m_sol)
    assert np.allclose(reconstructed.vertices, expected.vertices, atol=1e-6)

    with pytest.raises(ValueError, match="part_frame"):
        export_separated_parts(
            box(name="base"),
            [local_m],
            tmp_path / "bad",
            part_frame="invalid",  # type: ignore[arg-type]
        )

    bad_manifest = tmp_path / "bad_assembly.json"
    bad_manifest.write_text(json.dumps({"schema_version": "9.9", "base": {}, "parts": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported assembly manifest"):
        load_separated_assembly(bad_manifest)
