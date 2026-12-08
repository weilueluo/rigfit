import io
import json
import os
import shutil
import struct
import subprocess
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from rigfit.codecs.gltf import GltfCodec
from rigfit.codecs.spec_io import load_spec
from rigfit.core.types import Animation, Material, Texture, Track


def _asset(humanoid):
    m = humanoid.meshes[0]
    stream = io.BytesIO()
    Image.new("RGB", (2, 2), (22, 83, 165)).save(stream, format="PNG")
    tex = Texture(stream.getvalue(), "image/png", {"wrapS": 33071})
    mat = Material(
        {
            "name": "Blue",
            "pbrMetallicRoughness": {"metallicFactor": 0.5, "baseColorTexture": {"index": 0}},
        },
        (tex,),
    )
    uv = np.random.default_rng(42).random((len(m.vertices), 2))
    m = replace(
        m, attributes={"TEXCOORD_0": uv}, materials=(mat,), material_ids=np.zeros(len(m.faces), int)
    )
    clip = Animation(
        "bend", (Track(1, "rotation", [0, 1], [[0, 0, 0, 1], [0.5, 0, 0, np.sqrt(0.75)]]),)
    )
    return replace(humanoid, meshes=(m,), animations=(clip,))


@pytest.mark.parametrize("ext", [".gltf", ".glb"])
def test_round_trip_skin_pbr_uv_animation(humanoid, tmp_path, ext):
    source = _asset(humanoid)
    path = tmp_path / ("mesh" + ext)
    codec = GltfCodec()
    codec.write(path, source)
    out = codec.read(path)
    a, b = source.meshes[0], out.meshes[0]
    np.testing.assert_allclose(a.vertices, b.vertices, atol=1e-6)
    np.testing.assert_array_equal(a.faces, b.faces)
    np.testing.assert_array_equal(a.skin.joints, b.skin.joints)
    np.testing.assert_array_equal(a.skin.weights, b.skin.weights)
    np.testing.assert_allclose(a.attributes["TEXCOORD_0"], b.attributes["TEXCOORD_0"])
    assert a.materials[0].textures[0].data == b.materials[0].textures[0].data
    assert a.materials[0].definition == b.materials[0].definition
    assert source.skeleton.names == out.skeleton.names
    np.testing.assert_allclose(
        source.skeleton.inverse_bind_matrices, out.skeleton.inverse_bind_matrices
    )
    np.testing.assert_allclose(
        source.animations[0].tracks[0].values, out.animations[0].tracks[0].values
    )
    if ext == ".glb":
        raw = path.read_bytes()
        magic, version, length, n, tag = struct.unpack_from("<4sIII4s", raw)
        assert (magic, version, length, tag) == (b"glTF", 2, len(raw), b"JSON")
        doc = json.loads(raw[20 : 20 + n])
        assert doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]["type"] == "MAT4"
        assert all(v.get("byteOffset", 0) % 4 == 0 for v in doc["bufferViews"])
        validator = os.getenv("GLTF_VALIDATOR") or shutil.which("gltf_validator")
        if validator:
            r = subprocess.run([validator, "-o", str(path)], capture_output=True, timeout=60)
            issues = json.loads(r.stdout)["issues"]
            assert issues["numErrors"] == 0, issues
        destination = os.getenv("RIGFIT_VALIDATION_SAMPLE")
        if destination:
            shutil.copyfile(path, destination)


def test_manifest_rejects_bad_fields_and_loads_yaml(tmp_path):
    path = tmp_path / "assembly.yaml"
    path.write_text("base: b.glb\nparts:\n  - {name: x, mesh: p.obj, anchor: [1, 2, 3]}")
    assert load_spec(path).parts[0].mesh == tmp_path / "p.obj"
    path.write_text("base: b.glb\nparts:\n  - {name: x, mesh: p.obj, typo: 2}")
    with pytest.raises(ValueError, match="unknown property"):
        load_spec(path)


@pytest.mark.parametrize("ext", [".obj", ".ply", ".stl"])
def test_static_triangle_formats(box, tmp_path, ext):
    from rigfit.codecs.obj_stl import StaticMeshCodec
    from rigfit.core.types import Asset

    mesh = box((2, -3, 1), (0.2, 0.7, 1.3))
    path = tmp_path / ("bracket" + ext)
    codec = StaticMeshCodec()
    codec.write(path, Asset((mesh,)))
    got = codec.read(path).meshes[0]
    np.testing.assert_allclose(got.vertices.min(0), mesh.vertices.min(0), atol=1e-6)
    np.testing.assert_allclose(got.vertices.max(0), mesh.vertices.max(0), atol=1e-6)
    assert len(got.faces) == len(mesh.faces)


def test_eight_influences_survive_export(box, tmp_path):
    from rigfit.core.types import Asset, Skeleton
    from rigfit.stages.skinning import quantize

    sk = Skeleton(
        tuple(f"j{i}" for i in range(8)), [-1, *range(7)], np.repeat(np.eye(4)[None], 8, axis=0)
    )
    m = box()
    m = replace(m, skin=quantize(np.tile(np.arange(1, 9), (len(m.vertices), 1)), 8))
    path = tmp_path / "eight.gltf"
    codec = GltfCodec()
    codec.write(path, Asset((m,), sk))
    attrs = json.loads(path.read_bytes())["meshes"][0]["primitives"][0]["attributes"]
    assert {"JOINTS_1", "WEIGHTS_1"} <= attrs.keys()
    got = codec.read(path).meshes[0].skin
    np.testing.assert_array_equal(got.weights, m.skin.weights)
    np.testing.assert_array_equal(got.joints, m.skin.joints)


def test_skeleton_on_unweighted_base_can_supply_joint_anchors(humanoid, tmp_path):
    base = replace(humanoid, meshes=(replace(humanoid.meshes[0], skin=None),))
    path = tmp_path / "mounts.glb"
    codec = GltfCodec()
    codec.write(path, base)
    loaded = codec.read(path)
    assert loaded.meshes[0].skin is None
    assert loaded.skeleton.names == base.skeleton.names
    np.testing.assert_allclose(loaded.skeleton.rest_local, base.skeleton.rest_local)
