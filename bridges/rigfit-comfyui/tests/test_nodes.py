"""Tests for the rigfit-comfyui ComfyUI custom node pack."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from rigfit.codecs.gltf import GltfCodec

PACK_DIR = Path(__file__).resolve().parents[1]


def _load_comfy_pack():
    """Load bridges/rigfit-comfyui as a package, matching ComfyUI's custom_nodes loader."""
    pkg_name = "rigfit_comfyui_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name], sys.modules[f"{pkg_name}.nodes"]

    spec = importlib.util.spec_from_file_location(
        pkg_name,
        PACK_DIR / "__init__.py",
        submodule_search_locations=[str(PACK_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module, sys.modules[f"{pkg_name}.nodes"]


def _write_box_glb(path: Path, extents: tuple[float, float, float], offset=(0.0, 0.0, 0.0)) -> Path:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(offset)
    mesh.export(path)
    return path


def _write_box_obj(path: Path, extents: tuple[float, float, float], offset=(0.0, 0.0, 0.0)) -> Path:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(offset)
    mesh.export(path)
    return path


def test_node_mappings_and_comfy_schema_validity() -> None:
    pack, _ = _load_comfy_pack()

    class_map = pack.NODE_CLASS_MAPPINGS
    display_map = pack.NODE_DISPLAY_NAME_MAPPINGS

    expected_names = {
        "RigFitAssembleNeural": "RigFit: Concept-Guided 3D Assembly",
        "RigFitFitCPU": "RigFit: CPU Contact Fitting & Skinning",
        "RigFitScanMeshFolder": "RigFit: Scan Generated Parts Folder",
    }
    assert set(class_map.keys()) == set(expected_names.keys())
    assert display_map == expected_names

    for node_key, node_cls in class_map.items():
        schema = node_cls.INPUT_TYPES()
        assert isinstance(schema, dict)
        assert "required" in schema and isinstance(schema["required"], dict)
        assert len(schema["required"]) >= 1

        for section in ("required", "optional"):
            for input_name, spec in schema.get(section, {}).items():
                assert isinstance(input_name, str) and input_name
                assert isinstance(spec, tuple) and 1 <= len(spec) <= 2
                input_type = spec[0]
                assert isinstance(input_type, (str, list))
                if isinstance(input_type, list):
                    assert len(input_type) >= 1
                if len(spec) == 2:
                    assert isinstance(spec[1], dict)

        assert isinstance(node_cls.RETURN_TYPES, tuple) and len(node_cls.RETURN_TYPES) >= 1
        assert isinstance(node_cls.RETURN_NAMES, tuple)
        assert len(node_cls.RETURN_NAMES) == len(node_cls.RETURN_TYPES)
        assert isinstance(node_cls.CATEGORY, str) and node_cls.CATEGORY == "RigFit"
        assert hasattr(node_cls, node_cls.FUNCTION)
        assert callable(getattr(node_cls(), node_cls.FUNCTION)), f"{node_key} FUNCTION not callable"

    neural_inputs = class_map["RigFitAssembleNeural"].INPUT_TYPES()
    assert set(neural_inputs["required"]) == {
        "front_image",
        "base_mesh_path",
        "parts_dir_or_paths",
    }
    assert set(neural_inputs["optional"]) == {
        "left_image",
        "back_image",
        "right_image",
        "output_dir",
        "skip_deform",
        "device",
        "preset",
    }
    assert neural_inputs["optional"]["device"][0] == ["cuda", "cpu"]
    assert neural_inputs["optional"]["preset"][0] == ["auto", "humanoid", "quadruped", "generic"]
    assert class_map["RigFitAssembleNeural"].RETURN_TYPES == ("STRING", "IMAGE", "STRING")

    cpu_inputs = class_map["RigFitFitCPU"].INPUT_TYPES()
    assert set(cpu_inputs["required"]) == {
        "base_mesh_path",
        "parts_dir_or_paths",
        "part_mode",
        "contact",
        "weights",
        "culling",
        "output_path",
    }
    assert cpu_inputs["required"]["part_mode"][0] == [
        "auto",
        "rigid",
        "drape",
        "wrap",
        "seat",
        "tube",
    ]
    assert cpu_inputs["required"]["contact"][0] == ["S5", "S2", "S0"]
    assert cpu_inputs["required"]["weights"][0] == ["W2", "W0"]
    assert cpu_inputs["required"]["culling"][0] == ["C2", "C0"]
    assert class_map["RigFitFitCPU"].RETURN_TYPES == ("STRING", "STRING")

    assert class_map["RigFitScanMeshFolder"].RETURN_TYPES == ("STRING", "STRING", "INT")


def test_comfy_image_tensor_png_roundtrip(tmp_path: Path) -> None:
    _, nodes = _load_comfy_pack()

    rng = np.random.default_rng(123)
    rgb = rng.uniform(0.0, 1.0, size=(1, 32, 48, 3)).astype(np.float32)
    tensor_in = torch.from_numpy(rgb)

    png_path = tmp_path / "views" / "front.png"
    saved = nodes.save_comfy_image(tensor_in, png_path)
    assert saved == png_path and png_path.is_file()

    tensor_out = nodes.load_comfy_image(png_path)
    assert isinstance(tensor_out, torch.Tensor)
    assert tuple(tensor_out.shape) == (1, 32, 48, 3)
    assert tensor_out.dtype == torch.float32
    assert float(tensor_out.min()) >= 0.0
    assert float(tensor_out.max()) <= 1.0
    assert np.max(np.abs(tensor_out.numpy() - rgb)) <= (0.5 / 255.0 + 1e-5)

    # RGBA tensor with transparent border composites cleanly over white
    rgba = torch.zeros((1, 8, 8, 4), dtype=torch.float32)
    rgba[0, 2:6, 2:6, 0] = 1.0
    rgba[0, 2:6, 2:6, 3] = 1.0
    rgba_png = tmp_path / "rgba.png"
    nodes.save_comfy_image(rgba, rgba_png)
    loaded_rgba = nodes.load_comfy_image(rgba_png)
    assert tuple(loaded_rgba.shape) == (1, 8, 8, 3)
    assert torch.allclose(loaded_rgba[0, 0, 0], torch.tensor([1.0, 1.0, 1.0]), atol=1e-3)
    assert torch.allclose(loaded_rgba[0, 3, 3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-3)

    with pytest.raises(ValueError, match="Expected ComfyUI IMAGE"):
        nodes.comfy_image_to_pil(torch.zeros((8, 8), dtype=torch.float32))


def test_scan_mesh_folder(tmp_path: Path) -> None:
    pack, _ = _load_comfy_pack()
    scanner = pack.RigFitScanMeshFolder()

    flat_dir = tmp_path / "tripo_export"
    flat_dir.mkdir()
    base = _write_box_glb(flat_dir / "base.glb", (0.5, 1.0, 0.3))
    helmet = _write_box_glb(flat_dir / "helmet.glb", (0.2, 0.2, 0.2))
    armor = _write_box_obj(flat_dir / "armor.obj", (0.4, 0.4, 0.2))
    (flat_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    Image.new("RGB", (8, 8), (255, 255, 255)).save(flat_dir / "front.png")

    base_out, parts_out, count = scanner.scan(str(flat_dir))
    assert Path(base_out) == base
    assert count == 2
    assert [Path(p) for p in parts_out.splitlines()] == [armor, helmet]

    # Also supports structured rigfit-neural layout with parts_raw/
    structured_dir = tmp_path / "scene_layout"
    (structured_dir / "parts_raw").mkdir(parents=True)
    s_base = _write_box_glb(structured_dir / "base.glb", (0.5, 1.0, 0.3))
    s_cloak = _write_box_glb(structured_dir / "parts_raw" / "cloak.glb", (0.4, 0.6, 0.2))
    s_boots = _write_box_glb(structured_dir / "parts_raw" / "boots.glb", (0.2, 0.2, 0.2))

    s_base_out, s_parts_out, s_count = scanner.scan(str(structured_dir))
    assert Path(s_base_out) == s_base
    assert s_count == 2
    assert [Path(p) for p in s_parts_out.splitlines()] == [s_boots, s_cloak]

    with pytest.raises(FileNotFoundError):
        scanner.scan(str(tmp_path / "missing_dir"))


def test_fit_cpu_end_to_end_synthetic_glb(tmp_path: Path) -> None:
    pack, _ = _load_comfy_pack()
    node = pack.RigFitFitCPU()

    mesh_dir = tmp_path / "inputs"
    mesh_dir.mkdir()
    base_glb = _write_box_glb(mesh_dir / "base.glb", (0.6, 1.0, 0.4))
    plate_glb = _write_box_glb(mesh_dir / "plate.glb", (0.22, 0.20, 0.12))
    out_glb = tmp_path / "out" / "fitted_assembly.glb"

    glb_path, report_json = node.fit_parts(
        base_mesh_path=str(base_glb),
        parts_dir_or_paths=str(plate_glb),
        part_mode="auto",
        contact="S5",
        weights="W2",
        culling="C2",
        output_path=str(out_glb),
    )

    assert Path(glb_path) == out_glb
    assert out_glb.is_file() and out_glb.stat().st_size > 0

    decoded = GltfCodec().read(out_glb)
    assert len(decoded.meshes) == 2
    assert decoded.meshes[-1].name == "plate"

    report = json.loads(report_json)
    assert report["status"] == "fitted"
    assert "plate" in report["parts"]
    assert report["parts"]["plate"]["placement"] == "placed"
    assert "qa" in report and "culling" in report

    # Passing the whole directory automatically excludes base_mesh_path
    out_dir_glb = tmp_path / "out" / "folder_fitted.glb"
    glb_from_dir, report_dir_json = node.fit_parts(
        base_mesh_path=str(base_glb),
        parts_dir_or_paths=str(mesh_dir),
        part_mode="rigid",
        contact="S2",
        weights="W0",
        culling="C0",
        output_path=str(out_dir_glb),
    )
    assert Path(glb_from_dir) == out_dir_glb and out_dir_glb.is_file()
    report_dir = json.loads(report_dir_json)
    assert report_dir["status"] == "fitted"
    assert list(report_dir["parts"]) == ["plate"]


def test_assemble_neural_orchestration_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack, nodes = _load_comfy_pack()
    node = pack.RigFitAssembleNeural()

    mesh_dir = tmp_path / "hero"
    mesh_dir.mkdir()
    base_glb = _write_box_glb(mesh_dir / "base.glb", (0.6, 1.0, 0.4))
    helmet_glb = _write_box_glb(mesh_dir / "helmet.glb", (0.25, 0.25, 0.25))
    cape_obj = _write_box_obj(mesh_dir / "cape.obj", (0.5, 0.7, 0.1))
    out_dir = tmp_path / "neural_out"

    front = torch.full((1, 24, 24, 3), 0.2, dtype=torch.float32)
    left = torch.full((1, 24, 24, 3), 0.4, dtype=torch.float32)
    back = torch.full((1, 24, 24, 3), 0.6, dtype=torch.float32)
    right = torch.full((1, 24, 24, 3), 0.8, dtype=torch.float32)

    captured: dict = {}

    def fake_assemble_scene(
        *,
        scene_dir: Path,
        out_dir: Path,
        n_stage5_steps: int = 130,
        device: str = "cuda",
    ) -> dict:
        captured["scene_dir"] = Path(scene_dir)
        captured["out_dir"] = Path(out_dir)
        captured["n_stage5_steps"] = n_stage5_steps
        captured["device"] = device

        # Verify full staged rigfit-neural directory layout during execution
        meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
        captured["meta"] = meta
        assert (scene_dir / "base.glb").is_file()
        captured["staged_views"] = sorted(p.name for p in (scene_dir / "views").glob("*.png"))
        captured["staged_parts"] = sorted(p.name for p in (scene_dir / "parts_raw").glob("*.glb"))

        front_px = np.asarray(Image.open(scene_dir / "views" / "front.png").convert("RGB"))
        captured["front_mean"] = float(front_px.mean() / 255.0)

        assembled = out_dir / f"{scene_dir.name}_assembled.glb"
        _write_box_glb(assembled, (0.6, 1.0, 0.4))
        preview_arr = np.zeros((36, 48, 3), dtype=np.uint8)
        preview_arr[:, :, 1] = 200
        Image.fromarray(preview_arr, mode="RGB").save(out_dir / "stage5_final.png")

        return {
            "pair": scene_dir.name,
            "glb": str(assembled),
            "total_s": 1.25,
            "crossings_before": 12,
            "crossings_after": 0,
            "layer_edges": [],
        }

    monkeypatch.setattr(nodes, "_load_assemble_scene", lambda: fake_assemble_scene)

    glb_path, preview_image, metrics_json = node.assemble(
        front_image=front,
        base_mesh_path=str(base_glb),
        parts_dir_or_paths=f"{helmet_glb}\n{cape_obj}",
        left_image=left,
        back_image=back,
        right_image=right,
        output_dir=str(out_dir),
        skip_deform=True,
        device="cuda",
        preset="humanoid",
    )

    assert captured["meta"] == {"up_axis": "+Y", "forward_axis": "+Z", "preset": "humanoid"}
    assert captured["staged_views"] == ["back.png", "front.png", "left.png", "right.png"]
    assert captured["staged_parts"] == ["cape.glb", "helmet.glb"]
    assert captured["n_stage5_steps"] == 0
    assert captured["device"] == "cuda"
    assert abs(captured["front_mean"] - 0.2) < 0.01
    assert not captured["scene_dir"].exists()  # temporary staging cleaned up

    assert Path(glb_path).is_file()
    assert isinstance(preview_image, torch.Tensor)
    assert tuple(preview_image.shape) == (1, 36, 48, 3)
    assert preview_image.dtype == torch.float32
    assert float(preview_image.min()) >= 0.0
    assert float(preview_image.max()) <= 1.0
    assert abs(float(preview_image[0, 0, 0, 1]) - (200.0 / 255.0)) < 1e-3

    metrics = json.loads(metrics_json)
    assert metrics["crossings_before"] == 12
    assert metrics["crossings_after"] == 0
    assert metrics["preset"] == "humanoid"
    assert metrics["skip_deform"] is True
    assert metrics["device"] == "cuda"
    assert metrics["part_count"] == 2

    # Verify default skip_deform=False (n_stage5_steps=130), folder input, and preview fallback
    captured_fb: dict = {}

    def fake_no_preview(*, scene_dir: Path, out_dir: Path, n_stage5_steps: int = 130, device: str = "cuda"):
        captured_fb["n_stage5_steps"] = n_stage5_steps
        captured_fb["parts"] = sorted(p.name for p in (scene_dir / "parts_raw").glob("*.glb"))
        assembled = out_dir / f"{scene_dir.name}_assembled.glb"
        _write_box_glb(assembled, (0.6, 1.0, 0.4))
        return {"pair": scene_dir.name, "glb": str(assembled)}

    monkeypatch.setattr(nodes, "_load_assemble_scene", lambda: fake_no_preview)
    fb_out = tmp_path / "neural_fallback"
    _, fb_preview, _ = node.assemble(
        front_image=front,
        base_mesh_path=str(base_glb),
        parts_dir_or_paths=str(mesh_dir),
        output_dir=str(fb_out),
        skip_deform=False,
        device="cpu",
    )
    assert captured_fb["n_stage5_steps"] == 130
    assert captured_fb["parts"] == ["cape.glb", "helmet.glb"]
    assert tuple(fb_preview.shape) == (1, 24, 24, 3)
    assert fb_preview.dtype == torch.float32


def test_assemble_neural_missing_dependency_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack, _ = _load_comfy_pack()
    node = pack.RigFitAssembleNeural()

    base_glb = _write_box_glb(tmp_path / "base.glb", (0.5, 0.5, 0.5))
    part_glb = _write_box_glb(tmp_path / "hat.glb", (0.2, 0.2, 0.2))
    front = torch.zeros((1, 8, 8, 3), dtype=torch.float32)

    # Simulate rigfit_neural not installed
    monkeypatch.setitem(sys.modules, "rigfit_neural", None)
    monkeypatch.setitem(sys.modules, "rigfit_neural.pipeline", None)

    with pytest.raises(RuntimeError, match="pip install -e bridges/rigfit-neural") as exc_info:
        node.assemble(
            front_image=front,
            base_mesh_path=str(base_glb),
            parts_dir_or_paths=str(part_glb),
            output_dir=str(tmp_path / "out"),
        )
    assert "RigFitFitCPU" in str(exc_info.value)


def test_example_workflow_json_valid() -> None:
    pack, _ = _load_comfy_pack()
    wf_path = PACK_DIR / "examples" / "rigfit_tripo_workflow.json"
    workflow = json.loads(wf_path.read_text(encoding="utf-8"))

    nodes_by_id = {n["id"]: n for n in workflow["nodes"]}
    assert workflow["last_node_id"] == max(nodes_by_id)
    assert workflow["last_link_id"] == max(link[0] for link in workflow["links"])

    for n in workflow["nodes"]:
        if n["type"].startswith("RigFit"):
            assert n["type"] in pack.NODE_CLASS_MAPPINGS

    for link_id, src_id, src_slot, dst_id, dst_slot, link_type in workflow["links"]:
        src_node = nodes_by_id[src_id]
        dst_node = nodes_by_id[dst_id]
        assert src_node["outputs"][src_slot]["type"] == link_type
        assert link_id in src_node["outputs"][src_slot]["links"]
        assert dst_node["inputs"][dst_slot]["type"] == link_type
        assert dst_node["inputs"][dst_slot]["link"] == link_id
