"""Tests for RigFit Colab notebook and Hugging Face Gradio Space demos."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import trimesh
import yaml
from PIL import Image

try:
    import nbformat
except ImportError:
    nbformat = None

DEMOS_DIR = Path(__file__).resolve().parent.parent
COLAB_NB_PATH = DEMOS_DIR / "colab_rigfit.ipynb"
HF_SPACE_DIR = DEMOS_DIR / "hf_space"
HF_README_PATH = HF_SPACE_DIR / "README.md"
HF_REQS_PATH = HF_SPACE_DIR / "requirements.txt"
HF_APP_PATH = HF_SPACE_DIR / "app.py"

FORBIDDEN_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\"),
    re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+"),
    re.compile(r"\b(?:ghp|hf)_[A-Za-z0-9]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
)


def _load_hf_app_module():
    spec = importlib.util.spec_from_file_location("rigfit_hf_space_app", HF_APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _strip_ipython_magics(source: str) -> str:
    cleaned = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            cleaned.append("")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def test_colab_notebook_valid_nbformat_and_syntax():
    raw_text = COLAB_NB_PATH.read_text(encoding="utf-8")
    raw = json.loads(raw_text)
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] == 5

    if nbformat is not None:
        nb = nbformat.reads(raw_text, as_version=4)
        nbformat.validate(nb)

    cells = raw["cells"]
    assert len(cells) >= 5
    assert cells[0]["cell_type"] == "markdown"
    assert "https://github.com/weilueluo/rigfit" in _cell_source(cells[0])

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    joined_code = "\n".join(_cell_source(c) for c in code_cells)
    assert "git clone" in joined_code
    assert "rigfit.cli" in joined_code
    assert "assemble" in joined_code
    assert "google.colab" in joined_code

    for idx, cell in enumerate(code_cells):
        py_src = _strip_ipython_magics(_cell_source(cell))
        ast.parse(py_src, filename=f"colab_rigfit.ipynb#cell_{idx}")


def test_colab_synthetic_cell_runs_end_to_end(tmp_path, monkeypatch):
    raw = json.loads(COLAB_NB_PATH.read_text(encoding="utf-8"))
    synth_cell = next(c for c in raw["cells"] if c.get("id") == "synthetic-scene-demo")
    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {}
    exec(compile(_cell_source(synth_cell), "colab_rigfit.ipynb#synthetic-scene-demo", "exec"), ns)

    scene_dir = Path(ns["SCENE_DIR"])  # type: ignore[arg-type]
    assert (scene_dir / "meta.json").is_file()
    assert (scene_dir / "base.glb").is_file()
    assert len(list((scene_dir / "parts_raw").glob("*.glb"))) == 2
    assert len(list((scene_dir / "views").glob("*.png"))) == 4


def test_hf_space_readme_frontmatter_and_requirements():
    text = HF_README_PATH.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    parts = text.split("---", 2)
    assert len(parts) == 3, "README.md must contain YAML frontmatter delimited by ---"

    meta = yaml.safe_load(parts[1])
    assert isinstance(meta, dict)
    assert meta["title"] == "RigFit"
    assert meta["emoji"]
    assert meta["sdk"] == "gradio"
    assert str(meta["sdk_version"]).startswith("5.")
    assert meta["app_file"] == "app.py"
    assert meta["license"] == "apache-2.0"
    assert meta["suggested_hardware"]

    reqs = HF_REQS_PATH.read_text(encoding="utf-8")
    assert "gradio" in reqs
    assert "https://github.com/weilueluo/rigfit.git" in reqs
    assert "[gpu]" in reqs


def test_hf_space_synthetic_and_mocked_assembly(tmp_path, monkeypatch):
    app = _load_hf_app_module()

    base_path, part_paths, view_paths, load_msg = app.generate_synthetic_example(work_dir=tmp_path)
    assert Path(base_path).exists()
    assert len(part_paths) == 2
    assert all(Path(p).exists() for p in part_paths)
    assert set(view_paths.keys()) == {"front", "left", "back", "right"}
    assert "base.glb" in load_msg

    info = app.inspect_glb(base_path)
    assert info["mesh_count"] >= 1

    monkeypatch.setattr(app, "_runtime_status", lambda: (True, "Mock CUDA GPU"))

    def fake_assemble_scene(*, scene_dir: Path, out_dir: Path, run_critic: bool = False, device: str = "cuda"):
        assert (scene_dir / "meta.json").is_file()
        assert (scene_dir / "base.glb").is_file()
        assert len(list((scene_dir / "parts_raw").glob("*.glb"))) == 2
        assert len(list((scene_dir / "views").glob("*.png"))) == 4
        out_glb = out_dir / f"{scene_dir.name}_assembled.glb"
        trimesh.creation.box().export(out_glb)
        Image.new("RGB", (32, 32), (100, 180, 120)).save(out_dir / "stage5_final.png")
        return {
            "glb": str(out_glb),
            "crossings_before": 100,
            "crossings_after": 0,
            "total_s": 12.3,
        }

    monkeypatch.setattr(app, "_load_assemble_scene", lambda: fake_assemble_scene)

    glb_out, proof_out, md, rep = app.run_assembly(
        base_file=base_path,
        part_files=part_paths,
        front_img=view_paths["front"],
        left_img=view_paths["left"],
        back_img=view_paths["back"],
        right_img=view_paths["right"],
        work_dir=tmp_path / "run",
    )
    assert glb_out is not None and Path(glb_out).is_file()
    assert proof_out is not None and Path(proof_out).is_file()
    assert rep["status"] == "assembled"
    assert rep["crossings_before"] == 100
    assert rep["crossings_after"] == 0
    assert "Assembly Complete" in md


def test_hf_space_unavailable_gpu_and_missing_inputs(tmp_path, monkeypatch):
    app = _load_hf_app_module()

    monkeypatch.setattr(app, "_runtime_status", lambda: (False, "CUDA GPU required."))
    glb, proof, md, rep = app.run_assembly(None, None, None, work_dir=tmp_path)
    assert glb is None and proof is None
    assert rep["available"] is False
    assert "CUDA GPU required" in md

    monkeypatch.setattr(app, "_runtime_status", lambda: (True, "Mock GPU"))
    glb2, proof2, md2, rep2 = app.run_assembly(None, None, None, work_dir=tmp_path)
    assert glb2 is None and proof2 is None
    assert rep2["status"] == "error"
    assert "Input Needed" in md2


def test_hf_space_build_demo_or_gradio_guard():
    app = _load_hf_app_module()
    if importlib.util.find_spec("gradio") is not None:
        import gradio as gr

        blocks = app.build_demo()
        assert isinstance(blocks, gr.Blocks)
    else:
        assert app.demo is None
        with pytest.raises(RuntimeError, match="Gradio"):
            app.build_demo()


def test_demos_contain_no_private_references():
    demo_files = [COLAB_NB_PATH, HF_README_PATH, HF_REQS_PATH, HF_APP_PATH]
    for path in demo_files:
        content = path.read_text(encoding="utf-8")
        for rx in FORBIDDEN_PATTERNS:
            assert rx.search(content) is None, f"Forbidden pattern {rx.pattern!r} matched in {path.name}"
