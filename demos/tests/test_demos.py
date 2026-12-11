"""Tests for RigFit Colab notebook and Hugging Face Gradio Space demos."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

try:
    import nbformat
except ImportError:
    nbformat = None

from rigfit.codecs.gltf import GltfCodec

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
    assert "rigfit.fit(" in joined_code
    assert "rigfit-neural" in joined_code
    assert "google.colab" in joined_code

    for idx, cell in enumerate(code_cells):
        py_src = _strip_ipython_magics(_cell_source(cell))
        ast.parse(py_src, filename=f"colab_rigfit.ipynb#cell_{idx}")


def test_colab_synthetic_cell_runs_end_to_end(tmp_path, monkeypatch):
    raw = json.loads(COLAB_NB_PATH.read_text(encoding="utf-8"))
    synth_cell = next(c for c in raw["cells"] if c.get("id") == "synthetic-cpu-demo")
    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {}
    exec(compile(_cell_source(synth_cell), "colab_rigfit.ipynb#synthetic-cpu-demo", "exec"), ns)

    out_glb = Path(ns["OUTPUT_GLB"])  # type: ignore[arg-type]
    assert out_glb.exists() and out_glb.stat().st_size > 0
    result = ns["result"]
    assert result.report.status == "fitted"
    assert result.report.qa["placed"]["raw_crossings"] > 0
    assert result.report.qa["fitted"]["raw_crossings"] == 0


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
    assert "[contact]" in reqs


def test_hf_space_synthetic_and_cpu_fit_end_to_end(tmp_path):
    app = _load_hf_app_module()

    base_path, part_paths, load_msg = app.generate_synthetic_example(work_dir=tmp_path)
    assert Path(base_path).exists()
    assert len(part_paths) == 2
    assert all(Path(p).exists() for p in part_paths)
    assert "synthetic_base.glb" in load_msg

    # Verify auto mode classifies open cloth tunic as drape and solid chest plate as rigid
    modes = {Path(p).stem: app.infer_part_mode(p) for p in part_paths}
    assert modes["tunic"] == "drape"
    assert modes["chest_plate"] == "rigid"

    glb_path, summary_md, report = app.run_cpu_fit(
        base_file=base_path,
        part_files=part_paths,
        part_mode="auto",
        contact_solver="S5",
        weight_solver="W2",
        culling_solver="C2",
        preset="generic",
        preplaced=True,
        work_dir=tmp_path,
    )

    assert glb_path is not None
    out_file = Path(glb_path)
    assert out_file.exists() and out_file.stat().st_size > 0

    decoded = GltfCodec().read(out_file)
    assert len(decoded.meshes) == 3  # base + tunic + chest_plate

    assert report["status"] == "fitted"
    assert report["before"]["raw_crossings"] > 0
    assert report["after"]["raw_crossings"] < report["before"]["raw_crossings"]
    assert report["after"]["raw_crossings"] == 0
    assert report["after"]["clear_at_sample"] is True
    assert report["reduction_pct"] == 100.0
    assert report["resolved_modes"] == {"tunic": "drape", "chest_plate": "rigid"}
    assert len(report["pairs"]) == 3
    assert "Triangle Intersections" in summary_md


def test_hf_space_error_and_cpu_only_neural_fallback(tmp_path, monkeypatch):
    app = _load_hf_app_module()

    glb, md, rep = app.run_cpu_fit(None, None, work_dir=tmp_path)
    assert glb is None
    assert rep["status"] == "error"
    assert "Input needed" in md

    monkeypatch.setattr(
        app,
        "_neural_runtime_status",
        lambda: (False, "CUDA GPU required; use Tab 1 on CPU hardware."),
    )
    glb_n, proof_n, md_n, rep_n = app.run_neural_assembly(
        base_file=None,
        part_files=None,
        front_img=None,
        left_img=None,
        back_img=None,
        right_img=None,
        work_dir=tmp_path,
    )
    assert glb_n is None
    assert proof_n is None
    assert rep_n["available"] is False
    assert "CPU" in md_n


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
