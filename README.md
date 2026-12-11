<div align="center">

# rigfit

**Concept-guided multi-part 3D assembly and contact fitting — for any base mesh.**

[![CI](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml/badge.svg)](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-38BDF8.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

Give `rigfit` turnaround concept images, a bare 3D base mesh, and separate unplaced 3D part meshes (clothes, armor, vehicle attachments, props) — and get a **cleanly assembled, contact-fitted, modular GLB** with the original rig intact and zero per-asset tuning.

</div>

https://github.com/user-attachments/assets/eefd81e3-84b7-4841-ba00-e34dd623e0f0

---

## What It Does

![Concept images plus bare base and unplaced 3D parts passed through rigfit to produce cleanly assembled 3D models](docs/img/pipeline_hero.jpg)

One unified pipeline across characters, stylized models, quadrupeds, creatures, vehicles, and props — **no species templates, no skeleton heuristics, and no manual placement.**

---

## Comparison

![Ranger comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_ranger.jpg)

![Warhorse comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_warhorse.jpg)

![Mech comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_mech.jpg)

| Method | Ranger Intersections ↓ | Warhorse Intersections ↓ | Mech Intersections ↓ | Notes |
|---|---:|---:|---:|---|
| **RigFit (Ours)** | **8,577** | **6,021** | **9,714** | 65%–96% fewer mesh intersections; 0% rigid geometry distortion |
| Raw Placement | 39,594 | 28,565 | 27,419 | Clipping and mis-scaled parts |
| Blender SW + DT | 172,251 | 100,231 | 80,256 | Shrinkwrap crushes armor and cloth into base |
| RSWT + ARAP | 198,094 | 31,794 | 72,711 | High clipping and 106%–210% surface strain |

<sub>Lower is better. Exact mesh-to-mesh triangle intersections against the full unculled base mesh. See [docs/benchmarks.md](docs/benchmarks.md) for methodology and details.</sub>

---

## Pipeline

```text
  Concept Views ──▶ [1] Camera Calibration & Diffeomorphic Base Warp
                          │
                          ▼
  Unplaced Parts ─▶ [2] Multi-View 3D Grounding & Geometry Classification
                          │
                          ▼
                    [3] Dense DINOv2 Correspondences + Closed-Form Ortho PnP
                          │
                          ▼
                    [4] Joint Typed Pose Optimization (Augmented Lagrangian)
                          │
                          ▼
                    [5] Rigid-Preserving Contact Fitting & GLB Export
```

1. **Camera Calibration & Base Warp** — Fits orthographic turnaround cameras (`front`, `left`, `back`, `right`) to the bare 3D base mesh and applies a regularized diffeomorphic B-spline warp when concept proportions differ from the bare base.
2. **Multi-View 3D Grounding** — Segments each part across views, enforces 3D visual-hull consistency, resolves front-to-back layer ordering and bilateral mirror pairs, and classifies each part's geometry (`rigid` vs. `draped_shell`) and attachment topology purely from 3D/2D geometry.
3. **Global `SO(3)` Initialization** — Matches multi-view DINOv2 patch descriptors from each unplaced 3D part against the grounded concept regions and solves closed-form orthographic PnP + RANSAC to recover global orientation without local minima.
4. **Joint Typed Pose Optimization** — Jointly optimizes all parts via differentiable silhouette/depth/layer-order rendering under an Augmented Lagrangian objective: strict similarity `Sim(3)` on rigid and mirrored parts, bounded anisotropy on draped shells, and deterministic best-iterate rollback.
5. **Rigid-Preserving Contact Fitting & Export** — Keeps rigid pieces distortion-free via symmetric rigid `Sim(3)` micro-clearance, adapts only colliding zones of hollow draped shells with a rest-anchored volumetric cage + exact C++ `ipctk` crossing polish, and exports a Khronos-validated modular GLB preserving the original skeleton.

> **Input Contract:** Expects canonical orthographic turnaround views (`front`, `left`, `back`, `right`) and one part instance (or bilateral left/right mirror pair) per part file.

---

## Quickstart

### Install

```bash
git clone https://github.com/weilueluo/rigfit.git
cd rigfit
pip install -e ".[gpu]"
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

Set `GEMINI_API_KEY` for Stage 2 semantic grounding:

```bash
export GEMINI_API_KEY="your-key"
```

### Run

Prepare a scene folder:

```text
my_scene/
├── meta.json        # {"up_axis": "+Y", "forward_axis": "+Z"}
├── base.glb         # bare 3D base mesh (rigged or static)
├── views/           # turnaround concept views: front.png, left.png, back.png, right.png
└── parts_raw/       # unplaced 3D part meshes: hat.glb, cloak.glb, armor.glb, ...
```

Assemble via CLI:

```bash
rigfit assemble my_scene --out output_dir
rigfit inspect output_dir/my_scene/my_scene_assembled.glb
```

Or from Python:

```python
from rigfit import assemble_scene

report = assemble_scene("my_scene", "output_dir")
print(report["glb"], report["crossings_before"], "->", report["crossings_after"])
```

---

## Integrations & Interactive Demos

- **Google Colab** — [Run `demos/colab_rigfit.ipynb`](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb) (T4 / L4 / A100 GPU ready)
- **Hugging Face Gradio Space** — [`demos/hf_space/`](demos/hf_space/README.md) (ZeroGPU / CUDA Space with interactive 3D viewer)
- **Blender 4.2+ Extension** — [`bridges/rigfit-blender/`](bridges/rigfit-blender/README.md) (3D Viewport N-panel calling `rigfit assemble` via isolated subprocess; separate GPL-3.0-or-later package)
- **ComfyUI Custom Nodes** — [`bridges/rigfit-comfyui/`](bridges/rigfit-comfyui/README.md) (`RigFitAssemble`, `RigFitScanMeshFolder` + Tripo/Hunyuan3D workflow)
- **Unreal Editor Import** — [`bridges/rigfit-unreal/`](bridges/rigfit-unreal/README.md) (Interchange glTF import helper)

---

## Documentation

- [Quickstart](docs/quickstart.md) — installation, scene folder format, CLI options, and Python API
- [Architecture](docs/architecture.md) — 5-stage pipeline design and strict module boundaries
- [Benchmarks](docs/benchmarks.md) — quantitative comparison across Ranger, Warhorse, and Mech

## License

`rigfit`, `bridges/rigfit-comfyui`, `bridges/rigfit-unreal`, and `demos/` are licensed under [Apache-2.0](LICENSE).
- Differentiable GPU rasterization uses NVIDIA [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast), installed separately under its non-commercial research license.
- The optional Blender extension (`bridges/rigfit-blender`) is licensed separately under GPL-3.0-or-later and communicates strictly over subprocess and GLB files.
