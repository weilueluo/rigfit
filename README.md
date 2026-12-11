<div align="center">

# rigfit

**Concept-guided multi-part 3D assembly, contact fitting, and skinning — for any rigged or static base mesh.**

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

One generic pipeline across characters, stylized models, quadrupeds, creatures, vehicles, and props — **no species templates, no filename hacks, and no manual placement.**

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

<sub>Lower is better. Counts exact mesh-to-mesh triangle intersections (clipping) against the full unculled base mesh. See [docs/benchmarks.md](docs/benchmarks.md) for full CPU/GPU ablations and stress-pose metrics.</sub>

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
                    [5] Rigid-Preserving Contact Fitting, Skinning & GLB Export
```

1. **Camera Calibration & Base Warp** — Fits orthographic turnaround cameras (`front`, `left`, `back`, `right`) to the bare 3D base mesh and applies a regularized diffeomorphic B-spline warp when concept proportions differ from the bare base.
2. **Multi-View 3D Grounding** — Segments each part across views, enforces 3D visual-hull consistency, resolves front-to-back layer ordering and bilateral mirror pairs, and classifies each part's geometry (`rigid` vs. `draped_shell`) and attachment topology (`detached_floating`, `socket_cantilever`, `surface_contact`, `enclosing_wrap`) purely from 3D/2D geometry.
3. **Global `SO(3)` Initialization** — Matches multi-view DINOv2 patch descriptors from each unplaced 3D part against the grounded concept regions and solves closed-form orthographic PnP + RANSAC to recover global orientation without local minima.
4. **Joint Typed Pose Optimization** — Jointly optimizes all parts via differentiable silhouette/depth/layer-order rendering under an Augmented Lagrangian objective: strict similarity `Sim(3)` on rigid and mirrored parts, bounded anisotropy on draped shells, and per-part best-iterate rollback protection.
5. **Rigid-Preserving Contact Fitting & Export** — Keeps rigid pieces distortion-free via symmetric rigid `Sim(3)` micro-clearance, adapts only colliding zones of hollow draped shells with a rest-anchored volumetric cage + exact C++ `ipctk` crossing polish, transfers skin weights onto the untouched source skeleton, and exports a Khronos-validated GLB.

> **v1 Input Contract:** Expects upright canonical turnaround views (`front`, `left`, `back`, `right`) and one part instance (or bilateral left/right mirror pair) per part file. For multi-copy assemblies (e.g., four separate wheels), merge symmetric copies into a single part mesh or pass each copy separately.

---

## Quickstart

### Concept-Guided 3D Assembly (GPU · `bridges/rigfit-neural`)

Use when starting from turnaround concept art + bare `base.glb` + unplaced `parts_raw/*.glb`:

```bash
python -m pip install -e ".[contact]" -e bridges/rigfit-neural
rigfit-neural path/to/scene_dir --out output_dir
```

See [bridges/rigfit-neural/README.md](bridges/rigfit-neural/README.md) for folder layout and options.

### Offline CPU Fitting & Skinning (`rigfit` Core · Zero GPU or Images)

Use when you already have approximate anchors and want deterministic CPU contact fitting, biharmonic weight transfer, culling, and pose-stress QA:

```bash
python -m pip install -e ".[contact]"
rigfit fit assembly.json --output fitted.glb --report fit.json
rigfit inspect fitted.glb
```

```python
from rigfit import FitConfig, PartSpec, fit

result = fit(
    "base.glb",
    [PartSpec("armor", "armor.glb", mode="rigid", anchor=(0.0, 0.0, 1.1))],
    config=FitConfig(placement="P0", contact="S5", weights="W2", culling="C2"),
    output="fitted.glb",
    report="fit.json",
)
```

---

## Integrations & Interactive Demos

- **Google Colab** — [Run `demos/colab_rigfit.ipynb`](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb) (zero local setup; CPU contact fitting + optional T4/L4/A100 neural assembly)
- **Hugging Face Gradio Space** — [`demos/hf_space/`](demos/hf_space/README.md) (interactive 3D viewer, 1-click synthetic demo, CPU + ZeroGPU ready)
- **Blender 4.2+ Extension / Add-on** — [`bridges/rigfit-blender/`](bridges/rigfit-blender/README.md) (1-click 3D Viewport N-panel for CPU fitting & neural assembly; separate GPL-3.0-or-later subprocess bridge)
- **ComfyUI Custom Nodes** — [`bridges/rigfit-comfyui/`](bridges/rigfit-comfyui/README.md) (`RigFitAssembleNeural`, `RigFitFitCPU`, `RigFitScanMeshFolder` + Tripo/Hunyuan3D example workflow)

---

## Documentation

- [Quickstart](docs/quickstart.md) — installation extras, manifests, and CLI usage
- [Neural Assembly Bridge](bridges/rigfit-neural/README.md) — concept-guided GPU multi-view placement & deformation
- [Benchmarks](docs/benchmarks.md) — quantitative ablations and stress-pose metrics
- [How-To Guides](docs/guides.md) · [Architecture](docs/architecture.md) · [API Reference](docs/reference.md)

## License

`rigfit` core, `bridges/rigfit-neural`, `bridges/rigfit-comfyui`, `bridges/rigfit-unreal`, and `demos/` are licensed under [Apache-2.0](LICENSE). The optional Blender bridge (`bridges/rigfit-blender`) is separate under GPL-3.0-or-later.



