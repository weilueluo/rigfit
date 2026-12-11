<div align="center">

# rigfit

**Automatically assemble 3D models from concept art.**

[![CI](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml/badge.svg)](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-38BDF8.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

Drop in concept art, a base 3D model, and separate 3D parts (clothes, armor, accessories) — get one cleanly fitted `.glb` with your original rig intact.

</div>

https://github.com/user-attachments/assets/eefd81e3-84b7-4841-ba00-e34dd623e0f0

---

## What It Does

![Concept images plus base model and unplaced 3D parts assembled by rigfit](docs/img/pipeline_hero.jpg)

Works on characters, creatures, vehicles, and props — **no templates, no rigging rules, and no manual placement.**

---

## Comparison

![Ranger comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_ranger.jpg)

![Warhorse comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_warhorse.jpg)

![Mech comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_mech.jpg)

| Method | Ranger Overlaps ↓ | Warhorse Overlaps ↓ | Mech Overlaps ↓ | Notes |
|---|---:|---:|---:|---|
| **RigFit (Ours)** | **8,577** | **6,021** | **9,714** | 65%–96% fewer mesh overlaps; rigid parts keep their exact shape |
| Raw Placement | 39,594 | 28,565 | 27,419 | Heavy clipping and mis-scaled parts |
| Blender SW + DT | 172,251 | 100,231 | 80,256 | Shrinkwrap crushes armor and cloth into the base |
| RSWT + ARAP | 198,094 | 31,794 | 72,711 | High clipping and heavy surface distortion |

<sub>Fewer mesh overlaps (clipping) is better. Measured as exact triangle intersections against the full base mesh. See [docs/benchmarks.md](docs/benchmarks.md) for details.</sub>

---

## How It Works

1. **Align views** — Matches turnaround concept art to your base 3D model's camera angles and proportions.
2. **Locate parts** — Finds where each part belongs across views, which layers sit on top, and left/right mirror pairs.
3. **Find 3D orientation** — Matches visual features (DINOv2) to turn each unplaced part right-side-up automatically.
4. **Refine pose** — Optimizes all parts together to match the concept silhouette, depth, and layering.
5. **Remove clipping & export** — Fits cloth and armor cleanly off the body while keeping rigid parts undistorted, then exports a validated `.glb` with your original rig intact.

See [docs/architecture.md](docs/architecture.md) for the full technical design.

---

## Quickstart

### Install

```bash
git clone https://github.com/weilueluo/rigfit.git
cd rigfit
pip install -e ".[gpu]"
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
export GEMINI_API_KEY="your-key"
```

### Run

Prepare a folder with orthographic turnaround views (`front`, `left`, `back`, `right`) and one part (or left/right mirror pair) per `.glb`:

```text
my_scene/
├── meta.json        # {"up_axis": "+Y", "forward_axis": "+Z"}
├── base.glb         # base 3D model (rigged or static)
├── views/           # front.png, left.png, back.png, right.png
└── parts_raw/       # hat.glb, cloak.glb, armor.glb, ...
```

Run from the CLI:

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

## Demos & Integrations

Watch `rigfit` assemble a character, a vehicle, and an armored creature live side-by-side:

https://github.com/user-attachments/assets/72e9bedb-f522-4503-81c0-85163b269047

- **Google Colab** — [Run `demos/colab_rigfit.ipynb`](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb) (T4 / L4 / A100 GPU)
- **Hugging Face Space** — [`demos/hf_space/`](demos/hf_space/README.md) (Gradio app with interactive 3D viewer)
- **Blender 4.2+ Extension** — [`bridges/rigfit-blender/`](bridges/rigfit-blender/README.md) (3D Viewport panel via isolated subprocess; separate GPL-3.0-or-later package)
- **ComfyUI Nodes** — [`bridges/rigfit-comfyui/`](bridges/rigfit-comfyui/README.md) (`RigFitAssemble`, `RigFitScanMeshFolder` + Tripo/Hunyuan3D workflow)
- **Unreal Editor** — [`bridges/rigfit-unreal/`](bridges/rigfit-unreal/README.md) (Interchange glTF import helper)

---

## Documentation

- [Quickstart](docs/quickstart.md) — setup, scene folder format, CLI options, and Python API
- [Architecture](docs/architecture.md) — 5-stage pipeline design and module boundaries
- [Benchmarks](docs/benchmarks.md) — full Ranger, Warhorse, and Mech benchmark details

## License

`rigfit`, `bridges/rigfit-comfyui`, `bridges/rigfit-unreal`, and `demos/` are licensed under [Apache-2.0](LICENSE).
- GPU rasterization uses NVIDIA [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast), installed separately under its non-commercial research license.
- The optional Blender extension (`bridges/rigfit-blender`) is licensed separately under GPL-3.0-or-later and communicates strictly over subprocess and GLB files.
