# Quickstart

Assemble unplaced 3D part meshes (from Tripo3D, Hunyuan3D, Meshy, or artist exports) onto any bare 3D base mesh guided by turnaround concept images.

## 1. Requirements

- **Python 3.11+**
- **NVIDIA CUDA GPU** (8+ GB VRAM recommended) for Stages 1–5
- **`GEMINI_API_KEY`** environment variable for Stage 2 semantic multi-view grounding (and optional `--critic` Stage 6 check)

> **Lightweight CPU install:** `pip install -e .` installs the pure-Python GLB/OBJ codecs and `rigfit inspect` without pulling PyTorch or CUDA dependencies.

## 2. Install

```bash
git clone https://github.com/weilueluo/rigfit.git
cd rigfit

# Install RigFit with GPU pipeline dependencies (PyTorch, DINOv2, SAM 2, Warp, ipctk)
pip install -e ".[gpu]"

# Install NVIDIA nvdiffrast (separate non-commercial research license)
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

## 3. Prepare a Scene Directory

Create a folder containing your base mesh, unplaced parts, turnaround concept views, and coordinate-axis metadata:

```text
my_character/
├── meta.json
├── base.glb
├── views/
│   ├── front.png
│   ├── left.png
│   ├── back.png
│   └── right.png
└── parts_raw/
    ├── hat.glb
    ├── cloak.glb
    └── boots.glb
```

`meta.json` specifies the base mesh's up and forward axes (glTF default is `+Y` up, `+Z` forward):

```json
{
  "up_axis": "+Y",
  "forward_axis": "+Z"
}
```

- **Views:** Provide canonical orthographic turnaround PNGs (`front`, `left`, `back`, `right`). At least `front.png` is required; all 4 views give the highest 3D accuracy.
- **Parts:** Place one `.glb` per part in `parts_raw/`. Bilateral mirror pairs (e.g., left and right boots or shoulder guards) can be supplied either as a single mesh or as a symmetric pair — Stage 2 automatically detects bilateral pairs from the concept views.

## 4. Run via CLI

```bash
export GEMINI_API_KEY="your-key"

# Assemble one or more scenes
rigfit assemble my_character --out rigfit_out

# Optional: run Stage 6 VLM visual critic after assembly
rigfit assemble my_character --out rigfit_out --critic

# Inspect any GLB/OBJ mesh (mesh counts, rig joints, animations)
rigfit inspect rigfit_out/my_character/my_character_assembled.glb
```

### Outputs

Each scene writes to `<out>/<scene_name>/`:

| File | Description |
|---|---|
| `<scene_name>_assembled.glb` | Final modular GLB with base mesh (original skeleton preserved) + all fitted parts |
| `stage5_final.png` | 4-view turnaround proof render comparing concept vs. assembled 3D result |
| `report.json` | Stage timings, exact before/after triangle crossings, layer DAG, and optional critic scores |

## 5. Run from Python

```python
from rigfit import assemble_scene

report = assemble_scene(
    scene_dir="my_character",
    out_dir="rigfit_out/my_character",
    run_critic=False,
    device="cuda",
)
print("GLB:", report["glb"])
print("Crossings:", report["crossings_before"], "->", report["crossings_after"])
```

To process a batch of scenes while reusing the DINOv2 model and `nvdiffrast` context across runs:

```python
from rigfit import NvDiffRenderer, TorchDinoExtractor, assemble_scene

extractor = TorchDinoExtractor(device="cuda")
renderer = NvDiffRenderer(device="cuda")

for scene in ["scene_a", "scene_b"]:
    assemble_scene(scene, f"rigfit_out/{scene}", extractor=extractor, ren=renderer)
```

## 6. Editor & Workflow Integrations

- **Blender 4.2+:** Install the add-on from [`bridges/rigfit-blender/`](../bridges/rigfit-blender/README.md) to pick base/parts from the 3D Viewport and re-import the assembled GLB in one click.
- **ComfyUI:** Load [`bridges/rigfit-comfyui/`](../bridges/rigfit-comfyui/README.md) to chain Tripo3D / Hunyuan3D / Meshy generation directly into `RigFitAssemble`.
- **Unreal Engine:** Import the output `.glb` with [`bridges/rigfit-unreal/`](../bridges/rigfit-unreal/README.md).
