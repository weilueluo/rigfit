# rigfit-comfyui

ComfyUI custom node pack for **RigFit** — assemble, contact-fit, and skin 3D parts from **Tripo3D**, **Hunyuan3D**, and **Meshy** onto rigged or static base meshes directly inside ComfyUI.

## Installation

### 1. Clone into ComfyUI `custom_nodes`

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/weilueluo/rigfit.git
# Point ComfyUI to the node pack directory (or copy bridges/rigfit-comfyui into custom_nodes/rigfit-comfyui)
```

Alternatively, copy or symlink `bridges/rigfit-comfyui` directly to `ComfyUI/custom_nodes/rigfit-comfyui`.

### 2. Install Python dependencies (into ComfyUI's Python environment)

```bash
# Core RigFit (CPU contact fitting, skinning, culling)
pip install -e ComfyUI/custom_nodes/rigfit
pip install -r ComfyUI/custom_nodes/rigfit/bridges/rigfit-comfyui/requirements.txt

# Optional: GPU concept-guided multi-view assembly (requires CUDA + nvdiffrast)
pip install -e ComfyUI/custom_nodes/rigfit/bridges/rigfit-neural
```

Restart ComfyUI — nodes appear under the **`RigFit`** category.

## Nodes

### `RigFit: Concept-Guided 3D Assembly` (`RigFitAssembleNeural`)
Places and contact-fits unplaced 3D part meshes onto a base mesh guided by 1–4 orthographic concept turnaround `IMAGE` inputs using `rigfit-neural`.
- **Required inputs:** `front_image` (`IMAGE`), `base_mesh_path` (`STRING`), `parts_dir_or_paths` (`STRING`, folder or newline-separated paths)
- **Optional inputs:** `left_image`, `back_image`, `right_image` (`IMAGE`), `output_dir` (`STRING`), `skip_deform` (`BOOLEAN`), `device` (`cuda`/`cpu`), `preset` (`auto`/`humanoid`/`quadruped`/`generic`)
- **Outputs:** `glb_path` (`STRING`), `preview_image` (`IMAGE`), `metrics_json` (`STRING`)

### `RigFit: CPU Contact Fitting & Skinning` (`RigFitFitCPU`)
Zero-GPU contact fitting, skinning weight transfer, and hidden-face culling powered by core `rigfit.fit()`.
- **Inputs:** `base_mesh_path` (`STRING`), `parts_dir_or_paths` (`STRING`), `part_mode` (`auto`/`rigid`/`drape`/`wrap`/`seat`/`tube`), `contact` (`S5`/`S2`/`S0`), `weights` (`W2`/`W0`), `culling` (`C2`/`C0`), `output_path` (`STRING`)
- **Outputs:** `glb_path` (`STRING`), `report_json` (`STRING`)

### `RigFit: Scan Generated Parts Folder` (`RigFitScanMeshFolder`)
Scans a Tripo3D / Hunyuan3D / Meshy output directory for `base.glb` and part meshes (`*.glb` / `*.obj`, including `parts_raw/` or `parts/` subdirectories).
- **Inputs:** `folder_path` (`STRING`), optional `base_filename` (`STRING`, default `base.glb`)
- **Outputs:** `base_mesh_path` (`STRING`), `part_paths` (`STRING`), `part_count` (`INT`)

## Example Workflow

Load [`examples/rigfit_tripo_workflow.json`](examples/rigfit_tripo_workflow.json) in ComfyUI to connect turnaround `LoadImage` nodes and a scanned Tripo3D / Hunyuan3D mesh folder into `RigFitAssembleNeural` and `PreviewImage`.

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Note that the optional `rigfit-neural` bridge depends on NVIDIA's `nvdiffrast` under its separate non-commercial research license; core `rigfit` and `RigFitFitCPU` have zero dependency on `nvdiffrast`.
