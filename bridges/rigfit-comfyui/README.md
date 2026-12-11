# rigfit-comfyui

ComfyUI custom node pack for **RigFit** — assemble and contact-fit 3D parts from **Tripo3D**, **Hunyuan3D**, and **Meshy** onto any base mesh guided by turnaround concept art directly inside ComfyUI.

## Installation

### 1. Clone into ComfyUI `custom_nodes`

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/weilueluo/rigfit.git
# Copy or symlink bridges/rigfit-comfyui into ComfyUI/custom_nodes/rigfit-comfyui
```

### 2. Install Python dependencies (into ComfyUI's Python environment)

```bash
pip install -e "ComfyUI/custom_nodes/rigfit[gpu]"
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

Set `GEMINI_API_KEY` in your environment for Stage 2 semantic grounding, then restart ComfyUI — nodes appear under **`RigFit`**.

## Nodes

### `RigFit: Concept-Guided 3D Assembly` (`RigFitAssemble`)
Places and contact-fits unplaced 3D part meshes onto a base mesh guided by 1–4 orthographic concept turnaround `IMAGE` inputs.
- **Required inputs:** `front_image` (`IMAGE`), `base_mesh_path` (`STRING`), `parts_dir_or_paths` (`STRING`, folder or newline-separated paths)
- **Optional inputs:** `left_image`, `back_image`, `right_image` (`IMAGE`), `output_dir` (`STRING`), `output_mode` (`assembled`/`parts`/`both`), `part_frame` (`local`/`world`), `skip_deform` (`BOOLEAN`), `device` (`cuda`/`cpu`)
- **Outputs:** `glb_path` (`STRING` — assembled `.glb`, or `assembly.json` when `output_mode="parts"`), `preview_image` (`IMAGE`), `metrics_json` (`STRING`)

### `RigFit: Scan Generated Parts Folder` (`RigFitScanMeshFolder`)
Scans a Tripo3D / Hunyuan3D / Meshy output directory for `base.glb` and part meshes (`*.glb` / `*.obj`, including `parts_raw/` or `parts/` subdirectories).
- **Inputs:** `folder_path` (`STRING`), optional `base_filename` (`STRING`, default `base.glb`)
- **Outputs:** `base_mesh_path` (`STRING`), `part_paths` (`STRING`), `part_count` (`INT`)

## Example Workflow

Load [`examples/rigfit_tripo_workflow.json`](examples/rigfit_tripo_workflow.json) in ComfyUI to connect turnaround `LoadImage` nodes and a scanned Tripo3D / Hunyuan3D mesh folder into `RigFitAssemble` and `PreviewImage`.

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Note that GPU differentiable rendering uses NVIDIA's `nvdiffrast`, installed separately under its non-commercial research license.
