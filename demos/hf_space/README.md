---
title: RigFit
emoji: 🦾
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
license: apache-2.0
suggested_hardware: zerogpu
short_description: Concept-guided 3D multi-part assembly onto any base mesh
---

# RigFit — Concept-Guided 3D Assembly Demo

Interactive web demo for [RigFit](https://github.com/weilueluo/rigfit): place and contact-fit unplaced 3D part meshes (Tripo3D, Hunyuan3D, Meshy, or artist-made) onto any base 3D mesh guided by turnaround concept art.

## Hardware & Requirements

- **ZeroGPU / CUDA GPU Space (T4 / L4 / A10G)** with `nvdiffrast` installed for running the 5-stage neural assembly pipeline (`rigfit assemble`).
- Set `GEMINI_API_KEY` under **Settings → Variables and secrets** for Stage 2 semantic grounding.
- **CPU fallback:** On CPU hardware without a GPU, you can still load the synthetic example scene, stage inputs, and inspect `.glb` meshes.

## Deploy to Hugging Face Spaces

1. Create a new Space on Hugging Face with **SDK: Gradio** (`5.20.0`).
2. Copy `README.md`, `requirements.txt`, and `app.py` from `demos/hf_space/` into your Space repository.
3. Select **ZeroGPU** or a **CUDA GPU** hardware tier.
4. Add `GEMINI_API_KEY` under **Settings → Variables and secrets**.

## Run Locally

```bash
pip install -r requirements.txt
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
python app.py
```

## License

`rigfit` and this Space app are licensed under [Apache-2.0](https://github.com/weilueluo/rigfit/blob/main/LICENSE). Differentiable rendering uses NVIDIA `nvdiffrast`, installed separately under its non-commercial research license.
