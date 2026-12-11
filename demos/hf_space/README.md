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
short_description: Interactive 3D mesh contact fitting, skinning, and neural assembly
---

# RigFit — Interactive Demo Space

Interactive web demo for [RigFit](https://github.com/weilueluo/rigfit): contact-preserving 3D part fitting, biharmonic skin weight transfer, occluded face culling, and concept-guided multi-view neural assembly.

## What Works on Which Hardware

- **Tab 1 — CPU Contact Fitting & Skinning (`rigfit`)**: Runs on **free CPU hardware** with zero GPU required. Click **Load Synthetic Example** to test end-to-end contact resolution in ~1 second, or upload your own `base.glb` and part GLBs.
- **Tab 2 — Concept-Guided Neural Assembly (`rigfit-neural`)**: Requires a **ZeroGPU** or **CUDA GPU** Space (T4 / L4 / A10G) with `bridges/rigfit-neural` + `nvdiffrast` installed and a `GEMINI_API_KEY` Space secret for Stage 2 visual grounding.

## Deploy to Hugging Face Spaces

1. Create a new Space on Hugging Face with **SDK: Gradio** (`5.20.0`).
2. Copy the files from `demos/hf_space/` (`README.md`, `requirements.txt`, `app.py`) into your Space repository.
3. Choose hardware:
   - **CPU basic (free)** for Tab 1 (CPU contact fitting, skinning, culling, and QA).
   - **ZeroGPU** or **Nvidia T4 / L4 / A10G** if you also want Tab 2 (`rigfit-neural`).
4. *(Optional, for Tab 2)* Add `GEMINI_API_KEY` under **Settings → Variables and secrets**, and install `nvdiffrast` + `rigfit-neural` (see comments in `requirements.txt`).
5. *(Headless Linux note)* If Open3D requires system OpenGL libraries on a custom Linux container, include `libegl1`, `libgl1`, and `libgomp1` in a Space `packages.txt`.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

## License

Core `rigfit` and this Space app are licensed under [Apache-2.0](https://github.com/weilueluo/rigfit/blob/main/LICENSE). The optional `rigfit-neural` bridge depends on NVIDIA `nvdiffrast`, which is licensed separately for non-commercial research use.
