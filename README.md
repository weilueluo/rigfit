# rigfit

Fit triangle meshes to a rigged or static base, transfer skin weights and measure contact before export. The solver uses metres, a right-handed frame and column-vector transforms. The default fit needs no images, model weights, network service or host editor.

```console
python -m pip install -e .
rigfit fit assembly.json --output fitted.glb
rigfit inspect fitted.glb
```

## Assemble two files

Paths in `assembly.json` are relative to the manifest. An anchor can be a joint, a named socket or an `[x, y, z]` position.

```json
{
  "version": 1,
  "base": "frame.glb",
  "sockets": {"mount": [0.2, 0, 0.6]},
  "parts": [{"name": "bracket", "mesh": "bracket.obj", "mode": "rigid", "anchor": "mount"}]
}
```

```python
from rigfit import FitConfig, PartSpec, fit

result = fit(
    "frame.glb",
    [PartSpec("bracket", "bracket.obj", mode="rigid", anchor=(0.2, 0, 0.6))],
    config=FitConfig(placement="P0", contact="S5", weights="W2", culling="C2"),
    output="fitted.glb", report="fit.json",
)
print(result.report.status, result.report.qa["fitted"]["raw_crossings"])
```

`result.reference` retains every base triangle. If culling removes faces, `fit` also writes `fitted.unculled.glb`. Use that reference for `rigfit qa fitted.glb --reference fitted.unculled.glb`. `fitted` means all stages ran; it does not mean the assembly has no intersections.

## Select a solver

| Config field | Built-in names |
| --- | --- |
| `preset` | `generic`, `humanoid`, `quadruped` |
| `placement` | `P0` anchor/symmetry; `P1` silhouette plus ray depth; `P2` orthogonal pair; `P3` four views |
| `contact` | `S5` default: per-instance similarities or welded coarse-to-fine contact; `S2` vertex projective dynamics; `S0` unchanged |
| `weights` | `W0` nearest vertex; `W2` screened biharmonic transfer with SuperLU; `W3` with Cholespy |
| `culling` | `C0` keep all faces; `C1` rest rays; `C2` rest and pose-sweep rays |
| `vision` | `null`, `masks`, `concept` (cardinal silhouettes / isolated color exemplar), `onnx` |

Use the same names on the CLI, for example `rigfit fit assembly.json -o raw.glb --contact S0 --weights W0 --culling C0`. Run `rigfit plugins` for installed names and long-form aliases. Install `rigfit[contact]` for accelerated `S5`; a core-only install automatically uses `S2` and records the fallback in the part report.

## Install options

| Extra | Use |
| --- | --- |
| `.[bvh]` | Open3D CPU ray scenes and IPC edge/face broad phase. Without these, NumPy/SciPy handle triangle queries. |
| `.[contact]` | Open3D, fast-simplification for dense material proxies, and IPC for broad phase and optional localized CCD diagnostics. |
| `.[yaml]` | Read YAML manifests. JSON and schema validation need no extra. |
| `.[cholespy]` | Factor the `W3` sparse system. |
| `.[vision]` | Run compatible local ONNX matting/detection exports with a local tokenizer. No model files are included. |
| `.[dev]` | pytest, Ruff, Import Linter and schema tools. |

The [API and module index](docs/reference.md) lists plugin signatures, pose conventions, QA units and format limits. [Host bridges](bridges/) exchange files with Blender and Unreal Editor. The Python package is Apache-2.0; the Blender bridge is GPL-3.0-or-later.
