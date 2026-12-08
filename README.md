# rigfit

[![CI](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml/badge.svg)](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Fit multi-part triangle meshes onto any rigged or static 3D base, resolve layered contact, transfer skin weights, and audit intersections before export. The default pipeline runs deterministically on CPU in metres (`+Z` up, `-Y` forward) with no concept images, neural weights, network calls, or host editor.

![Three multi-part Tripo H3.5 assemblies fitted with one default config (P0 + S5 + W2 + C2, zero concept images, CPU only): humanoid ranger, quadruped warhorse, and mech walker](docs/img/hero.jpg)

*Humanoid ranger (4 parts), quadruped warhorse (3 parts), and mech walker (3 parts) assembled from separate Tripo H3.5 part meshes with one default config (`P0 + S5 + W2 + C2`), zero concept images, and zero per-subject tuning.*

## Visual comparisons

Each plate below uses fixed orthographic cameras, calibrated three-point AgX lighting, and the source rig's maximum-displacement authored key for **Stress Pose**. Crossings are measured with exact closed-set bidirectional edge/triangle predicates against the **unculled** base mesh (`result.reference`).

### Quadruped warhorse (`pair11`, 3 parts)

![Quadruped warhorse multi-angle comparison across 2D concept, Tripo H3.5 whole, Blender SW+DT, RSWT+ARAP, and rigfit default](docs/img/comparison_warhorse.jpg)

### Humanoid ranger (`pair10`, 4 parts)

![Humanoid ranger multi-angle comparison across 2D concept, Tripo H3.5 whole, Blender SW+DT, RSWT+ARAP, and rigfit default](docs/img/comparison_ranger.jpg)

### Mech walker (`pair12`, 3 parts)

![Mech walker multi-angle comparison across 2D concept, Tripo H3.5 whole, Blender SW+DT, RSWT+ARAP, and rigfit default](docs/img/comparison_mech.jpg)

### Multi-species and static rigs (CC0, `generic` preset)

`rigfit` core carries no humanoid assumptions. The same `generic` preset and `P0 + S5 + W2 + C2` config fits hexapodal winged dragons, quadrupeds, custom-rig mechs, and static modular props:

![Multi-species CC0 showcase comparing raw placement and rigfit default across winged dragon, quadruped warhorse, custom-rig mech, and static modular prop](docs/img/multispecies.jpg)

## Quickstart

Install with the `[contact]` extra for accelerated `S5` clearance (Open3D CPU ray scenes, proxy simplification, and optional IPC diagnostics):

```console
python -m pip install -e ".[contact]"
rigfit fit assembly.json --output fitted.glb --report fit.json
rigfit inspect fitted.glb
```

Or run from Python with an explicit manifest or `PartSpec` list:

```python
from rigfit import FitConfig, PartSpec, fit

result = fit(
    "frame.glb",
    [PartSpec("bracket", "bracket.obj", mode="rigid", anchor=(0.2, 0, 0.6))],
    config=FitConfig(placement="P0", contact="S5", weights="W2", culling="C2"),
    output="fitted.glb",
    report="fit.json",
)
print(result.report.status, result.report.qa["fitted"]["raw_crossings"])
```

`result.reference` retains every base triangle. When culling removes occluded base faces, `fit` also writes `fitted.unculled.glb` for independent QA checks (`rigfit qa fitted.glb --reference fitted.unculled.glb`).

## Measured results

Comparison on the three multi-part Tripo H3.5 PBR assemblies (77k–155k vertices per part, Windows CPU host, zero per-subject parameters, commit `8d78409`). All 52 `rigfit` display and unculled reference exports passed Khronos `glTF-Validator` with 0 errors and 0.000 mm seam tear.

| Method | Ranger hits (cloth / total) ↓ | Warhorse hits (cloth / total) ↓ | Mech hits (cloth / total) ↓ | Cloth p95 strain % | Swappable & rigged | Notes |
|---|---:|---:|---:|---:|---|---|
| **`rigfit` Default (`P0+S5+W2+C2`)** | **5,903 / 18,761** | **284 / 16,519** | **7,192 / 18,008** | **22.2–46.3** | Yes | Zero images; reduced crossings on 3/3 H3.5 and 7/7 CC0 |
| `rigfit` Raw (`P0+S0+W0+C0`) | 21,963 / 39,594 | 5,464 / 28,565 | 13,204 / 27,419 | 0.0 | Yes | Placement + nearest weights baseline |
| Blender Shrinkwrap + DT | 123,487 / 172,251 | 12,727 / 100,231 | 32,941 / 80,256 | 206.6–265.7 | Yes | More rest hits than input on 3/3 subjects |
| RSWT + ARAP | 128,322 / 198,094 | 7,789 / 31,794 | 31,030 / 72,711 | 106.1–209.7 | Yes | Seed fallback on all 3 subjects |
| Blender Cloth Collision | — | — | — | — | Yes | Timed out at step 5/15 (~1 h, 16.4–19.1 GiB commit) |
| pyuipc GPU IPC | — | — | — | — | Yes | Rejected initial state at frame 0 on 3/3 subjects |
| Tripo H3.5 Whole | — | — | — | — | No | 4.8–5.0M tris, 1 mesh, 0 skins, no stress pose |

Full 26-run H3.5 tables, 7-assembly CC0 results, and stage timings: [docs/benchmarks.md](docs/benchmarks.md).

## Architecture

![rigfit layered architecture](docs/img/architecture.svg)

Six `import-linter` contracts enforce dependency direction: `rigfit.core` holds species-agnostic data structures and geometry kernels, `rigfit.ports` defines `typing.Protocol` interfaces, and `rigfit.stages`, `rigfit.presets`, and `rigfit.codecs` stay decoupled from each other and from host editors. External plugins register through `importlib.metadata` entry points across seven groups (`rigfit plugins`). Design details: [docs/architecture.md](docs/architecture.md).

## Select a solver

| Config field | Built-in names |
| --- | --- |
| `preset` | `generic`, `humanoid`, `quadruped` |
| `placement` | `P0` anchor/symmetry (default); `P1` silhouette + ray depth; `P2` orthogonal pair; `P3` four views |
| `contact` | `S5` welded mode-aware contact (default); `S2` vertex projective dynamics; `S0` unchanged |
| `weights` | `W2` screened biharmonic SuperLU (default); `W3` Cholespy; `W0` nearest vertex |
| `culling` | `C2` rest + pose-sweep rays (default); `C1` rest rays; `C0` keep all faces |
| `vision` | `null`, `masks`, `concept` (cardinal silhouettes / color exemplar), `onnx` |

Use the same names on the CLI, for example `rigfit fit assembly.json -o raw.glb --contact S0 --weights W0 --culling C0`. A core-only install without `rigfit[contact]` falls back from `S5` to `S2` and records the fallback in `fit.json`.

## Install options

| Extra | Use |
| --- | --- |
| `.[bvh]` | Open3D CPU ray scenes and IPC edge/face broad phase. Without these, NumPy/SciPy handle triangle queries. |
| `.[contact]` | Open3D, `fast-simplification` for dense cloth proxies, and IPC for broad phase and localized CCD diagnostics. |
| `.[cholespy]` | Factor the `W3` sparse cotangent skinning system with Cholespy instead of SuperLU. |
| `.[yaml]` | Read YAML manifests. JSON and schema validation need no extra. |
| `.[vision]` | Run compatible local ONNX matting/detection exports with a local tokenizer. No model weights are bundled. |
| `.[dev]` | `pytest`, Ruff, Import Linter, and JSON Schema tools. |

## Documentation

[Quickstart](docs/quickstart.md) · [How-to guides](docs/guides.md) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [API reference](docs/reference.md)

## Known limits

- **Residual intersections on attached rigid armor.** `S5` bounds rigid translation and scale (`[0.95, 1.15]`) to preserve attachment. The normal translation budget is 3.5% of instance extent (35 mm maximum); only outward trials that strictly reduce exact crossings may reach 6% (60 mm maximum). Residual crossings are measured and reported in `fit.json`.
- **Cloth compression under lined rigid shells.** Tucking loose cloth into a tight corridor between a base mesh and an enclosing rigid shell can raise hidden under-layer edge strain (up to `46.3%` p95 on the Ranger tunic) when the rigid lining leaves little clearance.
- **CPU solve time on dense Tripo meshes.** Fitting 3–4 parts of ~77k vertices each takes 394–651 s total stage time in concurrent 4-slot CPU batch runs (`215–519 s` in `S5` contact and `24–162 s` in `W2` SuperLU skinning). Install `.[cholespy]` and pass `--weights W3` to speed up sparse skinning in batch.
- **glTF codec scope.** Supports indexed/non-indexed triangles, PBR maps, embedded/local PNG/JPEG textures, 4 or 8 skin influences, and joint TRS animation. Rejects morph targets, compressed primitives (Draco/Meshopt), and multi-skin scenes.

## License

The `rigfit` Python package and Unreal bridge (`bridges/rigfit-unreal`) are licensed under [Apache-2.0](LICENSE). The separate Blender bridge (`bridges/rigfit-blender`) lives outside the wheel and is licensed under GPL-3.0-or-later.

