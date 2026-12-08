# Quickstart

This tutorial fits two parts onto a rigged GLB base, checks the contact report, and inspects the output without an editor or concept images.

## 1. Install

Install the package with the contact extra for accelerated `S5` clearance:

```console
python -m pip install "rigfit[contact]"
```

From a local checkout:

```console
python -m pip install -e ".[contact]"
```

Without `[contact]`, `rigfit` runs on NumPy, SciPy, Pillow, and trimesh and falls back from `S5` to `S2`. On headless Linux containers, Open3D's wheel also expects `libegl1`, `libgl1`, and `libgomp1` (`sudo apt-get install -y libegl1 libgl1 libgomp1`).

## 2. Write an assembly manifest

Create `assembly.json` next to your mesh files. Paths are resolved relative to the manifest file.

```json
{
  "version": 1,
  "base": "base_character.glb",
  "preset": "humanoid",
  "parts": [
    {
      "name": "tunic",
      "mesh": "tunic.glb",
      "mode": "cloth",
      "layer": 1,
      "bones": ["spine_01", "spine_02", "pelvis"]
    },
    {
      "name": "cuirass",
      "mesh": "cuirass.glb",
      "mode": "rigid",
      "layer": 2,
      "over": ["tunic"],
      "bones": ["spine_02"]
    }
  ]
}
```

Use `"preset": "quadruped"` for four-legged rigs, or `"preset": "generic"` with explicit joint names or `[x, y, z]` sockets for mechs, creatures, and static props.

## 3. Run a fit from the CLI

```console
rigfit fit assembly.json --output fitted.glb --report fit.json
rigfit inspect fitted.glb
```

When culling (`C1` or `C2`) removes occluded base triangles, `rigfit` writes two files:

- `fitted.glb` — the display assembly with PBR materials, UVs, skin weights, and embedded animations preserved.
- `fitted.unculled.glb` — the full unculled base for contact QA.

Verify the exported file against its unculled reference at any time:

```console
rigfit qa fitted.glb --reference fitted.unculled.glb
```

## 4. Call the Python API

```python
from rigfit import FitConfig, PartSpec, fit

result = fit(
    "base_character.glb",
    [
        PartSpec("tunic", "tunic.glb", mode="cloth", layer=1, bones=("spine_01", "spine_02")),
        PartSpec("cuirass", "cuirass.glb", mode="rigid", layer=2, over=("tunic",), bones=("spine_02",)),
    ],
    preset="humanoid",
    config=FitConfig(placement="P0", contact="S5", weights="W2", culling="C2"),
    output="fitted.glb",
    report="fit.json",
)

print("status:", result.report.status)
print("rest crossings:", result.report.qa["fitted"]["raw_crossings"])
print("worst pose crossings:", result.report.qa["pose"]["worst_raw_crossings"])
```

`status == "fitted"` means every stage finished and wrote outputs. Check `result.report.qa` for remaining crossings, penetration depth, and edge strain before shipping an asset.

## Next steps

- [How-to guides](guides.md) — custom species presets, solver plugins, 4-view concept input, and host bridges.
- [Benchmarks](benchmarks.md) — measured crossings, timings, and multi-angle comparisons across 10 subjects.
- [API and format reference](reference.md) — full manifest schema, solver parameters, and glTF limits.
