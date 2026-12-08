# How-to guides

Task-focused recipes for extending `rigfit` to custom rigs, third-party solvers, and host editors.

## Fit a non-humanoid rig or static prop

Use the `generic` preset and attach parts to existing bone names, directed bone chains, or static `[x, y, z]` sockets in metres.

```json
{
  "version": 1,
  "base": "drake.glb",
  "preset": "generic",
  "sockets": {
    "saddle_mount": [0.0, -0.15, 1.12]
  },
  "parts": [
    {
      "name": "wing_harness",
      "mesh": "harness.glb",
      "mode": "cloth",
      "layer": 1,
      "bones": ["spine_02", "wing_l_01", "wing_r_01"]
    },
    {
      "name": "pack",
      "mesh": "pack.glb",
      "mode": "socket",
      "layer": 2,
      "over": ["wing_harness"],
      "anchor": "saddle_mount"
    }
  ]
}
```

To bend a cable, strap, or chain along a bone sequence, supply `bone_chain` in parent-to-child order:

```json
{
  "name": "power_cable",
  "mesh": "cable.glb",
  "mode": "chain",
  "bone_chain": ["spine_02", "clavicle_l", "upperarm_l"]
}
```

## Add a custom preset

Implement the `Preset` protocol from `rigfit.ports.protocols` to map your studio's skeleton naming convention to regions and mirror pairs, then register it on a `Registry` or via `pyproject.toml`:

```python
from rigfit import FitConfig, Registry, RigFitPipeline
from rigfit.presets.generic import GenericPreset

class MechPreset(GenericPreset):
    name = "mech"
    aliases = {
        "torso": ("chassis_upper", "core_spine"),
        "shoulder_l": ("mount_l", "pod_l"),
        "shoulder_r": ("mount_r", "pod_r"),
    }

registry = Registry()
registry.register("presets", "mech", MechPreset)
pipeline = RigFitPipeline(FitConfig(preset="mech"), registry=registry)
```

To distribute the preset as an installable plugin without editing `rigfit`:

```toml
[project.entry-points."rigfit.presets"]
mech = "my_studio_rigfit:MechPreset"
```

Verify discovery with `rigfit plugins`.

## Swap in a custom solver stage

Every pipeline stage (`placement_solvers`, `contact_solvers`, `weight_solvers`, `culling_solvers`, `vision_providers`, `codecs`) uses a `typing.Protocol` port. Register a replacement locally or publish it as an entry point:

```python
from rigfit import ContactReport, FitConfig, Registry, RigFitPipeline

class PassthroughAudit:
    def solve(self, context, part, placement):
        from rigfit.stages.contact import S0
        report = S0().solve(context, part, placement)
        return ContactReport(placement.mesh, 0, report.max_violation_m, report.diagnostics)

registry = Registry()
registry.register("contact_solvers", "audit", PassthroughAudit)
pipeline = RigFitPipeline(FitConfig(contact="audit"), registry=registry)
```

## Speed up biharmonic skinning with Cholespy (`W3`)

On 77k-vertex Tripo meshes, `W2` (SciPy SuperLU) takes 400–600 s across a 3–4 part assembly. Install `rigfit[cholespy]` and select `W3` to factor the sparse cotangent system with Cholespy instead of SuperLU:

```console
python -m pip install "rigfit[contact,cholespy]"
rigfit fit assembly.json -o fitted.glb --weights W3
```

## Run optional four-view concept registration (`P3`)

When geometry alone leaves yaw or framing ambiguous, supply up to four cardinal views (`front`, `left`, `back`, `right`) and an optional isolated part exemplar image:

```console
rigfit fit assembly.json -o fitted.glb --placement P3 --vision concept
```

`P3` gates every view against the base silhouette and ROI before accepting a refinement. Views that fail the gate are dropped, and refinements that push a part's upper envelope more than 2.5% of base extent above the anatomical prior fall back to `P0`.

To supply local ONNX matting and box-detection weights instead of color matching:

```console
python -m pip install "rigfit[vision]"
rigfit fit assembly.json -o fitted.glb --placement P1 --vision onnx --vision-options models.json
```

`models.json` lists local paths for `matting_model`, `detector_model`, and `tokenizer`. `rigfit` ships no model weights.

## Exchange files with Blender or Unreal Editor

The host bridges live outside the `rigfit` Python wheel so core stays free of `bpy` and `unreal`:

- **Blender (`bridges/rigfit-blender`, GPL-3.0-or-later):** exports the active rig and selected part meshes to a manifest, invokes the `rigfit` CLI in a subprocess, and re-imports the fitted GLB.
- **Unreal Editor (`bridges/rigfit-unreal`, Apache-2.0):** imports fitted GLB/glTF outputs into a target content folder while preserving skeleton bindings.

See [the API reference](reference.md) for manifest fields, pose-sweep JSON format, and plugin group names.
