# RigFit for Blender

1-click installable **Blender 4.2+ Extension** (also compatible with **Blender 3.6–4.1 Add-ons**) for fitting, skinning, and assembling 3D part meshes onto rigged or static base meshes using [RigFit](https://github.com/weilueluo/rigfit).

## 3-Step Install & Usage

### 1. Build the installable zip

```console
python bridges/rigfit-blender/build_addon_zip.py
```

This creates and validates `bridges/rigfit-blender/dist/rigfit_blender_addon.zip`.

### 2. Install in Blender & configure Python

- **Blender 4.2+:** Open **Edit → Preferences → Get Extensions**, click the top-right **⌄** menu → **Install from Disk…**, and pick `rigfit_blender_addon.zip`.
- **Blender 3.6–4.1:** Open **Edit → Preferences → Add-ons → Install…**, pick `rigfit_blender_addon.zip`, and enable **Rigging: RigFit**.
- Expand the **RigFit** extension/add-on preferences, set **Python Executable** to the Python interpreter (or virtualenv folder) where `rigfit` (and optionally `rigfit-neural`) is installed, and click **Verify RigFit Environment**.

### 3. Assemble in the 3D Viewport

1. Open the 3D Viewport sidebar (`N`) → **RigFit** tab.
2. Pick a **Base** object (Mesh or Armature) and a **Parts** collection (or select part meshes directly in the viewport).
3. Choose a mode and click **Assemble**:
   - **CPU Fit (`rigfit`):** Configure Preset (`generic`/`humanoid`/`quadruped`), Contact (`S5`/`S2`/`S0`), Weights (`W2`/`W3`/`W0`), and Culling (`C2`/`C1`/`C0`).
   - **Neural Concept (`rigfit-neural`):** Point **Concept Views** to a folder containing turnaround PNGs (`front.png`, `left.png`, `back.png`, `right.png`).

The add-on exports GLBs, runs `rigfit` or `rigfit-neural` in an isolated subprocess, imports the assembled GLB into the **`RigFit_Output`** collection, and displays crossing/penetration metrics in the panel.

## Headless CLI Bridge

For scripted headless workflows (`blender -b scene.blend --python bridges/rigfit-blender/rigfit_blender/bridge.py -- ...`), the standalone `rigfit_blender` helper module remains available.

## License Isolation

This Blender bridge (`bridges/rigfit-blender/`) is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE) and [COPYING](COPYING)). It communicates with core `rigfit` (Apache-2.0) and optional `rigfit-neural` strictly through GLB files, JSON manifests, and subprocess execution — core `rigfit` never imports `bpy`.
