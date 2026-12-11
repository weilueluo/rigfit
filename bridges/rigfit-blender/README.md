# RigFit for Blender

1-click installable **Blender 4.2+ Extension** (also compatible with **Blender 3.6–4.1 Add-ons**) for concept-guided multi-part 3D assembly and contact fitting using [RigFit](https://github.com/weilueluo/rigfit).

## 3-Step Install & Usage

### 1. Build the installable zip

```console
python bridges/rigfit-blender/build_addon_zip.py
```

This creates and validates `bridges/rigfit-blender/dist/rigfit_blender_addon.zip`.

### 2. Install in Blender & configure Python

- **Blender 4.2+:** Open **Edit → Preferences → Get Extensions**, click the top-right **⌄** menu → **Install from Disk…**, and pick `rigfit_blender_addon.zip`.
- **Blender 3.6–4.1:** Open **Edit → Preferences → Add-ons → Install…**, pick `rigfit_blender_addon.zip`, and enable **Object: RigFit**.
- Expand the **RigFit** extension/add-on preferences, set **Python Executable** to the Python interpreter (or virtualenv folder) where `rigfit[gpu]` + `nvdiffrast` is installed, and click **Verify RigFit Environment**.

### 3. Assemble in the 3D Viewport

1. Open the 3D Viewport sidebar (`N`) → **RigFit** tab.
2. Pick a **Base** object (Mesh or Armature) and a **Parts** collection (or select part meshes directly in the viewport).
3. Point **Concept Views** to a folder containing turnaround PNGs (`front.png`, `left.png`, `back.png`, `right.png`), choose **Output** (`Assembled GLB`, `Separated Parts`, or `Both`), and click **Assemble**.

The add-on exports GLBs, runs `rigfit assemble` in an isolated subprocess, imports either the assembled GLB or the separated `assembly.json` (placing each part GLB at its exact `SE(3)` transform with `rigfit_*` custom properties) into the **`RigFit_Output`** collection, and displays crossing/timing metrics in the panel.

## Headless CLI Bridge

For scripted headless GLB or `assembly.json` import/export (`blender -b scene.blend --python bridges/rigfit-blender/rigfit_blender/bridge.py -- import-assembly out/assembly.json`), the standalone `rigfit_blender` helper module remains available.

## License Isolation

This Blender bridge (`bridges/rigfit-blender/`) is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE) and [COPYING](COPYING)). It communicates with `rigfit` (Apache-2.0) strictly through GLB files and subprocess execution — `rigfit` never imports `bpy`.
