# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender File > Import action for a rigfit GLB."""

bl_info = {
    "name": "Rigfit GLB bridge",
    "author": "rigfit contributors",
    "version": (0, 1, 0),
    "blender": (4, 0, 0),
    "location": "File > Import",
    "category": "Import-Export",
}


def _menu(self, _context):
    self.layout.operator("import_scene.gltf", text="Rigfit assembly (.glb)")


def register():
    import bpy

    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    import bpy

    bpy.types.TOPBAR_MT_file_import.remove(_menu)
