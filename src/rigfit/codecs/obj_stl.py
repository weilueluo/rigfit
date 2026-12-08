"""Static OBJ, PLY and STL through trimesh. File coordinates are solver coordinates."""

from pathlib import Path

import trimesh

from rigfit.core.topology import join_meshes
from rigfit.core.types import Asset, Mesh

__all__ = ["StaticMeshCodec"]


class StaticMeshCodec:
    extensions = (".obj", ".ply", ".stl")

    def read(self, path) -> Asset:
        source = trimesh.load(str(path), force="scene", process=False)
        meshes = []
        for node in source.graph.nodes_geometry:
            matrix, key = source.graph[node]
            g = source.geometry[key].copy()
            g.apply_transform(matrix)
            attrs = {}
            if getattr(g.visual, "uv", None) is not None:
                attrs["TEXCOORD_0"] = g.visual.uv
            meshes.append(Mesh(g.vertices, g.faces, str(node), attributes=attrs))
        return Asset(tuple(meshes))

    def write(self, path, asset):
        if asset.skeleton is not None:
            raise ValueError("static output cannot carry a joint palette; use GLB")
        mesh = join_meshes(asset.meshes)
        trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(Path(path))
