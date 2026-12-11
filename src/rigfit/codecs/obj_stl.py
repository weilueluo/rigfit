"""Static OBJ, PLY and STL through trimesh. File coordinates are solver coordinates."""

from pathlib import Path

from rigfit.core.topology import join_meshes
from rigfit.core.types import Asset, Mesh

__all__ = ["StaticMeshCodec"]


def _trimesh():
    # Load Open3D before trimesh (which may pull in embreex's Embree/TBB DLLs
    # and otherwise degrades Open3D RaycastingScene BVH commits by ~200x on Windows).
    try:
        import open3d  # noqa: F401
    except ImportError:
        pass
    import trimesh

    return trimesh


class StaticMeshCodec:
    extensions = (".obj", ".ply", ".stl")

    def read(self, path) -> Asset:
        source = _trimesh().load(str(path), force="scene", process=False)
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
        _trimesh().Trimesh(mesh.vertices, mesh.faces, process=False).export(Path(path))
