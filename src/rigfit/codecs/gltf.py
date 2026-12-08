"""Read and write triangle glTF 2.0 scenes with one shared joint palette."""

import json

import numpy as np

from rigfit.core.topology import join_meshes, unit, vertex_normals
from rigfit.core.transforms import decompose, transform_mesh, trs
from rigfit.core.types import (
    Animation,
    Asset,
    Material,
    Mesh,
    Skeleton,
    SkinWeights,
    Texture,
    Track,
)

from ._gltf_buffers import Reader, Writer

__all__ = ["GltfCodec"]

# glTF +Y up, +Z forward to solver +Z up, -Y forward.
_C = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])
_IDENTITY = np.eye(4)


def _local(node):
    return (
        np.asarray(node["matrix"]).reshape(4, 4).T
        if "matrix" in node
        else trs(
            node.get("translation", [0, 0, 0]),
            node.get("rotation", [0, 0, 0, 1]),
            node.get("scale", [1, 1, 1]),
        )
    )


def _hierarchy(doc):
    nodes = doc.get("nodes", [])
    parents = np.full(len(nodes), -1)
    for i, n in enumerate(nodes):
        for c in n.get("children", ()):
            if not 0 <= c < len(nodes) or parents[c] != -1:
                raise ValueError("invalid glTF node parent")
            parents[c] = i
    local = [_local(n) for n in nodes]
    world = {}

    def visit(i, ancestors):
        if i not in world:
            if i in ancestors:
                raise ValueError("glTF node cycle")
            p = parents[i]
            world[i] = visit(p, ancestors | {i}) @ local[i] if p >= 0 else local[i]
        return world[i]

    for i in range(len(nodes)):
        visit(i, set())
    return parents, world


def _active(doc, parents):
    nodes = doc["nodes"]
    roots = (
        doc["scenes"][doc.get("scene", 0)].get("nodes", [])
        if doc.get("scenes")
        else np.flatnonzero(parents < 0)
    )
    ids, pending = set(), list(roots)
    while pending:
        i = pending.pop()
        if i not in ids:
            ids.add(i)
            pending.extend(nodes[i].get("children", ()))
    return sorted(ids)


def _read_skeleton(r, i, parents, world):
    skin = r.doc["skins"][i]
    joints = skin["joints"]
    lookup = {j: k for k, j in enumerate(joints)}
    ps, rest = [], []
    for j in joints:
        p = parents[j]
        while p >= 0 and p not in lookup:
            p = parents[p]
        ps.append(lookup.get(p, -1))
        loc = np.linalg.solve(world[p], world[j]) if p >= 0 else world[j]
        rest.append(_C @ loc @ _C.T)
    ibm = (
        r.access(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        if "inverseBindMatrices" in skin
        else np.repeat(_IDENTITY[None], len(joints), axis=0)
    )
    names = tuple(r.doc["nodes"][j].get("name", f"joint_{j}") for j in joints)
    return Skeleton(names, ps, rest, _C @ ibm @ _C.T), lookup


def _orient_track(values, path, change):
    v = np.array(values, dtype=float, copy=True)
    v[:, :3] = v[:, :3] @ (abs(change) if path == "scale" else change).T
    return v


def _clips(r, lookup, parents, world):
    clips = []
    for clip in r.doc.get("animations", []):
        tracks = []
        for ch in clip["channels"]:
            target = ch["target"]
            node, path = target["node"], target["path"]
            if node not in lookup or path not in ("translation", "rotation", "scale"):
                raise ValueError("only joint TRS animation channels are supported")
            j = parents[node]
            if j >= 0 and j not in lookup:
                p = j
                while p >= 0 and p not in lookup:
                    p = parents[p]
                pre = np.linalg.solve(world[p], world[j]) if p >= 0 else world[j]
                if not np.allclose(pre, _IDENTITY):
                    raise ValueError("animated joint has a transformed non-joint parent")
            s = clip["samplers"][ch["sampler"]]
            tracks.append(
                Track(
                    lookup[node],
                    path,
                    r.access(s["input"]).ravel(),
                    _orient_track(r.access(s["output"]), path, _C[:3, :3]),
                    s.get("interpolation", "LINEAR"),
                )
            )
        if tracks:
            clips.append(Animation(clip.get("name", "animation"), tuple(tracks)))
    return tuple(clips)


def _materials(r):
    textures = []
    for t in r.doc.get("textures", []):
        if "source" not in t:
            raise ValueError("texture needs a PNG or JPEG source")
        img = r.doc["images"][t["source"]]
        data = r.image(t["source"])
        mime = img.get("mimeType") or ("image/png" if data.startswith(b"\x89PNG") else "image/jpeg")
        sampler = r.doc["samplers"][t["sampler"]] if "sampler" in t else None
        textures.append(Texture(data, mime, sampler, t.get("name", img.get("name", ""))))
    return tuple(Material(d, tuple(textures)) for d in r.doc.get("materials", []))


def _read_mesh(r, node, world, mats):
    desc = r.doc["meshes"][node["mesh"]]
    groups = {}
    for p in desc["primitives"]:
        if p.get("mode", 4) != 4 or p.get("targets") or p.get("extensions"):
            raise ValueError("expected uncompressed triangles without morph targets")
        key = tuple(sorted(p["attributes"].items()))
        ix = (
            r.access(p["indices"], raw=True).ravel()
            if "indices" in p
            else np.arange(r.doc["accessors"][p["attributes"]["POSITION"]]["count"])
        )
        faces = ix.reshape(-1, 3)
        groups.setdefault(key, []).append((faces, np.full(len(faces), p.get("material", -1), int)))
    meshes = []
    for key, group in groups.items():
        attrs = dict(key)
        v = r.access(attrs.pop("POSITION"))
        joints, weights = [], []
        for k in (0, 1):
            if f"JOINTS_{k}" in attrs:
                joints.append(r.access(attrs.pop(f"JOINTS_{k}"), raw=True))
                wi = attrs.pop(f"WEIGHTS_{k}")
                weights.append(r.access(wi, raw=True))
        if bool(joints) != ("skin" in node):
            raise ValueError("skin assignment and vertex joint attributes disagree")
        if len(weights) > 1 and weights[0].dtype != weights[1].dtype:
            weights = [
                a.astype(float) / np.iinfo(a.dtype).max if a.dtype.kind == "u" else a
                for a in weights
            ]
        skin = SkinWeights(np.hstack(joints), np.hstack(weights)) if joints else None
        a = {name: r.access(i) for name, i in attrs.items()}
        faces, ids = map(np.concatenate, zip(*group))
        mesh = Mesh(v, faces, node.get("name", desc.get("name", "mesh")), skin, a, mats, ids)
        meshes.append(transform_mesh(mesh, _C if skin else _C @ world))
    return meshes[0] if len(meshes) == 1 else join_meshes(meshes, meshes[0].name)


def _map_material(value, texture_map, extensions, key=""):
    if isinstance(value, list):
        return [_map_material(v, texture_map, extensions) for v in value]
    if not isinstance(value, dict):
        return value
    if key == "extensions":
        extensions.update(value)
    out = {k: _map_material(v, texture_map, extensions, k) for k, v in value.items()}
    if key.lower().endswith("texture") and "index" in out:
        out["index"] = texture_map[out["index"]]
    return out


class _Materials:
    def __init__(self, writer):
        self.w = writer
        self.images, self.textures, self.materials, self.samplers = {}, {}, {}, {}
        self.extensions = set()

    def texture(self, t):
        key = t.mime_type, t.data
        if key not in self.images:
            self.images[key] = self.w.add(
                "images", {"bufferView": self.w.view(t.data), "mimeType": t.mime_type}
            )
        desc = {"source": self.images[key]}
        if t.sampler is not None:
            s = json.dumps(dict(t.sampler), sort_keys=True)
            if s not in self.samplers:
                self.samplers[s] = self.w.add("samplers", dict(t.sampler))
            desc["sampler"] = self.samplers[s]
        if t.name:
            desc["name"] = t.name
        k = json.dumps(desc, sort_keys=True)
        if k not in self.textures:
            self.textures[k] = self.w.add("textures", desc)
        return self.textures[k]

    def material(self, material):
        tx = [self.texture(t) for t in material.textures]
        desc = _map_material(dict(material.definition), tx, self.extensions)
        k = json.dumps(desc, sort_keys=True)
        if k not in self.materials:
            self.materials[k] = self.w.add("materials", desc)
        return self.materials[k]


def _write_rig(w, asset):
    sk = asset.skeleton
    if sk is None:
        return
    roots = []
    for j, name in enumerate(sk.names):
        loc = _C.T @ sk.rest_local[j] @ _C
        p = sk.parents[j]
        desc = {"name": name}
        if asset.animations:
            t, r, s = decompose(loc)
            desc.update(translation=t.tolist(), rotation=r.tolist(), scale=s.tolist())
        elif not np.array_equal(loc, _IDENTITY):
            desc["matrix"] = loc.T.ravel().tolist()
        w.add("nodes", desc)
        if p < 0:
            roots.append(j)
    for j, p in enumerate(sk.parents):
        if p >= 0:
            w.doc["nodes"][p].setdefault("children", []).append(j)
    root = roots[0] if len(roots) == 1 else w.add("nodes", {"name": "Rig", "children": roots})
    w.doc["scenes"][0]["nodes"].append(root)
    ibm = (_C.T @ sk.inverse_bind_matrices @ _C).transpose(0, 2, 1)
    w.add(
        "skins",
        {
            "joints": list(range(len(sk.names))),
            "skeleton": root,
            "inverseBindMatrices": w.access(ibm, "MAT4", 5126),
        },
    )
    for clip in asset.animations:
        samplers, channels = [], []
        for t in clip.tracks:
            v = _orient_track(t.values, t.path, _C[:3, :3].T)
            channels.append({"sampler": len(samplers), "target": {"node": t.joint, "path": t.path}})
            samplers.append(
                {
                    "input": w.access(t.times, "SCALAR", 5126, bounds=True),
                    "output": w.access(v, "VEC4" if t.path == "rotation" else "VEC3", 5126),
                    "interpolation": t.interpolation,
                }
            )
        w.add("animations", {"name": clip.name, "channels": channels, "samplers": samplers})


def _write_mesh(w, m, materials):
    m = transform_mesh(m, _C.T)
    attrs = {"POSITION": w.access(m.vertices, "VEC3", 5126, target=34962, bounds=True)}
    for name, a in m.attributes.items():
        if name == "NORMAL":
            a = unit(a)
            bad = ~a.any(1)
            if bad.any():
                a[bad] = vertex_normals(m.vertices, m.faces)[bad]
                a[~a.any(1)] = [0, 1, 0]
        if name == "TANGENT" and (np.any(~a[:, :3].any(1)) or np.any(abs(a[:, 3]) != 1)):
            raise ValueError("glTF tangents need nonzero directions and handedness +/-1")
        width = 1 if a.ndim == 1 else a.shape[1]
        attrs[name] = w.access(a, "SCALAR" if width == 1 else f"VEC{width}", 5126, target=34962)
    if m.skin is not None:
        for start in range(0, m.skin.joints.shape[1], 4):
            idx = slice(start, start + 4)
            vals = m.skin.weights[:, idx]
            k = start // 4
            attrs[f"JOINTS_{k}"] = w.access(m.skin.joints[:, idx], "VEC4", 5123, target=34962)
            typ = {np.dtype("uint8"): 5121, np.dtype("uint16"): 5123}.get(vals.dtype, 5126)
            attrs[f"WEIGHTS_{k}"] = w.access(
                vals, "VEC4", typ, target=34962, normalized=typ != 5126
            )
    prim = []
    for mat in np.unique(m.material_ids):
        faces = m.faces[m.material_ids == mat]
        d = {"attributes": attrs, "indices": w.access(faces, "SCALAR", 5125, target=34963)}
        if mat >= 0:
            d["material"] = materials.material(m.materials[mat])
        prim.append(d)
    if not prim:
        raise ValueError("cannot export an empty mesh primitive")
    node = {"name": m.name, "mesh": w.add("meshes", {"name": m.name, "primitives": prim})}
    if m.skin is not None:
        node["skin"] = 0
    w.doc["scenes"][0]["nodes"].append(w.add("nodes", node))


class GltfCodec:
    extensions = (".glb", ".gltf")

    def read(self, path) -> Asset:
        r = Reader(path)
        for ext in r.doc.get("extensionsRequired", ()):
            if not (ext.startswith("KHR_materials_") or ext == "KHR_texture_transform"):
                raise ValueError(f"unsupported required glTF extension: {ext}")
        parents, world = _hierarchy(r.doc)
        active = _active(r.doc, parents)
        nodes = r.doc["nodes"]
        skins = {nodes[i]["skin"] for i in active if "skin" in nodes[i]}
        if not skins:
            standalone = [
                i
                for i, s in enumerate(r.doc.get("skins", ()))
                if s["joints"] and set(s["joints"]).issubset(active)
            ]
            if len(standalone) == 1:
                skins = set(standalone)
        if len(skins) > 1:
            raise ValueError("multiple skin palettes in one asset are not supported")
        sk, lut = _read_skeleton(r, skins.pop(), parents, world) if skins else (None, {})
        mats = _materials(r)
        meshes = tuple(
            _read_mesh(r, nodes[i], world[i], mats) for i in active if "mesh" in nodes[i]
        )
        return Asset(
            meshes,
            sk,
            _clips(r, lut, parents, world),
            bool(r.doc["asset"].get("extras", {}).get("rigfit_export_culling")),
            int(r.doc["asset"].get("extras", {}).get("rigfit_base_mesh_count", 1)),
        )

    def write(self, path, asset: Asset) -> None:
        w = Writer()
        extras = {}
        if asset.culled:
            extras["rigfit_export_culling"] = True
        if asset.base_mesh_count != 1:
            extras["rigfit_base_mesh_count"] = asset.base_mesh_count
        if extras:
            w.doc["asset"]["extras"] = extras
        _write_rig(w, asset)
        materials = _Materials(w)
        for m in asset.meshes:
            _write_mesh(w, m, materials)
        if materials.extensions:
            w.doc["extensionsUsed"] = sorted(materials.extensions)
        w.write(path)
