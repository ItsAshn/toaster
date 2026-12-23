# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Cloth from Stitch, the cloth generator that works like a tailor: flat pieces, sewn, simulated and woven yarn by yarn.

`cloth_simulate` writes a scene for Stitch, with objects of this scene as bodies that the cloth lies on or is tied to,
and runs it in the background. `cloth_load` brings the result in: cloth with thickness, hems and stitches, threads,
cords and loose fibers, with the pictures of the weave at true size. It also reads the cloth of other programs.

Stitch uses meters with Y up, Toaster meters with Z up. Frame n of Stitch is frame `frame_start + n` of the scene.
"""

import json
import os
import re
import shutil
import subprocess

import bpy
import numpy as np
from mathutils import Euler, Vector

from . import common, jobs
from .common import array, choice, flag, get_object, group, integer, names, number, set_input, text, tool, vector
from .link_fegefeuer import TO_Z_UP, export_mesh, geometry, write_obj
from .link_morph import Companion, program
from .protocol import ToolError

COLLECTION = "Stitch Cloth"
TO_Y_UP = TO_Z_UP.inverted()
SOURCE, PART = "stitch_source", "stitch_part"
REST_SIZE = "mcp_rest_size"
LONGEST_STEP = 0.0015  # Meters that a body may move at once. Measured: 1.8 mm holds, 2.8 mm sometimes tears the cloth.
TORN = 0.3  # Stretch that no fabric survives.
EDGES = ("left", "right", "top", "bottom")


class Stitch(Companion):
    name = "stitch"


def _run(*args, timeout=300):
    try:
        return subprocess.run([program("stitch", "stitch_path"), *args], capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired as ex:
        raise ToolError("Stitch did not answer in {:d} seconds".format(timeout)) from ex


@tool("Is Stitch there", "Tells if Stitch is installed, its fabrics, and what an open Stitch window holds.",
      read_only=True)
def cloth_status():
    data = {"window": None}
    try:
        data["program"] = program("stitch", "stitch_path")
        data["fabrics"] = _run("fabric", "list").stdout.split()
    except ToolError as ex:
        data["program"] = str(ex)
    try:
        with Stitch() as stitch:
            data["window"] = stitch.ask("status")
    except ToolError:
        pass
    return data


# -----------------------------------------------------------------------------
# Simulation

_SHEET = group({
    "name": text("Name"),
    "size": vector("Width and length in meters", 2),
    "location": vector("Middle of the sheet before it falls, meters. Keep it clear of the objects"),
    "rotation": vector("Degrees. Without it the sheet lies flat; [90, 0, 0] stands it up like a flag or curtain, with "
                       "top above"),
    "fabric": text("From cloth_status, such as linen, denim, silk, canvas, tarp. Default: cotton"),
    "color": vector("Linear RGB of the yarns"),
    "resolution": number("Length of a triangle side in meters. Default: a 90th of the longer side. Half of it takes "
                         "many times longer", minimum=5e-4),
    "hold": array({"type": "string", "enum": [
        *EDGES, "top left", "top right", "bottom left", "bottom right"]}, "Edges and corners that are held"),
    "hold_to": text("Collider that the held parts are sewn to, also while it moves. Default: they stay in place"),
    "release": {"type": "integer", "description": "Frame at which held parts that stay in place are let go"},
    "edge": choice("How the edges are finished. Default: hem", ("hem", "raw", "torn", "bound")),
}, required=("size", "location"))


def _hex(color):
    def channel(c):
        c = min(max(c, 0.0), 1.0)
        return round(255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055))
    return "#{:02x}{:02x}{:02x}".format(*map(channel, color))


def _add_sheet(data, sheet, number, first, fps):
    width, length = sheet["size"]
    if min(width, length) <= 0:
        raise ToolError("The size of a sheet has to be above zero")
    name = sheet.get("name") or "Sheet {:d}".format(number)
    fabric = {"name": name, "preset": sheet.get("fabric") or "cotton"}
    if sheet.get("color"):
        fabric["weave"] = {"warp": _hex(sheet["color"]), "weft": _hex(sheet["color"])}
    data["fabrics"].append(fabric)
    turn = TO_Y_UP.to_3x3() @ Euler([np.radians(a) for a in sheet.get("rotation") or (0, 0, 0)]).to_matrix()
    corner = TO_Y_UP @ Vector(sheet["location"]) - turn @ Vector((width / 2, length / 2, 0))
    corners = [(0, 0), (width, 0), (width, length), (0, length)]
    edge = sheet.get("edge") or "hem"
    finish = {
        "hem": {"width": min(0.012, 0.04 * min(width, length))}, "raw": {}, "bound": {"width": 0.01},
        "torn": {"fray": 0.02}}[edge]
    data["pieces"].append({
        "name": name, "fabric": fabric["name"], "resolution": sheet.get("resolution") or max(width, length) / 90,
        "edges": [{"name": n, "pts": [corners[i], corners[(i + 1) % 4]]}
                  for i, n in enumerate(("bottom", "right", "top", "left"))],
        "finish": [{"on": n, "type": edge, **finish} for n in EDGES],
        "place": {"type": "plane", "origin": list(corner), "u": list(turn.col[0]), "v": list(turn.col[1])},
    })
    for held in sheet.get("hold") or ():
        where = {"piece": name}
        if held in EDGES:
            where["on"] = held
        else:
            where["points"] = [[width if "right" in held else 0, length if "top" in held else 0]]
        if sheet.get("hold_to"):
            data["attach"].append({"where": where, "to": "@" + sheet["hold_to"]})
        else:
            pin = {"where": where}
            if sheet.get("release") is not None:
                pin["release"] = max(0, sheet["release"] - first) / fps
            data["pins"].append(pin)


def _solids(name):
    """The objects behind the name of a collider: one object, or everything solid in a collection."""
    if name not in bpy.context.scene.objects and (home := bpy.data.collections.get(name)) is not None:
        found = [o for o in home.all_objects if o.type in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
                 and not o.hide_render]
        if not found:
            raise ToolError("The collection {:s} holds nothing solid".format(name))
        return found
    return [get_object(name)]


@tool(
    "Simulate cloth",
    "Runs Stitch in the background and returns a job. When it is done, call cloth_load with the job. Give sheets for "
    "tarps, curtains, flags, table cloths and blankets, or a Stitch scene for garments that are sewn from patterns. "
    "The cloth comes to rest first, then the frames begin.",
    {
        "sheets": array(_SHEET, "Rectangles of cloth"),
        "scene": {"type": "object", "description":
                  "A scene of Stitch: pieces, seams, pins, cords, fabrics. Meters, but Y up: [x, z, -y]. Colliders from "
                  "here can be named as \"@name\" in attach"},
        "scene_file": text("Or a file with such a scene"),
        "colliders": names("Objects, or collections as one body, that the cloth lies on or wraps. They may move and "
                           "deform. Hide nothing else in their way: other objects are ignored"),
        "skin": number("Wraps each collider into one closed skin with this detail in meters. For machines of many "
                       "parts, such as models from Morph. Only for colliders that stand still", minimum=1e-4),
        "friction": number("Of the colliders, default 0.35", minimum=0, maximum=2),
        "frames": array({"type": "integer"}, "First and last frame of the scene. Default: its range. The same frame "
                        "twice for cloth that lies still", minItems=2, maxItems=2),
        "settle": number("Seconds to come to rest before the first frame, default 2. 0 to see the cloth fall",
                         minimum=0, maximum=60),
        "wind": vector("Meters per second"),
        "turbulence": number("Default 0.3", minimum=0, maximum=2),
        "fibers": number("Loose fibers for close-ups, per square meter, such as 300000. Default 0", minimum=0),
        "settings": {"type": "object", "description": "More settings of Stitch, such as substeps or iterations"},
        "name": text("Name of the cloth. Default: Cloth"),
        "folder": text("Default: cloth beside the file"),
        "overwrite": flag("Replace an earlier run of this name"),
        "force": flag("Start although cloth crosses a body. What crosses at the start stays crossed"),
    },
    undo=False, destructive=True,
)
def cloth_simulate(
        sheets=(), scene=None, scene_file="", colliders=(), skin=0.0, friction=0.35, frames=None, settle=None,
        wind=None, turbulence=None, fibers=None, settings=None, name="Cloth", folder="", overwrite=False, force=False,
):
    stage = bpy.context.scene
    first, last = frames or (stage.frame_start, stage.frame_end)
    if last < first:
        raise ToolError("The last frame comes before the first one")
    source_folder = ""
    if scene_file:
        if scene:
            raise ToolError("Give either scene or scene_file")
        path = common.path_in(scene_file)
        source_folder = os.path.dirname(path)
        with open(path, encoding="utf-8") as fh:
            scene = json.load(fh)
    if not scene and not sheets:
        raise ToolError("Give sheets, a scene or a scene_file")
    data = json.loads(json.dumps(scene or {}))
    for key in ("fabrics", "pieces", "pins", "attach", "colliders"):
        data.setdefault(key, [])
    for body in data["colliders"]:  # Named relative to the scene file, which gets a new place.
        if source_folder and body.get("file"):
            body["file"] = os.path.join(source_folder, body["file"])
    fps = stage.render.fps / stage.render.fps_base
    for n, sheet in enumerate(sheets, 1):
        _add_sheet(data, sheet, n, first, fps)

    name = bpy.path.clean_name(name)
    base = common.path_in(folder, exists=False) if folder else common.work_folder("cloth")
    out = os.path.join(base, name)
    if os.path.exists(os.path.join(out, "cloth.json")) and not overwrite:
        raise ToolError("{:s} holds an earlier run. Set overwrite to true, or give another name".format(out))
    program("stitch", "stitch_path")
    bodies = os.path.join(out, "bodies")
    shutil.rmtree(bodies, ignore_errors=True)
    os.makedirs(bodies)

    given = {n: _solids(n) for n in colliders}
    data["colliders"] = [c for c in data["colliders"] if c.get("name") not in given]
    longest = 0.0
    scene_frames = list(range(first, last + 1))
    for body, objects in given.items():
        if skin:
            raw, path = os.path.join(bodies, "raw.obj"), os.path.join(bodies, bpy.path.clean_name(body) + ".ply")
            write_obj(raw, *geometry(objects, TO_Y_UP))
            result = _run("wrap", raw, path, str(skin))
            if result.returncode != 0:
                raise ToolError("Stitch: " + result.stderr[-1000:])
            os.remove(raw)
        else:
            path, way = export_mesh(bodies, body, objects, TO_Y_UP, scene_frames)
            longest = max(longest, way)
        data["colliders"].append({
            "name": body, "shape": "mesh", "file": path, "friction": friction, "sequenceFps": fps, "show": False})
    if stage.use_gravity:
        gravity = list(TO_Y_UP.to_3x3() @ stage.gravity)
    else:
        gravity = [0.0, 0.0, 0.0]
    own = data.get("settings", {})
    own.update(fps=fps, frames=last - first, gravity=gravity)
    if settle is not None or "settleTime" not in own:
        own["settleTime"] = 2.0 if settle is None else settle
    substeps = int(np.ceil(longest / LONGEST_STEP))
    own["substeps"] = max(own.get("substeps", 6), min(substeps, 160))
    if fibers is not None:
        own["fuzz"] = fibers
    own.update(settings or {})
    data["settings"], data["name"] = own, name
    if wind is not None:
        blow = TO_Y_UP.to_3x3() @ Vector(wind)
        data["wind"] = {**data.get("wind", {}), "dir": list(blow.normalized()) if blow.length else [1, 0, 0],
                        "speed": blow.length}
    if turbulence is not None:
        data.setdefault("wind", {})["turbulence"] = turbulence
    scene_path = os.path.join(out, "scene.json")
    with open(scene_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    check = _run("check", scene_path)
    if check.returncode != 0 and not (force and check.stdout):
        raise ToolError("Stitch: {:s}{:s}".format(
            (check.stderr or check.stdout)[-1500:].strip(),
            "\nMove the cloth away from the bodies, or set force to true" if check.stdout else ""))
    for left in ("cloth.json", "cloth.bin"):
        if os.path.exists(os.path.join(out, left)):
            os.remove(os.path.join(out, left))
    shutil.rmtree(os.path.join(out, "frames"), ignore_errors=True)
    with open(os.path.join(out, "toaster.json"), "w", encoding="utf-8") as fh:
        json.dump({"frame_start": first}, fh)
    job = jobs.Job("cloth", out, [program("stitch", "stitch_path"), "run", scene_path, "--out", out],
                   progress=r"(?m)^frame (\d+) .*newton", info={"scene_file": scene_path, "total": last - first})
    size = re.search(r"(\d+) triangles", check.stdout)
    return {**job.status(), "triangles": int(size.group(1)) if size else None,
            "substeps": own["substeps"],
            **({"note": "A body moves very fast, up to {:.2f} m in a frame. If the cloth tears loose, slow it down or "
                        "raise substeps in settings".format(longest)} if substeps > own["substeps"] else {}),
            "next": "Wait with jobs, then call cloth_load with this job"}


@tool(
    "Ask Stitch",
    "Calls one tool of the MCP server in the open Stitch window, for when you are not connected to Stitch yourself. "
    "Fetch the result with cloth_load.",
    {
        "tool": text("Stitch tool: status, get_scene, set_scene, edit_scene, open_scene, save_scene, fabrics, check, "
                     "simulate, stop, inspect, undo, redo"),
        "arguments": {"type": "object", "description": "Arguments of the tool"},
    },
    ("tool",),
    destructive=True, undo=False,
)
def cloth_call(tool, arguments=None):
    with Stitch() as stitch:
        return stitch.ask(tool, **(arguments or {}))


# -----------------------------------------------------------------------------
# Result of Stitch

def _add(nodes, kind, **values):
    node = nodes.new(kind)
    for key, value in values.items():
        setattr(node, key, value)
    return node


def _uneven(nodes, links, vector_socket, scale, low, high, color):
    """The color, a little lighter and darker from place to place. It hides that a weave repeats."""
    noise = _add(nodes, "ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = scale, 5.0
    links.new(vector_socket, noise.inputs["Vector"])
    ramp, paint = _add(nodes, "ShaderNodeMapRange"), _add(nodes, "ShaderNodeVectorMath", operation='SCALE')
    for key, value in (("From Min", 0.3), ("From Max", 0.7), ("To Min", low), ("To Max", high)):
        ramp.inputs[key].default_value = value
    links.new(noise.outputs[0], ramp.inputs["Value"])
    links.new(ramp.outputs["Result"], paint.inputs["Scale"])
    if isinstance(color, bpy.types.NodeSocket):
        links.new(color, paint.inputs[0])
    else:
        paint.inputs[0].default_value = color
    return paint.outputs[0], noise.outputs[0]


def _woven_material(mat, info, folder):
    """Pictures of the weave at true size, fuzz as sheen, and light that shines through thin cloth."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out, bsdf = _add(nodes, "ShaderNodeOutputMaterial"), _add(nodes, "ShaderNodeBsdfPrincipled")
    warp = tuple(info["warp"])
    uv = _add(nodes, "ShaderNodeUVMap", uv_map="UVMap")
    maps, normal, color = info.get("maps"), None, warp
    set_input(bsdf, "Roughness", info["roughness"])
    if maps:
        size = _add(nodes, "ShaderNodeMapping")
        size.inputs["Scale"].default_value = (1 / maps["width"], 1 / maps["length"], 1)
        links.new(uv.outputs[0], size.inputs[0])

        def picture(key, is_data):
            node = _add(nodes, "ShaderNodeTexImage", interpolation='Cubic')
            path = os.path.join(folder, "textures", maps[key])
            node.image = next((i for i in bpy.data.images if bpy.path.abspath(i.filepath) == path), None)
            if node.image is not None:
                node.image.reload()
            else:
                node.image = bpy.data.images.load(path)
            if is_data:
                node.image.colorspace_settings.name = "Non-Color"
            links.new(size.outputs[0], node.inputs[0])
            return node

        paint, bumps, mask = picture("color", False), picture("normal", True), picture("mask", True)
        color = paint.outputs[0]
        turned, split = _add(nodes, "ShaderNodeNormalMap", uv_map="UVMap"), _add(nodes, "ShaderNodeSeparateColor")
        links.new(bumps.outputs[0], turned.inputs["Color"])
        normal = turned.outputs[0]
        links.new(normal, bsdf.inputs["Normal"])
        links.new(mask.outputs[0], split.inputs[0])
        links.new(split.outputs[0], bsdf.inputs["Roughness"])
        if info["kind"] == "gauze":
            links.new(paint.outputs["Alpha"], bsdf.inputs["Alpha"])
    color, _noise = _uneven(nodes, links, uv.outputs[0], 7.0, 0.84, 1.13, color)
    links.new(color, bsdf.inputs["Base Color"])
    set_input(bsdf, "Sheen Weight", info["sheen"])
    set_input(bsdf, "Sheen Roughness", 0.32 if info["kind"] == "velvet" else 0.5)
    set_input(bsdf, "Sheen Tint", tuple(min(1.0, c * 1.6 + 0.08) for c in warp))
    set_input(bsdf, "Specular IOR Level", 0.28 if info["sheen"] > 0.15 else 0.5)
    set_input(bsdf, "Coat Weight", info["coat"])
    set_input(bsdf, "Coat Roughness", 0.35)
    through = max(0.0, 0.42 - info["thickness"] * 550)
    if through > 0:
        glow, mix = _add(nodes, "ShaderNodeBsdfTranslucent"), _add(nodes, "ShaderNodeMixShader")
        mix.inputs[0].default_value = through
        links.new(color, glow.inputs[0])
        if normal is not None:
            links.new(normal, glow.inputs["Normal"])
        links.new(bsdf.outputs[0], mix.inputs[1])
        links.new(glow.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs["Surface"])
    else:
        links.new(bsdf.outputs[0], out.inputs["Surface"])


def _strand_material(mat, kind, color):
    """Cords, yarns and sewing thread: twisted fibers. Loose fibers: hair."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = _add(nodes, "ShaderNodeOutputMaterial")
    if kind == "fibre":
        bsdf = _add(nodes, "ShaderNodeBsdfHairPrincipled", model='CHIANG', parametrization='COLOR')
        bsdf.inputs["Color"].default_value = (*(min(1.0, c * 1.5 + 0.02) for c in color), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
    else:
        bsdf = _add(nodes, "ShaderNodeBsdfPrincipled")
        set_input(bsdf, "Roughness", 0.55 if kind in {"thread", "collider"} else 0.85)
        set_input(bsdf, "Base Color", color)
    if kind in {"cord", "yarn", "thread"}:
        set_input(bsdf, "Sheen Weight", 0.3)
        uv, size = _add(nodes, "ShaderNodeUVMap", uv_map="UVMap"), _add(nodes, "ShaderNodeMapping")
        size.inputs["Scale"].default_value = (26, 260 if kind == "cord" else 900, 1)
        size.inputs["Rotation"].default_value = (0, 0, 0.5)
        links.new(uv.outputs[0], size.inputs[0])
        paint, noise = _uneven(nodes, links, size.outputs[0], 1.0, 0.62, 1.25, color)
        links.new(paint, bsdf.inputs["Base Color"])
        bump = _add(nodes, "ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.55
        bump.inputs["Distance"].default_value = 0.0006 if kind == "cord" else 0.00008
        links.new(noise, bump.inputs["Height"])
        links.new(bump.outputs[0], bsdf.inputs["Normal"])
    links.new(bsdf.outputs[0], out.inputs["Surface"])


def _to_z_up(flat):
    points = flat.reshape(-1, 3)
    return np.stack((points[:, 0], -points[:, 2], points[:, 1]), axis=1)


def _part_mesh(part, raw, points):
    count = part["triangles"]
    mesh = bpy.data.meshes.new(part["name"])
    mesh.vertices.add(part["points"])
    mesh.loops.add(count * 3)
    mesh.polygons.add(count)
    mesh.vertices.foreach_set("co", points.ravel())
    mesh.loops.foreach_set("vertex_index", raw[part["tri"]:part["tri"] + count * 12].view(np.int32))
    mesh.polygons.foreach_set("loop_start", np.arange(0, count * 3, 3, np.int32))
    if "uv" in part:
        mesh.uv_layers.new(name="UVMap").uv.foreach_set(
            "vector", raw[part["uv"]:part["uv"] + count * 24].view(np.float32))
    for key in ("edge", "seam"):  # Meters to the next edge and seam, to darken or wear them in the material.
        if key in part:
            mesh.attributes.new(key, 'FLOAT', 'POINT').data.foreach_set(
                "value", raw[part[key]:part[key] + part["points"] * 4].view(np.float32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    return mesh


def _part_hair(part, points):
    hair = bpy.data.hair_curves.new(part["name"])
    count = part["points"] // part["strand"]
    hair.add_curves([part["strand"]] * count)
    hair.attributes["position"].data.foreach_set("vector", points.ravel())
    radius = hair.attributes.get("radius") or hair.attributes.new("radius", 'FLOAT', 'POINT')
    radius.data.foreach_set("value", np.tile(np.array(part["width"], np.float32), count))
    return hair


def _follow_points():
    """Hair cannot play a point cache, a mesh can: this takes the places over from a mesh of the same points."""
    name = "Follow Points"
    if (tree := bpy.data.node_groups.get(name)) is not None:
        return tree
    tree = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    tree.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket("Points", in_out='INPUT', socket_type='NodeSocketObject')
    tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    start, info, sample, place, index, move, end = (tree.nodes.new(n) for n in (
        "NodeGroupInput", "GeometryNodeObjectInfo", "GeometryNodeSampleIndex", "GeometryNodeInputPosition",
        "GeometryNodeInputIndex", "GeometryNodeSetPosition", "NodeGroupOutput"))
    sample.data_type = 'FLOAT_VECTOR'
    links = tree.links
    links.new(start.outputs["Points"], info.inputs["Object"])
    links.new(info.outputs["Geometry"], sample.inputs["Geometry"])
    links.new(place.outputs[0], sample.inputs["Value"])
    links.new(index.outputs[0], sample.inputs["Index"])
    links.new(start.outputs["Geometry"], move.inputs["Geometry"])
    links.new(sample.outputs[0], move.inputs["Position"])
    links.new(move.outputs[0], end.inputs[0])
    return tree


def _play(obj, path, start):
    """Plays a point cache through the timeline, between the frames too, so that motion blur is right."""
    mod = obj.modifiers.get("Stitch") or obj.modifiers.new("Stitch", 'MESH_CACHE')
    mod.cache_format, mod.filepath = 'PC2', path
    mod.interpolation, mod.frame_start = 'LINEAR', start
    mod.forward_axis, mod.up_axis = 'POS_Z', 'NEG_Y'  # Turns Y up into Z up.
    if obj.modifiers.find(mod.name) > 0:
        obj.modifiers.move(obj.modifiers.find(mod.name), 0)


def _write_cache(path, folder, part, first, last):
    """A point cache of loose fibers and bodies, which Stitch only writes frame by frame."""
    with open(path, "wb") as fh:
        fh.write(b"POINTCACHE2\0" + np.array([1, part["points"]], np.int32).tobytes() +
                 np.array([first, 1], np.float32).tobytes() + np.array([last - first + 1], np.int32).tobytes())
        for frame in range(first, last + 1):
            fh.write(np.fromfile(os.path.join(folder, "frames", "{:04d}.bin".format(frame)), np.float32,
                                 part["points"] * 3, offset=part["frameOffset"]).tobytes())


def _load_stitch(folder, frame_start, bodies):
    with open(os.path.join(folder, "cloth.json"), encoding="utf-8") as fh:
        head = json.load(fh)
    if "stitch" not in head or "parts" not in head:
        raise ToolError("{:s} is not a result of Stitch".format(folder))
    if frame_start is None:
        frame_start = bpy.context.scene.frame_start
        note = os.path.join(folder, "toaster.json")
        if os.path.exists(note):
            with open(note, encoding="utf-8") as fh:
                frame_start = json.load(fh)["frame_start"]
    first, last = head["first"], head["last"]
    raw = np.fromfile(os.path.join(folder, "cloth.bin"), np.uint8)
    start = np.fromfile(os.path.join(folder, "frames", "{:04d}.bin".format(first)), np.float32)
    home = common.ensure_collection(COLLECTION)
    old = {o[PART]: o for o in home.objects if o.get(SOURCE) == folder}
    materials, objects = {}, []

    def material(part):
        # Kept when the cloth is simulated again, with what was changed in it.
        key = part["kind"] + " " + part["material"]
        if key not in materials:
            mat = next((m for m in bpy.data.materials if m.get(SOURCE) == folder and m.get(PART) == key), None)
            if mat is None:
                mat = bpy.data.materials.new(part["material"] if part["kind"] == "cloth" else part["name"])
                mat[SOURCE], mat[PART] = folder, key
                if part["kind"] == "cloth":
                    _woven_material(mat, head["fabrics"][part["material"]], folder)
                else:
                    _strand_material(mat, part["kind"], tuple(part["color"]))
            else:
                for node in mat.node_tree.nodes:
                    if node.type == 'TEX_IMAGE' and node.image is not None:
                        node.image.reload()
            materials[key] = mat
        return materials[key]

    def place(name, data):
        obj = old.pop(name, None)
        if obj is None or obj.data.bl_rna != data.bl_rna:
            if obj is not None:
                common.remove_object(obj)
            obj = bpy.data.objects.new(name, data)
            obj[SOURCE], obj[PART] = folder, name
            home.objects.link(obj)
        else:
            stale, obj.data = obj.data, data
            for mat in stale.materials:
                data.materials.append(mat)
            bpy.data.batch_remove([stale])
        return obj

    for part in head["parts"]:
        if not part["points"] or (part["kind"] == "collider" and not bodies):
            continue
        at = part["frameOffset"] // 4
        points = _to_z_up(start[at:at + part["points"] * 3])
        cache = os.path.join(folder, part["name"] + ".pc2")
        if part["kind"] == "fibre":
            obj = place(part["name"], _part_hair(part, points))
            if last > first:
                cache = os.path.join(folder, "toaster " + part["name"] + ".pc2")
                _write_cache(cache, folder, part, first, last)
                guide = bpy.data.meshes.new(part["name"] + " Points")
                guide.from_pydata(points, [], [])
                guide = place(part["name"] + " Points", guide)
                guide.hide_render = True
                guide.hide_set(True)
                _play(guide, cache, frame_start + first)
                mod = obj.modifiers.get("Follow") or obj.modifiers.new("Follow", 'NODES')
                mod.node_group = _follow_points()
                socket = next(i.identifier for i in mod.node_group.interface.items_tree
                              if i.name == "Points" and i.in_out == 'INPUT')
                set_modifier_input(mod, socket, guide)
        else:
            obj = place(part["name"], _part_mesh(part, raw, points))
            if last > first:
                if part["kind"] == "collider":
                    cache = os.path.join(folder, "toaster " + part["name"] + ".pc2")
                    _write_cache(cache, folder, part, first, last)
                _play(obj, cache, frame_start + first)
            elif (mod := obj.modifiers.get("Stitch")) is not None:
                obj.modifiers.remove(mod)
        if not obj.data.materials:
            obj.data.materials.append(material(part))
        else:
            material(part)
        objects.append(obj)
    for obj in old.values():
        common.remove_object(obj)
    return head, objects, [frame_start + first, frame_start + last]


def _torn(folder):
    """The first frame where the solver of Stitch lost the cloth, and its stretch. Stitch itself does not tell."""
    try:
        with open(os.path.join(folder, "log.txt"), encoding="utf-8", errors="replace") as fh:
            for frame, stretch in re.findall(r"(?m)^frame (\d+) .*?stretch ([\d.]+)", fh.read()):
                if float(stretch) > TORN:
                    return int(frame), float(stretch)
    except OSError:
        pass
    return None


def set_modifier_input(mod, identifier, value):
    if hasattr(mod, "properties"):
        getattr(mod.properties.inputs, identifier).value = value
    else:
        mod[identifier] = value


# -----------------------------------------------------------------------------
# Cloth from other programs

# Color, roughness, sheen, sheen roughness, threads per meter, bump, thickness in meters, extra.
FABRICS = {
    "cotton": dict(color=(0.55, 0.53, 0.5), roughness=0.85, sheen=0.25, threads=2400, bump=0.35, thickness=0.0006),
    "denim": dict(color=(0.045, 0.075, 0.16), roughness=0.9, sheen=0.15, threads=1400, bump=0.7, thickness=0.0011),
    "wool": dict(color=(0.16, 0.15, 0.14), roughness=0.95, sheen=0.6, threads=900, bump=0.8, thickness=0.0022),
    "silk": dict(color=(0.5, 0.06, 0.08), roughness=0.32, sheen=0.1, threads=6000, bump=0.08, thickness=0.0003,
                 anisotropic=0.6),
    "velvet": dict(color=(0.09, 0.01, 0.03), roughness=0.9, sheen=1.0, threads=3000, bump=0.2, thickness=0.0018),
    "leather": dict(color=(0.05, 0.03, 0.022), roughness=0.45, sheen=0.0, threads=0, bump=0.3, thickness=0.0014),
}


def fabric_material(name, fabric, color=None):
    f = FABRICS[fabric]
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out, bsdf = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    base = color or f["color"]
    set_input(bsdf, "Roughness", f["roughness"])
    set_input(bsdf, "Sheen Weight", f["sheen"])
    set_input(bsdf, "Sheen Roughness", 0.35)
    set_input(bsdf, "Sheen Tint", tuple(min(1.0, c * 0.5 + 0.5) for c in base))
    set_input(bsdf, "Anisotropic", f.get("anisotropic", 0.0))
    # Fibers and folds: uneven tone over the garment.
    coords, tone = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeTexNoise")
    tone.inputs["Scale"].default_value, tone.inputs["Detail"].default_value = 9.0, 6.0
    links.new(coords.outputs["Object"], tone.inputs["Vector"])
    ramp, paint = nodes.new("ShaderNodeMapRange"), nodes.new("ShaderNodeVectorMath")
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.8, 1.2
    links.new(tone.outputs[0], ramp.inputs["Value"])
    paint.operation = 'SCALE'
    paint.inputs[0].default_value = base
    links.new(ramp.outputs["Result"], paint.inputs["Scale"])
    links.new(paint.outputs[0], bsdf.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = f["bump"]
    if f["threads"]:
        # Warp and weft from the rest shape, so that the weave moves with the cloth. Generated coordinates run from
        # 0 to 1 over the undeformed mesh, its size is a property of the object.
        size, rest = nodes.new("ShaderNodeAttribute"), nodes.new("ShaderNodeVectorMath")
        size.attribute_type, size.attribute_name = 'OBJECT', REST_SIZE
        rest.operation = 'MULTIPLY'
        links.new(coords.outputs["Generated"], rest.inputs[0])
        links.new(size.outputs["Vector"], rest.inputs[1])
        weave = None
        for axis in ('X', 'Z'):
            wave = nodes.new("ShaderNodeTexWave")
            wave.wave_type, wave.bands_direction, wave.wave_profile = 'BANDS', axis, 'SIN'
            # The node has 20 radians per unit of scale.
            wave.inputs["Scale"].default_value = f["threads"] * 2 * 3.14159 / 20.0
            links.new(rest.outputs[0], wave.inputs["Vector"])
            if weave is None:
                weave = wave.outputs["Fac"]
            else:
                mix = nodes.new("ShaderNodeMath")
                mix.operation = 'MULTIPLY'
                links.new(weave, mix.inputs[0])
                links.new(wave.outputs["Fac"], mix.inputs[1])
                weave = mix.outputs[0]
        links.new(weave, bump.inputs["Height"])
        bump.inputs["Distance"].default_value = 0.3 / f["threads"]
    else:
        cells = nodes.new("ShaderNodeTexVoronoi")
        cells.feature = 'DISTANCE_TO_EDGE'
        cells.inputs["Scale"].default_value = 700.0
        links.new(coords.outputs["Object"], cells.inputs["Vector"])
        links.new(cells.outputs[0], bump.inputs["Height"])
        bump.inputs["Distance"].default_value = 0.0004
    links.new(bump.outputs[0], bsdf.inputs["Normal"])
    return mat


def _smooth_normals():
    """Simulators often write a normal for each face, which shows every quad. This forgets them."""
    name = "Smooth Cloth"
    if (tree := bpy.data.node_groups.get(name)) is not None:
        return tree
    tree = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    for in_out in ('INPUT', 'OUTPUT'):
        tree.interface.new_socket("Geometry", in_out=in_out, socket_type='NodeSocketGeometry')
    start, normal, end = (tree.nodes.new(n) for n in (
        "NodeGroupInput", "GeometryNodeSetMeshNormal", "NodeGroupOutput"))
    normal.mode = 'SHARPNESS'
    normal.inputs["Remove Custom"].default_value = True
    normal.inputs["Edge Sharpness"].default_value = normal.inputs["Face Sharpness"].default_value = False
    tree.links.new(start.outputs[0], normal.inputs[0])
    tree.links.new(normal.outputs[0], end.inputs[0])
    return tree


def _load_other(path, fabric, color, smooth, thickness):
    from .tools_scene import import_any
    scene = bpy.context.scene
    frames = scene.frame_start, scene.frame_end
    fresh = import_any(path)
    scene.frame_start, scene.frame_end = frames  # Importers like to change it.
    cloth = [o for o in fresh if o.type == 'MESH']
    if not cloth:
        raise ToolError("{:s} holds no mesh".format(path))
    depth = thickness if thickness is not None else FABRICS[fabric]["thickness"] if fabric != "keep" else 0.0
    mat = fabric_material("Fabric " + fabric, fabric, color) if fabric != "keep" else None
    for obj in cloth:
        obj.data.shade_smooth()
        if mat is not None:
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        # What generated coordinates cover, in meters.
        obj[REST_SIZE] = [2.0 * a * b for a, b in zip(obj.data.texspace_size, obj.matrix_world.to_scale())]
        if fabric != "keep":
            mod = obj.modifiers.new("Normals", 'NODES')
            mod.node_group = _smooth_normals()
        if smooth:
            mod = obj.modifiers.new("Smooth", 'SUBSURF')
            mod.levels, mod.render_levels = 0, smooth
        if depth > 0:
            mod = obj.modifiers.new("Thickness", 'SOLIDIFY')
            mod.thickness, mod.offset = depth / max(obj.matrix_world.median_scale, 1e-9), 1.0
    return cloth


@tool(
    "Load cloth",
    "Brings cloth in, ready for the camera. From cloth_simulate, from the open Stitch window, or as a file of another "
    "cloth program. Call it again after a new simulation: changes to materials stay.",
    {
        "job": text("Job from cloth_simulate"),
        "folder": text("Or a folder that Stitch exported"),
        "window": flag("Or the cloth that is simulated in the open Stitch window"),
        "file": text("Or cloth of another program: .abc or .usd with animation, or a mesh"),
        "bodies": flag("Also the bodies that belong to the scene of Stitch, such as a tailor's dummy"),
        "frame_start": {"type": "integer", "description": "Scene frame of the first frame of the cloth"},
        "fabric": choice("Only for file. Default: cotton. keep: use the materials of the file", (*FABRICS, "keep")),
        "color": vector("Only for file: linear RGB instead of the color of the fabric"),
        "smooth": integer("Only for file: levels of subdivision, default 1", minimum=0, maximum=4),
        "thickness": number("Only for file: meters. Default: from the fabric. 0 for none", minimum=0),
        "replaces": names("Objects that the cloth replaces: they are hidden"),
    },
)
def cloth_load(job="", folder="", window=False, file="", bodies=False, frame_start=None, fabric="cotton", color=None,
               smooth=1, thickness=None, replaces=()):
    from .tools_scene import summary
    if sum(map(bool, (job, folder, window, file))) != 1:
        raise ToolError("Give one of job, folder, window or file")
    hidden = common.get_objects(replaces)
    if file:
        objects = _load_other(common.path_in(file), fabric, color, smooth, thickness)
        data = {"animated": any(m.type == 'MESH_SEQUENCE_CACHE' for o in objects for m in o.modifiers)}
    else:
        if job:
            state = jobs.get(job).status()
            if state["state"] != "done":
                raise ToolError("{:s} is {:s}. {:s}".format(job, state["state"], state.get("log", "Wait with jobs")))
            folder = state["folder"]
        elif window:
            folder = common.work_folder("cloth", "window")
            with Stitch() as stitch:
                answer = stitch.ask("export", folder=folder, wait_seconds=240)
                if (answer.get("job") or {}).get("running"):
                    raise ToolError("Stitch is still writing. Call this again in a while")
        head, objects, frames = _load_stitch(common.path_in(folder), frame_start, bodies)
        data = {"cloth": head["name"], "frames": frames, "fabrics": list(head["fabrics"]), "folder": folder}
        if (torn := _torn(folder)) is not None:
            data["warning"] = (
                "The simulation broke at frame {:d}: the cloth is stretched by {:.0f} % and may cut through bodies. "
                "Simulate again with twice the substeps in settings".format(frames[0] + torn[0], torn[1] * 100))
        if abs(head["fps"] - bpy.context.scene.render.fps / bpy.context.scene.render.fps_base) > 0.01:
            data["note"] = "The cloth was simulated at {:g} frames per second, the scene has another rate".format(
                head["fps"])
    for obj in hidden:
        obj.hide_render = True
        obj.hide_set(True)
    bpy.context.view_layer.update()
    return {"objects": [summary(o) for o in objects], **data}
