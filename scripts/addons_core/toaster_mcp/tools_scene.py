# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tools to read and edit the scene, and for files.
"""

import contextlib
import io
import math
import os

import bmesh
import bpy
from mathutils import Matrix

from . import common
from .common import (
    array, choice, flag, get_object, get_objects, group, integer, names, number, set_input, text, tool, vector,
)
from .protocol import ToolError


# -----------------------------------------------------------------------------
# Read

@tool("Status", "Version, open file, scene, render engine and devices, frame range. Call this first.", read_only=True)
def status():
    from . import tools_render
    scene = bpy.context.scene
    kinds = {}
    for obj in scene.objects:
        kinds[obj.type.lower()] = kinds.get(obj.type.lower(), 0) + 1
    return {
        "version": bpy.app.version_string,
        "mode": "headless" if bpy.app.background else "live window",
        "file": bpy.data.filepath,
        "unsaved": bpy.data.is_dirty,
        "scene": scene.name,
        "objects": kinds,
        "camera": scene.camera.name if scene.camera else None,
        "frame": scene.frame_current,
        "frames": [scene.frame_start, scene.frame_end],
        "fps": scene.render.fps / scene.render.fps_base,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "engine": scene.render.engine,
        "devices": tools_render.devices(),
        "unit_scale": scene.unit_settings.scale_length,
    }


def summary(obj):
    data = {
        "name": obj.name,
        "type": obj.type.lower(),
        "location": obj.matrix_world.translation,
    }
    if obj.type in common.SOLID_TYPES:
        data["size"] = obj.dimensions
    if obj.parent:
        data["parent"] = obj.parent.name
    if obj.hide_render:
        data["hidden"] = True
    if obj.animation_data and obj.animation_data.action:
        data["animated"] = True
    return data


@tool(
    "Read scene",
    "Objects with type, position and size. Filter large scenes with search or type.",
    {
        "search": text("Text in the name"),
        "type": text("Only this type, such as mesh, light, camera, volume, empty"),
        "collection": text("Only objects of this collection"),
        "offset": integer("First entry", minimum=0),
        "limit": integer("Most entries, default 100", minimum=1, maximum=2000),
    },
    read_only=True,
)
def scene(search="", type="", collection="", offset=0, limit=100):
    source = bpy.context.scene.objects
    if collection:
        if collection not in bpy.data.collections:
            raise ToolError("No collection \"{:s}\". There are: {:s}".format(
                collection, ", ".join(c.name for c in bpy.data.collections)))
        source = bpy.data.collections[collection].all_objects
    found = [
        o for o in source
        if search.lower() in o.name.lower() and (not type or o.type.lower() == type.lower())
    ]
    box = common.bounds()
    return {
        "total": len(found),
        "objects": [summary(o) for o in found[offset:offset + limit]],
        "collections": [c.name for c in bpy.data.collections],
        "materials": len(bpy.data.materials),
        "bounds": {"min": box[0], "max": box[1]} if box else None,
    }


def describe_material(material):
    data = {"name": material.name}
    if (bsdf := common.principled(material)) is not None:
        for name in ("Base Color", "Metallic", "Roughness", "Transmission Weight", "Emission Strength"):
            if (socket := bsdf.inputs.get(name)) is not None:
                data[name] = "linked" if socket.is_linked else socket.default_value
    return data


@tool(
    "Inspect objects",
    "Everything about a few objects: transform, mesh counts, modifiers, materials, light or camera settings, animation.",
    {"objects": names("Object names")},
    ("objects",),
    read_only=True,
)
def inspect(objects):
    result = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in get_objects(objects):
        data = summary(obj)
        data["rotation"] = [math.degrees(a) for a in obj.matrix_world.to_euler()]
        data["scale"] = obj.matrix_world.to_scale()
        data["modifiers"] = [{"name": m.name, "type": m.type} for m in obj.modifiers]
        data["constraints"] = [{"name": c.name, "type": c.type} for c in obj.constraints]
        data["materials"] = [describe_material(s.material) for s in obj.material_slots if s.material]
        data["children"] = [c.name for c in obj.children[:50]]
        if obj.type == 'MESH':
            mesh = obj.evaluated_get(depsgraph).data
            data["vertices"], data["faces"] = len(mesh.vertices), len(mesh.polygons)
            data["uv_maps"] = [uv.name for uv in obj.data.uv_layers]
        elif obj.type == 'LIGHT':
            light = obj.data
            data["light"] = {"type": light.type, "energy": light.energy, "color": light.color}
        elif obj.type == 'CAMERA':
            cam = obj.data
            data["lens"] = cam.lens
            data["fstop"] = cam.dof.aperture_fstop if cam.dof.use_dof else None
        elif obj.type == 'VOLUME':
            data["file"] = obj.data.filepath
            obj.data.grids.load()
            data["grids"] = [g.name for g in obj.data.grids]
        result.append(data)
    return {"objects": result}


# -----------------------------------------------------------------------------
# Edit

def _primitive(kind, segments):
    """A mesh that fits into a box of size 1 around the origin."""
    bm = bmesh.new()
    if kind == "cube":
        bmesh.ops.create_cube(bm, size=1.0)
    elif kind == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2, radius=0.5)
    elif kind in {"cylinder", "cone"}:
        bmesh.ops.create_cone(
            bm, cap_ends=True, segments=segments, radius1=0.5, radius2=0.5 if kind == "cylinder" else 0.0, depth=1.0)
    elif kind == "plane":
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    elif kind == "monkey":
        bmesh.ops.create_monkey(bm, matrix=Matrix.Scale(0.5, 4))
    mesh = bpy.data.meshes.new(kind.capitalize())
    if kind in {"sphere", "cylinder", "cone", "monkey"}:
        for face in bm.faces:
            face.smooth = len(face.verts) <= 4
    bm.to_mesh(mesh)
    bm.free()
    return mesh


_TRANSFORM = {
    "location": vector("Position in the space of the parent, meters"),
    "rotation": vector("Euler angles XYZ in degrees"),
    "scale": vector("Scale. For primitives this is the size in meters"),
}


def _place(obj, location=None, rotation=None, scale=None):
    if location is not None:
        obj.location = location
    if rotation is not None:
        obj.rotation_mode = 'XYZ'
        obj.rotation_euler = [math.radians(a) for a in rotation]
    if scale is not None:
        obj.scale = scale


@tool(
    "Add primitives",
    "Adds simple shapes, one meter large before scale. Model real parts in Morph and bring them with morph_pull.",
    {
        "items": array(group({
            "shape": choice("Shape", ("cube", "sphere", "cylinder", "cone", "plane", "monkey", "empty", "text")),
            "name": text("Object name"),
            "text": text("Letters, for text"),
            "segments": integer("Segments of round shapes, default 64", minimum=3, maximum=512),
            "material": text("Name of an existing material"),
            "parent": text("Parent object"),
            **_TRANSFORM,
        }, required=("shape",)), "Shapes", minItems=1),
    },
    ("items",),
)
def add(items):
    made = []
    for item in items:
        shape = item["shape"]
        name = item.get("name", shape.capitalize())
        if shape == "empty":
            data = None
        elif shape == "text":
            data = bpy.data.curves.new(name, 'FONT')
            data.body = item.get("text", name)
            data.align_x, data.align_y = 'CENTER', 'CENTER'
        else:
            data = _primitive(shape, item.get("segments", 64))
        obj = common.link(bpy.data.objects.new(name, data))
        if "parent" in item:
            obj.parent = get_object(item["parent"])
        if "material" in item:
            data.materials.append(_material(item["material"]))
        _place(obj, item.get("location"), item.get("rotation"), item.get("scale"))
        made.append(obj)
    bpy.context.view_layer.update()
    return {"objects": [summary(o) for o in made]}


@tool(
    "Change objects",
    "Moves, turns, scales, renames, parents, hides or duplicates objects.",
    {
        "objects": names("Object names"),
        **_TRANSFORM,
        "offset": vector("Moves by this much, meters"),
        "parent": text("New parent, empty text for none. The position in the world stays"),
        "hide_render": flag("Leave out of pictures"),
        "rename": text("New name, for a single object"),
        "duplicate": flag("Change linked copies, which share memory, instead of the objects themselves"),
        "smooth_angle": number("Smooth shading up to this angle in degrees, 0 for flat", minimum=0, maximum=180),
    },
    ("objects",),
)
def change(
        objects, location=None, rotation=None, scale=None, offset=None, parent=None, hide_render=None,
        rename=None, duplicate=False, smooth_angle=None,
):
    targets = get_objects(objects)
    if rename and len(targets) != 1:
        raise ToolError("rename needs a single object")
    if duplicate:
        copies = []
        for obj in targets:
            copy = obj.copy()
            for collection in obj.users_collection:
                collection.objects.link(copy)
            copies.append(copy)
        targets = copies
    for obj in targets:
        _place(obj, location, rotation, scale)
        if offset is not None:
            obj.location = [a + b for a, b in zip(obj.location, offset)]
        if parent is not None:
            bpy.context.view_layer.update()
            world = obj.matrix_world.copy()
            obj.parent = get_object(parent) if parent else None
            obj.matrix_world = world
        if hide_render is not None:
            obj.hide_render = hide_render
        if rename:
            obj.name = rename
        if smooth_angle is not None and obj.type == 'MESH':
            if smooth_angle > 0:
                obj.data.shade_smooth()
                obj.data.set_sharp_from_angle(angle=math.radians(smooth_angle))
            else:
                obj.data.shade_flat()
    bpy.context.view_layer.update()
    return {"objects": [summary(o) for o in targets]}


@tool(
    "Delete objects", "Deletes objects by name.",
    {"objects": names("Object names")}, ("objects",), destructive=True,
)
def delete(objects):
    targets = get_objects(dict.fromkeys(objects))
    for obj in targets:
        common.remove_object(obj)
    return {"deleted": len(targets)}


@tool(
    "Animate",
    "Keyframes one property of an object, light, camera, material or the world.",
    {
        "object": text("Object name. Leave out to animate the scene itself"),
        "path": text(
            "Data path from the object, such as location, rotation_euler (radians), scale, hide_render, data.energy, "
            "data.lens, [\"custom\"], or from the scene, such as view_settings.exposure"),
        "keys": array(group({
            "frame": number("Frame"),
            "value": {"description": "Number, true or false, or a list for vectors"},
        }, required=("frame", "value")), "Keyframes", minItems=1),
        "interpolation": choice("Default is bezier", ("bezier", "linear", "constant")),
        "cycle": flag("Repeat without end"),
    },
    ("path", "keys"),
)
def animate(path, keys, object=None, interpolation="bezier", cycle=False):
    root = get_object(object) if object else bpy.context.scene
    try:
        owner, attr = root.path_resolve(path, False).data, None
    except (ValueError, AttributeError) as ex:
        raise ToolError("{:s} has no property \"{:s}\"".format(root.name, path)) from ex
    # The keys belong to the data-block that holds the property, for example the light.
    ident = owner.id_data
    prefix = owner.path_from_id() if owner != ident else ""
    attr = path.rsplit(".", 1)[-1]
    if path.endswith("]") and "." not in path.rsplit("[", 1)[-1]:
        attr = path[path.rindex("["):]
    data_path = prefix + attr if attr.startswith("[") or not prefix else prefix + "." + attr
    frames = set()
    for key in keys:
        value = key["value"]
        if attr.startswith("["):
            owner[attr[2:-2]] = value
        else:
            setattr(owner, attr, value)
        ident.keyframe_insert(data_path, frame=key["frame"])
        frames.add(key["frame"])
    for curve in fcurves(ident, data_path):
        for point in curve.keyframe_points:
            if point.co.x in frames:
                point.interpolation = interpolation.upper()
        if cycle and not any(m.type == 'CYCLES' for m in curve.modifiers):
            curve.modifiers.new('CYCLES')
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    return {"data": ident.name, "path": data_path, "keys": len(keys)}


def fcurves(ident, data_path=None):
    """F-Curves of a data-block, through the layers of its action."""
    anim = ident.animation_data
    if anim is None or anim.action is None or anim.action_slot is None:
        return []
    return [
        curve
        for layer in anim.action.layers for strip in layer.strips
        if (bag := strip.channelbag(anim.action_slot)) is not None
        for curve in bag.fcurves
        if data_path is None or curve.data_path == data_path
    ]


# -----------------------------------------------------------------------------
# Materials

def _material(name):
    material = bpy.data.materials.get(name)
    if material is None:
        raise ToolError("No material \"{:s}\". There are: {:s}".format(
            name, ", ".join(m.name for m in bpy.data.materials[:40]) or "none"))
    return material


_MATERIAL_INPUTS = {
    "metallic": "Metallic",
    "roughness": "Roughness",
    "ior": "IOR",
    "alpha": "Alpha",
    "transmission": "Transmission Weight",
    "coat": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "sheen": "Sheen Weight",
    "subsurface": "Subsurface Weight",
    "subsurface_scale": "Subsurface Scale",
    "anisotropic": "Anisotropic",
    "emission_strength": "Emission Strength",
}
# Map name: (socket, colors).
_MAPS = {
    "base_color": ("Base Color", True),
    "metallic": ("Metallic", False),
    "roughness": ("Roughness", False),
    "normal": ("Normal", False),
    "alpha": ("Alpha", False),
    "emission": ("Emission Color", True),
}


@tool(
    "Make or change a material",
    "Physically based material. Colors are linear RGB. Texture maps are picture files, laid out by the UV map, or "
    "projected from three sides when box_size is given, which needs no UV map.",
    {
        "name": text("Material name. An existing one is changed"),
        "base_color": vector("Linear RGB, 0 to 1"),
        "emission_color": vector("Linear RGB"),
        **{key: number(label) for key, label in _MATERIAL_INPUTS.items()},
        "maps": group({key: text("Picture file") for key in _MAPS}, "Texture maps"),
        "box_size": number("Size of one tile in meters, for box projection", minimum=1e-6),
        "assign_to": names("Objects that get the material in all of their slots"),
    },
    ("name",),
)
def material(name, maps=None, box_size=None, assign_to=(), base_color=None, emission_color=None, **values):
    targets = get_objects(assign_to)
    files = {key: common.path_in(path) for key, path in (maps or {}).items()}
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    bsdf = common.principled(mat)
    if bsdf is None:
        raise ToolError("\"{:s}\" is not a Principled material".format(name))
    if base_color is not None:
        set_input(bsdf, "Base Color", base_color)
    if emission_color is not None:
        set_input(bsdf, "Emission Color", emission_color)
        if "emission_strength" not in values:
            values["emission_strength"] = 1.0
    for key, value in values.items():
        set_input(bsdf, _MATERIAL_INPUTS[key], value)

    if files:
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        for node in [n for n in nodes if n.name.startswith("MCP Map")]:
            nodes.remove(node)
        if box_size:
            coords = nodes.new("ShaderNodeTexCoord")
            coords.name = "MCP Map Coordinates"
            mapping = nodes.new("ShaderNodeMapping")
            mapping.name = "MCP Map Mapping"
            mapping.inputs["Scale"].default_value = (1.0 / box_size,) * 3
            links.new(coords.outputs["Object"], mapping.inputs["Vector"])
        for i, (key, path) in enumerate(files.items()):
            socket, is_color = _MAPS[key]
            image = bpy.data.images.load(path, check_existing=True)
            if not is_color:
                image.colorspace_settings.name = 'Non-Color'
            node = nodes.new("ShaderNodeTexImage")
            node.name = "MCP Map " + key
            node.image = image
            node.location = (-700, 300 - 280 * i)
            if box_size:
                node.projection = 'BOX'
                node.projection_blend = 0.2
                links.new(mapping.outputs[0], node.inputs["Vector"])
            source = node.outputs["Color"]
            if key == "normal":
                normal = nodes.new("ShaderNodeNormalMap")
                normal.name = "MCP Map Normal Vector"
                if box_size:
                    normal.space = 'OBJECT'
                links.new(source, normal.inputs["Color"])
                source = normal.outputs["Normal"]
            links.new(source, bsdf.inputs[socket])

    for obj in targets:
        if not hasattr(obj.data, "materials"):
            raise ToolError("{:s} cannot have a material".format(obj.name))
        if not obj.material_slots:
            obj.data.materials.append(mat)
        for slot in obj.material_slots:
            slot.material = mat
    return describe_material(mat)


@tool(
    "Add surface detail",
    "Makes clean CAD surfaces look real in close-ups: rounds hard edges in shading so that they catch light, "
    "breaks up the roughness, varies each part a little and wears the paint off at the edges. Works on Principled "
    "materials without texture maps. Cycles only. Costs render time on edges, so leave it off for background props.",
    {
        "materials": names("Material names. Default: every Principled material of the objects"),
        "objects": names("Objects whose materials are used. Default: all"),
        "edge": number("Radius of the rounded edges in meters, for example 0.001 for a hand prop", minimum=0),
        "wear": number("Bare edges, 0 to 1. Default 0.4", minimum=0, maximum=1),
        "grime": number("Uneven roughness and tone, 0 to 1. Default 0.4", minimum=0, maximum=1),
    },
    ("edge",),
)
def surface_detail(edge, materials=(), objects=(), wear=0.4, grime=0.4):
    if materials:
        found = [_material(n) for n in materials]
    else:
        source = get_objects(objects) if objects else bpy.context.scene.objects
        found = list(dict.fromkeys(s.material for o in source for s in o.material_slots if s.material))
    done, skipped = [], []
    for mat in found:
        (done if _surface_detail(mat, edge, wear, grime) else skipped).append(mat.name)
    return {"detailed": done, "skipped": skipped}


def _surface_detail(mat, edge, wear, grime):
    bsdf = common.principled(mat)
    if bsdf is None:
        return False
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    # A second call replaces the first one. The plain values were kept on the material.
    if "mcp_plain" in mat:
        for node in [n for n in nodes if n.name.startswith("MCP Detail")]:
            nodes.remove(node)
        color, rough = mat["mcp_plain"]["color"], mat["mcp_plain"]["roughness"]
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = rough
    if any(bsdf.inputs[n].is_linked for n in ("Base Color", "Roughness", "Normal")):
        return False
    if bsdf.inputs["Emission Strength"].default_value > 0.0 and max(bsdf.inputs["Emission Color"].default_value[:3]) > 0:
        return False
    color = tuple(bsdf.inputs["Base Color"].default_value)
    rough = bsdf.inputs["Roughness"].default_value
    metallic = bsdf.inputs["Metallic"].default_value
    clear = bsdf.inputs["Transmission Weight"].default_value > 0.0
    mat["mcp_plain"] = {"color": color, "roughness": rough}

    def node(kind, label, **attrs):
        n = nodes.new(kind)
        n.name = "MCP Detail " + label
        n.location = (-300 - 40 * len(nodes), 200 - 30 * len(nodes))
        for key, value in attrs.items():
            setattr(n, key, value)
        return n

    def remap(source, label, lo, hi, out_lo, out_hi):
        n = node("ShaderNodeMapRange", label)
        for key, value in (("From Min", lo), ("From Max", hi), ("To Min", out_lo), ("To Max", out_hi)):
            n.inputs[key].default_value = value
        links.new(source, n.inputs["Value"])
        return n.outputs["Result"]

    if edge > 0.0:
        bevel = node("ShaderNodeBevel", "Bevel", samples=4)
        bevel.inputs["Radius"].default_value = edge
        links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])
    if clear:
        return True

    geometry = node("ShaderNodeNewGeometry", "Geometry")
    size = max(edge, 1e-5) * 60.0
    noise = node("ShaderNodeTexNoise", "Noise")
    noise.inputs["Scale"].default_value = 1.0 / size
    noise.inputs["Detail"].default_value = 6.0
    links.new(geometry.outputs["Position"], noise.inputs["Vector"])
    fac = noise.outputs[0]
    if grime > 0.0:
        rough_out = remap(fac, "Roughness", 0.3, 0.7, max(rough - 0.25 * grime, 0.03), min(rough + 0.35 * grime, 1.0))
        links.new(rough_out, bsdf.inputs["Roughness"])
    info = node("ShaderNodeObjectInfo", "Info")
    tone = node("ShaderNodeMath", "Tone", operation='MULTIPLY')
    links.new(remap(info.outputs["Random"], "Part", 0.0, 1.0, 1.0 - 0.2 * grime, 1.0 + 0.2 * grime), tone.inputs[0])
    links.new(remap(fac, "Dirt", 0.35, 0.65, 1.0 - 0.25 * grime, 1.0 + 0.1 * grime), tone.inputs[1])
    paint = node("ShaderNodeVectorMath", "Paint", operation='SCALE')
    paint.inputs[0].default_value = color[:3]
    links.new(tone.outputs[0], paint.inputs["Scale"])
    result = paint.outputs[0]
    if wear > 0.0 and edge > 0.0 and metallic < 0.5:
        # The rounded normal leaves the true one only at edges.
        dot = node("ShaderNodeVectorMath", "Edge", operation='DOT_PRODUCT')
        links.new(bevel.outputs["Normal"], dot.inputs[0])
        links.new(geometry.outputs["Normal"], dot.inputs[1])
        mask = remap(dot.outputs["Value"], "Edge Mask", 0.995, 0.93, 0.0, 1.0)
        ragged = node("ShaderNodeMath", "Ragged", operation='MULTIPLY')
        links.new(mask, ragged.inputs[0])
        links.new(remap(fac, "Chips", 0.45, 0.6, 0.0, wear), ragged.inputs[1])
        mix = node("ShaderNodeMix", "Wear", data_type='RGBA')
        a, b = (next(s for s in mix.inputs if s.identifier == n) for n in ("A_Color", "B_Color"))
        links.new(ragged.outputs[0], mix.inputs[0])
        links.new(result, a)
        b.default_value = (*(min(1.0, c * 0.5 + 0.35) for c in color[:3]), 1.0)
        result = next(s for s in mix.outputs if s.identifier == "Result_Color")
        links.new(ragged.outputs[0], bsdf.inputs["Metallic"])
    links.new(result, bsdf.inputs["Base Color"])
    return True


# -----------------------------------------------------------------------------
# Python

_namespace = {}


@tool(
    "Run Python",
    "Runs Python with bpy for anything the other tools do not cover. Names stay defined between calls. Print, or "
    "assign to `result`, to send something back. An error takes back nothing: use undo.",
    {"code": text("Python code")},
    ("code",),
    destructive=True,
)
def python(code):
    prefs = common.preferences()
    if prefs is not None and not prefs.allow_python:
        raise ToolError("Python is turned off in the preferences of the MCP Server add-on")
    _namespace.update(bpy=bpy, C=bpy.context, D=bpy.data)
    _namespace.pop("result", None)
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(compile(code, "<assistant>", "exec"), _namespace)
    except Exception as ex:
        import traceback
        trace = traceback.extract_tb(ex.__traceback__)
        line = next((t.lineno for t in reversed(trace) if t.filename == "<assistant>"), None)
        raise ToolError("{:s}: {!s}{:s}{:s}".format(
            type(ex).__name__, ex, " (line {})".format(line) if line else "",
            "\nPrinted before:\n" + output.getvalue()[-4000:] if output.getvalue() else "",
        )) from ex
    printed = output.getvalue()
    data = {"printed": printed[-20000:]}
    if len(printed) > 20000:
        data["cut"] = "The first {:d} characters are left out".format(len(printed) - 20000)
    if "result" in _namespace:
        data["result"] = _namespace["result"]
    return data


# -----------------------------------------------------------------------------
# History

def _step(func, count):
    done = 0
    for _ in range(count):
        try:
            if func() != {'FINISHED'}:
                break
        except RuntimeError:
            break
        done += 1
    if done == 0:
        raise ToolError("Nothing more to take back or repeat")
    return {"steps": done}


@tool("Undo", "Takes back the last changes.", {"steps": integer("Default 1", minimum=1, maximum=100)}, undo=False)
def undo(steps=1):
    return _step(bpy.ops.ed.undo, steps)


@tool("Redo", "Repeats changes that were taken back.",
      {"steps": integer("Default 1", minimum=1, maximum=100)}, undo=False)
def redo(steps=1):
    return _step(bpy.ops.ed.redo, steps)


# -----------------------------------------------------------------------------
# Files

def _check_unsaved(discard):
    if bpy.data.is_dirty and not discard and (bpy.data.filepath or bpy.context.scene.objects):
        raise ToolError("There are unsaved changes. Save first, or set discard to true")


_DISCARD = flag("Drop unsaved changes")


@tool(
    "New file",
    "Starts an empty scene that is set up for film: Cycles on the fastest device, 24 frames per second, motion blur, "
    "a wide frame and a filmic view.",
    {
        "discard": _DISCARD,
        "fps": integer("Default 24", minimum=1, maximum=240),
        "frames": integer("Length, default 120", minimum=1),
        "resolution": array({"type": "integer", "minimum": 4, "maximum": 32768}, "Width and height, default 1920 x 804",
                            minItems=2, maxItems=2),
    },
    destructive=True, undo=False,
)
def new_file(discard=False, fps=24, frames=120, resolution=(1920, 804)):
    from . import tools_render
    _check_unsaved(discard)
    bpy.ops.wm.read_homefile(use_empty=True, load_ui=False)
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = fps, 1.0
    sc.frame_start, sc.frame_end = 1, frames
    sc.render.resolution_x, sc.render.resolution_y = map(int, resolution)
    sc.render.resolution_percentage = 100
    sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, 0.5
    sc.view_settings.view_transform = 'AgX'
    tools_render.apply_quality(sc, "final")
    return status()


@tool("Open file", "Opens a .blend file. Scripts inside it do not run.", {
    "file": text("Path"), "discard": _DISCARD,
}, ("file",), destructive=True, undo=False)
def open_file(file, discard=False):
    path = common.path_in(file)
    _check_unsaved(discard)
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    return status()


@tool("Save file", "Saves the .blend file.", {
    "file": text("Path. Default: the open file"),
    "overwrite": flag("Replace another existing file"),
    "pack": flag("Put pictures into the file"),
}, destructive=True, undo=False)
def save_file(file="", overwrite=False, pack=False):
    if not file and not bpy.data.filepath:
        raise ToolError("The file has no name yet. Give one")
    path = bpy.data.filepath
    if file:
        path = common.path_in(file, exists=False)
        if not path.endswith(".blend"):
            path += ".blend"
        if path != bpy.data.filepath:
            path = common.path_out(path, overwrite)
    if pack:
        bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=path)
    return {"file": path, "bytes": os.path.getsize(path)}


def import_any(path, scale=1.0):
    """Imports a file and returns the new objects."""
    ext = os.path.splitext(path)[1].lower()
    before = set(bpy.data.objects)
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.wm.fbx_import(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    elif ext in {".usd", ".usda", ".usdc", ".usdz"}:
        bpy.ops.wm.usd_import(filepath=path)
    elif ext == ".abc":
        bpy.ops.wm.alembic_import(filepath=path, as_background_job=False)
    elif ext == ".vdb":
        volume = bpy.data.volumes.new(os.path.splitext(os.path.basename(path))[0])
        volume.filepath = path
        common.link(bpy.data.objects.new(volume.name, volume))
    elif ext == ".blend":
        with bpy.data.libraries.load(path) as (source, target):
            target.collections = source.collections
            target.objects = [] if source.collections else source.objects
        for collection in target.collections:
            bpy.context.scene.collection.children.link(collection)
        for obj in target.objects:
            common.link(obj)
        # Objects that belong to no collection of the scene, such as shapes of bones, are not shown.
    else:
        raise ToolError("Cannot read {:s} files. Supported: glb, gltf, fbx, obj, stl, ply, usd, abc, vdb, blend. "
                        "For .morph use morph_pull".format(ext or "such"))
    fresh = [o for o in bpy.data.objects if o not in before]
    if scale != 1.0:
        for obj in fresh:
            if obj.parent is None or obj.parent not in fresh:
                obj.matrix_world = Matrix.Scale(scale, 4) @ obj.matrix_world
    bpy.context.view_layer.update()
    return fresh


@tool("Import file", "Adds a glTF, FBX, OBJ, STL, PLY, USD, Alembic, OpenVDB or .blend file to the scene.", {
    "file": text("Path"),
    "scale": number("Default 1", minimum=1e-9),
}, ("file",))
def import_file(file, scale=1.0):
    fresh = import_any(common.path_in(file), scale)
    return {"imported": len(fresh), "objects": [summary(o) for o in fresh[:100]]}


@contextlib.contextmanager
def only_selected(objects):
    """Exporters work on the selection."""
    layer = bpy.context.view_layer
    before, active = [o for o in layer.objects if o.select_get()], layer.objects.active
    for obj in layer.objects:
        obj.select_set(False)
    try:
        for obj in objects:
            obj.select_set(True)
        yield
    finally:
        for obj in layer.objects:
            obj.select_set(obj in before)
        layer.objects.active = active


@tool("Export file", "Writes glTF, FBX, OBJ, STL, USD or Alembic. The file name sets the format.", {
    "file": text("Path"),
    "objects": names("Default: all"),
    "animation": flag("Write the frame range of the scene, default true for USD, Alembic, FBX and glTF"),
    "overwrite": flag("Replace an existing file"),
}, ("file",), destructive=True, undo=False)
def export_file(file, objects=(), animation=True, overwrite=False):
    chosen = get_objects(objects) if objects else list(bpy.context.view_layer.objects)
    path = common.path_out(file, overwrite)
    ext = os.path.splitext(path)[1].lower()
    sc = bpy.context.scene
    with only_selected(chosen):
        if ext in {".glb", ".gltf"}:
            bpy.ops.export_scene.gltf(
                filepath=path, export_format='GLB' if ext == ".glb" else 'GLTF_SEPARATE', use_selection=True,
                export_apply=True, export_animations=animation, export_cameras=True, export_lights=True)
        elif ext == ".fbx":
            bpy.ops.export_scene.fbx(filepath=path, use_selection=True, bake_anim=animation)
        elif ext == ".obj":
            bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True)
        elif ext == ".stl":
            bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True)
        elif ext in {".usd", ".usda", ".usdc"}:
            bpy.ops.wm.usd_export(filepath=path, selected_objects_only=True, export_animation=animation)
        elif ext == ".abc":
            start, end = (sc.frame_start, sc.frame_end) if animation else (sc.frame_current,) * 2
            bpy.ops.wm.alembic_export(
                filepath=path, selected=True, start=start, end=end, as_background_job=False)
        else:
            raise ToolError("Cannot write {:s} files. Supported: glb, gltf, fbx, obj, stl, usd, abc".format(ext))
    return {"file": path, "bytes": os.path.getsize(path)}
