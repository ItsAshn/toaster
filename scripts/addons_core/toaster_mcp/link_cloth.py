# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Exchange with a cloth generator (Stitch), through files that any such program can read and write.

`cloth_send` writes a folder:

    cloth.json      what is in it, see `cloth_send`
    body.abc        Alembic: the animated body and obstacles
    garment.obj     optional: the garment to simulate, at rest

`cloth_receive` reads the simulated garment back, as Alembic, USD or a mesh, and makes it ready for close-ups. If the
program writes `result` into cloth.json, the folder alone is enough.
"""

import json
import os

import bpy

from . import common
from .common import array, choice, flag, get_object, get_objects, names, number, set_input, text, tool, vector
from .protocol import ToolError

FORMAT = 1
REST_SIZE = "mcp_rest_size"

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


@tool(
    "Send a body to the cloth generator",
    "Writes the animated body and, if given, the garment into a folder for Stitch or another cloth program. The "
    "file cloth.json describes it: meters, Z up, frame rate, frames, wind and how the result comes back.",
    {
        "body": names("Objects that the cloth rests on or collides with, such as the character"),
        "garment": text("Garment mesh to simulate. Leave out when the program makes it"),
        "folder": text("Default: cloth beside the file"),
        "frames": array({"type": "integer"}, "First and last frame. Default: the range of the scene",
                        minItems=2, maxItems=2),
        "rest_frame": {"type": "integer", "description": "Frame with the pose the garment is made for. Default: first"},
        "fabric": choice("Kind of cloth. Default: cotton", FABRICS),
        "wind": vector("Meters per second"),
        "overwrite": flag("Replace an earlier folder"),
    },
    ("body",),
    destructive=True, undo=False,
)
def cloth_send(body, garment="", folder="", frames=None, rest_frame=None, fabric="cotton", wind=(0, 0, 0),
               overwrite=False):
    from .tools_scene import only_selected
    scene = bpy.context.scene
    objects = get_objects(body)
    cloth = get_object(garment) if garment else None
    if cloth is not None and cloth.type != 'MESH':
        raise ToolError("{:s} is not a mesh".format(garment))
    first, last = frames or (scene.frame_start, scene.frame_end)
    out = common.path_in(folder, exists=False) if folder else common.work_folder("cloth")
    os.makedirs(out, exist_ok=True)
    manifest = common.path_out(os.path.join(out, "cloth.json"), overwrite)
    rest = first if rest_frame is None else rest_frame
    with only_selected(objects):
        bpy.ops.wm.alembic_export(
            filepath=os.path.join(out, "body.abc"), selected=True, start=first, end=last, uvs=True, normals=True,
            packuv=False, as_background_job=False)
    data = {
        "format": FORMAT,
        "units": "m",
        "up": "Z",
        "alembic_up": "Y",  # The file format defines it.
        "fps": scene.render.fps / scene.render.fps_base,
        "frames": [first, last],
        "rest_frame": rest,
        "gravity": list(scene.gravity) if scene.use_gravity else [0, 0, 0],
        "wind": list(wind),
        "body": {"file": "body.abc", "objects": [o.name for o in objects]},
        "garment": None,
        "fabric": {"name": fabric, "thickness": FABRICS[fabric]["thickness"]},
        "result": None,  # The cloth program writes the name of its file here, best an Alembic with UV maps.
    }
    if cloth is not None:
        back = scene.frame_current
        scene.frame_set(rest)
        with only_selected([cloth]):
            bpy.ops.wm.obj_export(
                filepath=os.path.join(out, "garment.obj"), export_selected_objects=True, export_materials=False,
                forward_axis='Y', up_axis='Z')
        scene.frame_set(back)
        data["garment"] = {"file": "garment.obj", "object": cloth.name, "up": "Z"}
    with open(manifest, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    return {"folder": out, "manifest": manifest, **data}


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


@tool(
    "Bring cloth back",
    "Loads a simulated garment and prepares it for the camera: fabric material, real thickness and smooth folds.",
    {
        "folder": text("Folder from cloth_send, when its cloth.json names the result"),
        "file": text("Or the file itself: .abc or .usd with animation, or a mesh"),
        "fabric": choice("Default: from cloth.json, otherwise cotton. keep: use the materials of the file",
                         (*FABRICS, "keep")),
        "color": vector("Linear RGB instead of the color of the fabric"),
        "smooth": {"type": "integer", "minimum": 0, "maximum": 4, "description": "Levels of subdivision, default 1"},
        "thickness": number("Meters. Default: from the fabric. 0 for none", minimum=0),
        "replaces": text("Object that the result replaces: it is hidden"),
    },
)
def cloth_receive(folder="", file="", fabric=None, color=None, smooth=1, thickness=None, replaces=""):
    from .tools_scene import import_any, summary
    data = {}
    if folder:
        folder = common.path_in(folder)
        with open(common.path_in(os.path.join(folder, "cloth.json")), encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("format") != FORMAT:
            raise ToolError("cloth.json has format {!s}, this version reads {:d}".format(data.get("format"), FORMAT))
        if not file:
            if not data.get("result"):
                raise ToolError("cloth.json names no result yet. Run the cloth program, or give the file")
            file = os.path.join(folder, data["result"])
    if not file:
        raise ToolError("Give a folder or a file")
    fabric = fabric or (data.get("fabric") or {}).get("name", "cotton")
    if fabric != "keep" and fabric not in FABRICS:
        fabric = "cotton"
    old = get_object(replaces) if replaces else None
    scene = bpy.context.scene
    frames = scene.frame_start, scene.frame_end
    fresh = import_any(common.path_in(file))
    scene.frame_start, scene.frame_end = frames  # Importers like to change it.
    cloth = [o for o in fresh if o.type == 'MESH']
    if not cloth:
        raise ToolError("{:s} holds no mesh".format(file))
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
    if old is not None:
        old.hide_render = True
        old.hide_set(True)
    bpy.context.view_layer.update()
    return {"objects": [summary(o) for o in cloth], "fabric": fabric, "thickness": depth,
            "animated": any(m.type == 'MESH_SEQUENCE_CACHE' for o in cloth for m in o.modifiers)}
