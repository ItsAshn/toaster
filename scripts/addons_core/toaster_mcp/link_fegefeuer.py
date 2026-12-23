# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Fire, smoke and explosions from Fegefeuer, the gas simulator.

`fire_simulate` writes a scene file for Fegefeuer, with objects of this scene as obstacles and burning things, and
runs it in the background. `fire_load` brings the OpenVDB files in, with a material that follows the light model of
Fegefeuer, so that the picture matches its editor.

Fegefeuer uses meters with Y up, Toaster meters with Z up. The volume object carries the turn. Frame n of the
simulation is frame `frame_start - preroll - 1 + n` of the scene.
"""

import json
import math
import os
import re
import subprocess
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import common, jobs
from .common import array, choice, flag, get_objects, integer, names, number, text, tool, vector
from .link_morph import program
from .protocol import ToolError

TO_Z_UP = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def _run(*args):
    result = subprocess.run(
        [program("fegefeuer", "fegefeuer_path"), *args], capture_output=True, text=True, timeout=60, check=False)
    if result.returncode != 0:
        raise ToolError("Fegefeuer: " + (result.stderr or result.stdout)[-1500:])
    return result.stdout


def _template(preset, scene_file):
    if scene_file:
        path = common.path_in(scene_file)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        # Meshes are named relative to the scene file, which gets a new place.
        for item in data.get("emitters", []) + data.get("colliders", []):
            if item.get("meshPath"):
                item["meshPath"] = os.path.join(os.path.dirname(path), item["meshPath"])
        return data
    known = _run("--list-presets").split()
    if preset not in known:
        raise ToolError("No preset \"{:s}\". There are: {:s}".format(preset, ", ".join(known)))
    with common.scratch_file(".json") as path:
        _run("--write-preset", preset, path)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)


@tool("Fire presets", "Effects that Fegefeuer brings: names, size in meters and grid.", read_only=True)
def fire_presets():
    result = []
    for name in _run("--list-presets").split():
        data = _template(name, "")
        grid = data["grid"]
        x, y, z = (n * grid["voxelSize"] for n in grid["resolution"])
        result.append({
            "preset": name, "size": [x, z, y], "voxel_size": grid["voxelSize"],
            "million_voxels": np.prod(grid["resolution"]) / 1e6,
            "emitters": [e["name"] for e in data["emitters"]], "colliders": [c["name"] for c in data["colliders"]],
        })
    return {"presets": result}


# -----------------------------------------------------------------------------
# Meshes for the simulation

def geometry(objects, to_local):
    """One triangle mesh of all objects at the current frame, modifiers included, with Y up."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points, faces, count = [], [], 0
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        if mesh is None or not mesh.vertices:
            evaluated.to_mesh_clear()
            continue
        mesh.calc_loop_triangles()
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
        evaluated.to_mesh_clear()
        matrix = np.array(to_local @ obj.matrix_world)
        points.append(co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        if np.linalg.det(matrix[:3, :3]) < 0:  # Mirrored: keep the outside outside.
            tri = tri.reshape(-1, 3)[:, ::-1].ravel()
        faces.append(tri.reshape(-1, 3) + count)
        count += len(points[-1])
    if not points:
        raise ToolError("{:s} have no surface to simulate with".format(", ".join(o.name for o in objects)))
    return np.concatenate(points), np.concatenate(faces)


def write_obj(path, points, faces):
    with open(path, "w", encoding="ascii") as fh:
        fh.write("# Toaster\n")
        np.savetxt(fh, points, "v %.6g %.6g %.6g")
        np.savetxt(fh, faces + 1, "f %d %d %d")


def _moves(objects):
    """True when an object can change over time. A wrong yes only costs time."""
    for obj in objects:
        while obj is not None:
            if obj.animation_data or obj.constraints or obj.rigid_body or any(
                    m.type in {'ARMATURE', 'CLOTH', 'SOFT_BODY', 'NODES', 'MESH_SEQUENCE_CACHE', 'HOOK', 'WAVE'}
                    for m in obj.modifiers) or (obj.type == 'MESH' and obj.data.shape_keys):
                return True
            obj = obj.parent
    return False


def export_mesh(folder, name, objects, to_local, scene_frames):
    """
    Writes the mesh, or one file for each frame when it moves. Returns the path for the scene file, and the longest way
    that a point goes in one frame.
    """
    safe = bpy.path.clean_name(name)
    if not _moves(objects):
        path = os.path.join(folder, safe + ".obj")
        write_obj(path, *geometry(objects, to_local))
        return path, 0.0
    scene = bpy.context.scene
    back = scene.frame_current
    before, longest = None, 0.0
    try:
        for n, frame in enumerate(scene_frames):
            scene.frame_set(frame)
            points, found = geometry(objects, to_local)
            # The way that a square is cut must not change while it moves.
            if before is None or before.shape != points.shape:
                faces = found
            write_obj(os.path.join(folder, "{:s}_{:04d}.obj".format(safe, n)), points, faces)
            if before is not None and before.shape == points.shape:
                longest = max(longest, float(np.linalg.norm(points - before, axis=1).max()))
            before = points
    finally:
        scene.frame_set(back)
    return os.path.join(folder, safe + "_####.obj"), longest


def _mesh_detail(obj, place, grid):
    """Cells along the longest side of a mesh: about twice as fine as the gas. More only costs time in each frame."""
    lo, hi = common.bounds([obj])
    longest = max(hi - lo) / place.to_scale().x
    return min(max(math.ceil(2.0 * longest / grid["voxelSize"]), 24), 128)


def _override(data, path, value):
    """Sets render.fireOpacity or emitters.0.fuel. Unknown names are errors, because Fegefeuer ignores them."""
    *parents, last = path.split(".")
    owner = data
    for part in parents:
        if isinstance(owner, list):
            if not part.isdigit() or int(part) >= len(owner):
                raise ToolError("{:s}: there is no number {:s}".format(path, part))
            owner = owner[int(part)]
        elif isinstance(owner, dict) and part in owner:
            owner = owner[part]
        else:
            raise ToolError("{:s}: unknown \"{:s}\". There is: {:s}".format(path, part, ", ".join(owner)))
    if not isinstance(owner, dict) or last not in owner:
        near = ", ".join(owner) if isinstance(owner, dict) else "a list"
        raise ToolError("{:s}: unknown \"{:s}\". There is: {:s}".format(path, last, near))
    owner[last] = value


@tool(
    "Simulate fire or smoke",
    "Runs Fegefeuer in the background on a preset or scene file and returns a job. When it is done, call fire_load "
    "with the job. Objects of this scene can stand in the way of the gas or burn, also while they move.",
    {
        "preset": text("From fire_presets. Default: campfire"),
        "scene_file": text("A Fegefeuer scene (.json) instead of a preset"),
        "name": text("Name of the effect"),
        "location": vector("Where the middle of the floor of the effect stands, meters"),
        "scale": number("Size of the effect, default 1. Fire of another size also moves at another speed, so prefer "
                        "a preset of the right size", minimum=1e-3, maximum=1e3),
        "frames": array({"type": "integer"}, "First and last frame of the scene. Default: its range",
                        minItems=2, maxItems=2),
        "preroll": integer("Frames that burn before the first one, so that the fire stands already. Default 0",
                           minimum=0, maximum=2000),
        "colliders": names("Objects that the gas flows around. They replace those of the preset"),
        "burning": names("Objects that burn on their surface. They replace the emitters of the preset, with the "
                         "settings of its first one"),
        "domain": vector("Size of the simulated box in meters: x, y, z. Default: from the preset"),
        "voxel_size": number("Detail in meters. Half the size costs 8 times the memory", minimum=1e-5),
        "resolution": integer("Detail in percent of the preset, for quick tests", minimum=5, maximum=400),
        "settings": {
            "type": "object",
            "description": "Any value of the scene file, such as {\"simulation.turbulence\": 5, "
                           "\"simulation.wind\": [1, 0, 0], \"emitters.0.fuel\": 30}. Axes here are Y up",
        },
        "folder": text("Where the .vdb files go. Default: fire beside the file"),
        "overwrite": flag("Replace the files of an earlier run"),
    },
    undo=False, destructive=True,
)
def fire_simulate(
        preset="campfire", scene_file="", name="", location=(0, 0, 0), scale=1.0, frames=None, preroll=0,
        colliders=(), burning=(), domain=None, voxel_size=None, resolution=None, settings=None, folder="",
        overwrite=False,
):
    scene = bpy.context.scene
    first, last = frames or (scene.frame_start, scene.frame_end)
    if last < first:
        raise ToolError("The last frame comes before the first one")
    data = _template(preset, scene_file)
    name = bpy.path.clean_name(name or (os.path.splitext(os.path.basename(scene_file))[0] if scene_file else preset))
    base = common.path_in(folder, exists=False) if folder else common.work_folder("fire")
    out = os.path.join(base, name)
    if os.path.isdir(out) and any(f.endswith(".vdb") for f in os.listdir(out)):
        if not overwrite:
            raise ToolError("{:s} holds an earlier run. Set overwrite to true, or give another name".format(out))
        for f in os.listdir(out):
            if re.fullmatch(re.escape(name) + r"_\d+\.vdb", f):
                os.remove(os.path.join(out, f))
    os.makedirs(out, exist_ok=True)

    place = Matrix.Translation(Vector(location)) @ Matrix.Scale(scale, 4) @ TO_Z_UP
    total = preroll + last - first + 1
    # Simulation frame n shows scene frame first - preroll - 1 + n. File 0 is the start pose.
    scene_frames = [first - preroll - 1 + n for n in range(total + 1)]
    data["simulation"]["fps"] = scene.render.fps / scene.render.fps_base

    grid = data["grid"]
    if domain is not None or voxel_size is not None:
        old = [n * grid["voxelSize"] for n in grid["resolution"]]
        # Sizes are given with Z up and in the scale of the scene.
        size = [domain[0] / scale, domain[2] / scale, domain[1] / scale] if domain is not None else old
        voxel = voxel_size / scale if voxel_size is not None else grid["voxelSize"]
        middle = [grid["origin"][0] + old[0] / 2, grid["origin"][1], grid["origin"][2] + old[2] / 2]
        grid["resolution"] = [max(8, round(s / voxel)) for s in size]
        grid["voxelSize"] = voxel
        grid["origin"] = [middle[0] - size[0] / 2, middle[1], middle[2] - size[2] / 2]
    if resolution is not None:
        k = resolution / 100.0
        width = grid["resolution"][0] * grid["voxelSize"]
        grid["resolution"] = [max(8, round(n * k)) for n in grid["resolution"]]
        grid["voxelSize"] = width / grid["resolution"][0]
    voxels = float(np.prod(grid["resolution"], dtype=np.float64))

    to_local = place.inverted()
    still = {"position": [0, 0, 0], "rotation": [0, 0, 0], "scale": 1.0}
    mesh_folder = os.path.join(out, "meshes")
    if colliders or burning:
        os.makedirs(mesh_folder, exist_ok=True)
    if colliders:
        data["colliders"] = [{
            "name": n, "shape": "mesh", "transform": still, "meshResolution": _mesh_detail(obj, place, grid),
            "meshPath": export_mesh(mesh_folder, "collider_" + n, [obj], to_local, scene_frames)[0],
        } for n, obj in zip(colliders, get_objects(colliders))]
    if burning:
        emitter = dict(data["emitters"][0]) if data["emitters"] else {}
        data["emitters"] = [{
            **emitter, "name": n, "shape": "mesh", "transform": still, "animation": {},
            "meshPath": export_mesh(mesh_folder, "burning_" + n, [obj], to_local, scene_frames)[0],
            "meshResolution": _mesh_detail(obj, place, grid),
            "meshShell": 3.0 * grid["voxelSize"], "falloff": 2.0 * grid["voxelSize"],
        } for n, obj in zip(burning, get_objects(burning))]
        # Tracks and drivers of the old emitters would point to the wrong things.
        data["tracks"] = [t for t in data.get("tracks", []) if not t["param"].startswith(("emitter", "collider"))]
    for key, value in (settings or {}).items():
        _override(data, key, value)
    data["export"].update(
        directory=out, baseName=name, density=True, temperature=True, flame=True, velocity=True, fuel=False,
        images=False, exr=False, loop=False, startFrame=preroll + 1, endFrame=total, packed=[])
    data["toaster"] = {
        "location": list(location), "scale": scale, "frame_start": first, "frames": last - first + 1,
        "preroll": preroll,
    }
    scene_path = os.path.join(out, name + ".json")
    with open(scene_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    job = jobs.Job(
        "fire", out, [program("fegefeuer", "fegefeuer_path"), "--headless", scene_path],
        progress=r"frame (\d+)/(\d+)", info={"scene_file": scene_path, "total": total})
    return {**job.status(), "million_voxels": voxels / 1e6, "voxel_size": grid["voxelSize"] * scale,
            "next": "Wait with jobs, then call fire_load with this job"}


# -----------------------------------------------------------------------------
# Material

def fire_material(name, render, brightness=1.0, density=1.0):
    """
    The light model of Fegefeuer (shaders/render_common.glsl, emission and extinction) as shader nodes.

    Smoke scatters with an albedo, fire adds extinction of its own, and emission is a color over temperature times
    (kelvin / 2200) ^ contrast times the amount of flame and hot gas.
    """
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    def new(kind, **attrs):
        node = nodes.new(kind)
        node.location = (180 * (len(nodes) // 6), -170 * (len(nodes) % 6))
        for key, value in attrs.items():
            setattr(node, key, value)
        return node

    def plug(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            links.new(value, socket)
        else:
            socket.default_value = value

    def calc(operation, *values):
        node = new("ShaderNodeMath", operation=operation)
        for value, socket in zip(values, node.inputs):
            plug(value, socket)
        return node.outputs[0]

    def smoothstep(value, lo, hi):
        node = new("ShaderNodeMapRange", interpolation_type='SMOOTHSTEP')
        plug(value, node.inputs["Value"])
        node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = lo, hi
        return node.outputs["Result"]

    def grid(attribute):
        return new("ShaderNodeAttribute", attribute_name=attribute).outputs["Fac"]

    smoke, heat, flame = grid("density"), grid("temperature"), grid("flame")
    albedo = render["smokeColor"]
    if render.get("smokeEdge", 0) > 0:
        edge = render["smokeEdge"]
        smoke = calc('MULTIPLY', smoke, smoothstep(smoke, 0.3 * edge, edge))
    thick = calc('MULTIPLY', smoke, render["densityScale"] * density)

    sheets = render.get("flameSheets", 0)
    if sheets > 0:
        # Flames glow where the flame field crosses a level: 1 / cosh^2 of the distance to it.
        def band(level, width):
            c = calc('COSH', calc('MAXIMUM', -8.0, calc('MINIMUM', 8.0, calc(
                'DIVIDE', calc('SUBTRACT', flame, level), width))))
            return calc('DIVIDE', 1.0, calc('MULTIPLY', c, c))
        level, width = render["sheetLevel"], render["sheetWidth"]
        thin = calc('MULTIPLY_ADD', band(2.2 * level, 1.6 * width), render["sheetInner"], band(level, width))
        flame = calc('ADD', calc('MULTIPLY', flame, 1.0 - sheets), calc('MULTIPLY', thin, sheets))

    kelvin = calc('MULTIPLY_ADD', heat, render["blackbodyScale"], 300.0)
    power = calc('MINIMUM', calc('POWER', calc('DIVIDE', kelvin, 2200.0), max(render["fireContrast"], 1.0)), 40.0)
    hot = smoothstep(heat, 0.15, 1.4)
    amount = calc('MULTIPLY_ADD', flame, 0.6 * render["fireIntensity"], calc('MULTIPLY', hot, 0.35 * render["glow"]))
    # Cold gas does not glow, whatever the flame field says.
    lit = calc('MAXIMUM', calc('GREATER_THAN', heat, 0.05), calc('GREATER_THAN', flame, 0.01))
    strength = calc('MULTIPLY', calc('MULTIPLY', power, amount), lit)
    stops = render.get("fireStops") or []
    if render.get("fireGradient") and stops:
        ramp = new("ShaderNodeValToRGB")
        # Ramps hold colors up to 1, brighter ones go into the strength.
        peak = max(1.0, max(max(s["color"]) for s in stops))
        elements = ramp.color_ramp.elements
        while len(elements) < min(len(stops), 32):
            elements.new(1.0)
        for element, stop in zip(elements, sorted(stops, key=lambda s: s["position"])):
            element.position = stop["position"]
            element.color = (*(c / peak for c in stop["color"]), 1.0)
        plug(calc('DIVIDE', heat, max(render["gradientRange"], 1e-3)), ramp.inputs[0])
        color = ramp.outputs["Color"]
        strength = calc('MULTIPLY', strength, peak)
    else:
        body = new("ShaderNodeBlackbody")
        plug(kelvin, body.inputs[0])
        color = body.outputs[0]
    strength = calc('MULTIPLY', strength, brightness)

    # One volume closure for everything: scattering and absorption of the smoke, and the light and veil of the fire.
    veil = 0.0
    if render.get("fireOpacity", 0) > 0:
        veil = calc('MULTIPLY', calc(
            'MULTIPLY_ADD', flame, 0.6, calc('MULTIPLY', hot, 0.35 * render["glow"] / max(render["fireIntensity"], 1e-3)),
        ), render["fireOpacity"] * density)

    def scaled(color, amount, add=0.0):
        node = new("ShaderNodeVectorMath", operation='SCALE')
        plug(color, node.inputs[0])
        plug(amount, node.inputs["Scale"])
        if not isinstance(add, bpy.types.NodeSocket):
            return node.outputs[0]
        both = new("ShaderNodeVectorMath", operation='ADD')
        links.new(node.outputs[0], both.inputs[0])
        links.new(add, both.inputs[1])
        return both.outputs[0]

    gas = new("ShaderNodeVolumeCoefficients")
    gas.inputs["Anisotropy"].default_value = (
        render["anisotropy"] * (1 - render["lobeBlend"]) + render["backAnisotropy"] * render["lobeBlend"])
    plug(scaled(albedo, thick), gas.inputs["Scatter Coefficients"])
    plug(scaled([1.0 - c for c in albedo], thick, veil), gas.inputs["Absorption Coefficients"])
    plug(scaled(color, strength), gas.inputs["Emission Coefficients"])
    out = new("ShaderNodeOutputMaterial")
    links.new(gas.outputs[0], out.inputs["Volume"])
    return mat


def _openvdb():
    try:
        import openvdb
    except ModuleNotFoundError:
        # The bpy module keeps its own libraries in a folder that Python does not look into.
        version = "{:d}.{:d}".format(*sys.version_info)
        sys.path.append(os.path.join(
            bpy.utils.resource_path('LOCAL'), "python", "lib", "python" + version, "site-packages"))
        import openvdb
    return openvdb


def _emission(path, render):
    """Light of one frame: power per volume summed up (all directions), its color and its center."""
    openvdb = _openvdb()
    grids = {g.name: g for g in openvdb.readAll(path)[0]}
    if "temperature" not in grids or grids["temperature"].activeVoxelCount() == 0:
        return 0.0, np.ones(3), None
    heat_grid = grids["temperature"]
    lo, hi = heat_grid.evalActiveVoxelBoundingBox()
    size = tuple(b - a + 1 for a, b in zip(lo, hi))
    heat = np.zeros(size, np.float32)
    heat_grid.copyToArray(heat, ijk=lo)
    flame = np.zeros(size, np.float32)
    if "flame" in grids:
        grids["flame"].copyToArray(flame, ijk=lo)
    voxel = heat_grid.transform.voxelSize()[0]

    sheets = render.get("flameSheets", 0)
    if sheets > 0:
        def band(level, width):
            return 1.0 / np.cosh(np.clip((flame - level) / width, -8, 8)) ** 2
        level, width = render["sheetLevel"], render["sheetWidth"]
        thin = band(level, width) + render["sheetInner"] * band(2.2 * level, 1.6 * width)
        shown = flame * (1 - sheets) + thin * sheets
    else:
        shown = flame
    kelvin = 300.0 + heat * render["blackbodyScale"]
    power = np.minimum((kelvin / 2200.0) ** max(render["fireContrast"], 1.0), 40.0)
    t = np.clip((heat - 0.15) / 1.25, 0, 1)
    amount = render["fireIntensity"] * shown * 0.6 + render["glow"] * t * t * (3 - 2 * t) * 0.35
    light = power * amount * ((heat > 0.05) | (flame > 0.01))
    # Thick fire hides its own inside. The share that gets out of a cloud as wide as the flames, one axis at a time.
    veil = render.get("fireOpacity", 0) * (
        shown * 0.6 + render["glow"] / max(render["fireIntensity"], 1e-3) * t * t * (3 - 2 * t) * 0.35)
    escape = np.zeros(size, np.float32)
    for axis in range(3):
        depth = veil * voxel
        front = np.cumsum(depth, axis) - depth / 2
        escape += np.exp(-front) + np.exp(-(depth.sum(axis, keepdims=True) - front))
    light = light * (escape / 6.0)
    total = float(light.sum())
    if total <= 0:
        return 0.0, np.ones(3), None
    if render.get("fireGradient") and render.get("fireStops"):
        stops = sorted(render["fireStops"], key=lambda s: s["position"])
        at = heat / max(render["gradientRange"], 1e-3)
        color = np.array([
            (np.interp(at, [s["position"] for s in stops], [s["color"][c] for s in stops]) * light).sum() / total
            for c in range(3)])
    else:
        mean = float((kelvin * light).sum() / total)
        wave = np.array((0.610, 0.550, 0.465))
        color = 1.0 / (wave ** 5 * (np.exp(14388.0 / (wave * mean)) - 1.0))
        color /= color @ np.array((0.2126, 0.7152, 0.0722))
    index = np.indices(size, np.float32)
    center = [float((index[i] * light).sum() / total) + lo[i] for i in range(3)]
    return total * voxel ** 3, color, heat_grid.transform.indexToWorld(center)


@tool(
    "Load fire or smoke",
    "Brings a finished simulation into the scene with a material that matches Fegefeuer. Also loads .vdb sequences "
    "that were exported from its editor.",
    {
        "job": text("Job of fire_simulate"),
        "scene_file": text("Or the .json scene file of a run"),
        "brightness": number("Of the flames, default 1", minimum=0),
        "density": number("Of the smoke, default 1", minimum=0),
        "light": choice("How fire lights the surroundings. lamp: a flickering point light with the measured power and "
                        "place of the flames in each frame, little noise, default; volume: by the flames themselves, "
                        "exact but noisy; none", ("lamp", "volume", "none")),
    },
)
def fire_load(job="", scene_file="", brightness=1.0, density=1.0, light="lamp"):
    if job:
        state = jobs.get(job).status()
        if state["state"] == "running":
            raise ToolError("The simulation still runs: frame {} of {}".format(state["done"], state["total"]))
        if state["state"] != "done":
            raise ToolError("The simulation {:s}: {:s}".format(state["state"], state.get("log", "")))
        scene_file = state["scene_file"]
    if not scene_file:
        raise ToolError("Give a job or a scene_file")
    path = common.path_in(scene_file)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    export, render = data["export"], data["render"]
    folder = export["directory"]
    if not os.path.isabs(folder) or not os.path.isdir(folder):
        folder = os.path.dirname(path)
    name = export["baseName"]
    files = sorted(f for f in os.listdir(folder) if re.fullmatch(re.escape(name) + r"_\d+\.vdb", f))
    if not files:
        raise ToolError("There are no {:s}_####.vdb files in {:s}".format(name, folder))
    first_file = int(files[0][len(name) + 1:-4])
    here = data.get("toaster", {
        "location": [0, 0, 0], "scale": 1.0, "frame_start": bpy.context.scene.frame_start,
        "frames": len(files), "preroll": first_file - 1,
    })

    for old in [o for o in bpy.context.scene.objects if o.get("mcp_fire") == path]:
        if (blockers := old.light_linking.blocker_collection) is not None:
            bpy.data.collections.remove(blockers)
        common.remove_object(old)
    volume = bpy.data.volumes.new(name)
    volume.filepath = os.path.join(folder, files[0])
    volume.is_sequence = True
    volume.frame_start = here["frame_start"]
    volume.frame_duration = len(files)
    volume.frame_offset = first_file - 1
    volume.sequence_mode = 'CLIP'
    collection = common.ensure_collection("Fire")
    obj = common.link(bpy.data.objects.new(name, volume), collection)
    obj["mcp_fire"] = path
    # Emission and extinction are measured per meter, so a larger effect must be thinner by the same factor.
    volume.materials.append(fire_material("Fire " + name, render, brightness / here["scale"], density / here["scale"]))
    volume.render.space = 'OBJECT'
    volume.velocity_unit = 'SECOND'
    # The name of the grid is looked up in the file of the current frame.
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    volume.grids.load()
    if "vel" in volume.grids:
        volume.velocity_grid = "vel"  # Motion blur.
    obj.matrix_world = Matrix.Translation(here["location"]) @ Matrix.Scale(here["scale"], 4) @ TO_Z_UP
    result = {"object": obj.name, "frames": [here["frame_start"], here["frame_start"] + len(files) - 1],
              "material": volume.materials[0].name}

    if light == "lamp":
        lamp = _fire_lamp(obj, folder, files, render, here, brightness)
        # Otherwise the same light would arrive twice.
        obj.visible_diffuse = lamp is None
        if lamp is not None:
            _shine_through(lamp, obj)
        if lamp is not None:
            lamp["mcp_fire"] = path
            result["lamp"] = lamp.name
    elif light == "none":
        obj.visible_diffuse = obj.visible_glossy = False
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    lo, hi = common.bounds([obj]) or ((0, 0, 0), (0, 0, 0))
    result["bounds"] = {"min": lo, "max": hi}
    if bpy.context.scene.view_settings.view_transform in {'AgX', 'ACES 2.0', 'ACES 1.3'} and render["fireIntensity"] > 0:
        result["note"] = "Bright flames turn pink in this color view. Use look with view Filmic for yellow and orange"
    return result


def _shine_through(lamp, volume):
    """
    The lamp stands inside the flames, and its power is already what gets out of them. Without a shadow of their own
    a picture takes half the time.
    """
    blockers = bpy.data.collections.new(lamp.name + " Blockers")
    lamp.light_linking.blocker_collection = blockers
    blockers.objects.link(volume)
    blockers.collection_objects[0].light_linking.link_state = 'EXCLUDE'


def _fire_lamp(volume, folder, files, render, here, brightness):
    from .tools_cinema import _bake
    values = [_emission(os.path.join(folder, f), render) for f in files]
    if not any(power for power, _color, _center in values):
        return None  # Smoke only.
    data = bpy.data.lights.new(volume.name + " Light", 'POINT')
    lamp = common.link(bpy.data.objects.new(data.name, data), volume.users_collection[0])
    scale = here["scale"]
    data.shadow_soft_size = max(volume.dimensions) * 0.04 or 0.1 * scale
    frames = [here["frame_start"] + i for i in range(len(files))]
    watts, colors, places = [], [], []
    place, color = None, np.ones(3)
    known = next(c for _p, _c, c in values if c is not None)
    for power, tint, center in values:
        if center is not None:
            place, color = center, tint
        # A point light of P watts lights like a source of power density e (per steradian) with P = 4 pi * sum(e dV).
        # Emission per meter falls with the scale, volume grows with its cube.
        peak = max(float(color.max()), 1e-6)
        watts.append(float(4.0 * np.pi * power * brightness * scale ** 2 * peak))
        colors.append(tuple(float(c) / peak for c in color))
        places.append(volume.matrix_world @ Vector(place or known))
    _bake(lamp, "location", frames, places)
    _bake(data, "energy", frames, watts)
    _bake(data, "color", frames, colors)
    return lamp
