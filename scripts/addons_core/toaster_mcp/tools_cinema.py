# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tools for camera, light, atmosphere, look and shots.

A camera made here is a rig of three objects, so that every part stays editable by hand:

- `<name>.rig` carries the position and always looks at the target,
- `<name>.target` is the point of interest,
- `<name>` is the camera itself, a child of the rig, with roll and handheld shake.
"""

import itertools
import math

import bpy
from mathutils import Matrix, Vector, noise

from . import common
from .common import (
    array, choice, flag, get_object, get_objects, group, integer, names, number, set_input, text, tool, vector,
)
from .protocol import ToolError

# Share of the picture height that the subject fills. Above 1 only a part of it is seen.
SHOT_SIZES = {
    "extreme_wide": 0.12,
    "wide": 0.35,
    "full": 0.8,
    "medium": 1.6,
    "close": 3.0,
    "extreme_close": 7.0,
}


# -----------------------------------------------------------------------------
# Camera

def _rig(name):
    """The camera, its rig and its target. Makes what is missing, also around a camera that exists."""
    scene = bpy.context.scene
    camera = scene.objects.get(name)
    if camera is None:
        camera = common.link(bpy.data.objects.new(name, bpy.data.cameras.new(name)), common.ensure_collection("Cameras"))
    elif camera.type != 'CAMERA':
        raise ToolError("{:s} is not a camera".format(name))
    rig = camera.parent
    if rig is not None and rig.get("mcp_rig"):
        return camera, rig, rig.constraints["Aim"].target
    bpy.context.view_layer.update()
    world = camera.matrix_world.copy()
    if camera.animation_data or camera.constraints:
        raise ToolError("{:s} is already animated by hand. Use another name".format(name))
    collection = camera.users_collection[0]
    rig = common.link(bpy.data.objects.new(name + ".rig", None), collection)
    target = common.link(bpy.data.objects.new(name + ".target", None), collection)
    rig["mcp_rig"] = True
    rig.empty_display_size = target.empty_display_size = 0.1
    rig.location = world.translation
    target.location = world @ Vector((0.0, 0.0, -1.0))
    aim = rig.constraints.new('TRACK_TO')
    aim.name = "Aim"
    aim.target, aim.track_axis, aim.up_axis = target, 'TRACK_NEGATIVE_Z', 'UP_Y'
    camera.parent = rig
    camera.matrix_parent_inverse = Matrix()
    camera.matrix_basis = Matrix()
    camera.rotation_mode = 'XYZ'
    return camera, rig, target


def _half_angles(camera_data):
    """Half of the horizontal and vertical field of view, for the shape of the picture."""
    render = bpy.context.scene.render
    x, y = render.resolution_x * render.pixel_aspect_x, render.resolution_y * render.pixel_aspect_y
    if camera_data.sensor_fit == 'VERTICAL':
        ky = camera_data.sensor_height / 2 / camera_data.lens
        kx = ky * x / y
    else:
        wide = camera_data.sensor_width / 2 / camera_data.lens
        if camera_data.sensor_fit == 'HORIZONTAL' or x >= y:
            kx, ky = wide, wide * y / x
        else:
            kx, ky = wide * x / y, wide
    return math.atan(kx), math.atan(ky)


def _fit(data, box, way, fill):
    """Distance from the center of the box at which it takes this share of the height or the width of the picture."""
    lo, hi = box
    center, turn = (lo + hi) / 2, common.aim_rotation(way, (0.0, 0.0, 0.0)).inverted()
    wide, high = (math.tan(a) * fill for a in _half_angles(data))
    best = 0.0
    for corner in itertools.product(*zip(lo, hi)):
        # In the axes of the camera, whose view goes along -Z.
        p = turn @ (Vector(corner) - center)
        best = max(best, p.z + max(abs(p.x) / wide, abs(p.y) / high))
    return max(best, 1e-4)


def _clip(camera_data, distance, radius):
    camera_data.clip_start = max(min(distance, max(distance - radius, distance * 0.02)) * 0.02, 1e-5)
    camera_data.clip_end = max((distance + radius) * 1000.0, 1000.0)


def _camera_report(camera, rig, target):
    bpy.context.view_layer.update()
    distance = (rig.matrix_world.translation - target.matrix_world.translation).length
    data = camera.data
    report = {
        "camera": camera.name,
        "location": rig.matrix_world.translation,
        "target": target.matrix_world.translation,
        "distance": distance,
        "lens": data.lens,
        "sensor_width": data.sensor_width,
        "fstop": data.dof.aperture_fstop if data.dof.use_dof else None,
    }
    if data.dof.use_dof and data.dof.focus_object is not None:
        # Thin lens: how much depth is sharp, for a circle of confusion of 1/1500 of the sensor.
        focal, coc = data.lens / 1000.0, data.sensor_width / 1000.0 / 1500.0
        hyper = focal * focal / (data.dof.aperture_fstop * coc) + focal
        near = hyper * distance / (hyper + distance)
        far = hyper * distance / (hyper - distance) if distance < hyper else None
        report["sharp_from_to"] = [near, far]
    return report


@tool(
    "Set up a camera",
    "Makes or changes a camera that always looks at a target, and makes it the active one. Either place it with "
    "location, or let it frame objects by shot size and angle. Angles: azimuth 0 is the front (-Y), 90 the right "
    "side (+X); elevation 0 is eye level, negative looks up at the subject.",
    {
        "name": text("Default: Camera"),
        "frame": names("Objects to frame. Default: the whole scene"),
        "shot_size": choice("How large the subject is in the picture. Default: full", SHOT_SIZES),
        "azimuth": number("Degrees around the subject, default 30"),
        "elevation": number("Degrees above the subject, default 10", minimum=-89, maximum=89),
        "location": vector("Exact position, instead of framing"),
        "target": vector("Point to look at. Default: the center of the framed objects"),
        "offset": vector("Moves the subject away from the center of the picture: right and up, -1 to 1. "
                         "0.33 puts it on a third", 2),
        "lens": number("Focal length in mm. 18-28 wide, 35-50 natural, 85-135 portrait and compression",
                       minimum=1, maximum=5000),
        "sensor_width": number("Sensor in mm, default 36", minimum=1),
        "fstop": number("Depth of field at this aperture, on the target. 0 turns it off. Small scenes need a high "
                        "number, for example f/11 for a prop 20 cm large", minimum=0),
        "blades": integer("Aperture blades, 0 for round highlights", minimum=0, maximum=16),
        "anamorphic": number("Squeeze of the out-of-focus highlights, for example 2. 1 is spherical",
                             minimum=0.25, maximum=4),
        "roll": number("Tilted horizon in degrees"),
        "at": integer("Frame at which the subject is framed, when it moves. Default: the current one"),
        "activate": flag("Make it the camera of the scene, default true"),
    },
)
def camera(
        name="Camera", frame=(), shot_size=None, azimuth=None, elevation=None, location=None, target=None,
        offset=None, lens=None, sensor_width=None, fstop=None, blades=None, anamorphic=None, roll=None,
        at=None, activate=True,
):
    fresh = name not in bpy.context.scene.objects
    subject = get_objects(frame) if frame else None
    framing = location is None and (
        fresh or any(v is not None for v in (shot_size, azimuth, elevation, target)) or bool(frame))
    if fresh and lens is None:
        lens = 50.0
    with common.at_frame(at):
        if framing or subject or fresh:
            center, radius = common.subject_sphere(subject)
            box = common.bounds(subject)
    cam, rig, aim = _rig(name)
    data = cam.data
    if lens is not None:
        data.lens = lens
    if sensor_width is not None:
        data.sensor_width = sensor_width

    if framing or location is not None:
        if rig.animation_data:
            rig.animation_data_clear()
        if aim.animation_data:
            aim.animation_data_clear()
        for obj in (rig, aim):  # A new place ends the travel with an object.
            for con in [c for c in obj.constraints if c.name == "Follow"]:
                obj.constraints.remove(con)
            obj.delta_location = (0.0, 0.0, 0.0)
    if framing:
        if target is not None:
            center = Vector(target)
        way = common.direction(30.0 if azimuth is None else azimuth, 10.0 if elevation is None else elevation)
        distance = _fit(data, box, way, SHOT_SIZES[shot_size or "full"])
        rig.location, aim.location = center + way * distance, center
        _clip(data, distance, radius)
    elif location is not None:
        rig.location = location
        if target is not None:
            aim.location = target
        elif subject or fresh:
            aim.location = center
        distance = (rig.location - aim.location).length
        if distance < 1e-6:
            raise ToolError("The camera stands on its target")
        _clip(data, distance, distance)
    if offset is not None:
        data.shift_x, data.shift_y = _shift(data, offset)
    if roll is not None:
        cam.rotation_euler.z = math.radians(roll)
    if fstop is not None:
        data.dof.use_dof = fstop > 0
        if fstop > 0:
            data.dof.aperture_fstop = fstop
            data.dof.focus_object = aim
    if blades is not None:
        data.dof.aperture_blades = blades
    if anamorphic is not None:
        data.dof.aperture_ratio = anamorphic
    if activate:
        bpy.context.scene.camera = cam
    return _camera_report(cam, rig, aim)


def _shift(data, offset):
    # Lens shift keeps verticals straight. Its unit is the longer side of the picture.
    render = bpy.context.scene.render
    x, y = render.resolution_x, render.resolution_y
    long = max(x, y)
    return -offset[0] / 2 * x / long, -offset[1] / 2 * y / long


def _smooth(t, ease):
    if ease == "linear":
        return t
    if ease == "in":
        return t * t
    if ease == "out":
        return 1.0 - (1.0 - t) ** 2
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)  # No jump in speed or acceleration.


def _bake(obj, path, frames, values):
    """Writes one key on each frame, quickly. The values are vectors or numbers."""
    from .tools_scene import fcurves
    if not frames:
        return
    # The first key makes the action, its slot and the curves.
    setattr(obj, path, values[0])
    obj.keyframe_insert(path, frame=frames[0])
    for curve in fcurves(obj, path):
        points = curve.keyframe_points
        points.clear()
        points.add(len(frames))
        flat = [0.0] * (2 * len(frames))
        flat[0::2] = frames
        flat[1::2] = values if isinstance(values[0], (int, float)) else [v[curve.array_index] for v in values]
        points.foreach_set("co", flat)
        for point in points:
            point.interpolation = 'LINEAR'
        curve.update()


MOVES = ("dolly", "truck", "pedestal", "orbit", "crane", "push_through", "dolly_zoom", "static")


@tool(
    "Move the camera",
    "Animates a camera made with the camera tool. Pick a move with an amount, or give keys. Each call replaces the "
    "motion of the camera. dolly: toward the target; truck: sideways; pedestal: up; orbit: around the target; "
    "crane: up while it keeps the target in the picture; push_through: flies past the target; dolly_zoom: the subject "
    "keeps its size while the background stretches.",
    {
        "camera": text("Default: the active camera"),
        "move": choice("Kind of move", MOVES),
        "amount": number("orbit: degrees. Others: share of the distance to the target, for example 0.3. "
                         "Negative turns the direction around"),
        "frames": array({"type": "integer"}, "First and last frame. Default: the range of the scene",
                        minItems=2, maxItems=2),
        "ease": choice("Default: both", ("both", "in", "out", "linear")),
        "keys": array(group({
            "frame": integer("Frame"),
            "location": vector("Position of the camera"),
            "target": vector("Point it looks at"),
            "lens": number("Focal length in mm", minimum=1),
        }, required=("frame",)), "Own path instead of a move", minItems=2),
        "follow": text("Object that the camera travels with and looks at"),
        "handheld": number("Shake: 0 none, 0.3 calm operator, 1 nervous, 3 impact", minimum=0, maximum=20),
        "seed": integer("Another shake"),
    },
)
def camera_move(
        camera="", move=None, amount=None, frames=None, ease="both", keys=(), follow="", handheld=None, seed=0,
):
    scene = bpy.context.scene
    if not camera and scene.camera is None:
        raise ToolError("There is no camera. Make one with the camera tool")
    if move and keys:
        raise ToolError("Give either a move or keys")
    if follow:
        get_object(follow)
    cam, rig, aim = _rig(camera or scene.camera.name)
    first, last = frames or (scene.frame_start, scene.frame_end)
    if last <= first:
        raise ToolError("The last frame must come after the first one")
    span = list(range(first, last + 1))
    data = cam.data

    if move or keys:
        # Start again from the first pose of an older motion.
        if rig.animation_data or aim.animation_data:
            scene.frame_set(first)
        start, goal, lens = rig.location.copy(), aim.location.copy(), data.lens
        for owner in (rig, aim, data):
            owner.animation_data_clear()
        rig.location, aim.location, data.lens = start, goal, lens
    if move:
        arm = start - goal
        length = arm.length
        ahead = -arm.normalized()
        side = ahead.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-6 else Vector((1, 0, 0))
        amount = (45.0 if move == "orbit" else 0.3) if amount is None else amount
        if move in {"dolly", "dolly_zoom"} and amount >= 0.98:
            raise ToolError("The camera would reach the target. Use push_through")
        where, look, zoom = [], [], []
        for f in span:
            t = _smooth((f - first) / (last - first), ease)
            p, g, z = start.copy(), goal.copy(), lens
            if move == "dolly":
                p = start + ahead * (length * amount * t)
            elif move == "dolly_zoom":
                p = start + ahead * (length * amount * t)
                z = lens * (goal - p).length / length
            elif move == "truck":
                p, g = start + side * (length * amount * t), goal + side * (length * amount * t)
            elif move == "pedestal":
                lift = Vector((0, 0, length * amount * t))
                p, g = start + lift, goal + lift
            elif move == "crane":
                p = start + Vector((0, 0, length * amount * t))
            elif move == "orbit":
                p = goal + Matrix.Rotation(math.radians(amount) * t, 3, 'Z') @ arm
            elif move == "push_through":
                # The target runs ahead, so the camera never turns on the spot.
                way = ahead * (length * (1.0 + abs(amount)) * t)
                p, g = start + way, goal + way
            where.append(p)
            look.append(g)
            zoom.append(z)
        _bake(rig, "location", span, where)
        _bake(aim, "location", span, look)
        if move == "dolly_zoom":
            _bake_lens(data, span, zoom)
    elif keys:
        for key in sorted(keys, key=lambda k: k["frame"]):
            for owner, path, name in ((rig, "location", "location"), (aim, "location", "target"), (data, "lens", "lens")):
                if name in key:
                    setattr(owner, path, key[name])
                    owner.keyframe_insert(path, frame=key["frame"])
        from .tools_scene import fcurves
        for owner in (rig, aim, data):
            for curve in fcurves(owner):
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR' if ease == "linear" else 'BEZIER'
                    point.handle_left_type = point.handle_right_type = 'AUTO_CLAMPED'
                curve.update()

    if follow:
        # Both ends travel with the object, but do not turn with it.
        subject = get_object(follow)
        for obj in (rig, aim):
            for con in [c for c in obj.constraints if c.name == "Follow"]:
                obj.constraints.remove(con)
            con = obj.constraints.new('COPY_LOCATION')
            con.name, con.target, con.use_offset = "Follow", subject, True
            obj.constraints.move(len(obj.constraints) - 1, 0)
        # The offset is measured from the object, not from the world.
        origin = subject.matrix_world.translation.copy()
        for obj in (rig, aim):
            obj.delta_location = -origin

    if handheld is not None:
        _handheld(cam, handheld, span, seed)
    scene.frame_set(scene.frame_current)
    return {**_camera_report(cam, rig, aim), "frames": [first, last]}


def _bake_lens(data, frames, values):
    for frame, value in zip(frames, values):
        data.lens = value
        data.keyframe_insert("lens", frame=frame)


def _handheld(cam, strength, frames, seed):
    """Slow sway, breathing and a little tremor, on the rotation and position inside the rig."""
    roll = cam.rotation_euler.z
    if cam.animation_data:
        roll = cam.get("mcp_roll", 0.0)
        cam.animation_data_clear()
    cam.rotation_euler, cam.location = (0.0, 0.0, roll), (0.0, 0.0, 0.0)
    if strength <= 0.0:
        return
    cam["mcp_roll"] = roll
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    # A long lens shows more of the same movement of the hand, but operators hold it calmer.
    angle = math.radians(0.55) * strength * (35.0 / max(cam.data.lens, 10.0)) ** 0.5
    distance = cam.parent.matrix_world.translation - cam.parent.constraints["Aim"].target.matrix_world.translation
    sway = distance.length * 0.004 * strength

    def wave(t, channel):
        value = 0.0
        for speed, share in ((0.45, 1.0), (1.3, 0.35), (5.5, 0.06)):
            value += share * noise.noise(Vector((t * speed, channel * 17.3 + 0.5, seed * 3.7 + speed)))
        return value

    turns, moves = [], []
    for f in frames:
        t = f / fps
        turns.append((angle * wave(t, 0), angle * wave(t, 1), roll + 0.4 * angle * wave(t, 2)))
        moves.append((sway * wave(t, 3), sway * wave(t, 4), sway * wave(t, 5)))
    _bake(cam, "rotation_euler", frames, turns)
    _bake(cam, "location", frames, moves)


# -----------------------------------------------------------------------------
# Light

# Name: azimuth from the camera, elevation, distance and size in radii of the subject, irradiance, Kelvin.
RIGS = {
    "three_point": (
        ("Key", -45, 40, 4.0, 1.6, 6.6, 5200),
        ("Fill", 55, 15, 5.0, 4.0, 1.21, 6500),
        ("Rim", 155, 45, 4.0, 1.2, 8.8, 7500),
    ),
    "rembrandt": (
        ("Key", -50, 50, 3.5, 0.9, 7.7, 4600),
        ("Fill", 60, 10, 6.0, 4.0, 0.44, 7000),
    ),
    "rim": (
        ("Rim Left", -140, 25, 4.0, 1.0, 12.1, 8500),
        ("Rim Right", 140, 35, 4.0, 1.0, 9.9, 4000),
        ("Fill", 0, 60, 6.0, 5.0, 0.19, 7000),
    ),
    "softbox": (
        ("Top", 0, 85, 3.0, 4.0, 7.0, 5600),
        ("Left", -80, 15, 3.5, 3.0, 4.0, 5600),
        ("Right", 80, 15, 3.5, 3.0, 2.4, 5600),
    ),
    "neon": (
        ("Magenta", -70, 15, 3.5, 1.5, 7.7, (1.0, 0.08, 0.55)),
        ("Cyan", 75, 20, 3.5, 1.5, 6.6, (0.05, 0.65, 1.0)),
        ("Top", 180, 65, 4.0, 1.5, 2.75, 9000),
    ),
}


@tool(
    "Light the subject",
    "Places a set of area lights around the subject, measured from the active camera. Brightness is set by the light "
    "that arrives, so a rig looks the same on a screw and on a ship. Replaces the last rig.",
    {
        "rig": choice("three_point: balanced; rembrandt: one-sided portrait; rim: dark with bright outlines; softbox: "
                      "product; neon: two colors; none: only remove", (*RIGS, "none")),
        "subject": names("Objects to light. Default: the whole scene"),
        "strength": number("Default 1", minimum=0),
        "contrast": number("Above 1 darkens the fill, below 1 lifts it", minimum=0.05, maximum=20),
        "warmth": number("Shifts all colors: -1 cold to 1 warm", minimum=-1, maximum=1),
        "softness": number("Size of the lights, default 1", minimum=0.01, maximum=20),
        "turn": number("Turns the rig around the subject, degrees"),
        "at": integer("Frame for which subject and camera are measured. Default: the current one"),
    },
    ("rig",),
)
def light_rig(rig, subject=(), strength=1.0, contrast=1.0, warmth=0.0, softness=1.0, turn=0.0, at=None):
    scene = bpy.context.scene
    for obj in [o for o in scene.objects if o.get("mcp_light_rig")]:
        common.remove_object(obj)
    if rig == "none":
        return {"lights": []}
    base = 0.0
    with common.at_frame(at):
        bpy.context.view_layer.update()
        center, radius = common.subject_sphere(get_objects(subject) if subject else None)
        if scene.camera is not None:
            way = scene.camera.matrix_world.translation - center
            base = math.degrees(math.atan2(way.x, -way.y))
    collection = common.ensure_collection("Lights")
    made = []
    for name, azimuth, elevation, distance, size, irradiance, color in RIGS[rig]:
        light = bpy.data.lights.new(name, 'AREA')
        light.shape = 'DISK'
        light.size = size * radius * softness
        reach = distance * radius
        # A small area light of P watts gives P / (pi d^2) of irradiance on its axis.
        light.energy = irradiance * strength * math.pi * reach * reach
        if name == "Fill":
            light.energy /= contrast
        if isinstance(color, tuple):
            light.color = color
        else:
            light.use_temperature = True
            light.temperature = min(max(color * 2.0 ** -warmth, 1000), 20000)
        obj = common.link(bpy.data.objects.new(name, light), collection)
        obj["mcp_light_rig"] = True
        obj.location = center + common.direction(base + azimuth + turn, elevation) * reach
        # Large lights must not reach into the ground.
        rim = light.size / 2 * math.cos(math.radians(elevation))
        obj.location.z = max(obj.location.z, center.z - radius * 0.7 + rim)
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = common.aim_rotation(obj.location, center)
        obj.visible_camera = False
        made.append(obj)
    bpy.context.view_layer.update()
    return {"lights": [{"name": o.name, "location": o.location, "watts": o.data.energy, "size": o.data.size}
                       for o in made]}


# -----------------------------------------------------------------------------
# World

@tool(
    "Set the world",
    "Sky, surrounding light, ground and haze. sky: physical sky whose sun sets the time of day; hdri: panorama "
    "picture; color: even light, dark by default, for studio and space.",
    {
        "type": choice("Kind of surrounding", ("sky", "hdri", "color")),
        "sun_elevation": number("Degrees: 60 noon, 15 afternoon, 4 golden hour, -3 dusk. Default 25",
                                minimum=-10, maximum=90),
        "sun_azimuth": number("Degrees, measured like the camera azimuth: a sun at the azimuth of the camera shines "
                              "from behind the camera. Default 120"),
        "sun_size": number("Diameter in degrees, default 0.55. Larger is softer", minimum=0.05, maximum=90),
        "dust": number("Haze in the sky, default 1", minimum=0, maximum=10),
        "file": text("Panorama, for hdri"),
        "rotation": number("Turns the panorama, degrees"),
        "color": vector("Linear RGB, for color. Default 0.02 0.022 0.027"),
        "strength": number("Brightness, default 1", minimum=0),
        "background": vector("Color that only the camera sees, linear RGB. The light stays"),
        "ground": flag("A large floor below the scene, dark and slightly glossy"),
        "haze": number("Share of light that haze takes on the way across the scene, 0 to 0.95. Gives depth and light "
                       "beams, costs render time", minimum=0, maximum=0.95),
        "haze_height": number("Haze thins out toward this height in meters. Default: even"),
    },
    ("type",),
)
def world(
        type, sun_elevation=25.0, sun_azimuth=120.0, sun_size=0.55, dust=1.0, file="", rotation=0.0, color=None,
        strength=1.0, background=None, ground=None, haze=None, haze_height=None,
):
    scene = bpy.context.scene
    if type == "hdri" and not file:
        raise ToolError("hdri needs a file")
    image = bpy.data.images.load(common.path_in(file), check_existing=True) if type == "hdri" else None
    wd = scene.world or bpy.data.worlds.new("World")
    scene.world = wd
    nodes, links = wd.node_tree.nodes, wd.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    light = nodes.new("ShaderNodeBackground")
    light.inputs["Strength"].default_value = strength
    surface = light.outputs[0]
    if type == "sky":
        sky = nodes.new("ShaderNodeTexSky")
        sky.sky_type = 'MULTIPLE_SCATTERING'
        sky.sun_elevation = math.radians(sun_elevation)
        # The node measures from +Y toward +X, the tools from -Y toward +X.
        sky.sun_rotation = math.radians(180.0 - sun_azimuth)
        sky.sun_size = math.radians(sun_size)
        sky.aerosol_density = dust
        links.new(sky.outputs[0], light.inputs["Color"])
        # The sky has physical units. This brings noon to the exposure of the light rigs.
        light.inputs["Strength"].default_value = 0.1 * strength
    elif type == "hdri":
        coords, mapping = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rotation))
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = image
        links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs[0], env.inputs["Vector"])
        links.new(env.outputs[0], light.inputs["Color"])
    else:
        light.inputs["Color"].default_value = (*(color or (0.02, 0.022, 0.027)), 1.0)
    if background is not None:
        path, seen, mix = (nodes.new("ShaderNode" + n) for n in ("LightPath", "Background", "MixShader"))
        seen.inputs["Color"].default_value = (*background, 1.0)
        links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        links.new(surface, mix.inputs[1])
        links.new(seen.outputs[0], mix.inputs[2])
        surface = mix.outputs[0]
    links.new(surface, out.inputs["Surface"])

    box = common.bounds()
    if ground is not None:
        _remove_environment("Ground")
        if ground:
            if box is None:
                raise ToolError("The scene is empty. Add the ground when there is something on it")
            _ground(box)
    if haze is not None:
        _remove_environment("Haze")
        if haze > 0.0:
            if box is None:
                raise ToolError("The scene is empty. Add the haze when there is something in it")
            _haze(box, haze, haze_height)
    return {"world": type, "strength": light.inputs["Strength"].default_value}


def _remove_environment(name):
    for obj in [o for o in bpy.context.scene.objects if o.get("mcp_environment") == name]:
        common.remove_object(obj)


def _environment(name, mesh):
    obj = common.link(bpy.data.objects.new(name, mesh), common.ensure_collection("Environment"))
    obj["mcp_environment"] = name
    return obj


def _ground(box):
    from .tools_scene import _primitive
    lo, hi = box
    radius = (hi - lo).length / 2
    obj = _environment("Ground", _primitive("plane", 4))
    # A little below the lowest point, so that surfaces that stand on it do not flicker.
    obj.location = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z - radius * 1e-4)
    obj.scale = (radius * 400,) * 3
    mat = bpy.data.materials.get("Ground") or bpy.data.materials.new("Ground")
    bsdf = common.principled(mat)
    if bsdf is not None and not bsdf.inputs["Roughness"].is_linked:
        set_input(bsdf, "Base Color", (0.045, 0.045, 0.048))
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        geometry, tex, ramp = (nodes.new("ShaderNode" + n) for n in ("NewGeometry", "TexNoise", "MapRange"))
        tex.inputs["Scale"].default_value = 1.2 / radius
        tex.inputs["Detail"].default_value = 8.0
        ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = 0.35, 0.65
        ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.5, 0.65
        links.new(geometry.outputs["Position"], tex.inputs["Vector"])
        links.new(tex.outputs[0], ramp.inputs["Value"])
        links.new(ramp.outputs["Result"], bsdf.inputs["Roughness"])
    obj.data.materials.append(mat)


def _haze(box, amount, height):
    from .tools_scene import _primitive
    lo, hi = box
    center, radius = (lo + hi) / 2, (hi - lo).length / 2
    cam = bpy.context.scene.camera
    if cam is not None:  # The camera must be inside, or the front of the box would be seen.
        radius = max(radius, (cam.matrix_world.translation - center).length * 1.1)
    obj = _environment("Haze", _primitive("cube", 4))
    size = radius * 6
    obj.scale = (size, size, size)
    obj.location = (center.x, center.y, lo.z + size / 2 - radius * 0.01)
    obj.display_type = 'WIRE'
    mat = bpy.data.materials.new("Haze")
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out, vol = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeVolumeScatter")
    # Beer's law over the diameter of the scene.
    density = -math.log(1.0 - amount) / (2.0 * radius)
    vol.inputs["Color"].default_value = (0.92, 0.95, 1.0, 1.0)
    vol.inputs["Density"].default_value = density
    vol.inputs["Anisotropy"].default_value = 0.45
    links.new(vol.outputs[0], out.inputs["Volume"])
    if height:
        geometry, split, fall = (nodes.new("ShaderNode" + n) for n in ("NewGeometry", "SeparateXYZ", "MapRange"))
        fall.inputs["From Min"].default_value, fall.inputs["From Max"].default_value = lo.z, lo.z + height
        fall.inputs["To Min"].default_value, fall.inputs["To Max"].default_value = density, 0.0
        links.new(geometry.outputs["Position"], split.inputs[0])
        links.new(split.outputs["Z"], fall.inputs["Value"])
        links.new(fall.outputs["Result"], vol.inputs["Density"])
    obj.data.materials.append(mat)


# -----------------------------------------------------------------------------
# Look

LOOKS = {
    # exposure, contrast look, saturation, shadow tint, highlight tint, bloom, vignette, grain, fringe
    "clean": dict(contrast="none", saturation=1.0, shadows=(1, 1, 1), highlights=(1, 1, 1),
                  bloom=0.0, vignette=0.0, grain=0.0, fringe=0.0),
    "film": dict(contrast="medium_high", saturation=1.0, shadows=(0.97, 1.0, 1.04), highlights=(1.03, 1.0, 0.96),
                 bloom=0.12, vignette=0.25, grain=0.25, fringe=0.15),
    "blockbuster": dict(contrast="high", saturation=1.05, shadows=(0.86, 1.0, 1.12), highlights=(1.1, 1.0, 0.86),
                        bloom=0.2, vignette=0.3, grain=0.15, fringe=0.2),
    "noir": dict(contrast="very_high", saturation=0.0, shadows=(1, 1, 1), highlights=(1, 1, 1),
                 bloom=0.15, vignette=0.45, grain=0.5, fringe=0.0),
    "bleach": dict(contrast="very_high", saturation=0.45, shadows=(0.97, 1.0, 1.03), highlights=(1.0, 1.0, 0.97),
                   bloom=0.1, vignette=0.25, grain=0.4, fringe=0.0),
    "dream": dict(contrast="low", saturation=1.05, shadows=(1.03, 0.98, 1.05), highlights=(1.05, 1.0, 0.95),
                  bloom=0.6, vignette=0.15, grain=0.1, fringe=0.1),
}
_CONTRAST = {
    "none": "None",
    "very_low": "Very Low Contrast",
    "low": "Low Contrast",
    "medium_low": "Medium Low Contrast",
    "base": "Base Contrast",
    "medium_high": "Medium High Contrast",
    "high": "High Contrast",
    "very_high": "Very High Contrast",
}


@tool(
    "Set the look",
    "Color view, grade and lens of the finished picture. Start from a preset and change single values. Works in the "
    "compositor on linear light, before the view transform, so EXR frames contain it too.",
    {
        "preset": choice("Default: keep the current look, or film the first time", LOOKS),
        "view": choice("Display transform, default AgX", ("AgX", "ACES 2.0", "ACES 1.3", "Filmic",
                                                          "Khronos PBR Neutral", "Standard")),
        "exposure": number("Stops", minimum=-10, maximum=10),
        "contrast": choice("Contrast curve of the view", _CONTRAST),
        "saturation": number("0 is black and white", minimum=0, maximum=3),
        "shadows": vector("Tint of dark tones, RGB factors around 1"),
        "highlights": vector("Tint of bright tones, RGB factors around 1"),
        "bloom": number("Glow around bright light, 0 to 1", minimum=0, maximum=1),
        "vignette": number("Darker corners, 0 to 1", minimum=0, maximum=1),
        "grain": number("Film grain, 0 to 1. Also hides banding", minimum=0, maximum=1),
        "fringe": number("Color fringes toward the corners, 0 to 1", minimum=0, maximum=1),
        "motion_blur": number("Shutter in frames: 0.5 is film, 0 turns it off", minimum=0, maximum=4),
        "aspect": number("Width by height of the picture, such as 2.39, 1.85 or 1.78. The width stays",
                         minimum=0.1, maximum=10),
    },
)
def look(preset=None, view=None, exposure=None, contrast=None, motion_blur=None, aspect=None, **changes):
    scene = bpy.context.scene
    values = scene.get("mcp_look")
    values = values.to_dict() if values is not None else None
    if preset is not None or values is None:
        values = dict(LOOKS[preset or "film"])
    values.update(changes)
    if contrast is not None:
        values["contrast"] = contrast
    settings = scene.view_settings
    if view is not None:
        settings.view_transform = view
    if exposure is not None:
        settings.exposure = exposure
    settings.look = _find_look(settings, values["contrast"])
    if motion_blur is not None:
        scene.render.use_motion_blur = motion_blur > 0
        if motion_blur > 0:
            scene.render.motion_blur_shutter = motion_blur
    if aspect is not None:
        # Video codecs need even sizes.
        scene.render.resolution_y = max(2, round(scene.render.resolution_x / aspect / 2) * 2)
    _build_look(scene, values)
    scene["mcp_look"] = values
    return {
        **values, "view": settings.view_transform, "look": settings.look, "exposure": settings.exposure,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "motion_blur": scene.render.motion_blur_shutter if scene.render.use_motion_blur else 0,
    }


def _find_look(settings, contrast):
    """Views have looks of their own with a prefix, such as "AgX - High Contrast"."""
    if contrast == "none":
        return 'None'
    wanted = _CONTRAST[contrast]
    for candidate in ("{:s} - {:s}".format(settings.view_transform, wanted), wanted):
        try:
            settings.look = candidate
            return candidate
        except TypeError:
            continue
    return 'None'


def _build_look(scene, v):
    """The look as a compositor group between the render layer and the output."""
    tree = scene.compositing_node_group
    if tree is not None and not tree.get("mcp_look"):
        raise ToolError("The scene has compositor nodes of its own (\"{:s}\"). Remove them from the scene first, or "
                        "build the look there".format(tree.name))
    if tree is None:
        tree = bpy.data.node_groups.new("Look", "CompositorNodeTree")
        tree["mcp_look"] = True
        tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
    nodes, links = tree.nodes, tree.links
    nodes.clear()

    def new(kind, **inputs):
        node = nodes.new(kind)
        node.location = (220 * len(nodes), 0)
        for key, value in inputs.items():
            set_input(node, key.replace("_", " "), value)
        return node

    def math_node(operation, a, b, c=None):
        node = new("ShaderNodeMath")
        node.operation = operation
        for socket, value in zip(node.inputs, (a, b, c)):
            if isinstance(value, bpy.types.NodeSocket):
                links.new(value, socket)
            elif value is not None:
                socket.default_value = value
        return node.outputs[0]

    def multiply(image, factor):
        """Color times a value or a color."""
        node = new("ShaderNodeMix")
        node.data_type, node.blend_type, node.clamp_result = 'RGBA', 'MULTIPLY', False
        a, b = (next(s for s in node.inputs if s.identifier == n) for n in ("A_Color", "B_Color"))
        node.inputs[0].default_value = 1.0
        links.new(image, a)
        links.new(factor, b)
        return next(s for s in node.outputs if s.identifier == "Result_Color")

    layers = new("CompositorNodeRLayers")
    layers.scene = scene
    image = source = layers.outputs["Image"]
    if v["bloom"] > 0:
        # Real lenses scatter a small part of all light, so the threshold is low and soft.
        glare = new("CompositorNodeGlare", Type='Bloom', Quality='High', Threshold=1.0, Smoothness=0.8,
                    Strength=v["bloom"], Size=0.6, Saturation=0.9)
        links.new(image, glare.inputs["Image"])
        image = glare.outputs["Image"]
    if v["fringe"] > 0:
        lens = new("CompositorNodeLensdist", Dispersion=0.012 * v["fringe"], Distortion=0.0, Fit=True)
        links.new(image, lens.inputs["Image"])
        image = lens.outputs["Image"]
    neutral = (1, 1, 1)
    if v["saturation"] != 1 or tuple(v["shadows"]) != neutral or tuple(v["highlights"]) != neutral:
        # Weight of the highlights: 0.5 at middle gray, in stops.
        gray = new("CompositorNodeRGBToBW")
        links.new(image, gray.inputs[0])
        level = math_node('ADD', gray.outputs[0], 0.0)
        weight = math_node('DIVIDE', level, math_node('ADD', level, 0.18))
        tint = new("ShaderNodeMix")
        tint.data_type = 'RGBA'
        a, b = (next(s for s in tint.inputs if s.identifier == n) for n in ("A_Color", "B_Color"))
        a.default_value, b.default_value = (*v["shadows"], 1.0), (*v["highlights"], 1.0)
        links.new(weight, tint.inputs[0])
        if v["saturation"] != 1:
            sat = new("ShaderNodeMix")
            sat.data_type, sat.clamp_factor, sat.clamp_result = 'RGBA', False, False
            sa, sb = (next(s for s in sat.inputs if s.identifier == n) for n in ("A_Color", "B_Color"))
            sat.inputs[0].default_value = v["saturation"]
            links.new(gray.outputs[0], sa)
            links.new(image, sb)
            image = next(s for s in sat.outputs if s.identifier == "Result_Color")
        image = multiply(image, next(s for s in tint.outputs if s.identifier == "Result_Color"))
    if v["vignette"] > 0 or v["grain"] > 0:
        coords = new("CompositorNodeImageCoordinates")
        links.new(source, coords.inputs[0])
    if v["vignette"] > 0:
        # Natural falloff, cos^4 of the angle to the axis: 1 / (1 + (k r)^2)^2.
        centered = new("ShaderNodeVectorMath")
        centered.operation = 'LENGTH'
        shifted = new("ShaderNodeVectorMath")
        shifted.operation = 'SUBTRACT'
        shifted.inputs[1].default_value = (0.5, 0.5, 0.0)
        links.new(coords.outputs["Normalized"], shifted.inputs[0])
        links.new(shifted.outputs[0], centered.inputs[0])
        radius = centered.outputs["Value"]
        square = math_node('MULTIPLY', math_node('MULTIPLY', radius, radius), 1.6 * v["vignette"])
        falloff = math_node('POWER', math_node('ADD', square, 1.0), -2.0)
        image = multiply(image, falloff)
    if v["grain"] > 0:
        time = new("CompositorNodeSceneTime")
        speck = new("ShaderNodeTexWhiteNoise")
        speck.noise_dimensions = '4D'
        links.new(coords.outputs["Pixel"], speck.inputs["Vector"])
        links.new(time.outputs["Frame"], speck.inputs["W"])
        soft = new("CompositorNodeBlur", Size=(0.7, 0.7))
        links.new(speck.outputs["Value"], soft.inputs["Image"])
        # Around 1, as a factor on the light: grain follows the exposure of the film.
        factor = math_node('MULTIPLY_ADD', soft.outputs["Image"], 0.5 * v["grain"], 1.0 - 0.25 * v["grain"])
        image = multiply(image, factor)
    out = new("NodeGroupOutput")
    links.new(image, out.inputs[0])
    scene.compositing_node_group = tree
    scene.render.use_compositing = True


# -----------------------------------------------------------------------------
# Shots

def shot_list(scene):
    """Shots are markers with a camera. A shot lasts until the next one."""
    marks = sorted((m for m in scene.timeline_markers if m.camera is not None), key=lambda m: m.frame)
    result = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].frame - 1 if i + 1 < len(marks) else scene.frame_end
        if end >= mark.frame:
            result.append({"name": mark.name, "camera": mark.camera.name, "start": mark.frame, "end": end})
    return result


@tool(
    "Shots",
    "The edit of the film as a list of shots, each with its camera. Shots follow each other without gaps from the "
    "first frame of the scene. Without arguments it returns the list. Stored as timeline markers.",
    {
        "shots": array(group({
            "name": text("Shot name, such as 010_reveal"),
            "camera": text("Camera object"),
            "frames": integer("Length", minimum=1),
        }, required=("name", "camera", "frames")), "The whole list. Replaces the shots of before", minItems=1),
    },
)
def shots(shots=None):
    scene = bpy.context.scene
    if shots is not None:
        for shot in shots:
            if get_object(shot["camera"]).type != 'CAMERA':
                raise ToolError("{:s} is not a camera".format(shot["camera"]))
            if not shot["name"] or any(c in shot["name"] for c in "/\\:*?\"<>|") or shot["name"].startswith("."):
                raise ToolError("\"{:s}\" cannot be the name of a folder".format(shot["name"]))
        if len({s["name"] for s in shots}) != len(shots):
            raise ToolError("Two shots have the same name")
        for mark in [m for m in scene.timeline_markers if m.camera is not None]:
            scene.timeline_markers.remove(mark)
        frame = scene.frame_start
        for shot in shots:
            mark = scene.timeline_markers.new(shot["name"], frame=frame)
            mark.camera = get_object(shot["camera"])
            frame += shot["frames"]
        scene.frame_end = frame - 1
        scene.frame_set(scene.frame_start)
    listed = shot_list(scene)
    fps = scene.render.fps / scene.render.fps_base
    return {"shots": listed, "frames": [scene.frame_start, scene.frame_end],
            "seconds": (scene.frame_end - scene.frame_start + 1) / fps}
