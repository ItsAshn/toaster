# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Shared by all tools: the registry, schema helpers and access to the scene.
"""

import base64
import contextlib
import math
import os
import tempfile

import bpy
from mathutils import Vector

from .protocol import Registry, ToolError

registry = Registry()
tool = registry.tool


# -----------------------------------------------------------------------------
# Schema helpers

def text(description, **extra):
    return {"type": "string", "description": description, **extra}


def number(description, **extra):
    return {"type": "number", "description": description, **extra}


def integer(description, **extra):
    return {"type": "integer", "description": description, **extra}


def flag(description):
    return {"type": "boolean", "description": description}


def choice(description, items):
    return {"type": "string", "description": description, "enum": list(items)}


def array(items, description, **extra):
    return {"type": "array", "items": items, "description": description, **extra}


def names(description):
    return array({"type": "string"}, description)


def vector(description, size=3):
    return array({"type": "number"}, description, minItems=size, maxItems=size)


def group(properties, description="", required=()):
    schema = {"type": "object", "properties": properties, "additionalProperties": False}
    if description:
        schema["description"] = description
    if required:
        schema["required"] = list(required)
    return schema


# -----------------------------------------------------------------------------
# Scene access

def preferences():
    """Preferences of this add-on, or None when it runs without being enabled."""
    addon = bpy.context.preferences.addons.get(__package__)
    return addon.preferences if addon else None


def get_object(name):
    obj = bpy.context.scene.objects.get(name)
    if obj is None:
        near = [o.name for o in bpy.context.scene.objects if name.lower() in o.name.lower()][:8]
        raise ToolError("No object \"{:s}\" in the scene{:s}".format(
            name, ". Similar: " + ", ".join(near) if near else ""))
    return obj


def get_objects(object_names):
    return [get_object(name) for name in object_names]


SOLID_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META', 'CURVES', 'POINTCLOUD', 'VOLUME'}


def bounds(objects=None):
    """Corners of the box around objects (default: everything that renders), modifiers and instances included."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    wanted = None if objects is None else {o.name_full for o in objects}
    lo, hi = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type not in SOLID_TYPES:
            continue
        owner = inst.parent if inst.is_instance else obj
        if wanted is not None:
            if owner.original.name_full not in wanted and obj.original.name_full not in wanted:
                continue
        elif obj.hide_render or owner.hide_render or owner.original.get("mcp_environment"):
            continue
        for corner in obj.bound_box:
            p = inst.matrix_world @ Vector(corner)
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
    if lo.x > hi.x:
        if objects is None:
            return None
        points = [o.matrix_world.translation for o in objects]
        if not points:
            return None
        lo = Vector([min(p[i] for p in points) for i in range(3)])
        hi = Vector([max(p[i] for p in points) for i in range(3)])
    return lo, hi


def subject_sphere(objects=None):
    """Center and radius of the subject."""
    box = bounds(objects)
    if box is None:
        raise ToolError("The scene has nothing to look at yet")
    lo, hi = box
    return (lo + hi) / 2, max((hi - lo).length / 2, 1e-4)


def link(obj, collection=None):
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def ensure_collection(name):
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
    if collection.name not in {c.name for c in bpy.context.scene.collection.children_recursive}:
        bpy.context.scene.collection.children.link(collection)
    return collection


@contextlib.contextmanager
def at_frame(frame):
    """Shows the scene at another frame for a moment. None stays where it is."""
    scene = bpy.context.scene
    back = scene.frame_current
    if frame is None or frame == back:
        yield
        return
    scene.frame_set(frame)
    try:
        yield
    finally:
        scene.frame_set(back)


def remove_object(obj):
    """Removes an object and its data when nothing else uses it."""
    data = obj.data
    bpy.data.objects.remove(obj)
    if data is not None and data.users == 0:
        bpy.data.batch_remove([data])


def principled(material):
    """The Principled BSDF of a material, or None."""
    if material.node_tree is None:
        return None
    return next((n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)


def set_input(node, name, value):
    """Sets a socket by name. Sockets come and go between versions, so a missing one is not an error."""
    socket = node.inputs.get(name)
    if socket is None:
        return False
    if socket.type == 'RGBA' and len(value) == 3:
        value = (*value, 1.0)
    socket.default_value = value
    return True


def aim_rotation(origin, target):
    """Rotation of a camera or light at origin that looks at target."""
    direction = Vector(target) - Vector(origin)
    if direction.length < 1e-9:
        raise ToolError("Position and target are the same point")
    return direction.to_track_quat('-Z', 'Y')


def direction(azimuth, elevation):
    """Unit vector for degrees around Z (0 is -Y, the front view, positive turns to +X) and above the horizon."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))


# -----------------------------------------------------------------------------
# Files

def path_in(path, *, exists=True):
    path = os.path.abspath(os.path.expanduser(bpy.path.abspath(path)))
    if exists and not os.path.exists(path):
        raise ToolError("{:s} does not exist".format(path))
    return path


def path_out(path, overwrite=False):
    path = path_in(path, exists=False)
    if os.path.exists(path) and not overwrite:
        raise ToolError("{:s} exists. Set overwrite to true to replace it".format(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def work_folder(*parts):
    """A folder for results: beside the saved file, otherwise in the user's cache."""
    if bpy.data.filepath:
        base = os.path.dirname(bpy.data.filepath)
    else:
        base = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "toaster")
    path = os.path.join(base, *parts)
    os.makedirs(path, exist_ok=True)
    return path


@contextlib.contextmanager
def scratch_file(suffix):
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="toaster-")
    os.close(fd)
    try:
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


def encode_file(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


@contextlib.contextmanager
def kept(*pairs):
    """Puts attributes back afterwards. Each pair is an owner and the names of its attributes."""
    saved = [(owner, name, getattr(owner, name)) for owner, attrs in pairs for name in attrs]
    try:
        yield
    finally:
        for owner, name, value in reversed(saved):
            try:
                setattr(owner, name, value)
            except (TypeError, ReferenceError):
                pass  # An enum that depends on another value, or data that is gone.
