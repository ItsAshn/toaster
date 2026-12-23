# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Brings models from Morph, the solid modeler, and keeps them up to date.

Reads the open Morph window through its MCP socket, or a .morph file through `morph --mcp --headless`.

Parts that Morph repeats arrive as objects that share one mesh, which keeps memory and render time low for models of
thousands of bodies. What is changed here stays when the model is read again: materials, modifiers and movement on
top of the place that a part has in Morph.
"""

import json
import os
import re
import shutil
import socket
import subprocess

import bpy
from mathutils import Matrix

from . import common
from .common import names, number, text, tool
from .protocol import ToolError

COLLECTION = "Morph Model"  # Not "Morph": that one belongs to the Morph Link add-on.
KEY = "morph"  # Custom property with the number of the object, written by the exporter of Morph.
PLACE = "morph_place"


def program(name, pref):
    """Path of a companion program: from the preferences, the PATH or ~/.local/bin."""
    prefs = common.preferences()
    given = getattr(prefs, pref, "") if prefs else ""
    given = given or os.environ.get("TOASTER_" + name.upper(), "")
    if given:
        path = os.path.expanduser(given)
        if not os.access(path, os.X_OK):
            raise ToolError("{:s} is set to {:s}, which is not a program".format(name.capitalize(), path))
        return path
    path = shutil.which(name) or shutil.which(name, path=os.path.expanduser("~/.local/bin"))
    if path is None:
        raise ToolError("{0:s} was not found. Install it, or set its path in the preferences of the MCP Server add-on "
                        "or in TOASTER_{1:s}".format(name.capitalize(), name.upper()))
    return path


class Companion:
    """One conversation with the MCP server of a companion program. Without a file it is the open window."""

    name = ""

    def __init__(self, file=""):
        self.process = self.sock = None
        self.title = self.name.capitalize()
        if file:
            self.process = subprocess.Popen(
                [program(self.name, self.name + "_path"), "--mcp", "--headless", file],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.reader, self.writer = self.process.stdout, self.process.stdin
        else:
            base = os.environ.get("XDG_RUNTIME_DIR") or "/run/user/{:d}".format(getattr(os, "getuid", lambda: 0)())
            try:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.settimeout(300)
                self.sock.connect(os.path.join(base, self.name + "-mcp.sock"))
            except (OSError, AttributeError) as ex:
                if self.sock is not None:
                    self.sock.close()
                raise ToolError("No open {0:s} window was found. Open one, or give a file".format(self.title)) from ex
            self.reader = self.sock.makefile("rb")
            self.writer = self.sock.makefile("wb")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        for stream in (self.writer, self.reader):
            try:
                stream.close()
            except OSError:
                pass
        if self.sock is not None:
            self.sock.close()
        if self.process is not None:
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def ask(self, name, **arguments):
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        try:
            self.writer.write(json.dumps(request).encode() + b"\n")
            self.writer.flush()
            line = self.reader.readline()
        except OSError as ex:
            raise ToolError("{:s} closed the connection: {!s}".format(self.title, ex)) from ex
        if not line:
            raise ToolError("{:s} closed the connection. Can it read the file?".format(self.title))
        answer = json.loads(line)
        if "error" in answer:
            raise ToolError(self.title + ": " + answer["error"].get("message", "unknown error"))
        result = answer["result"]
        words = result.get("content", [{}])[0].get("text", "")
        try:
            data = result.get("structuredContent") or json.loads(words)
        except ValueError:
            data = {"text": words}
        if result.get("isError") or data.get("ok") is False:
            raise ToolError(self.title + ": " + (data.get("error") or words or "unknown error"))
        return data


class Morph(Companion):
    name = "morph"


def _merge_materials(known):
    """A material that is here already is used again, with the changes made to it."""
    for mat in [m for m in bpy.data.materials if m not in known]:
        old = bpy.data.materials.get(re.sub(r"\.\d{3,}$", "", mat.name))
        if old is not None and old != mat and old in known:
            mat.user_remap(old)
            bpy.data.materials.remove(mat)


def _to_matrix(flat):
    return Matrix([flat[i:i + 4] for i in range(0, 16, 4)])


def merge(path, source, scale):
    """Imports a glTF file from Morph into the collection and matches it with what is there."""
    from .tools_scene import import_any
    home = common.ensure_collection(COLLECTION)
    # Numbers are only unique inside of one document.
    old = {o[KEY]: o for o in home.objects if KEY in o and o.get("morph_source") == source}
    materials, meshes = set(bpy.data.materials), set(bpy.data.meshes)
    fresh = import_any(path)
    _merge_materials(materials)
    grow = Matrix.Scale(scale, 4)
    places = {o: grow @ o.matrix_world for o in fresh}
    parts = [o for o in fresh if o.type == 'MESH' and KEY in o]
    counts = {"added": 0, "updated": 0, "removed": 0}
    seen = set()
    for obj in parts:
        ref, place = obj[KEY], places[obj]
        seen.add(ref)
        target = old.get(ref)
        if target is None:
            target = obj
            target.parent = None
            for collection in list(target.users_collection):
                collection.objects.unlink(target)
            home.objects.link(target)
            target.matrix_world = place
            counts["added"] += 1
        else:
            # Movement on top of the old place is kept on top of the new one. Animated or parented parts keep
            # their transform altogether, except for the change of place.
            if PLACE in target:
                moved = target.matrix_basis @ _to_matrix(target[PLACE]).inverted_safe()
            else:
                moved = Matrix()
            stale, mesh = target.data, obj.data
            if any(stale.materials):
                for i, mat in enumerate(stale.materials):
                    if i < len(mesh.materials) and mat is not None:
                        mesh.materials[i] = mat
            target.data = mesh
            if target.parent is None and target.animation_data is None:
                target.matrix_basis = moved @ place
            counts["updated"] += 1
        target[PLACE] = [v for row in place for v in row]
        target["morph_source"] = source
    for obj in fresh:
        if obj not in parts or obj[KEY] in old:
            bpy.data.objects.remove(obj)
    for ref, obj in old.items():
        if ref not in seen:
            bpy.data.objects.remove(obj)
            counts["removed"] += 1
    unused = [m for m in bpy.data.meshes if m.users == 0 and (m in meshes or KEY in m)]
    if unused:
        bpy.data.batch_remove(unused)
    bpy.context.view_layer.update()
    return counts


@tool(
    "Bring a model from Morph",
    "Reads the model from the open Morph window, or from a .morph file, in true size (meters). Call it again after "
    "changes in Morph: parts are matched by their number, and materials, modifiers and movement made here stay.",
    {
        "file": text("A .morph file. Default: the open Morph window"),
        "refs": names("Only these Morph objects, such as \"12\". Default: everything visible. Parts that are not named "
                      "are removed here"),
        "scale": number("Default 1", minimum=1e-9),
        "deflection": number("Largest distance between mesh and true surface, in Morph units. Default: automatic. "
                             "Smaller is rounder in close-ups", minimum=0),
        "angle": number("Largest angle between facets in degrees", minimum=0, maximum=90),
        "detail": number("Also adds surface detail with this edge radius in meters, see surface_detail", minimum=0),
    },
)
def morph_pull(file="", refs=(), scale=1.0, deflection=0.0, angle=0.0, detail=0.0):
    from .tools_scene import _surface_detail
    path = common.path_in(file) if file else ""
    with Morph(path) as morph, common.scratch_file(".glb") as model:
        info = morph.ask("status")
        options = {k: v for k, v in (("deflection", deflection), ("angle", angle)) if v > 0}
        if refs:
            options["refs"] = list(refs)
        morph.ask("export_file", file=model, overwrite=True, **options)
        source = path or info.get("file") or "window"
        counts = merge(model, source, scale)
    home = bpy.data.collections[COLLECTION]
    if detail > 0:
        for mat in {s.material for o in home.objects for s in o.material_slots if s.material}:
            _surface_detail(mat, detail, 0.4, 0.4)
    parts = [o for o in home.objects if o.get("morph_source") == source]
    lo, hi = common.bounds(parts) if parts else ((0, 0, 0), (0, 0, 0))
    return {
        **counts, "source": source, "revision": info.get("revision"), "objects": len(parts),
        "meshes": len({o.data for o in parts}), "bounds": {"min": lo, "max": hi}, "collection": COLLECTION,
        "materials": sorted({s.material.name for o in parts for s in o.material_slots if s.material})[:60],
    }


@tool(
    "Ask Morph",
    "Calls one tool of the MCP server in the open Morph window, for when you are not connected to Morph yourself. "
    "Start with the tool commands, then describe_command and run.",
    {
        "tool": text("Morph tool: status, scene, commands, describe_command, run, batch, inspect, find, undo"),
        "arguments": {"type": "object", "description": "Arguments of the tool"},
    },
    ("tool",),
    destructive=True, undo=False,
)
def morph_call(tool, arguments=None):
    with Morph() as morph:
        return morph.ask(tool, **(arguments or {}))


@tool("Is Morph there", "Tells if a Morph window is open and what it holds.", read_only=True)
def morph_status():
    data = {}
    try:
        data["program"] = program("morph", "morph_path")
    except ToolError as ex:
        data["program"] = str(ex)
    try:
        with Morph() as morph:
            data["window"] = morph.ask("status")
    except ToolError:
        data["window"] = None
    return data

