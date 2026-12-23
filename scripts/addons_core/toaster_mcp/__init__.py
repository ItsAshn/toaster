# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
MCP server: lets AI assistants see the scene and work in it, with tools made for cinema.

    toaster --command mcp

speaks the Model Context Protocol on standard input and output. When a window is open the assistant works there and
every step can be undone, otherwise it works in a scene of its own without a window.
"""

bl_info = {
    "name": "MCP Server",
    "author": "Toaster Authors",
    "version": (1, 0, 0),
    "blender": (5, 4, 0),
    "location": "3D View > Sidebar > MCP, or --command mcp",
    "description": "Lets AI assistants build, light, shoot and render scenes. Links to Morph, Fegefeuer and Stitch",
    "support": 'OFFICIAL',
    "category": "System",
}

import argparse
import json
import sys

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, StringProperty

from . import common, guide, protocol, transport
# Importing them registers their tools.
from . import tools_scene, tools_cinema, tools_render, jobs, link_morph, link_fegefeuer, link_stitch  # noqa: F401

VERSION = ".".join(map(str, bl_info["version"]))

_live = None
_last = []  # The latest calls, for the panel.
_commands = []


# -----------------------------------------------------------------------------
# Server

def _window_context():
    """Operators of a timer need a window, best with a 3D view."""
    windows = bpy.context.window_manager.windows
    if not windows:
        return {}
    found = [(w, a) for w in windows for a in w.screen.areas if a.type == 'VIEW_3D']
    if not found:
        return {"window": windows[0]}
    window, area = found[0]
    region = next(r for r in area.regions if r.type == 'WINDOW')
    return {"window": window, "area": area, "region": region}


def _call(tool, arguments):
    """Runs a tool in object mode and closes it with an undo step."""
    with bpy.context.temp_override(**_window_context()):
        if tool.undo and bpy.context.mode != 'OBJECT' and bpy.ops.object.mode_set.poll():
            bpy.ops.object.mode_set(mode='OBJECT')
        if tool.undo and not _call.has_base:
            # The state before the first change, to come back to.
            bpy.ops.ed.undo_push(message="MCP Start")
            _call.has_base = True
    try:
        with bpy.context.temp_override(**_window_context()):
            result = tool.func(**arguments)
        if tool.name in {"new_file", "open_file"}:
            _call.has_base = False
    except Exception:
        _note(tool, False)
        if tool.undo:  # Take back what a failed call did until then.
            _take_back(tool)
        raise
    if tool.undo:
        with bpy.context.temp_override(**_window_context()):
            bpy.ops.ed.undo_push(message="MCP " + tool.title)
    _note(tool, True)
    return result if isinstance(result, tuple) else (result, [])


_call.has_base = False


def _take_back(tool):
    if tool.name == "python":
        return  # Says so in its description: the assistant may want to look at what is there.
    try:
        with bpy.context.temp_override(**_window_context()):
            bpy.ops.ed.undo_push(message="MCP Failed")
            bpy.ops.ed.undo()
    except RuntimeError:
        pass


def _note(tool, ok):
    _last.append((tool.title, ok))
    del _last[:-6]
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def make_server():
    return protocol.Server(
        common.registry, _call,
        name="toaster", title="Toaster", version=VERSION, guide=guide.GUIDE,
        resources={
            "toaster://guide": ("Guide", "text/markdown", lambda: guide.GUIDE),
            "toaster://scene": (
                "Scene", "application/json", lambda: json.dumps(protocol.clean(tools_scene.scene(limit=2000)))),
        },
        prompts=guide.PROMPTS,
    )


# -----------------------------------------------------------------------------
# Window

def _poll():
    if _live is None or not _live.running:
        return None
    count = _live.poll()
    # Quick while somebody works, idle otherwise.
    return 0.01 if count else 0.05 if _live.clients else 0.25


def start_live():
    global _live
    if _live is not None and _live.running:
        return
    server = transport.LiveServer(make_server())
    server.start()
    _live = server
    # Persistent: opening a file must not end it.
    bpy.app.timers.register(_poll, first_interval=0.1, persistent=True)


def stop_live():
    global _live
    if _live is not None:
        _live.stop()
        _live = None
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)


@persistent
def _file_loaded(*_args):
    _call.has_base = False


# -----------------------------------------------------------------------------
# Command line

def command_mcp(argv):
    parser = argparse.ArgumentParser(
        prog="toaster --command mcp", description="Model Context Protocol server on standard input and output")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Work only in the open window")
    mode.add_argument("--headless", action="store_true", help="Never use the open window")
    parser.add_argument("file", nargs="?", help="Open this .blend file, without a window")
    args = parser.parse_args(argv)
    out = transport.take_stdout()
    if not args.headless and not args.file:
        if (sock := transport.connect_live()) is not None:
            transport.relay(sock, out)
            return 0
        if args.live:
            print("No open window was found", file=sys.stderr)
            return 1
    if args.file:
        bpy.ops.wm.open_mainfile(filepath=common.path_in(args.file), load_ui=False, use_scripts=False)
    else:
        tools_scene.new_file(discard=True)
    transport.serve_stdio(make_server(), out)
    return 0


# -----------------------------------------------------------------------------
# User interface

def _listen_changed(self, _context):
    if bpy.app.background:
        return
    if not self.listen:
        stop_live()
        return
    try:
        start_live()
    except OSError as ex:
        print("MCP Server:", ex)


class ToasterMCPPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    listen: BoolProperty(
        name="Work in This Window",
        description="Let assistants that you start on this computer work in the open window. Only programs of your "
        "own user account can connect, and nothing is reachable over a network",
        default=True, update=_listen_changed,
    )
    allow_python: BoolProperty(
        name="Allow Python",
        description="Let assistants run Python code, with all rights that you have on this computer",
        default=True,
    )
    morph_path: StringProperty(
        name="Morph", description="The program. Empty: look it up in the PATH and in ~/.local/bin", subtype='FILE_PATH')
    fegefeuer_path: StringProperty(
        name="Fegefeuer", description="The program. Empty: look it up in the PATH and in ~/.local/bin",
        subtype='FILE_PATH')
    stitch_path: StringProperty(
        name="Stitch", description="The program. Empty: look it up in the PATH and in ~/.local/bin", subtype='FILE_PATH')

    def draw(self, _context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "listen")
        layout.prop(self, "allow_python")
        col = layout.column(heading="Programs")
        col.prop(self, "morph_path")
        col.prop(self, "fegefeuer_path")
        col.prop(self, "stitch_path")
        layout.operator("wm.toaster_mcp_copy_command", icon='COPYDOWN')


class WM_OT_toaster_mcp_copy_command(bpy.types.Operator):
    bl_idname = "wm.toaster_mcp_copy_command"
    bl_label = "Copy Command for Claude Code"
    bl_description = "Copies the shell command that adds this server to Claude Code"

    def execute(self, context):
        import shlex
        context.window_manager.clipboard = "claude mcp add toaster -- {:s} --addons {:s} --command mcp".format(
            shlex.quote(bpy.app.binary_path), __package__)
        self.report({'INFO'}, "Copied. Paste it into a terminal")
        return {'FINISHED'}


class RENDER_OT_toaster_quality(bpy.types.Operator):
    bl_idname = "render.toaster_quality"
    bl_label = "Render Quality"
    bl_description = "Sets samples, noise, bounces, denoising and device for this quality"
    bl_options = {'REGISTER', 'UNDO'}

    quality: bpy.props.EnumProperty(name="Quality", items=[(k, k.capitalize(), "") for k in tools_render.QUALITY])

    def execute(self, context):
        tools_render.apply_quality(context.scene, self.quality)
        return {'FINISHED'}


class VIEW3D_PT_toaster_mcp(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "MCP"
    bl_label = "Assistant"

    def draw(self, _context):
        layout = self.layout
        prefs = common.preferences()
        if prefs is not None:
            layout.active = transport.LIVE_SUPPORTED
            layout.prop(prefs, "listen", toggle=True, icon='LINKED' if _live is not None else 'UNLINKED')
        if _live is None:
            layout.label(text="Not listening", icon='INFO')
        else:
            count = len(_live.clients)
            layout.label(text="Assistant connected" if count else "Waiting for an assistant")
        layout.operator("wm.toaster_mcp_copy_command", icon='COPYDOWN')
        if _last:
            col = layout.column(align=True)
            for title, ok in reversed(_last):
                col.label(text=title, icon='CHECKMARK' if ok else 'ERROR')
        col = layout.column(align=True)
        col.label(text="Render Quality")
        row = col.row(align=True)
        for quality in tools_render.QUALITY:
            row.operator("render.toaster_quality", text=quality.capitalize()).quality = quality


classes = (
    ToasterMCPPreferences,
    WM_OT_toaster_mcp_copy_command,
    RENDER_OT_toaster_quality,
    VIEW3D_PT_toaster_mcp,
)


def _start_when_ready():
    prefs = common.preferences()
    if prefs is not None and prefs.listen and transport.LIVE_SUPPORTED:
        try:
            start_live()
        except OSError as ex:
            print("MCP Server:", ex)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    _commands.append(bpy.utils.register_cli_command("mcp", command_mcp))
    bpy.app.handlers.load_post.append(_file_loaded)
    if not bpy.app.background:
        bpy.app.timers.register(_start_when_ready, first_interval=0.5)


def unregister():
    stop_live()
    if bpy.app.timers.is_registered(_start_when_ready):
        bpy.app.timers.unregister(_start_when_ready)
    bpy.app.handlers.load_post.remove(_file_loaded)
    while _commands:
        bpy.utils.unregister_cli_command(_commands.pop())
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
