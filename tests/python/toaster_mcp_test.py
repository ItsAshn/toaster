# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tests of the MCP server.

    toaster --background --factory-startup --python tests/python/toaster_mcp_test.py -- [--verbose] [Class.test]

It also runs with the bpy module of the same version. The tests of the companion programs run when
TOASTER_MORPH, TOASTER_FEGEFEUER and TOASTER_STITCH name them.
"""

import base64
import importlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import unittest.mock

import bpy
import numpy as np

try:
    import toaster_mcp
except ModuleNotFoundError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "addons_core"))
    toaster_mcp = importlib.import_module("toaster_mcp")

from toaster_mcp import tools_render, transport  # noqa: E402

MODERN = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}


class ToolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = toaster_mcp.make_server()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.images = []
        self.ok("new_file", discard=True, resolution=[320, 180])

    def path(self, name):
        return os.path.join(self.temp.name, name)

    def rpc(self, method, params=None):
        line = json.dumps({"jsonrpc": "2.0", "id": 7, "method": method, "params": params or {}})
        answer = json.loads(self.server.handle_line(line.encode()))
        self.assertEqual(answer["id"], 7)
        return answer

    def call(self, tool, /, **arguments):
        return self.rpc("tools/call", {"name": tool, "arguments": arguments})["result"]

    def ok(self, tool, /, **arguments):
        result = self.call(tool, **arguments)
        self.assertFalse(result.get("isError"), result["content"][0]["text"])
        self.images = [base64.b64decode(c["data"]) for c in result["content"] if c["type"] == "image"]
        return result["structuredContent"]

    def fails(self, tool, words, /, **arguments):
        result = self.call(tool, **arguments)
        self.assertTrue(result.get("isError"), result)
        self.assertIn(words.lower(), result["content"][0]["text"].lower())

    def cube(self, name="Cube", **more):
        self.ok("add", items=[{"shape": "cube", "name": name, **more}])
        return bpy.data.objects[name]


class ProtocolTest(ToolTest):
    def test_handshake(self):
        for version in ("2025-11-25", "2025-06-18", "2024-11-05"):
            answer = self.rpc("initialize", {
                "protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
            self.assertEqual(answer["result"]["protocolVersion"], version)

    def test_stateless(self):
        answer = self.rpc("server/discover", MODERN)["result"]
        self.assertIn("2026-07-28", answer["supportedVersions"])
        answer = self.rpc("tools/list", MODERN)["result"]
        self.assertEqual(answer["resultType"], "complete")
        self.assertIn("ttlMs", answer)
        answer = self.rpc("tools/list", {"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}})
        self.assertEqual(answer["error"]["code"], -32022)

    def test_errors(self):
        self.assertEqual(json.loads(self.server.handle_line(b"nonsense"))["error"]["code"], -32700)
        self.assertEqual(self.rpc("no/such")["error"]["code"], -32601)
        self.assertIn("error", self.rpc("tools/call", {"name": "no_such", "arguments": {}}))
        self.fails("camera", "Unknown argument", foo=1)
        self.fails("camera", "is not one of", shot_size="huge")
        self.fails("inspect", "No object", objects=["Nope"])
        self.assertIsNone(self.server.handle_line(b'{"jsonrpc":"2.0","method":"notifications/initialized"}'))

    def test_schemas(self):
        tools = self.rpc("tools/list")["result"]["tools"]
        self.assertEqual(len(tools), len({t["name"] for t in tools}))
        for tool in tools:
            with self.subTest(tool["name"]):
                self.assertEqual(tool["inputSchema"]["type"], "object")
                self.assertTrue(tool["description"])
                func = toaster_mcp.common.registry.tools[tool["name"]].func.__code__
                known = set(func.co_varnames[:func.co_argcount + func.co_kwonlyargcount])
                if not func.co_flags & 0x08:  # Without **values the function must know every argument.
                    self.assertLessEqual(set(tool["inputSchema"].get("properties", {})), known)

    def test_resources_and_prompts(self):
        for item in self.rpc("resources/list")["result"]["resources"]:
            self.assertTrue(self.rpc("resources/read", {"uri": item["uri"]})["result"]["contents"][0]["text"])
        text = self.rpc("prompts/get", {"name": "direct_scene", "arguments": {"idea": "rain"}})
        self.assertIn("rain", text["result"]["messages"][0]["content"]["text"])


class SceneTest(ToolTest):
    def test_add_change_delete(self):
        self.ok("add", items=[
            {"shape": s, "name": s} for s in
            ("cube", "sphere", "cylinder", "cone", "plane", "monkey", "empty")] + [{"shape": "text", "text": "Hi"}])
        self.assertEqual(self.ok("scene")["total"], 8)
        self.ok("change", objects=["cube"], location=[1, 2, 3], rotation=[0, 0, 90], scale=[2, 1, 1])
        self.ok("change", objects=["cube"], offset=[0, 0, 1])
        data = self.ok("inspect", objects=["cube"])["objects"][0]
        self.assertEqual(data["location"], [1, 2, 4])
        self.assertAlmostEqual(data["size"][0], 2.0, 4)  # Along its own axes.
        self.ok("change", objects=["cone"], parent="cube")
        self.assertAlmostEqual(bpy.data.objects["cone"].matrix_world.translation.length, 0.0, 5)
        self.ok("change", objects=["cube"], rename="Box", duplicate=False, smooth_angle=30)
        self.ok("delete", objects=["Box", "sphere"])
        self.assertNotIn("Box", bpy.data.objects)

    def test_undo(self):
        self.cube()
        self.ok("change", objects=["Cube"], location=[5, 0, 0])
        self.ok("undo")
        self.assertEqual(bpy.data.objects["Cube"].location.x, 0)
        self.ok("redo")
        self.assertEqual(bpy.data.objects["Cube"].location.x, 5)
        self.ok("undo", steps=2)
        self.assertNotIn("Cube", bpy.data.objects)

    def test_failed_calls_change_nothing(self):
        self.cube()
        self.fails("add", "", items=[{"shape": "cube", "name": "First"}, {"shape": "cube", "parent": "Nope"}])
        self.assertEqual(self.ok("scene")["total"], 1)

    def test_animate(self):
        self.cube()
        self.ok("animate", object="Cube", path="location", interpolation="linear",
                keys=[{"frame": 1, "value": [0, 0, 0]}, {"frame": 11, "value": [10, 0, 0]}])
        self.ok("light_rig", rig="three_point")
        self.ok("animate", object="Key", path="data.energy",
                keys=[{"frame": 1, "value": 0}, {"frame": 11, "value": 100}], interpolation="linear")
        self.ok("animate", path="view_settings.exposure", interpolation="constant",
                keys=[{"frame": 1, "value": 0}, {"frame": 5, "value": 2}])
        bpy.data.objects["Cube"]["glow"] = 0.0
        self.ok("animate", object="Cube", path='["glow"]', interpolation="linear", cycle=True,
                keys=[{"frame": 1, "value": 0.0}, {"frame": 11, "value": 1.0}])
        self.ok("animate", object="Cube", path="hide_render",
                keys=[{"frame": 1, "value": False}, {"frame": 6, "value": True}])
        self.ok("material", name="Lamp", emission_strength=1.0, assign_to=["Cube"])
        self.ok("animate", object="Cube", path='material_slots[0].material.diffuse_color',
                keys=[{"frame": 1, "value": [0, 0, 0, 1]}, {"frame": 11, "value": [1, 1, 1, 1]}])
        bpy.context.scene.frame_set(6)
        self.assertAlmostEqual(bpy.data.objects["Cube"].location.x, 5, 4)
        self.assertAlmostEqual(bpy.data.objects["Key"].data.energy, 50, 3)
        self.assertEqual(bpy.context.scene.view_settings.exposure, 2)
        self.assertTrue(bpy.data.objects["Cube"].hide_render)
        self.assertAlmostEqual(bpy.data.objects["Cube"]["glow"], 0.5, 4)
        self.fails("animate", "no property", object="Cube", path="nothing", keys=[{"frame": 1, "value": 1}])

    def test_material(self):
        self.cube()
        self.ok("add", items=[{"shape": "plane", "name": "Floor"}])
        self.ok("material", name="Paint", base_color=[0.5, 0.1, 0.1], roughness=0.3, coat=1.0, assign_to=["Cube"])
        self.assertEqual(bpy.data.objects["Cube"].material_slots[0].material.name, "Paint")
        image = bpy.data.images.new("map", 8, 8)
        image.filepath_raw = self.path("map.png")
        image.file_format = 'PNG'
        image.save()
        key = next(iter(toaster_mcp.tools_scene._MAPS))
        self.ok("material", name="Tiles", maps={key: self.path("map.png")}, box_size=0.5, assign_to=["Floor"])
        result = self.ok("surface_detail", edge=0.01)
        self.assertEqual(result["detailed"], ["Paint"])
        # Again: replaces the detail instead of piling it up.
        count = len(bpy.data.materials["Paint"].node_tree.nodes)
        self.ok("surface_detail", edge=0.02)
        self.assertEqual(len(bpy.data.materials["Paint"].node_tree.nodes), count)

    def test_files(self):
        self.cube(location=[1, 0, 0])
        self.ok("animate", object="Cube", path="location",
                keys=[{"frame": 1, "value": [1, 0, 0]}, {"frame": 5, "value": [2, 0, 0]}])
        for ext in ("glb", "fbx", "obj", "stl", "usdc", "abc"):
            with self.subTest(ext):
                path = self.path("model." + ext)
                self.ok("export_file", file=path)
                self.assertGreater(os.path.getsize(path), 100)
                self.fails("export_file", "exists", file=path)
                before = self.ok("scene")["total"]
                self.ok("import_file", file=path)
                self.assertGreater(self.ok("scene")["total"], before)
                self.ok("undo")
        self.ok("save_file", file=self.path("scene.blend"))
        self.cube("Later")
        self.fails("open_file", "unsaved", file=self.path("scene.blend"))
        self.ok("open_file", file=self.path("scene.blend"), discard=True)
        self.assertNotIn("Later", bpy.data.objects)

    def test_python(self):
        self.assertIn("4", self.ok("python", code="x = 2\nprint(x * 2)")["printed"])
        self.assertEqual(self.ok("python", code="result = {'x': x}")["result"], {"x": 2})
        self.fails("python", "line 2", code="a = 1\nb = a / 0")


class CinemaTest(ToolTest):
    def corners(self, name):
        """Where the box of an object is in the picture, from 0 to 1."""
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Vector
        scene, obj = bpy.context.scene, bpy.data.objects[name]
        bpy.context.view_layer.update()
        found = [world_to_camera_view(scene, scene.camera, obj.matrix_world @ Vector(c)) for c in obj.bound_box]
        return [min(p.x for p in found), max(p.x for p in found), min(p.y for p in found), max(p.y for p in found)]

    def test_framing(self):
        self.cube(location=[3, 4, 5], scale=[1, 3, 0.5])
        for azimuth, elevation, lens in ((0, 0, 50), (75, 20, 24), (200, -30, 135)):
            self.ok("camera", frame=["Cube"], azimuth=azimuth, elevation=elevation, lens=lens)
            left, right, bottom, top = self.corners("Cube")
            self.assertGreater(min(left, bottom, 1 - right, 1 - top), 0.05)
            self.assertAlmostEqual(max(right - 0.5, 0.5 - left, top - 0.5, 0.5 - bottom), 0.4, 2)
        self.ok("camera", offset=[0.5, 0.0])
        left, right, _bottom, _top = self.corners("Cube")
        self.assertGreater((left + right) / 2, 0.65)

    def test_framing_at_frame(self):
        self.cube()
        self.ok("animate", object="Cube", path="location",
                keys=[{"frame": 1, "value": [0, 0, 0]}, {"frame": 10, "value": [50, 0, 0]}])
        self.assertAlmostEqual(self.ok("camera", frame=["Cube"], at=10)["target"][0], 50, 4)
        self.assertEqual(bpy.context.scene.frame_current, 1)

    def test_moves(self):
        self.cube()
        for move in ("dolly", "truck", "pedestal", "orbit", "crane", "push_through", "dolly_zoom", "static"):
            with self.subTest(move):
                self.ok("camera", frame=["Cube"], azimuth=0, elevation=0, lens=50)
                scene = bpy.context.scene
                self.ok("camera_move", move=move, frames=[1, 20])
                poses = []
                for frame in (1, 20):
                    scene.frame_set(frame)
                    poses.append(scene.camera.matrix_world.translation.copy())
                    if move == "dolly_zoom":
                        left, right, _b, _t = self.corners("Cube")
                        poses[-1].z = right - left
                far = (poses[1] - poses[0]).length
                self.assertTrue(far < 1e-4 if move == "static" else far > 0.1, far)
                if move == "orbit":
                    self.assertAlmostEqual(poses[0].length, poses[1].length, 3)
                scene.frame_set(1)
        self.ok("camera_move", keys=[
            {"frame": 1, "location": [0, -9, 1], "target": [0, 0, 0], "lens": 35},
            {"frame": 20, "location": [3, -9, 1], "target": [0, 0, 0], "lens": 50}], handheld=0.4)
        self.ok("camera_move", follow="Cube", handheld=0.0)

    def test_light_rig(self):
        self.fails("light_rig", "nothing", rig="rim")
        self.cube(scale=[0.01, 0.01, 0.01])
        small = self.ok("light_rig", rig="rembrandt")["lights"]
        self.ok("change", objects=["Cube"], scale=[10, 10, 10])
        large = self.ok("light_rig", rig="rembrandt")["lights"]
        self.assertAlmostEqual(large[0]["watts"] / small[0]["watts"] / 1e6, 1, 2)
        for rig in ("three_point", "rim", "softbox", "neon"):
            self.ok("light_rig", rig=rig)
        self.assertEqual(self.ok("light_rig", rig="none")["lights"], [])
        self.assertFalse(bpy.data.lights)

    def test_world(self):
        self.cube()
        self.ok("world", type="sky", sun_elevation=5, ground=True, haze=0.4, haze_height=3)
        self.ok("world", type="color", color=[0.1, 0.1, 0.1], background=[0, 0, 0])
        image = bpy.data.images.new("sky", 16, 8, float_buffer=True)
        image.filepath_raw, image.file_format = self.path("sky.hdr"), 'HDR'
        image.save()
        self.ok("world", type="hdri", file=self.path("sky.hdr"), rotation=90, ground=False, haze=0)
        self.assertEqual(self.ok("scene")["total"], 1)
        self.fails("world", "needs a file", type="hdri")

    def test_look(self):
        scene = bpy.context.scene
        for preset in toaster_mcp.tools_cinema.LOOKS:
            for view in ("AgX", "Filmic", "ACES 2.0", "Standard"):
                with self.subTest(preset=preset, view=view):
                    self.assertEqual(self.ok("look", preset=preset, view=view)["view"], view)
        self.ok("look", preset="film")
        count = len(bpy.data.node_groups)
        self.ok("look", grain=0.7, aspect=2.0, motion_blur=0)
        self.assertEqual(len(bpy.data.node_groups), count)
        self.assertEqual(scene.render.resolution_y, 160)

    def test_shots(self):
        self.cube()
        self.ok("camera", name="A", frame=["Cube"])
        self.ok("camera", name="B", frame=["Cube"], azimuth=90)
        result = self.ok("shots", shots=[
            {"name": "010", "camera": "A", "frames": 10}, {"name": "020", "camera": "B", "frames": 5}])
        self.assertEqual([(s["start"], s["end"]) for s in result["shots"]], [(1, 10), (11, 15)])
        bpy.context.scene.frame_set(12)
        self.assertEqual(bpy.context.scene.camera.name, "B")
        self.fails("shots", "folder", shots=[{"name": "../x", "camera": "A", "frames": 10}])


class DeviceTest(ToolTest):
    """Picks graphics cards from lists as Cycles gives them. Nothing renders."""

    def cards(self, *cards):
        import _cycles
        listed = [types.SimpleNamespace(
            id=kind + name, name=name, type=kind, meets_driver_requirement=driver, has_execution_optimization=False,
            has_openimagedenoise=True, has_optixdenoiser=False) for kind, name, driver in cards]
        kinds = {c.type for c in listed}
        order = ('CUDA', 'OPTIX', 'HIP', 'METAL', 'ONEAPI')
        for patch in (
                unittest.mock.patch.object(
                    _cycles, "get_device_types", lambda: (*(k in kinds for k in order), False)),
                unittest.mock.patch.object(
                    _cycles, "available_devices", lambda kind: tuple(c for c in listed if c.type in (kind, 'CPU')))):
            patch.start()
            self.addCleanup(patch.stop)
        self.prefs = bpy.context.preferences.addons["cycles"].preferences
        self.prefs.devices.clear()
        self.addCleanup(self.prefs.devices.clear)

    def test_render_process(self):
        from toaster_mcp import render_job
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        self.cards(('CPU', "Processor", True), ('OPTIX', "Card A", True), ('OPTIX', "Card B", False))
        render_job.use_device(scene, 'OPTIX')
        self.assertEqual([d.name for d in self.prefs.devices if d.use], ["Card A"])
        self.assertEqual(scene.cycles.device, 'GPU')
        with self.assertRaises(RuntimeError):
            render_job.use_device(scene, 'CUDA')

    def pick(self, **args):
        self.ok("render_settings", quality="preview", **args)
        return tools_render.current_device(bpy.context.scene), [d.name for d in self.prefs.devices if d.use]

    def test_fastest(self):
        self.cards(('CPU', "Processor", True), ('CUDA', "Card A", True), ('OPTIX', "Card A", True),
                   ('CUDA', "Card B", True), ('OPTIX', "Card B", False))
        self.assertEqual(self.pick(), ('OPTIX', ["Card A"]))
        self.assertEqual(bpy.context.scene.cycles.device, 'GPU')
        self.assertTrue(bpy.context.scene.cycles.denoising_use_gpu)
        self.assertEqual(self.ok("status")["devices"]["available"], ["CPU", "OPTIX: Card A", "CUDA: Card A, Card B"])
        self.assertEqual(self.pick(device="CUDA"), ('CUDA', ["Card A", "Card B"]))
        self.assertEqual(self.pick(device="CPU")[0], 'CPU')

    def test_metal(self):
        self.cards(('CPU', "Processor", True), ('METAL', "Chip", True))
        self.assertEqual(self.pick(), ('METAL', ["Chip"]))

    def test_old_driver(self):
        self.cards(('CPU', "Processor", True), ('OPTIX', "Card", False))
        self.assertEqual(self.pick()[0], 'CPU')


class RenderTest(ToolTest):
    def setUp(self):
        super().setUp()
        self.cube()
        self.ok("material", name="Grey", base_color=[0.5, 0.5, 0.5], assign_to=["Cube"])
        self.ok("camera", frame=["Cube"], azimuth=30)
        self.ok("light_rig", rig="three_point")
        self.ok("render_settings", quality="draft", device="CPU", samples=4)

    def wait(self, job):
        for _ in range(600):
            state = self.ok("jobs", job=job, wait=5)
            if state["state"] != "running":
                return state
            time.sleep(0.1)
        self.fail("The job does not end")

    def test_picture(self):
        before = self.ok("render_settings")
        result = self.ok("render", width=96, quality="scene", file=self.path("a.png"))
        self.assertTrue(self.images[0].startswith(b"\xff\xd8"))
        self.assertEqual(result["size"], [96, 54])
        self.assertTrue(0.02 < result["tones"]["average"] < 0.95)
        self.assertTrue(os.path.exists(self.path("a.png")))
        self.assertEqual(self.ok("render", width=96, quality="scene", crop=[0.25, 0.25, 0.5, 0.75])["size"][0], 96)
        self.assertEqual(self.ok("render_settings"), before)

    def test_contact_sheet(self):
        self.assertEqual(len(self.ok("contact_sheet", frames=[1, 5, 9], width=64)["frames"]), 3)
        self.assertEqual(len(self.images), 1)

    def test_quality(self):
        for quality in ("draft", "preview", "final", "master"):
            self.ok("render_settings", quality=quality, device="CPU")

    def test_film(self):
        self.ok("camera", name="B", frame=["Cube"], azimuth=90)
        self.ok("shots", shots=[
            {"name": "010", "camera": "Camera", "frames": 3}, {"name": "020", "camera": "B", "frames": 2}])
        folder = self.path("film")
        job = self.ok("render_film", folder=folder)
        self.fails("render_film", "still", folder=folder)
        state = self.wait(job["job"])
        self.assertEqual(state["state"], "done", state)
        self.assertEqual(sorted(os.listdir(os.path.join(folder, "010"))),
                         ["010_{:04d}.exr".format(n) for n in (1, 2, 3)])
        if bpy.app.ffmpeg.supported:
            self.assertEqual(state["video_frames"], 5)
            self.assertGreater(os.path.getsize(os.path.join(folder, "film.mp4")), 500)
        # What exists stays, what is missing comes back.
        kept, gone = (os.path.join(folder, "010", "010_{:04d}.exr".format(n)) for n in (1, 2))
        stamp = os.stat(kept).st_mtime_ns
        os.remove(gone)
        job = self.ok("render_film", folder=folder)
        self.assertIn("4 of 5", job["note"])
        self.assertEqual(self.wait(job["job"])["state"], "done")
        self.assertEqual(os.stat(kept).st_mtime_ns, stamp)
        self.assertTrue(os.path.exists(gone))

    def test_film_cancel(self):
        self.ok("render_settings", samples=4096, noise_threshold=0, resolution=[1920, 1080], percentage=100)
        job = self.ok("render_film", folder=self.path("film"), frames=[1, 50], format="png", video=False)
        time.sleep(2)
        self.assertEqual(self.ok("cancel_job", job=job["job"])["state"], "cancelled")

    def test_layers(self):
        job = self.ok("render_film", folder=self.path("film"), frames=[1, 1], format="exr_layers", video=False)
        self.assertEqual(self.wait(job["job"])["state"], "done")
        self.assertFalse(bpy.context.view_layer.use_pass_cryptomatte_object)

    def test_tune(self):
        result = self.ok("render_tune", width=64, reference_samples=64)
        self.assertGreaterEqual(len(result["tried"]), 3)
        kept = result["settings"]["adaptive_threshold"]
        self.assertAlmostEqual(bpy.context.scene.cycles.adaptive_threshold, kept, 5)


class ClothTest(ToolTest):
    def test_other_program(self):
        self.ok("add", items=[{"shape": "plane", "name": "Sheet"}])
        self.ok("export_file", file=self.path("sheet.obj"))
        result = self.ok("cloth_load", file=self.path("sheet.obj"), fabric="silk", replaces=["Sheet"])
        self.assertAlmostEqual(result["objects"][0]["size"][0], bpy.data.objects["Sheet"].dimensions.x, 2)
        self.assertTrue(bpy.data.objects["Sheet"].hide_render)
        self.fails("cloth_load", "one of")


@unittest.skipUnless(os.environ.get("TOASTER_STITCH"), "TOASTER_STITCH is not set")
class StitchTest(ToolTest):
    def simulate(self, **args):
        job = self.ok("cloth_simulate", folder=self.path("c"), settle=0.2, **args)
        while (state := self.ok("jobs", job=job["job"], wait=10))["state"] == "running":
            time.sleep(0.2)
        self.assertEqual(state["state"], "done", state)
        return job

    def points(self, name):
        mesh = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        flat = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", flat)
        return flat.reshape(-1, 3)

    def test_sheet(self):
        self.ok("add", items=[{"shape": "sphere", "name": "Ball", "location": [0, 0, 1], "scale": [0.4, 0.4, 0.4]}])
        self.ok("animate", object="Ball", path="location", keys=[
            {"frame": 5, "value": [0, 0, 1]}, {"frame": 8, "value": [0, 0.05, 1]}])
        sheet = {"name": "Cover", "size": [0.5, 0.5], "location": [0, 0, 1.22], "fabric": "linen", "resolution": 0.04}
        self.fails("cloth_simulate", "force", sheets=[{**sheet, "location": [0, 0, 1.15]}], colliders=["Ball"],
                   frames=[5, 8], folder=self.path("c"))
        job = self.simulate(sheets=[sheet], colliders=["Ball"], frames=[5, 8], fibers=2000)
        self.assertGreater(job["substeps"], 6)
        result = self.ok("cloth_load", job=job["job"])
        self.assertEqual(result["frames"], [5, 8])
        # The cloth lies on the ball in each frame, the right way up, and the fibers stay on the cloth.
        for frame in (5, 8):
            bpy.context.scene.frame_set(frame)
            points = self.points("Cover")
            center = np.array(bpy.data.objects["Ball"].matrix_world.translation)
            away = np.linalg.norm(points - center, axis=1)
            self.assertGreater(away.min(), 0.195)
            self.assertGreater(points[:, 2].max(), 1.19)
            self.assertLess(points[:, 2].max(), 1.24)
            hair = bpy.data.objects["fibre_Cover"].evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            flat = np.empty(len(hair.points) * 3, np.float32)
            hair.attributes["position"].data.foreach_get("vector", flat)
            for tip in flat.reshape(-1, 3)[::50]:
                self.assertLess(np.linalg.norm(points - tip, axis=1).min(), 0.03)
        # Again: the changed material stays, nothing is there twice.
        cover = bpy.data.objects["Cover"]
        cover.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.77
        count = len(bpy.data.objects)
        self.ok("cloth_load", job=job["job"])
        self.assertEqual(len(bpy.data.objects), count)
        mat = bpy.data.objects["Cover"].data.materials[0]
        self.assertAlmostEqual(mat.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value, 0.77, 5)

    def test_still_and_tied(self):
        self.cube("Pole", location=[0, 0, 1], scale=[0.05, 0.05, 1])
        flag = {"name": "Flag", "size": [0.4, 0.3], "location": [0.31, 0, 1.2], "rotation": [90, 0, 0],
                "fabric": "silk", "color": [0.5, 0, 0], "resolution": 0.04, "hold": ["left"], "hold_to": "Pole"}
        job = self.simulate(sheets=[flag], colliders=["Pole"], skin=0.02, frames=[3, 3], name="Banner")
        self.ok("cloth_load", job=job["job"])
        self.assertFalse(bpy.data.objects["Flag"].modifiers)
        self.assertGreater(self.points("Flag")[:, 2].max(), 1.3)
        self.fails("cloth_simulate", "earlier run", sheets=[flag], colliders=["Pole"], name="Banner",
                   folder=self.path("c"))


@unittest.skipUnless(os.environ.get("TOASTER_FEGEFEUER"), "TOASTER_FEGEFEUER is not set")
class FireTest(ToolTest):
    def test_fire(self):
        self.assertIn("campfire", [p["preset"] for p in self.ok("fire_presets")["presets"]])
        self.cube("Log", location=[0, 0, 0.3], scale=[0.5, 0.5, 0.5])
        self.fails("fire_simulate", "unknown", settings={"simulation.nothing": 1}, folder=self.path("f"))
        job = self.ok("fire_simulate", burning=["Log"], frames=[1, 3], preroll=8, resolution=15, folder=self.path("f"))
        while (state := self.ok("jobs", job=job["job"], wait=10))["state"] == "running":
            time.sleep(0.2)
        self.assertEqual(state["state"], "done", state)
        for light in ("volume", "lamp"):
            result = self.ok("fire_load", job=job["job"], light=light)
        self.assertEqual(result["frames"], [1, 3])
        self.assertGreater(bpy.data.objects[result["lamp"]].data.energy, 0)
        self.assertEqual(sum(o.type == 'VOLUME' for o in bpy.context.scene.objects), 1)


@unittest.skipUnless(os.environ.get("TOASTER_MORPH"), "TOASTER_MORPH is not set")
class MorphTest(ToolTest):
    def test_pull(self):
        path = self.path("part.morph")
        box = {"command": "box.corner", "params": {"points": [[0, 0, 0], [40, 20, 0]], "height": 10}}
        lines = [json.dumps({"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {
            "name": name, "arguments": arguments}}) + "\n"
            for n, (name, arguments) in enumerate((("run", box), ("save_document", {"file": path})))]
        subprocess.run([os.environ["TOASTER_MORPH"], "--mcp", "--headless"], input="".join(lines).encode(),
                       stdout=subprocess.DEVNULL, check=True)
        result = self.ok("morph_pull", file=path)
        self.assertEqual((result["added"], result["objects"]), (1, 1))
        size = [b - a for a, b in zip(result["bounds"]["min"], result["bounds"]["max"])]
        self.assertTrue(all(math.isclose(a, b, rel_tol=1e-4) for a, b in zip(size, (0.04, 0.02, 0.01))), size)
        part = next(o for o in bpy.data.objects if o.type == 'MESH')
        self.ok("change", objects=[part.name], offset=[0, 0, 1])
        self.assertEqual(self.ok("morph_pull", file=path)["updated"], 1)
        self.assertAlmostEqual(self.ok("inspect", objects=[part.name])["objects"][0]["location"][2], 1, 4)


@unittest.skipUnless(transport.LIVE_SUPPORTED, "No local sockets here")
class LiveTest(unittest.TestCase):
    def test_socket(self):
        with tempfile.TemporaryDirectory() as folder:
            old = os.environ.get("XDG_RUNTIME_DIR")
            os.environ["XDG_RUNTIME_DIR"] = folder
            live = transport.LiveServer(toaster_mcp.make_server())
            try:
                live.start()
                self.assertEqual(os.stat(live.path).st_mode & 0o777, 0o600)
                self.assertRaises(OSError, transport.LiveServer(live.server).start)
                answers = []

                def client(number):
                    with transport.connect_live() as sock, sock.makefile("rb") as lines:
                        line = json.dumps({"jsonrpc": "2.0", "id": number, "method": "ping"})
                        sock.sendall(line.encode() + b"\n")
                        answers.append(json.loads(lines.readline())["id"])
                        sock.shutdown(socket.SHUT_RDWR)

                threads = [threading.Thread(target=client, args=(n,)) for n in range(4)]
                for thread in threads:
                    thread.start()
                end = time.monotonic() + 10
                while len(answers) < 4 and time.monotonic() < end:
                    live.poll()
                    time.sleep(0.01)
                for thread in threads:
                    thread.join(5)
                self.assertEqual(sorted(answers), [0, 1, 2, 3])
            finally:
                live.stop()
                if old is None:
                    del os.environ["XDG_RUNTIME_DIR"]
                else:
                    os.environ["XDG_RUNTIME_DIR"] = old
            self.assertFalse(os.path.exists(os.path.join(folder, "toaster-mcp.sock")))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    unittest.main(argv=[__file__, *argv])
