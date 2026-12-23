# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Runs in a process of its own: renders frames and encodes video, so that neither the window nor the assistant waits.

    blender --background --factory-startup --python render_job.py -- JOB_FOLDER
    python render_job.py -- JOB_FOLDER        (with the bpy module)

The folder holds `job.json` with the task. `status.json` tells the progress. A file named `cancel` ends the job
after the current frame. Frames that exist are skipped, so a job that was stopped goes on where it was.
"""

import glob
import json
import os
import re
import sys
import time
import traceback

import bpy

FOLDER = ""  # The folder of the job.


class Status:
    def __init__(self, total):
        self.data = {"state": "running", "pid": os.getpid(), "done": 0, "total": total, "started": time.time()}
        self.write()

    def write(self, **changes):
        self.data.update(changes, updated=time.time())
        path = os.path.join(FOLDER, "status.json")
        with open(path + ".part", "w", encoding="utf-8") as fh:
            json.dump(self.data, fh)
        os.replace(path + ".part", path)


def cancelled():
    return os.path.exists(os.path.join(FOLDER, "cancel"))


def use_device(scene, device):
    """The process starts with factory settings, so it has to be told about the graphics card."""
    if scene.render.engine != 'CYCLES':
        return
    if device == 'CPU':
        scene.cycles.device = 'CPU'
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    cards = {d.id for d in prefs.get_device_list(device) if d.type == device and d.meets_driver_requirement}
    if not cards:
        raise RuntimeError("No {:s} graphics card was found for this render".format(device))
    prefs.compute_device_type = device
    for dev in prefs.devices:
        dev.use = dev.type == device and dev.id in cards
    scene.cycles.device = 'GPU'


EXTENSIONS = {"exr": ".exr", "exr_layers": ".exr", "png": ".png"}


def use_format(scene, kind):
    settings = scene.render.image_settings
    if kind == "exr_layers":
        settings.media_type = 'MULTI_LAYER_IMAGE'
        settings.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        settings.media_type = 'IMAGE'
        settings.file_format = 'OPEN_EXR' if kind == "exr" else 'PNG'
    settings.color_mode = 'RGBA' if scene.render.film_transparent or kind == "exr_layers" else 'RGB'
    settings.color_depth = '16'
    if kind != "png":
        settings.exr_codec = 'ZIP'


def frame_path(clip, frame, kind):
    return os.path.join(clip["folder"], "{:s}_{:04d}{:s}".format(clip["name"], frame, EXTENSIONS[kind]))


def render(task, status):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(FOLDER, "scene.blend"), load_ui=False, use_scripts=False)
    scene = bpy.data.scenes[task["scene"]]
    bpy.context.window.scene = scene
    use_device(scene, task["device"])
    kind = task["format"]
    use_format(scene, kind)
    # Buffers and geometry that do not change stay on the device from frame to frame.
    scene.render.use_persistent_data = True
    scene.render.use_file_extension = True
    done, spent, rendered = 0, 0.0, 0
    for clip in task["clips"]:
        os.makedirs(clip["folder"], exist_ok=True)
        for frame in range(clip["start"], clip["end"] + 1, task["step"]):
            if cancelled():
                return False
            path = frame_path(clip, frame, kind)
            if not os.path.exists(path):
                start = time.perf_counter()
                scene.frame_set(frame)  # Also switches to the camera of the marker.
                if clip.get("camera"):
                    scene.camera = scene.objects[clip["camera"]]
                part = path[:-4] + ".part" + path[-4:]
                scene.render.filepath = part
                bpy.ops.render.render(write_still=True, scene=scene.name)
                os.replace(part, path)  # A file with the final name is always complete.
                spent += time.perf_counter() - start
                rendered += 1
            done += 1
            left = status.data["total"] - done
            status.write(
                done=done, last=path, clip=clip["name"],
                seconds_per_frame=spent / rendered if rendered else 0.0,
                seconds_left=left * spent / rendered if rendered else None,
            )
    return True


CODECS = {
    # Container, codec, 10 bit.
    "h264": ('MPEG4', 'H264', False),
    "h265": ('MPEG4', 'H265', True),
    "av1": ('MPEG4', 'AV1', True),
    "prores": ('QUICKTIME', 'PRORES', True),
}


def sequence_files(pattern):
    """Pictures of one clip, sorted by number. `pattern` is a folder or a glob."""
    files = glob.glob(pattern) if any(c in pattern for c in "*?[") else [
        os.path.join(pattern, f) for f in os.listdir(pattern)]
    files = [f for f in files if f.lower().endswith((".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff"))
             and ".part." not in f]
    return sorted(files, key=lambda f: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", f)])


def encode(task, status):
    scene = bpy.data.scenes.new("Encode")
    bpy.context.window.scene = scene
    render_settings, view = scene.render, task["view"]
    scene.display_settings.display_device = view["display"]
    scene.view_settings.view_transform = view["view_transform"]
    scene.view_settings.look = view["look"]
    scene.view_settings.exposure = view["exposure"]
    scene.view_settings.gamma = view["gamma"]
    strips = scene.sequence_editor_create().strips
    at = 1
    for i, clip in enumerate(task["inputs"]):
        files = clip if isinstance(clip, list) else sequence_files(clip)
        if not files:
            raise RuntimeError("No pictures in {:s}".format(clip))
        strip = strips.new_image("clip {:d}".format(i), files[0], channel=1 + i % 2, frame_start=at, fit_method='FIT')
        for path in files[1:]:
            strip.elements.append(os.path.basename(path))
        if i == 0:
            width, height = strip.elements[0].orig_width, strip.elements[0].orig_height
        at += len(files)
    if task.get("audio"):
        strips.new_sound("audio", task["audio"], channel=3, frame_start=1)
    scene.frame_start, scene.frame_end = 1, at - 1
    # Most players need even sizes.
    render_settings.resolution_x, render_settings.resolution_y = width // 2 * 2, height // 2 * 2
    render_settings.resolution_percentage = 100
    fps = task["fps"]
    render_settings.fps = round(fps)
    render_settings.fps_base = round(fps) / fps
    settings = render_settings.image_settings
    settings.media_type = 'VIDEO'
    settings.file_format = 'FFMPEG'
    container, codec, deep = CODECS[task["codec"]]
    settings.color_mode = 'RGB'
    ffmpeg = render_settings.ffmpeg
    ffmpeg.format, ffmpeg.codec = container, codec
    if deep:
        settings.color_depth = '10'
    if codec == 'PRORES':
        ffmpeg.ffmpeg_prores_profile = 'HQ'
    else:
        ffmpeg.constant_rate_factor = 'CUSTOM'
        ffmpeg.custom_constant_rate_factor = task["quality"]
        ffmpeg.ffmpeg_preset = 'GOOD'
        ffmpeg.gopsize = max(1, round(fps / 2))
    ffmpeg.audio_codec = 'AAC' if task.get("audio") and codec != 'PRORES' else 'PCM' if task.get("audio") else 'NONE'
    render_settings.use_file_extension = False
    render_settings.use_sequencer, render_settings.use_compositing = True, False
    root, ext = os.path.splitext(task["file"])
    render_settings.filepath = root + ".part" + ext
    status.write(encoding=task["file"])
    bpy.ops.render.render(animation=True, scene=scene.name)
    os.replace(render_settings.filepath, task["file"])
    status.write(video=task["file"], video_frames=at - 1)


def main():
    with open(os.path.join(FOLDER, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    status = Status(job.get("total", 0))
    try:
        complete = render(job["render"], status) if "render" in job else True
        if complete and "encode" in job:
            encode(job["encode"], status)
        status.write(state="done" if complete else "cancelled", seconds_left=0)
    except BaseException as ex:
        traceback.print_exc()
        status.write(state="failed", error="{:s}: {!s}".format(type(ex).__name__, ex))
        sys.stdout.flush()
        os._exit(1)


if __name__ == "__main__":
    FOLDER = sys.argv[sys.argv.index("--") + 1]
    main()
