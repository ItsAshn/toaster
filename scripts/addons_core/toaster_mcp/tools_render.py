# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tools for render settings, pictures, film and for finding the fastest settings that still look right.
"""

import contextlib
import os
import time

import bpy
import numpy as np

from . import common, jobs
from .common import array, choice, flag, get_object, integer, kept, number, text, tool
from .protocol import ToolError

GPU_TYPES = ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI')  # Fastest first.

QUALITY = {
    "draft": dict(
        percentage=50, samples=64, threshold=0.1, bounces=(4, 2, 2, 4, 0), clamp=6.0, blur=1.0,
        prefilter='FAST', denoise='FAST', volume_step=4.0),
    "preview": dict(
        percentage=100, samples=128, threshold=0.05, bounces=(6, 3, 3, 6, 0), clamp=10.0, blur=1.0,
        prefilter='FAST', denoise='BALANCED', volume_step=2.0),
    "final": dict(
        percentage=100, samples=1024, threshold=0.02, bounces=(8, 4, 4, 8, 1), clamp=20.0, blur=0.5,
        prefilter='ACCURATE', denoise='HIGH', volume_step=1.0),
    "master": dict(
        percentage=100, samples=4096, threshold=0.007, bounces=(16, 6, 8, 16, 2), clamp=0.0, blur=0.0,
        prefilter='ACCURATE', denoise='HIGH', volume_step=0.0),
}


# -----------------------------------------------------------------------------
# Devices

def _cycles_preferences():
    addon = bpy.context.preferences.addons.get("cycles")
    return addon.preferences if addon else None


def _gpus():
    """The graphics cards that can render, by type, with their names by identifier."""
    prefs = _cycles_preferences()
    found = {}
    if prefs is not None:
        offered = {t[0] for t in prefs.get_device_types(bpy.context)}
        for kind in GPU_TYPES:
            if kind in offered:
                # The list of Cycles itself: only it knows whether the driver is new enough. This also updates the entries
                # in the preferences, which move in memory as more are added, so none of them is kept here.
                cards = {
                    d.id: d.name for d in prefs.get_device_list(kind)
                    if d.type == kind and d.meets_driver_requirement}
                if cards:
                    found[kind] = cards
    return found


def current_device(scene):
    prefs = _cycles_preferences()
    if prefs is None or scene.cycles.device == 'CPU' or prefs.compute_device_type == 'NONE':
        return 'CPU'
    if not any(d.use and d.type == prefs.compute_device_type for d in prefs.devices):
        return 'CPU'  # Cycles falls back to it without a word.
    return prefs.compute_device_type


def devices():
    return {
        "active": current_device(bpy.context.scene),
        "available": ["CPU"] + ["{:s}: {:s}".format(k, ", ".join(v.values())) for k, v in _gpus().items()],
    }


def use_device(scene, device="auto"):
    """Selects a device type and turns on its cards. Returns what is used."""
    cards = _gpus()
    if device == "auto":
        device = next(iter(cards), 'CPU')
    if device != 'CPU':
        if device not in cards:
            raise ToolError("{:s} is not available here. There is: {:s}".format(device, ", ".join(("CPU", *cards))))
        prefs = _cycles_preferences()
        prefs.compute_device_type = device
        for dev in prefs.devices:
            dev.use = dev.type == device and dev.id in cards[device]
    scene.cycles.device = 'CPU' if device == 'CPU' else 'GPU'
    return device


# -----------------------------------------------------------------------------
# Settings

def _assign(owner, **values):
    """Sets what this build knows. Denoiser settings, for example, are missing without the library."""
    for name, value in values.items():
        try:
            setattr(owner, name, value)
        except (AttributeError, TypeError):
            pass


def apply_quality(scene, quality, device="auto"):
    q = QUALITY[quality]
    scene.render.engine = 'CYCLES'
    device = use_device(scene, device)
    cy = scene.cycles
    total, diffuse, glossy, transmission, volume = q["bounces"]
    _assign(
        cy, samples=q["samples"], use_adaptive_sampling=True, adaptive_threshold=q["threshold"],
        adaptive_min_samples=0, max_bounces=total, diffuse_bounces=diffuse, glossy_bounces=glossy,
        transmission_bounces=transmission, volume_bounces=volume, transparent_max_bounces=max(8, 2 * total),
        sample_clamp_direct=0.0, sample_clamp_indirect=q["clamp"], blur_glossy=q["blur"],
        use_denoising=True, denoiser='OPENIMAGEDENOISE', denoising_input_passes='RGB_ALBEDO_NORMAL',
        denoising_prefilter=q["prefilter"], denoising_quality=q["denoise"], denoising_use_gpu=device != 'CPU',
        use_light_tree=True,
        # Marching in fixed steps is slightly wrong and much faster than the unbiased way.
        volume_biased=q["volume_step"] > 0, volume_step_rate=q["volume_step"] or 1.0,
        # Noise that stands still looks like dirt on the lens.
        use_animated_seed=True,
    )
    scene.render.resolution_percentage = q["percentage"]
    scene.render.use_persistent_data = True


def report(scene):
    cy = scene.cycles
    return {
        "engine": scene.render.engine,
        "device": current_device(scene),
        "samples": cy.samples,
        "noise_threshold": cy.adaptive_threshold if cy.use_adaptive_sampling else None,
        "bounces": {k: getattr(cy, k + "_bounces") for k in ("max", "diffuse", "glossy", "transmission", "volume")},
        "denoise": cy.denoising_quality if cy.use_denoising else None,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage],
        "motion_blur": scene.render.use_motion_blur,
    }


@tool(
    "Render settings",
    "Quality of the scene for everything rendered later. draft: half size, seconds; preview: for checks; final: clean "
    "film frames; master: long, for the last pass. Then change single values, or let render_tune find them.",
    {
        "quality": choice("Preset", QUALITY),
        "device": choice("Default: auto, the fastest", ("auto", "CPU", *GPU_TYPES)),
        "samples": integer("Most samples per pixel", minimum=1, maximum=1 << 24),
        "noise_threshold": number("Pixels stop here. Lower is cleaner and slower", minimum=0, maximum=1),
        "bounces": integer("Most light bounces", minimum=0, maximum=1024),
        "volume_bounces": integer("Bounces in smoke and clouds. 0 is fast, 4 or more makes them bright and soft",
                                  minimum=0, maximum=1024),
        "caustics": flag("Focused light through glass and off metal"),
        "transparent": flag("Leave the background out of the picture"),
        "resolution": array({"type": "integer", "minimum": 4, "maximum": 32768}, "Width and height",
                            minItems=2, maxItems=2),
        "percentage": integer("Size of the picture in percent", minimum=1, maximum=400),
    },
)
def render_settings(
        quality=None, device=None, samples=None, noise_threshold=None, bounces=None, volume_bounces=None,
        caustics=None, transparent=None, resolution=None, percentage=None,
):
    scene = bpy.context.scene
    if quality is not None:
        apply_quality(scene, quality, device or "auto")
    elif device is not None:
        scene.render.engine = 'CYCLES'
        use_device(scene, device)
    cy = scene.cycles
    if samples is not None:
        cy.samples = samples
    if noise_threshold is not None:
        cy.use_adaptive_sampling, cy.adaptive_threshold = noise_threshold > 0, noise_threshold
    if bounces is not None:
        cy.max_bounces = bounces
    if volume_bounces is not None:
        cy.volume_bounces = volume_bounces
        cy.max_bounces = max(cy.max_bounces, volume_bounces)
    if caustics is not None:
        cy.caustics_reflective = cy.caustics_refractive = caustics
    if transparent is not None:
        scene.render.film_transparent = transparent
    if resolution is not None:
        scene.render.resolution_x, scene.render.resolution_y = map(int, resolution)
    if percentage is not None:
        scene.render.resolution_percentage = percentage
    return report(scene)


# -----------------------------------------------------------------------------
# Pictures

_RENDER_ATTRS = ("engine", "filepath", "resolution_x", "resolution_y", "resolution_percentage", "use_file_extension",
                 "use_persistent_data", "use_compositing", "use_sequencer", "use_border")
_FORMAT_ATTRS = ("media_type", "file_format", "color_mode", "color_depth", "quality", "exr_codec")
_CYCLES_ATTRS = (
    "device", "samples", "use_adaptive_sampling", "adaptive_threshold", "adaptive_min_samples", "max_bounces",
    "diffuse_bounces", "glossy_bounces", "transmission_bounces", "volume_bounces", "transparent_max_bounces",
    "sample_clamp_direct", "sample_clamp_indirect", "blur_glossy", "use_denoising", "denoiser",
    "denoising_input_passes", "denoising_prefilter", "denoising_quality", "denoising_use_gpu", "use_light_tree",
    "use_animated_seed", "use_guiding", "caustics_reflective", "caustics_refractive", "seed",
    "volume_biased", "volume_step_rate",
)


@contextlib.contextmanager
def settings_kept(scene):
    settings = scene.render.image_settings
    # The media type decides which formats exist, so it goes back first.
    media = settings.media_type
    known = [a for a in _CYCLES_ATTRS if hasattr(scene.cycles, a)]
    formats = [a for a in _FORMAT_ATTRS if a != "media_type"]
    values = {a: getattr(settings, a) for a in formats}
    with kept((scene.render, _RENDER_ATTRS), (scene.cycles, known), (scene, ("camera",))):
        try:
            yield
        finally:
            settings.media_type = media
            _assign(settings, **values)


def _write(scene, path, kind):
    settings = scene.render.image_settings
    settings.media_type = 'IMAGE'
    settings.file_format = {'.jpg': 'JPEG', '.png': 'PNG', '.exr': 'OPEN_EXR'}[kind]
    settings.color_mode = 'RGBA' if scene.render.film_transparent and kind != ".jpg" else 'RGB'
    if kind == ".jpg":
        settings.quality = 90
    elif kind == ".exr":
        settings.color_depth, settings.exr_codec = '16', 'ZIP'
    scene.render.use_file_extension = False
    scene.render.filepath = path
    start = time.perf_counter()
    bpy.ops.render.render(write_still=True, scene=scene.name)
    return time.perf_counter() - start


def read_pixels(path):
    """Rows from top to bottom, RGB."""
    image = bpy.data.images.load(path, check_existing=False)
    try:
        width, height = image.size
        flat = np.empty(width * height * image.channels, np.float32)
        image.pixels.foreach_get(flat)
        return flat.reshape(height, width, image.channels)[::-1, :, :3]
    finally:
        bpy.data.images.remove(image)


def _judge(pixels):
    """Numbers that a picture hides from a quick look. Pixels are display values."""
    gray = pixels @ np.array((0.2126, 0.7152, 0.0722), np.float32)
    data = {
        "average": float(gray.mean()),
        "black_percent": 100.0 * float((gray < 0.01).mean()),
        "white_percent": 100.0 * float((pixels.min(axis=2) > 0.985).mean()),
    }
    if data["average"] < 0.03:
        data["note"] = "Almost black. Add light or exposure"
    elif data["white_percent"] > 20:
        data["note"] = "Large areas are burnt out. Lower the exposure or the light"
    return data


def _need_camera(scene):
    if scene.camera is None:
        raise ToolError("The scene has no camera. Make one with the camera tool")


@tool(
    "Render a picture",
    "Renders one frame and shows it. Settings of the scene stay as they are. For film use render_film.",
    {
        "frame": integer("Default: the current frame"),
        "camera": text("Default: the active camera"),
        "quality": choice("Default: preview. scene uses the settings of the scene", (*QUALITY, "scene")),
        "width": integer("Width of the picture in pixels, default 1024", minimum=16, maximum=8192),
        "crop": array({"type": "number", "minimum": 0, "maximum": 1},
                      "Only this part, enlarged to the width, to check details: left, top, right, bottom from 0 to 1", minItems=4, maxItems=4),
        "file": text("Also save it here: png, jpg or exr"),
        "overwrite": flag("Replace an existing file"),
    },
    read_only=True, undo=False,
)
def render(frame=None, camera="", quality="preview", width=1024, crop=None, file="", overwrite=False):
    scene = bpy.context.scene
    back = scene.frame_current
    path = common.path_out(file, overwrite) if file else ""
    ext = os.path.splitext(path)[1].lower()
    if path and ext not in {".png", ".jpg", ".exr"}:
        raise ToolError("Pictures are saved as png, jpg or exr")
    with settings_kept(scene), common.scratch_file(".jpg") as shown:
        try:
            if frame is not None:
                scene.frame_set(frame)
            if camera:
                scene.camera = get_object(camera)
            _need_camera(scene)
            if quality != "scene":
                apply_quality(scene, quality, current_device(scene) if scene.cycles.device == 'GPU' else "auto")
            r = scene.render
            left, top, right, bottom = crop or (0, 0, 1, 1)
            if right - left < 0.01 or bottom - top < 0.01:
                raise ToolError("crop needs left < right and top < bottom")
            # The part itself gets the width, to see more than in the whole picture.
            whole = min(round(width / (right - left)), 32768)
            r.resolution_y = max(1, round(r.resolution_y * whole / r.resolution_x))
            r.resolution_x, r.resolution_percentage = whole, 100
            r.use_border = bool(crop)
            if crop:
                with kept((r, ("use_crop_to_border", "border_min_x", "border_max_x", "border_min_y", "border_max_y"))):
                    r.use_crop_to_border = True
                    r.border_min_x, r.border_max_x = left, right
                    r.border_min_y, r.border_max_y = 1 - bottom, 1 - top
                    seconds = _render_twice(scene, shown, path, ext)
            else:
                seconds = _render_twice(scene, shown, path, ext)
            pixels = read_pixels(shown)
            data = {
                "size": [pixels.shape[1], pixels.shape[0]], "seconds": round(seconds, 2),
                "frame": scene.frame_current, "camera": scene.camera.name, "tones": _judge(pixels),
            }
            if path:
                data["file"] = path
            return data, [("image/jpeg", common.encode_file(shown))]
        finally:
            if scene.frame_current != back:
                scene.frame_set(back)


def _render_twice(scene, shown, path, ext):
    """Renders once and writes both files from the same result."""
    seconds = _write(scene, shown, ".jpg")
    if path:
        settings = scene.render.image_settings
        settings.file_format = {'.jpg': 'JPEG', '.png': 'PNG', '.exr': 'OPEN_EXR'}[ext]
        if ext != ".jpg":
            settings.color_mode = 'RGBA' if scene.render.film_transparent else 'RGB'
            settings.color_depth = '16'
        bpy.data.images['Render Result'].save_render(path, scene=scene)
    return seconds


@tool(
    "Contact sheet",
    "One small picture from each shot, or from several frames, in a single sheet. Use it to judge the edit before "
    "rendering film.",
    {
        "frames": array({"type": "integer"}, "Default: the middle of every shot, or 6 frames of the scene",
                        minItems=1, maxItems=36),
        "columns": integer("Default 3", minimum=1, maximum=12),
        "width": integer("Width of one picture, default 480", minimum=64, maximum=1024),
        "quality": choice("Default: draft", QUALITY),
    },
    read_only=True, undo=False,
)
def contact_sheet(frames=None, columns=3, width=480, quality="draft"):
    from .tools_cinema import shot_list
    scene = bpy.context.scene
    names = []
    if frames is None:
        listed = shot_list(scene)
        if listed:
            frames = [(s["start"] + s["end"]) // 2 for s in listed]
            names = [s["name"] for s in listed]
        else:
            frames = sorted({round(f) for f in np.linspace(scene.frame_start, scene.frame_end, 6)})
    _need_camera(scene)
    back, tiles, start = scene.frame_current, [], time.perf_counter()
    with settings_kept(scene), common.scratch_file(".jpg") as shown:
        try:
            apply_quality(scene, quality)
            r = scene.render
            r.resolution_y = max(1, round(r.resolution_y * width / r.resolution_x))
            r.resolution_x, r.resolution_percentage = width, 100
            for frame in frames:
                scene.frame_set(frame)
                _write(scene, shown, ".jpg")
                tiles.append(read_pixels(shown))
        finally:
            scene.frame_set(back)
        height, gap = tiles[0].shape[0], 4
        columns = min(columns, len(tiles))
        rows = -(-len(tiles) // columns)
        sheet = np.full(
            (rows * (height + gap) - gap, columns * (width + gap) - gap, 4), (0.02, 0.02, 0.02, 1.0), np.float32)
        for i, tile in enumerate(tiles):
            y, x = (i // columns) * (height + gap), (i % columns) * (width + gap)
            sheet[y:y + height, x:x + width, :3] = tile
        image = bpy.data.images.new("Contact Sheet", sheet.shape[1], sheet.shape[0])
        try:
            image.pixels.foreach_set(sheet[::-1].ravel())
            image.filepath_raw, image.file_format = shown, 'JPEG'
            image.save()
        finally:
            bpy.data.images.remove(image)
        return {
            "frames": frames, "shots": names, "order": "left to right, top to bottom",
            "seconds": round(time.perf_counter() - start, 1),
        }, [("image/jpeg", common.encode_file(shown))]


# -----------------------------------------------------------------------------
# Tuning

def _display(pixels):
    """Scene light to something like what the eye sees, so that errors in shadows count and highlights do not rule."""
    pixels = np.maximum(pixels, 0.0)
    return (pixels / (1.0 + pixels)) ** (1.0 / 2.2) * 255.0


def difference(a, b):
    """Error in steps of 8 bit: over the picture, and in the worst parts, where a lost highlight or shadow hides."""
    square = ((_display(a) - _display(b)) ** 2).mean(axis=2)
    size = 16
    h, w = square.shape[0] // size * size, square.shape[1] // size * size
    blocks = square[:h, :w].reshape(h // size, size, w // size, size).mean(axis=(1, 3)) if h and w else square
    return float(np.sqrt(square.mean())), float(np.sqrt(np.percentile(blocks, 99)))


TARGETS = {"invisible": 1.0, "clean": 2.0, "fast": 4.0}


def _has_volumes(scene):
    trees = [scene.world.node_tree] if scene.world else []
    for obj in scene.objects:
        if obj.type == 'VOLUME':
            return True
        trees += [slot.material.node_tree for slot in obj.material_slots if slot.material]
    return any(
        node.inputs["Volume"].is_linked for tree in trees if tree for node in tree.nodes
        if node.bl_idname in {"ShaderNodeOutputMaterial", "ShaderNodeOutputWorld"})


@tool(
    "Find the fastest settings",
    "Measures on this scene and this machine which settings reach a quality at the least time, and applies them. "
    "Renders a long reference first, then tries noise thresholds, bounces, sampling and denoising against it. Takes "
    "a few minutes and saves them on every frame of a film. Use a typical frame, or the hardest one.",
    {
        "target": choice("Allowed difference to the reference. invisible: about 1 step of 8 bit; clean: 2, the "
                         "default; fast: 4", TARGETS),
        "frame": integer("Default: the current frame"),
        "width": integer("Width of the test pictures, default 640", minimum=64, maximum=4096),
        "reference_samples": integer("Default 2048", minimum=64, maximum=65536),
        "apply": flag("Keep the best settings, default true"),
    },
)
def render_tune(target="clean", frame=None, width=640, reference_samples=2048, apply=True):
    scene = bpy.context.scene
    _need_camera(scene)
    limit, back = TARGETS[target], scene.frame_current
    if scene.render.engine != 'CYCLES':
        apply_quality(scene, "final")
    cy, r = scene.cycles, scene.render
    tried, best = [], {}
    with settings_kept(scene), common.scratch_file(".exr") as path:
        try:
            if frame is not None:
                scene.frame_set(frame)
            r.resolution_y = max(1, round(r.resolution_y * width / r.resolution_x))
            r.resolution_x, r.resolution_percentage = width, 100
            r.use_compositing = r.use_border = False  # Grain would count as noise.
            r.use_persistent_data = True

            def measure(label, reference, **values):
                before = {k: getattr(cy, k) for k in values}
                _assign(cy, **values)
                seconds = _write(scene, path, ".exr")
                pixels = read_pixels(path)
                entry = {"try": label, "seconds": round(seconds, 2)}
                if reference is not None:
                    whole, worst = difference(pixels, reference)
                    # A small spot may be worse than the whole, but not by much.
                    entry["error"] = round(max(whole, worst / 3.0), 2)
                    tried.append(entry)
                return entry, pixels, before

            base = {
                "samples": cy.samples, "adaptive_threshold": cy.adaptive_threshold, "use_adaptive_sampling": True,
                "denoising_quality": cy.denoising_quality, "denoising_prefilter": cy.denoising_prefilter,
            }
            if hasattr(cy, "volume_biased"):
                base.update(volume_biased=cy.volume_biased, volume_step_rate=cy.volume_step_rate)
            bounces = {k: getattr(cy, k + "_bounces") for k in ("max", "diffuse", "glossy", "transmission", "volume")}
            _entry, reference, _old = measure(
                "reference", None, samples=reference_samples, adaptive_threshold=0.002, use_adaptive_sampling=True,
                use_denoising=True, denoising_quality='HIGH', denoising_prefilter='ACCURATE', seed=cy.seed + 1,
                volume_biased=False)
            reference_seconds = _entry["seconds"]
            cy.seed -= 1
            start, _pixels, _old = measure("before", reference, use_denoising=True, **base)

            # Clamping and blurred reflections stay as they are, in the reference too: this is about noise.
            # From coarse to fine: the first that is good enough is the fastest.
            chosen, stalls = None, 0
            for threshold in (0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005):
                values = {"adaptive_threshold": threshold, "samples": max(256, min(4096, int(16 / threshold)))}
                entry, _pixels, _old = measure("noise {:g}".format(threshold), reference, **values)
                # Where more samples hardly help, the rest is no noise, and they would only cost time.
                if chosen is not None and entry["error"] > 0.9 * chosen["error"]:
                    stalls += 1
                    if stalls == 2 and chosen["error"] <= 1.1 * start["error"]:
                        break
                    continue
                chosen, best, stalls = entry, values, 0
                if entry["error"] <= limit:
                    break
            if start["error"] <= limit < chosen["error"]:
                chosen, best = start, {k: base[k] for k in ("adaptive_threshold", "samples")}
            _assign(cy, **best)

            def attempt(label, **values):
                nonlocal chosen
                if not values or all(getattr(cy, k, None) == v for k, v in values.items()):
                    return
                entry, _pixels, old = measure(label, reference, **values)
                # Keep what is clearly faster and still good, or clearly better at the same time.
                good = entry["error"] <= max(limit, chosen["error"])
                if good and entry["seconds"] < 0.95 * chosen["seconds"]:
                    entry["kept"] = True
                    chosen = entry
                    best.update(values)
                else:
                    _assign(cy, **old)

            few = {"max": 4, "diffuse": 2, "glossy": 2, "transmission": 4, "volume": 0}
            some = {"max": 6, "diffuse": 3, "glossy": 3, "transmission": 6, "volume": 0}
            for label, wanted in (("few bounces", few), ("some bounces", some)):
                attempt(label, **{k + "_bounces": min(v, bounces[k]) for k, v in wanted.items()})
                if "max_bounces" in best:
                    break
            if hasattr(cy, "volume_biased") and _has_volumes(scene):
                for rate in (4.0, 2.0, 1.0):
                    attempt("smoke steps {:g}".format(rate), volume_biased=True, volume_step_rate=rate)
                    if best.get("volume_step_rate") == rate:
                        break
            attempt("no caustics", caustics_reflective=False, caustics_refractive=False)
            attempt("light tree off" if cy.use_light_tree else "light tree on", use_light_tree=not cy.use_light_tree)
            if cy.device == 'CPU' and hasattr(cy, "use_guiding"):
                attempt("path guiding off" if cy.use_guiding else "path guiding on", use_guiding=not cy.use_guiding)
            if current_device(scene) == 'OPTIX':
                attempt("OptiX denoiser", denoiser='OPTIX')
            attempt("fast denoise", denoising_quality='FAST', denoising_prefilter='FAST')

            # Two pictures that only differ in their noise show how much film would flicker.
            _assign(cy, **best)
            _entry, one, _old = measure("", None)
            _entry, two, _old = measure("", None, seed=cy.seed + 2)
            flicker = round(difference(one, two)[0], 2)
        finally:
            scene.frame_set(back)
    reached = chosen["error"] <= limit
    if apply:
        _assign(cy, use_adaptive_sampling=True, use_denoising=True, **best)
    full = scene.render.resolution_x * scene.render.resolution_y * (scene.render.resolution_percentage / 100.0) ** 2
    tested = reference.shape[0] * reference.shape[1]
    return {
        "reached": reached,
        "limit": limit,
        "best": chosen,
        "before": start,
        "flicker": flicker,
        "speedup": round(start["seconds"] / max(chosen["seconds"], 1e-3), 2),
        "settings": best,
        "applied": apply,
        "tried": tried,
        "reference_seconds": reference_seconds,
        "estimate_seconds_per_frame": round(chosen["seconds"] * full / tested, 1),
        "note": "Times include the setup of the scene, which does not grow with the picture, so the estimate for the "
                "full size is on the high side" if full > tested else "",
    }


# -----------------------------------------------------------------------------
# Film

_VIDEO = {
    "codec": choice("h264 plays everywhere, default; h265 and av1 are smaller with 10 bit; prores for editing",
                    ("h264", "h265", "av1", "prores")),
    "crf": integer("Compression, 0 best to 51 worst, default 17. Not for prores", minimum=0, maximum=51),
    "audio": text("Sound file, from the first frame on"),
}


def _view(scene):
    view = scene.view_settings
    return {
        "display": scene.display_settings.display_device, "view_transform": view.view_transform, "look": view.look,
        "exposure": view.exposure, "gamma": view.gamma,
    }


def _video_task(scene, inputs, path, codec, crf, audio, fps=None):
    wanted = ".mov" if codec == "prores" else ".mp4"
    if os.path.splitext(path)[1].lower() != wanted:
        path = os.path.splitext(path)[0] + wanted
    return {
        "inputs": inputs, "file": path, "codec": codec, "quality": crf, "view": _view(scene),
        "fps": fps or scene.render.fps / scene.render.fps_base,
        "audio": common.path_in(audio) if audio else "",
    }


@tool(
    "Render film",
    "Renders shots or a frame range in the background and returns a job. Works on a copy of the scene, so you can go "
    "on editing. Frames that exist are kept, so the same call again goes on after a stop: to render changes, use a "
    "new folder or set again. Follow it with jobs.",
    {
        "folder": text("Where the frames go. Default: renders beside the file"),
        "shots": array({"type": "string"}, "Names from the shots tool. Default: all, or the frame range"),
        "frames": array({"type": "integer"}, "First and last frame, instead of shots", minItems=2, maxItems=2),
        "step": integer("Every nth frame, for a quick look at the motion", minimum=1),
        "quality": choice("Default: scene, the settings of the scene", (*QUALITY, "scene")),
        "format": choice("exr: 16 bit float, for grading, default; exr_layers: with all passes for compositing; "
                         "png: finished 16 bit pictures", ("exr", "exr_layers", "png")),
        "again": flag("Delete the frames of these shots first"),
        "video": flag("Join the shots to one video at the end, default true"),
        **_VIDEO,
    },
    destructive=True, undo=False,
)
def render_film(
        folder="", shots=None, frames=None, step=1, quality="scene", format="exr", again=False, video=True,
        codec="h264", crf=17, audio="",
):
    from .tools_cinema import shot_list
    scene = bpy.context.scene
    if shots and frames:
        raise ToolError("Give either shots or frames")
    base = common.path_in(folder, exists=False) if folder else common.work_folder("renders")
    listed = [] if frames else shot_list(scene)
    if shots:
        known = {s["name"]: s for s in listed}
        for name in shots:
            if name not in known:
                raise ToolError("No shot \"{:s}\". There are: {:s}".format(name, ", ".join(known) or "none"))
        listed = [known[name] for name in shots]
    clips = [{**s, "folder": os.path.join(base, s["name"])} for s in listed]
    if not clips:
        _need_camera(scene)
        first, last = frames or (scene.frame_start, scene.frame_end)
        if last < first:
            raise ToolError("The last frame comes before the first one")
        name = bpy.path.clean_name(scene.name)
        clips = [{"name": name, "camera": None, "start": first, "end": last, "folder": os.path.join(base, name)}]

    folders = {c["folder"] for c in clips}
    if (busy := next((j for j in jobs.running() if folders & set(j.info.get("frames", ()))), None)) is not None:
        raise ToolError("{:s} is still rendering into this folder. Wait for it or cancel it".format(busy.ident))
    notes = []
    if video and not bpy.app.ffmpeg.supported:
        video = False
        notes.append("This build has no FFmpeg, so there will be frames but no video")
    if format == "exr_layers" and video:
        raise ToolError("Video cannot be made from layered files. Set video to false")
    task_folder = jobs.new_folder("film")
    with settings_kept(scene):
        if quality != "scene":
            apply_quality(scene, quality)
        layer = bpy.context.view_layer
        attrs = ("use_pass_z", "use_pass_normal", "use_pass_vector", "use_pass_cryptomatte_object",
                 "use_pass_cryptomatte_material", "use_pass_diffuse_color", "use_pass_emit")
        with kept((layer, attrs)):
            if format == "exr_layers":
                for attr in attrs:
                    # Motion vectors and rendered blur exclude each other.
                    setattr(layer, attr, attr != "use_pass_vector" or not scene.render.use_motion_blur)
            settings = report(scene)
            device = current_device(scene)
            bpy.ops.wm.save_as_mainfile(
                filepath=os.path.join(task_folder, "scene.blend"), copy=True, compress=False)
    ext = ".png" if format == "png" else ".exr"
    # By name: the folders may hold frames of longer shots from before.
    pictures = [[os.path.join(c["folder"], "{:s}_{:04d}{:s}".format(c["name"], f, ext))
                 for f in range(c["start"], c["end"] + 1, step)] for c in clips]
    paths = [path for clip in pictures for path in clip]
    if again:
        for path in filter(os.path.exists, paths):
            os.remove(path)
    total = len(paths)
    present = sum(map(os.path.exists, paths))
    task = {
        "total": total,
        "render": {"scene": scene.name, "device": device, "format": format, "clips": clips, "step": step},
    }
    info = {"frames": [c["folder"] for c in clips]}
    if video:
        fps = scene.render.fps / scene.render.fps_base / step
        task["encode"] = _video_task(
            scene, pictures, os.path.join(base, "film.mp4"), codec, crf, audio, fps)
    job = jobs.start_script("film", task_folder, task, info)
    data = {**job.status(), "total": total, "settings": settings}
    if present:
        notes.append("{:d} of {:d} frames exist already and are kept. If the scene changed since then, cancel and "
                     "start with again set to true".format(present, total))
    if notes:
        data["note"] = ". ".join(notes)
    return data


@tool(
    "Make a video",
    "Joins picture sequences to one video in the background, with the color view of the scene. Returns a job.",
    {
        "clips": array({"type": "string"}, "Folders or patterns such as /shots/010/*.exr, in order", minItems=1),
        "file": text("Video file"),
        "fps": number("Default: from the scene", minimum=1, maximum=240),
        "overwrite": flag("Replace an existing file"),
        **_VIDEO,
    },
    ("clips", "file"),
    destructive=True, undo=False,
)
def make_video(clips, file, fps=None, overwrite=False, codec="h264", crf=17, audio=""):
    if not bpy.app.ffmpeg.supported:
        raise ToolError("This build has no FFmpeg")
    inputs = [common.path_in(c, exists=not any(x in c for x in "*?[")) for c in clips]
    task = _video_task(
        bpy.context.scene, inputs, common.path_in(file, exists=False), codec, crf, audio, fps)
    common.path_out(task["file"], overwrite)
    job = jobs.start_script("video", jobs.new_folder("video"), {"encode": task}, {"video": task["file"]})
    return job.status()
