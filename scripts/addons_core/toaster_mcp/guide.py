# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What an assistant should know, sent when it connects.
"""

GUIDE = """\
Toaster is a Blender for film work, driven through these tools. Coordinates: meters, Z up, front is -Y. Angles are \
degrees, colors linear RGB from 0 to 1.

Order of work
1. `status`, then `new_file` for an empty scene that is set up for film, or `open_file`.
2. Bring models: `morph_pull` for exact solids from Morph, `import_file` for everything else, `add` for simple shapes. \
Give surfaces life with `material` and, for clean CAD parts in close-ups, `surface_detail`.
3. `world` for sky, ground and haze. `camera` frames objects by shot size and angle, so there is no need to calculate \
positions. `light_rig` places lights around the subject, seen from the camera: call it after the camera.
4. `render` shows a picture. Look at it, and at the tones it reports, before going on. `crop` shows details.
5. `camera_move` for motion, `animate` for everything else, `shots` for the edit, `contact_sheet` to judge it.
6. `look` for the grade and lens. `render_tune` once per kind of shot: it measures the fastest settings that still \
look right. Then `render_film` and `jobs`.

Fire and smoke: `fire_presets`, `fire_simulate` (runs in the background, objects can be obstacles or burn), `jobs`, \
`fire_load`, then `look` with the view Filmic, because AgX turns bright flames pink. \
Cloth: `cloth_simulate` drapes, hangs and ties sheets over objects, or sews a garment from a Stitch scene, also on \
bodies that move; then `jobs` and `cloth_load`. Tarps, flags, curtains and capes tell scale and wind.

Craft
- One idea per shot. Put the subject on a third with `offset`, leave room in the direction it looks or moves.
- 24 to 35 mm feels close and large, 85 mm and more calm and flat. Low angles make things big, high ones small.
- Light from the side or from behind shows form. Light from the camera kills it. Let parts of the picture be dark.
- Scale is told by haze, small things beside large ones and slow motion of heavy objects.
- Use depth of field where the eye should go. Set it high, f/8 and more, for props and miniatures.
- Handheld 0.2 to 0.4 makes a scene feel seen. Most moves should be slow and end at rest.

`python` covers everything else in bpy. `undo` takes back any change of the scene.
"""


def direct_scene(arguments):
    return (
        "Make a short cinematic sequence in Toaster: {:s}\n\n"
        "Length: about {:s} seconds.\n\n"
        "First write a list of shots, each with its purpose, shot size, lens, camera move and light. Then build the "
        "scene, check one picture of every shot and improve the weakest one, twice. Show the contact sheet before you "
        "render film, tune the render settings on the hardest shot, then render with video."
    ).format(arguments["idea"], arguments.get("seconds") or "12")


def review_shot(arguments):
    return (
        "Render the active camera of the Toaster scene at frame {:s} and judge it like a director of photography: "
        "where the eye goes first, silhouette, depth, light direction and contrast, exposure, horizon, edges of the "
        "frame, and what gives away that it is computer graphics. Name the three changes that help most, make them, "
        "and compare the pictures before and after."
    ).format(arguments.get("frame") or "now")


PROMPTS = {
    "direct_scene": (
        "Direct a scene", "Plans, builds and renders a short sequence",
        [("idea", "What happens", True), ("seconds", "Length, default 12", False)], direct_scene),
    "review_shot": (
        "Review a shot", "Judges the current shot and improves it",
        [("frame", "Default: the current frame", False)], review_shot),
}
