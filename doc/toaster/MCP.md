# MCP server

Toaster has a Model Context Protocol server, made for film work: an assistant can build a scene, light it, move the
camera, judge pictures and render film. It is the add-on `toaster_mcp` in `scripts/addons_core`, written in Python
without dependencies, and it is on by default.

## Connect

For Claude Code:

```sh
claude mcp add toaster -- /path/to/toaster/blender --addons toaster_mcp --command mcp
```

For other clients:

```json
{ "mcpServers": { "toaster": { "command": "/path/to/toaster/blender", "args": ["--addons", "toaster_mcp", "--command", "mcp"] } } }
```

`--addons toaster_mcp` is only needed with preferences from before the add-on. The button in the sidebar of the 3D view
(*MCP*) copies the first command.

| Command | Scene |
| --- | --- |
| `--command mcp` | The open window if there is one, otherwise a new scene without a window |
| `--command mcp --live` | Only the open window |
| `--command mcp --headless` | Always a separate scene |
| `--command mcp scene.blend` | This file, without a window |

In a window every step is an undo step, so you can work at the same time and take back what the assistant did.
A failed call takes back what it did until then.

The window listens on `$XDG_RUNTIME_DIR/toaster-mcp.sock`, on Linux and macOS. On Windows only the mode without a
window works. Both versions of the protocol are served: the stateless one of 2026-07-28 and the ones before it with
`initialize`.

**Security.** Only programs of your own user account can open the socket, and nothing is reachable over a network. A
connected assistant can read and write files and run Python with your rights. Your client asks before it calls a tool,
unless you allow the tool there. The preferences of the add-on turn off the socket or Python.

## Tools

| Tools | Purpose |
| --- | --- |
| `status`, `scene`, `inspect` | Read the scene |
| `add`, `change`, `delete`, `animate`, `material`, `surface_detail` | Build it. `surface_detail` rounds edges in shading and adds wear, for clean CAD parts |
| `camera`, `camera_move`, `shots` | Frame by shot size and angle, move with weight and handheld shake, edit |
| `light_rig`, `world`, `look` | Light measured at the subject, sky and haze, grade and lens |
| `render`, `contact_sheet` | See a picture, with a judgement of its tones, or one from each shot |
| `render_settings`, `render_tune` | Quality presets, and the fastest settings for this scene, measured |
| `render_film`, `make_video`, `jobs`, `cancel_job` | Film in the background. Goes on where it stopped |
| `morph_pull`, `morph_call`, `morph_status` | Models from Morph |
| `fire_presets`, `fire_simulate`, `fire_load` | Fire and smoke from Fegefeuer |
| `cloth_status`, `cloth_simulate`, `cloth_load`, `cloth_call` | Cloth from Stitch |
| `new_file`, `open_file`, `save_file`, `import_file`, `export_file`, `undo`, `redo`, `python` | Files and everything else |

Resources: `toaster://guide` and `toaster://scene`. Prompts: `direct_scene` and `review_shot`.

## Speed and quality

The presets `draft`, `preview`, `final` and `master` set samples, noise threshold, bounces, clamping, denoising and the
way through smoke together. `render_tune` goes further: it renders a reference of your scene, tries settings against it
and keeps the fastest that stay within a target. The differences are in steps of 8 bit, over the picture.

Measured on four CPU cores at 320 x 180. Flicker is the difference between two pictures that only differ in their noise.

| Settings | Studio scene with glass | | | Room lit by a window | | |
| --- | --- | --- | --- | --- | --- | --- |
| | Seconds | Error | Flicker | Seconds | Error | Flicker |
| Defaults of Blender, denoised | 25.0 | 3.5 | 0.7 | 100.0 | 2.0 | 0.5 |
| `master` | 62.8 | 1.1 | 0.9 | 158.7 | 0.7 | 0.6 |
| `final` | 8.2 | 2.9 | 1.2 | 26.6 | 2.0 | 0.8 |
| `preview` | 2.3 | 3.9 | 2.2 | 4.1 | 4.5 | 1.3 |
| `render_tune`, target `clean` | 2.0 | 3.2 | 2.1 | 1.5 | 2.5 | 1.9 |

The picture is small, so take the ratios as a hint and not as a promise. Tuned settings flicker more than the defaults.
For slow shots with large even surfaces, use the target `invisible` or `final`. Clamped light, such as the bright spot
behind glass, is lost in all settings but `master`: `render_tune` does not count it. Graphics cards were not
measured: their selection is tested with made-up lists of cards only. Run `render_tune` on your own machine.

Averaging each frame of a film with its neighbors, moved to the place of the same surface, was tried against flicker and
left out: it took away 8 % at best and added errors in reflections and soft light.

Fire from Fegefeuer took 33 seconds in a test picture at first, and 8.7 with the same look: one closure for the gas, a
lamp that the flames do not shadow, and steps through the smoke instead of the unbiased way (`draft` to `final`).

## Companion programs

The programs are looked up in the preferences of the add-on, then in `TOASTER_MORPH`, `TOASTER_FEGEFEUER` and
`TOASTER_STITCH`, in the `PATH` and in `~/.local/bin`.

### Morph

`morph_pull` reads the model from the open Morph window, or from a `.morph` file, in meters. Call it again after a
change in Morph: parts are matched by their number, and materials, modifiers and movement that were made in Toaster
stay. Instances share one mesh. The parts are in the collection *Morph Model*.

### Fegefeuer

`fire_simulate` runs a preset or a scene file in the background. Objects of the scene can burn or stand in the way,
also while they move. `fire_load` brings the `.vdb` sequence in with a material that follows the light model of
Fegefeuer, and a lamp with the measured power, color and place of the flames in each frame.

Use the *Filmic* view for flames. AgX turns bright orange into pink, Filmic shows them like Fegefeuer does.

### Stitch

`cloth_simulate` runs Stitch in the background. Give it sheets, for tarps, curtains, flags, blankets and table cloths,
or a scene of Stitch for garments that are sewn from patterns. Objects and whole collections of the scene are bodies:
the cloth lies on them, wraps them or is sewn to them, also while they move and deform. `skin` closes a machine of many
parts, such as a model from Morph, into one surface that cloth cannot slip into.

The cloth comes to rest before the first frame. When a body moves, the steps of the solver are made so short that it
moves no more than 1.5 mm in each: cloth tore at 2.8 mm. If it breaks nevertheless, `cloth_load` says at which frame.

`cloth_load` brings in the cloth with thickness, hems and stitches, sewing thread, cords, torn yarns and loose fibers,
and with the woven pictures of the fabric at true size. All of it plays through the timeline with motion blur. Load it
again after a new simulation: changes to the materials stay. It also takes the cloth out of the open Stitch window, and
reads Alembic and USD files of other cloth programs.

## Tests

```sh
blender --background --factory-startup --python tests/python/toaster_mcp_test.py
```

The add-on also works in builds without FFmpeg, which write frames but no video.

Or `ctest -R toaster_mcp` in a build folder. With `TOASTER_MORPH`, `TOASTER_FEGEFEUER` and
`TOASTER_STITCH` set, the real programs are tested too.
