# FusionKey

A realtime green screen keyer for OBS on Linux. It's built for small or unevenly lit screens and doesn't need perfect lighting.

It combines an AI matte with a classic colour key, and each does the part it's good at:

```
camera ─► RVM (AI matting, full res, GPU) ──► trimap: solid core / edge band / outside
      └─► screen model: the screen's local colour at every pixel,
          filled in from what the AI calls background, tracked over time
      └─► edge band only: colour-difference key against the LOCAL screen colour
          (hair strands, motion blur)
      └─► unmix against the local screen colour + edge-weighted despill
      ─► BGRA with alpha ─► /dev/shm ─► "FusionKey" source in OBS
```

- **The solid core comes from the AI**, so a green-ish shirt never goes see-through.
- **Everything well outside you is removed by the AI**, including bits of wall around a small screen.
- **Edges come from the colour key at full 1080p**, so you get real hair detail rather than an AI blob.
- **The screen model replaces the single key colour.** Dark corners and your own shadow on the screen key the same as the bright centre, and there's no Similarity slider to tune.

## Speed

On an RTX 5090 at 1920×1080, measured on the bundled comparison and live tests:

- **Keyer:** about 4 ms per frame. RVM itself takes 1.8 ms.
- **Live loop:** about 6 ms per frame including camera input and hand-off to OBS.

## Install

```bash
./install.sh
```

This needs `uv`, `ffmpeg`, `gcc`, `git` and the system OBS. You don't need `libobs-dev` or `sudo`: the plugin is compiled against your installed libobs, using headers from the matching OBS release.

The script does three things:
- sets up the Python environment
- downloads the RVM model and checks its SHA-256
- installs the plugin to `~/.config/obs-studio/plugins/fusionkey`

To remove it:

```bash
./install.sh --uninstall
```

## Use

1. Restart OBS so it loads the plugin.
2. Hide or remove other sources that use the same camera. The keyer needs it to itself.
3. Add a source: **FusionKey (AI green screen)**, and pick your camera in its properties.

That's it. The plugin starts the keyer while the source is shown (in preview or program) and stops it a few seconds after it's hidden, which frees the camera for other scenes.
- It restarts the keyer if it crashes, waiting longer after each quick failure.
- If OBS dies, the kernel ends the keyer too.
- The keyer's output goes to `~/.cache/fusionkey/keyer.log`.

**Pass through raw video (keying off)** in the source's properties switches the running keyer to the raw camera image, fully opaque, within a fraction of a second and without reloading the model. Untick it to key again. From the command line the same switch is `fusionkey --passthrough`, or write `passthrough=1` to `/dev/shm/fusionkey.control`.

To run the keyer by hand instead, untick **Start the keyer automatically** and run:

```bash
fusionkey --device /dev/video0
```

**Resolution:** the source's **Resolution** setting picks 1920x1080 at 60 fps or 3840x2160 at 30 fps. For 4K, the keyer asks the camera for NV12, which most capture cards only offer at 30 fps uncompressed, and scales its internal sizes so the look matches 1080p. Measured on an RTX 5090: about 5 ms per frame at 1080p and about 17 ms at 4K. On the command line, use `fusionkey --mode 4k30`.

Frames are shown as soon as they arrive (OBS's async buffering is off), and the keyer logs its own frame-in to frame-out time, about 5.5 ms at 1080p.

## Getting the best key (camera and screen)

These matter more than any setting in the code:

- **Lock exposure and white balance.** Auto exposure changes the screen's colour from frame to frame, and the screen model then has to keep catching up.
- **Use a 1/100–1/200 s shutter** (at 60 fps, 1/120 or faster). Motion blur turns fast hands into a mix of skin and screen that no keyer separates well. The experimental motion-blur options only partly make up for a 1/60 shutter.
- **Make the screen more saturated, light it evenly, and keep camera gain low.** The key signal is how much greener the screen is than everything else. On the development setup, G − max(R,B) on the screen is only 0.13–0.22 of full scale, with sensor noise around 0.005 per frame. That is roughly 2–4% alpha noise before the clip levels hide it. A brighter, cleaner green raises that ceiling more than any code change can.

## Comparing against your current setup

`fusionkey.compare` runs FusionKey and a reproduction of a typical OBS chain side by side over a bright test background. That chain is obs-backgroundremoval's RVM at 320×192 with threshold and mask expansion, followed by OBS's Chroma Key.

```bash
.venv/bin/python -m fusionkey.compare footage/clip.mkv out/clip
```

It writes `side-by-side.mp4`, zoomed head crops and `stats.txt` with the timing for each method.

To try the live path without a camera, loop a clip:

```bash
fusionkey --input footage/clip.mp4
```

## Layout

| Path | What |
|---|---|
| `fusionkey/keyer.py` | The keyer: RVM, trimap, push-pull screen model, local colour key, unmix and despill |
| `fusionkey/live.py` | Camera or clip → keyer → shared memory, with stats every 5 s |
| `fusionkey/shm.py` | Shared-memory writer (protocol in `obs-plugin/fusionkey-shm.h`) |
| `fusionkey/baseline.py` | Reproduction of the obs-backgroundremoval + Chroma Key chain |
| `fusionkey/compare.py` | Side-by-side renders and stats |
| `obs-plugin/` | The OBS source (C): reads frames and manages the keyer process. Also `build.sh` and headless tests (`test_plugin.c`, `test_autostart.c`, `test_passthrough.c`) |

To run the plugin test without OBS, start it and then feed it frames:

```bash
obs-plugin/build/test_plugin fusionkey-test 5 &
fusionkey --input clip.mp4 --name fusionkey-test
```

The harness uses the real libobs, with frame output intercepted.

## Tuning

The knobs live in `Params` in `fusionkey/keyer.py`:

| Param | What it does |
|---|---|
| `core_px` | How far inside your outline the solid core starts |
| `near_px` | How far outside your outline wisps can survive |
| `key_black` / `key_white` | Clip levels of the colour key |
| `spill_px` | How deep inside your outline despill still acts |
| `screen_ema` | How fast the screen model follows lighting changes |
| `keep_objects` | Keep non-green objects in front of the screen, not just people (experimental, off) |
| `edge_lum` / `despill_lum` | Brightness added back after unmixing and after despill. Both default to 0 since 2026-11-30, which removes a pale rim on dark backgrounds; 1 restores the old look |
| `key_denoise` | Temporal smoothing of the key on still pixels. The default of 0.5 halves edge flicker; 0 turns it off |
| `despill_mode`, `key_mode`, `linear`, `pha_solid_on_screen`, `triangulate`, `motion_relax` | Experiments; see the comments in `keyer.py` |

## Limitations

- **NVIDIA GPU only.** It uses PyTorch CUDA and ONNX Runtime's CUDA provider. AMD and Intel aren't wired up.
- **Native OBS on Linux.** `build.sh` links the system libobs, found via `ldconfig` or the usual Debian, Fedora and Arch paths. The **Flatpak** OBS is expected not to work (its sandbox can't see the host keyer or `/dev/shm` the same way); this is untested.
- **The keyer owns the camera.** Other OBS sources can't use the same V4L2 device while the FusionKey source is shown.
- **Tuning isn't in the OBS UI.** The `Params` in `fusionkey/keyer.py` were set on one person, one screen and one camera. Expect to adjust them for yours.
- **People only by default.** Objects in front of the screen (a mug, a mic arm, a prop you hold up) are removed unless they're attached to you. `keep_objects=True` (experimental) keeps them wherever the screen is behind them. As a side effect, the screen's own frame, stands and tape then show.
- **Fast motion.** Motion-blurred hands can keep a green cast and occasionally get blocky holes. See the shutter advice above.

## Related work

No free realtime tool on Linux was found that combines an AI matte with an automatically estimated per-pixel screen colour. The closest:

- **Halsu HybridKeyer:** Windows only, needs a manually captured empty-screen image, no AI matte.
- **Enhanced Hybrid Keyer:** an obs-shaderfilter shader; untested on Linux.
- **obs-advanced-masks "Super Key":** a single global key colour.
- **obs-backgroundremoval:** AI only, with mattes of 320 px or less and no green-screen mode.
- **CorridorKey OBS ports:** excellent quality, but the weights are non-commercial and it doesn't run in realtime.
- **Zapmatte:** offline.

## Evaluating changes

- `python -m fusionkey.harness` scores the keyer against reference mattes. It composites a reference foreground and alpha over the real screen in linear light, adds contact shadow, green spill, sensor noise and optional 4:2:2, then reports:
  - edge-band alpha error
  - foreground colour error
  - rim brightness and leftover green
  - flicker on still frames

  The references are CorridorKey run offline on a few frames of your own screen (put `src4.mkv` and `ck4.mov` in `footage/gt/`). They're a strong model's output, not true ground truth.
- `python -m fusionkey.compare` renders side by side. Test clips are decoded with interpolated chroma (`-sws_flags bicubic+full_chroma_int+accurate_rnd`, after `-i`) and composited the way OBS 32.1 draws an async frame: premultiply in gamma, then blend in linear light.

## Licences

RVM (Robust Video Matting, by Peter Lin et al.) is GPL-3.0, and so is this project. The OBS plugin links libobs, which is GPL-2.0-or-later.
