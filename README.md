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
2. Hide or remove your plain camera source. The keyer needs exclusive access to the camera.
3. Add a source: **FusionKey (AI green screen)**.
4. Start the keyer:

   ```bash
   fusionkey                       # /dev/video0, 1920x1080 @ 60
   fusionkey --device /dev/video2 --fps 30
   ```

If the keyer stops, the source goes transparent after 2 seconds, and it reconnects on its own when the keyer starts again.

**Tip:** lock your camera's exposure and white balance. Auto exposure changes the screen's colour from frame to frame, and the screen model then has to keep catching up.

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
| `obs-plugin/` | The OBS source (C, about 250 lines), `build.sh`, and a headless test harness |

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

## Licences

RVM (Robust Video Matting, by Peter Lin et al.) is GPL-3.0, and so is this project. The OBS plugin links libobs, which is GPL-2.0-or-later.
