# studio: learn-in-public visuals

A local web app that turns this project's work into things you can post: GIFs and MP4s of the robot in the simulator,
architecture and loss-function graphics, reframed report figures, a milestone timeline, and draft post texts.
Everything it makes lands in one Library folder with a JSON sidecar saying where it came from.

```bash
cd ~/code/learnrl/roborl && studio/studio.sh          # first run creates studio/.venv (uv)
# open http://localhost:8791/   (WSL2 forwards localhost to Windows)
```

Set your handle once under **settings**. It goes in the footer of every export, next to the footer text.

## Tabs

<!-- TABS -->

## Where things go

| What | Where |
|---|---|
| Finished exports (GIF / MP4 / PNG + `<name>.json`) | `~/data/learnrl/studio/exports/` |
| Draft posts | `~/data/learnrl/studio/posts.json` (seeded from `studio/posts_seed.json`) |
| Journey milestones and stats | `~/data/learnrl/studio/journey.json` (seeded from `studio/journey_seed.json`) |
| Settings (handle, footer, theme) | `~/data/learnrl/studio/settings.json` |
| Scratch frames and previews (safe to delete) | `~/data/learnrl/studio/work/` |

## Size guide for posting

- **MP4 beats GIF** everywhere that takes video (X, LinkedIn, Bluesky, Threads, Instagram): roughly 10–20× smaller at
  the same quality.
- **GIFs**: X accepts up to 15 MB on the web. Keep them under ~5 MB so they load fast on phones. Every GIF export has
  a "fit under N MB" option. It steps down colours, then frame rate, then size until the file fits, and the export's
  sidecar records what it gave up.
- **Aspect**: 4:5 or 1:1 fill a phone feed; 16:9 suits LinkedIn and X previews. Thin strips (the raw 4-camera eval
  video is 1024×312) look tiny in a feed, so use a 2×2 grid or a single camera.

## How it is built

- `server.py`: a stdlib HTTP server bound to 127.0.0.1. It auto-loads every tab in `tabs/`. A tab that fails to
  import is shown as broken and does not take the app down.
- `common.py`: what all tabs share.
  - `Decor` gives every export the same framing: title, caption, footer, aspect, outcome badge, dark/light theme.
  - GIF / MP4 / PNG encoders. GIFs use one global palette (no flicker); MP4 uses ffmpeg from imageio-ffmpeg.
  - `save_gif_fit`, the export library, and a background job queue.
- `static/core.js`: the app shell and UI helpers (framing form, job progress, export cards). No build step.
- A tab is `tabs/<id>.py` (`TAB`, `ROUTES`) plus `static/tabs/<id>.js` (`Studio.registerTab`). See the
  `server.py` docstring.
- Fonts: Inter (SIL Open Font License, `static/fonts/`). It has the →, π and θ glyphs the visuals need.

GPU rule: nothing here uses the GPU. Sim re-renders run MuJoCo on the CPU (software GL), like `vla/play.py`.
