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

| Tab | What it makes | Sources |
|---|---|---|
| **Journey** | A milestone timeline and big-number stat cards, still or animated (milestones appear one by one, numbers count up). Edit the milestones in the tab. | `journey_seed.json`, numbers from the notebook |
| **Clips** | GIF/MP4 from recorded simulator episodes. Single clip with frame-accurate trim, or two runs on the same scene side by side (flipped seeds listed first), or a grid of up to 9 episodes. Camera layouts: row, column, 2×2, big + insets. Header strip removable; outcome badges and labels. | `~/data/learnrl/vla_eval/<run>/videos`, `vla_play/` sessions |
| **Sim renders** | A recorded eval episode re-rendered on the CPU, bit-exact, from a cinematic camera (orbit, front three-quarter, side, top-down, close-up, or the scene's cameras), with the planned action paths in the arm colours. Then exported like a clip. | eval stores, replayed through `vla/play.py`'s replay machinery in the simulator venv |
| **Model & loss** | Nano VLA architecture (still and animated: one policy call, then the next), π0.5 vs nano to scale, five loss-function cards (flow matching as coded, reward, GAE, advantage-conditioned objective, policy gradient vs AWR/CFG), an animated flow-matching toy (MSE averages two modes into the obstacle; flow keeps both), animated training curves. | `vla/model.py`, `train.py`, the checkpoint config, `metrics_nano_bc1.jsonl`, report tabs |
| **Figures** | Any report figure reframed for a phone: drag to crop, card mode (the white figure on a rounded card), 1:1, 4:5 or 16:9, caption prefilled from the report's alt text. Carousels as numbered PNG sets, or a slideshow GIF/MP4. | `~/data/learnrl/reports/*/fig_*.png`, eval contact sheets |
| **Posts** | Draft posts with live counters (X 280, Bluesky 300, Threads 500, LinkedIn 3000), thread splitting, media attached from the Library, and a "posted" flag. Seeded with 14 drafts in the owner's voice; every number traces to a notebook file listed in the post. | `posts_seed.json` |
| **Library** | Every export so far, newest first: download, copy path, copy text, delete. | `~/data/learnrl/studio/exports/` |

## Zooming

Click any preview or export (or its ⤢ button) to open it full screen: scroll or pinch to zoom around the cursor, drag
to pan, double-click for 100% / fit, keys `+ - 0 1` and arrows, Esc to close. Previews also zoom in place with
ctrl/⌘ + scroll or pinch. The viewer swaps in the sharpest version it can get: the export-size render (Journey,
Figures), the full-resolution frame (Sim renders), the original figure (Figures source), and for **Model & loss** an
SVG, so diagram text stays sharp at any zoom. Model & loss also exports SVG, and PNG at 1×, 2× or 3× the width.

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
