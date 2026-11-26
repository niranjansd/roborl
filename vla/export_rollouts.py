"""Videos and contact sheets of recorded RoboEval rollouts (CPU only).

Reads the rbe stores that RoboEvalSolution's scripts/rollout.py --record writes (<run>/stores/w<k>/: meta.json,
episodes.json, images/<cam>.bin + <cam>.offsets.npy; format in its src/roboeval_solution/data/store.py) and writes:

  <out>/<Task>/<Task>_seed<seed>_<success|fail>.mp4   one per episode: the cameras tiled side by side, under a caption
                                                      (task, seed, outcome, step / time); 20 fps = real time; the last
                                                      frame is held for 1 s. H.264 via ffmpeg (imageio-ffmpeg's or the
                                                      system's); GIF (every 2nd frame, half size) if there is no ffmpeg.
  <out>/contact_<Task>.png                            per task: 6 frames across time for up to 3 episodes (failures
                                                      and successes mixed), one camera, 1600 px wide, text >= 12 pt.
  <out>/index.csv                                     every exported episode and its files.

    python -I vla/export_rollouts.py <run dir | stores dir | store dir> --out <dir> [--workers 4] \
        [--cameras head front left_wrist right_wrist] [--sheet-camera head] [--tasks LiftPot ...] [--no-videos]

Needs numpy, Pillow, matplotlib and (for MP4) imageio-ffmpeg or an ffmpeg on PATH. Run from anywhere; it imports
nothing from roborl or RoboEvalSolution. On Anyscale it runs at the end of anyscale/jobs/eval_vla.sh, submitted from
the roborl root with (dry run without --submit):

    .venv/bin/python anyscale/submit.py vla-eval --instance g6.xlarge --hours 2 \
        --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
        -- bash anyscale/jobs/eval_vla.sh <s3 ckpt uri> <run name> <episodes per task>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 20
TASK_ORDER = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
              "PickSingleBookFromTable", "RotateValve")  # RoboEvalSolution data/tasks.py order
DEFAULT_CAMS = ("head", "front", "left_wrist", "right_wrist")
GREEN, RED, INK, INK2 = (0, 138, 23), (236, 70, 71), (25, 25, 25), (102, 102, 102)


# ── store reading (rbe_store_v1, read-only) ──────────────────────────────────
class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        if self.meta.get("format") != "rbe_store_v1":
            raise ValueError(f"{root}: not an rbe_store_v1 store")
        self.episodes = json.loads((self.root / "episodes.json").read_text())
        self.cameras = list(self.meta["cameras"])
        self._mm, self._off = {}, {}

    def jpeg(self, cam: str, frame: int) -> bytes:
        if cam not in self._mm:
            self._off[cam] = np.load(self.root / "images" / f"{cam}.offsets.npy")
            self._mm[cam] = np.memmap(self.root / "images" / f"{cam}.bin", dtype=np.uint8, mode="r")
        o = self._off[cam]
        return bytes(self._mm[cam][o[frame]: o[frame + 1]])

    def image(self, cam: str, frame: int) -> Image.Image:
        return Image.open(io.BytesIO(self.jpeg(cam, frame))).convert("RGB")


def find_stores(path: Path) -> list[Path]:
    path = Path(path)
    if (path / "meta.json").exists():
        return [path]
    base = path / "stores" if (path / "stores").is_dir() else path
    return sorted(p.parent for p in base.glob("*/meta.json"))


def episodes_of(stores: list[Path]) -> list[dict]:
    """Every recorded episode: its store, frame range and episode info, in task order then seed."""
    out = []
    for root in stores:
        for ep in Store(root).episodes:
            out.append({**ep, "_store": str(root)})
    order = {t: i for i, t in enumerate(TASK_ORDER)}
    out.sort(key=lambda e: (order.get(e["family"], 99), e["family"], int(e["seed"]), int(e.get("repeat", 0))))
    return out


# ── drawing ───────────────────────────────────────────────────────────────────
def font(px: int, bold: bool = False):
    """DejaVu Sans (matplotlib ships it) at `px` pixels, else Pillow's default font."""
    try:
        from matplotlib import font_manager

        return ImageFont.truetype(font_manager.findfont(f"DejaVu Sans{':bold' if bold else ''}"), px)
    except Exception:  # noqa: BLE001
        try:
            return ImageFont.load_default(size=px)
        except TypeError:  # Pillow < 10.1
            return ImageFont.load_default()


def outcome(ep: dict) -> tuple[str, tuple]:
    if ep.get("success"):
        return "SUCCESS", GREEN
    return f"FAIL ({ep.get('termination', '?')})", RED


def stem(ep: dict) -> str:
    rep = int(ep.get("repeat", 0) or 0)
    return f"{ep['family']}_seed{ep['seed']}{f'_r{rep}' if rep else ''}_{'success' if ep.get('success') else 'fail'}"


class Captioner:
    BAR = 56

    def __init__(self, cams: list[str], tile: int):
        self.cams, self.tile = cams, tile
        self.f_big, self.f_small, self.f_cam = font(22, bold=True), font(20), font(15)

    def frame(self, store: Store, ep: dict, i: int) -> Image.Image:
        n, t0 = int(ep["length"]), int(ep.get("t0", 0) or 0)
        steps = int(ep.get("steps", n))
        W = self.tile * len(self.cams)
        im = Image.new("RGB", (W, self.BAR + self.tile), (255, 255, 255))
        for k, cam in enumerate(self.cams):
            tile = store.image(cam, int(ep["start"]) + i)
            if tile.size != (self.tile, self.tile):
                tile = tile.resize((self.tile, self.tile), Image.BILINEAR)
            im.paste(tile, (k * self.tile, self.BAR))
        d = ImageDraw.Draw(im)
        for k, cam in enumerate(self.cams):  # camera label on a dark chip
            x, y = k * self.tile + 6, self.BAR + 6
            box = d.textbbox((x, y), cam, font=self.f_cam)
            d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
            d.text((x, y), cam, font=self.f_cam, fill=(255, 255, 255))
        word, color = outcome(ep)
        title = f"{ep['family']}   seed {ep['seed']}"
        d.text((12, 16), title, font=self.f_big, fill=INK)
        x = 12 + d.textlength(title + "   ", font=self.f_big)
        d.text((x, 16), word, font=self.f_big, fill=color)
        step = t0 + i + 1
        right = f"step {step}/{steps}   t = {step / FPS:5.2f} s"
        d.text((W - 12 - d.textlength(right, font=self.f_small), 18), right, font=self.f_small, fill=INK2)
        d.line((0, self.BAR - 1, W, self.BAR - 1), fill=(210, 210, 210), width=2)
        return im


def ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def write_video(frames, size: tuple[int, int], path: Path, ffmpeg: str | None) -> Path:
    """frames: iterator of PIL images of `size`. MP4 (H.264, yuv420p, faststart) with ffmpeg, else GIF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg:
        out = path.with_suffix(".mp4")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
               "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(out)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for im in frames:
                p.stdin.write(np.asarray(im, np.uint8).tobytes())
            p.stdin.close()
        except BrokenPipeError:
            pass
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {out}: {p.stderr.read().decode()[-500:]}")
        return out
    out = path.with_suffix(".gif")
    small = [im.resize((im.width // 2, im.height // 2), Image.BILINEAR) for k, im in enumerate(frames) if k % 2 == 0]
    small[0].save(out, save_all=True, append_images=small[1:], duration=1000 * 2 // FPS, loop=0, optimize=True)
    return out


def video_job(args) -> dict:
    ep, cams, out_dir, ffmpeg = args
    store = Store(Path(ep["_store"]))
    tile = store.image(cams[0], int(ep["start"])).size[0]
    cap = Captioner(cams, tile)
    n = int(ep["length"])

    def frames():
        last = None
        for i in range(n):
            last = cap.frame(store, ep, i)
            yield last
        for _ in range(FPS):  # hold the final frame 1 s
            yield last

    size = (tile * len(cams), Captioner.BAR + tile)
    path = write_video(frames(), size, Path(out_dir) / ep["family"] / stem(ep), ffmpeg)
    return {"family": ep["family"], "seed": ep["seed"], "success": bool(ep.get("success")),
            "termination": ep.get("termination"), "steps": ep.get("steps", n), "frames": n, "video": str(path)}


# ── contact sheets ────────────────────────────────────────────────────────────
def pick(eps: list[dict], k: int) -> list[dict]:
    """Up to k episodes: about half failures (the interesting ones), the rest successes, by seed."""
    fail = [e for e in eps if not e.get("success")]
    ok = [e for e in eps if e.get("success")]
    nf = min(len(fail), max(k - len(ok), (k + 1) // 2))
    chosen = fail[:nf] + ok[: k - nf]
    return sorted(chosen, key=lambda e: int(e["seed"]))


def contact_sheet(task: str, eps: list[dict], all_eps: list[dict], cam: str, n_cols: int, k: int, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = pick(eps, k)
    rows = len(chosen)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    # explicit layout (no tight bbox, which shrinks equal-aspect images): 16 in x 100 dpi = 1600 px wide
    W, side, gap, label, top, bottom = 16.0, 0.12, 0.05, 0.42, 0.62, 0.08
    w = (W - 2 * side - (n_cols - 1) * gap) / n_cols  # square image cells
    H = top + rows * (label + w) + bottom
    fig, axes = plt.subplots(rows, n_cols, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=side / W, right=1 - side / W, top=1 - (top + label) / H, bottom=bottom / H,
                        wspace=gap / w, hspace=label / w)
    for r, ep in enumerate(chosen):
        store = Store(Path(ep["_store"]))
        c = cam if cam in store.cameras else store.cameras[0]
        n, t0 = int(ep["length"]), int(ep.get("t0", 0) or 0)
        idx = np.unique(np.linspace(0, n - 1, n_cols).round().astype(int))
        word, color = outcome(ep)
        for j in range(n_cols):
            ax = axes[r, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j >= len(idx):
                continue
            ax.imshow(store.image(c, int(ep["start"]) + int(idx[j])))
            ax.text(0.03, 0.04, f"t = {(t0 + idx[j] + 1) / FPS:.1f} s", transform=ax.transAxes, fontsize=12,
                    color="white", va="bottom", ha="left",
                    bbox={"facecolor": "black", "alpha": 0.6, "pad": 2.5, "edgecolor": "none"})
        axes[r, 0].text(0.0, 1.03, f"seed {ep['seed']}  ·  {word}  ·  {ep.get('steps', n)} steps",
                        transform=axes[r, 0].transAxes, fontsize=14, fontweight="bold",
                        color=tuple(v / 255 for v in color), va="bottom", ha="left")
    n_ok = sum(bool(e.get("success")) for e in all_eps)
    fig.text(side / W, 1 - 0.14 / H, f"{task}: {n_ok}/{len(all_eps)} episodes successful", fontsize=17,
             fontweight="bold", ha="left", va="top")
    fig.text(1 - side / W, 1 - 0.17 / H, f"{cam} camera · {rows} episode(s) shown", fontsize=13, color="#666666",
             ha="right", va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="rollout run dir (with stores/), a stores dir, or one store dir")
    p.add_argument("--out", required=True)
    p.add_argument("--cameras", nargs="+", default=None,
                   help=f"video tiles, left to right (default: those of {DEFAULT_CAMS} the store has, else all)")
    p.add_argument("--sheet-camera", default="head")
    p.add_argument("--sheet-frames", type=int, default=6)
    p.add_argument("--sheet-episodes", type=int, default=3)
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--max-videos-per-task", type=int, default=0, help="0 = every episode")
    p.add_argument("--no-videos", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = p.parse_args()

    stores = find_stores(Path(a.run))
    if not stores:
        sys.exit(f"no rbe stores under {a.run}")
    eps = episodes_of(stores)
    if a.tasks:
        eps = [e for e in eps if e["family"] in a.tasks]
    if not eps:
        sys.exit("no episodes to export")
    have = Store(stores[0]).cameras
    cams = a.cameras or [c for c in DEFAULT_CAMS if c in have] or have
    for root in stores:
        missing = [c for c in cams if c not in Store(root).cameras]
        if missing:
            sys.exit(f"{root} has no camera(s) {missing} (has {Store(root).cameras})")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = list(dict.fromkeys(e["family"] for e in eps))
    print(f"{len(eps)} episodes in {len(stores)} store(s), tasks {tasks}, cameras {cams}", flush=True)

    rows = []
    if not a.no_videos:
        ffmpeg = ffmpeg_exe()
        print(f"video: {'H.264 MP4 via ' + ffmpeg if ffmpeg else 'GIF (no ffmpeg found)'}", flush=True)
        jobs = []
        for t in tasks:
            te = [e for e in eps if e["family"] == t]
            jobs += [(e, cams, str(out), ffmpeg) for e in (te[: a.max_videos_per_task] if a.max_videos_per_task else te)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, r in enumerate(ex.map(video_job, jobs), 1):
                rows.append(r)
                print(f"[{k}/{len(jobs)}] {r['video']} ({r['frames']} frames)", flush=True)
    for t in tasks:
        te = [e for e in eps if e["family"] == t]
        path = contact_sheet(t, te, te, a.sheet_camera, a.sheet_frames, a.sheet_episodes, out / f"contact_{t}.png")
        print(f"sheet {path}", flush=True)
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["family", "seed", "success", "termination", "steps", "frames", "video"])
        w.writeheader()
        for e in eps:
            r = next((r for r in rows if r["family"] == e["family"] and r["seed"] == e["seed"]), None)
            w.writerow(r or {"family": e["family"], "seed": e["seed"], "success": bool(e.get("success")),
                             "termination": e.get("termination"), "steps": e.get("steps"), "frames": e["length"],
                             "video": ""})
    print(f"done: {len(rows)} video(s), {len(tasks)} contact sheet(s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
