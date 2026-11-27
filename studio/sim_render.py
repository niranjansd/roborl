"""Cinematic re-render of a recorded RoboEval eval episode: every (or every k-th) step to PNG at any resolution, no
debug text. Runs in RoboEvalSolution's SIMULATOR venv, as a subprocess of the studio's "Sim renders" tab:

    cd ~/code/learnrl/RoboEvalSolution && CUDA_VISIBLE_DEVICES= OPENBLAS_CORETYPE=Zen LP_NUM_THREADS=8 \\
        .venv-sim/bin/python -u ../roborl/studio/sim_render.py --run nano_bc1_3M --task LiftPot --episode 0 \\
        --camera orbit --size 960x720 --paths --out /tmp/liftpot

It drives vla/play.py's bit-exact replay (Recording + ReplayPlayer: the recorded env actions, checked against the
recording every step) and draws with its path painter, so the picture IS the recorded episode. Two passes:
  1. scout: replay the episode without rendering (~5 ms/step) and record where the hands, the arms and the task
     object go; the camera is then framed to keep all of it in view for the whole episode (no jitter: the presets
     and the orbit never chase the action, the close-up follows it smoothed over seconds);
  2. render: replay again from reset, rendering the state before each kept step t (= the eval's video frame t) and
     the final state after the last step.
Both passes carry play.py's determinism check; meta.json keeps both verdicts (expected: bit-exact, 0 mm).

Cameras (--camera):
  free       play.py's default free camera (fov 45, as the viewer opens)
  orbit      a slow azimuth sweep across the episode (+-35 deg around the front, gentle dolly-in), framed to fit
  front34    front three-quarter          side   side profile          top   top-down (robots at the top)
  close      close-up on the workspace (object + hands, follows them with heavy smoothing)
  cam:NAME   a camera of the scene at full resolution: head, front, external, left_wrist, right_wrist
Look (--look): studio = the scene on a seamless charcoal floor fading into the background (checker floor and sky
removed, a key light from the front-left, 2048 shadow map, light vignette); sim = RoboEval's own floor and sky.
Render-only changes go to a COPY of the model (and to the scene after mjv_updateScene), so the simulation (and the
determinism check) never sees them. In both looks the arm's manufacturer lettering is blanked (logo_decals) and the
painted paths cast no shadows.

Output (--out DIR, written to DIR.part and renamed when complete): frames/NNNN.png, thumbs/NNNN.jpg (320 px), and
meta.json (task, seed, outcome, determinism verdict, timing, the frame list incl. --hold repeats of the last frame).
Progress for the tab: stdout lines "@@ {json}" with "ev" = "stage" | "progress" | "done" | "error".

Software GL only: CUDA is hidden, Mesa llvmpipe through EGL (LP_NUM_THREADS defaults to 8), and the script refuses to
render if the GL renderer is not a software one. The local GPU drives the Windows display.
"""
from __future__ import annotations

import os

# Before numpy loads (play.py does the same; repeated here because this module imports numpy first).
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Zen")  # the eval node's OpenBLAS kernels: needed for bit-exact replays
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("LP_NUM_THREADS", "8")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # roborl
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RENDER_VERSION = 6  # bump when the look changes: the tab's cache keys include it
HZ = 20
CAMERAS = ("free", "orbit", "front34", "side", "top", "close")
NAMED = ("head", "front", "external", "left_wrist", "right_wrist")
LOOKS = ("studio", "sim")

# studio look (linear 0..1 RGB)
BG = np.array([0.075, 0.082, 0.098])        # background = fog colour (matches the studio's dark export frame)
FLOOR = np.array([0.20, 0.215, 0.24])       # floor, lit; fades into BG with distance
LOGO_MESHES = ("link5_1",)                  # the arm's manufacturer lettering (a decal mesh): blanked (logo_decals)


def emit(ev: str, **kw):
    print("@@ " + json.dumps({"ev": ev, **kw}, default=float), flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="eval run name under ~/data/learnrl/vla_eval/ or its dir")
    p.add_argument("--task", required=True)
    p.add_argument("--episode", type=int, required=True, help="eval episode index (seed = 100000 * (1 + task) + i)")
    p.add_argument("--camera", default="orbit", help=f"{' | '.join(CAMERAS)} | cam:<{'|'.join(NAMED)}>")
    p.add_argument("--size", default="960x720", help="WxH")
    p.add_argument("--paths", action=argparse.BooleanOptionalAction, default=True,
                   help="draw the policy call being executed (play.py's painter: cyan left, orange right)")
    p.add_argument("--trail", action=argparse.BooleanOptionalAction, default=True,
                   help="with --paths: a fading trail of where each fingertip went over the last 1.5 s")
    p.add_argument("--stride", type=int, default=1, help="render every k-th step (the final state always)")
    p.add_argument("--hold", type=int, default=0, help="repeat the last frame this many times in meta.json frames")
    p.add_argument("--look", default="studio", choices=LOOKS)
    p.add_argument("--shadow", type=int, default=2048, help="shadow map size (llvmpipe: 4096 costs ~1.5x)")
    p.add_argument("--samples", type=int, default=4, help="MSAA samples")
    p.add_argument("--vignette", type=float, default=0.14,
                   help="studio look: darken the corners by this fraction (0 = off)")
    p.add_argument("--only", default="", help="render only these steps (comma list; 'end' = the final state, 'mid', "
                                              "'grasp' = 4 steps after the first grasp attempt): stills")
    p.add_argument("--out", required=True, help="output dir (written as <out>.part, renamed when complete)")
    p.add_argument("--roboeval-solution", default=None)
    p.add_argument("--nice", type=int, default=5, help="os.nice increment (keeps the desktop responsive)")
    a = p.parse_args(argv)
    W, H = (int(x) for x in a.size.lower().split("x"))
    if not (64 <= W <= 3840 and 64 <= H <= 3840):
        p.error("--size out of range")
    a.W, a.H = W, H
    if a.camera not in CAMERAS and not (a.camera.startswith("cam:") and a.camera[4:]):
        p.error(f"--camera: one of {CAMERAS} or cam:<name>")
    a.stride = max(1, a.stride)
    return a


# ── camera geometry (MuJoCo free camera conventions) ───────────────────────────────────────────────────────────────
def cam_basis(az: float, el: float):
    """forward, up, right of a free camera at azimuth / elevation (degrees); position = lookat - distance * forward."""
    a, e = math.radians(az), math.radians(el)
    f = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    u = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    return f, u, np.cross(f, u)


def fit(points: np.ndarray, radii: np.ndarray, az: float, el: float, fovy: float, aspect: float,
        margin: float = 1.08, lookat=None) -> tuple[np.ndarray, float]:
    """(lookat, distance) so that every sphere (point, radius) is inside the view with `margin` to spare, centred on
    screen. A few fixed-point rounds: distance for the lookat, then the lookat re-centred on the projected extent."""
    f, u, r = cam_basis(az, el)
    ty = math.tan(math.radians(fovy) / 2) / margin
    tx = ty * aspect
    L = points.mean(0) if lookat is None else np.asarray(lookat, float)
    if lookat is None:  # start from the centre of the extent along the screen axes
        q = points - L
        L = L + r * (q @ r).min() / 2 + r * (q @ r).max() / 2 + u * (q @ u).min() / 2 + u * (q @ u).max() / 2
    D = 1.0
    for _ in range(6):
        q = points - L
        x, y, z = q @ r, q @ u, q @ f
        D = float(max(((np.abs(x) + radii) / tx - z).max(), ((np.abs(y) + radii) / ty - z).max(), 0.3))
        if lookat is not None:
            break
        sx, sy = x / (D + z), y / (D + z)  # projected (tan) coordinates: shift the lookat to centre them
        cx = (sx.min() + sx.max()) / 2
        cy = (sy.min() + sy.max()) / 2
        L = L + r * cx * D + u * cy * D
    return L, D


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 (edge-padded); sigma in samples."""
    if sigma <= 0 or len(x) < 3:
        return x
    k = int(3 * sigma) + 1
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    pad = np.concatenate([np.repeat(x[:1], k, 0), x, np.repeat(x[-1:], k, 0)], 0)
    return np.stack([np.convolve(pad[:, j], w, mode="valid") for j in range(x.shape[1])], 1)


def ease(u: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))


def make_visibility(m, d, see_through: set):
    """visible(camera position, points) -> fraction of the points with a clear line of sight to the camera. Rays
    (mj_ray, visible geom groups 0-2) go from each point to the camera on a COPY of the sim data; geoms in
    `see_through` (the arms, the task object) never occlude: the ray steps past them. Scene geometry does (a
    bookshelf in front of the robots, the counter seen from below its top)."""
    import mujoco

    scratch = copy.copy(d)
    group = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)

    def visible(cam_pos, pts) -> float:
        ok = 0
        for P in pts:
            v = np.asarray(cam_pos, float) - P
            left = float(np.linalg.norm(v))
            v /= left
            o = P.astype(float).copy()
            for _ in range(12):
                dist = mujoco.mj_ray(m, scratch, o, v, group, 1, -1, gid)
                if dist < 0 or dist >= left:
                    ok += 1
                    break
                if int(gid[0]) not in see_through:
                    break
                o, left = o + v * (dist + 1e-3), left - dist - 1e-3
        return ok / max(1, len(pts))

    return visible


def clear_view(visible, pts, prefs, frame) -> tuple:
    """The first (az, el) in `prefs` whose framed camera sees >= 90% of `pts`, else the best one seen.
    frame(az, el) -> (lookat, distance). Returns (az, el, lookat, distance, visible fraction)."""
    best = None
    for az, el in prefs:
        L, D = frame(az, el)
        f, _, _ = cam_basis(az, el)
        v = visible(L - D * f, pts)
        if best is None or v > best[4] + 1e-9:
            best = (az, el, L, D, v)
        if v >= 0.9:
            return az, el, L, D, v
    return best


def view_prefs(az0: float, el0: float) -> list:
    """Candidate views, most preferred first: the preset, then azimuths further and further round, then steeper."""
    out = []
    for el in (el0, el0 - 15, el0 - 30):
        for daz in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            out.append(((az0 + daz) % 360, max(-85.0, el)))
    return out


# ── the look ──────────────────────────────────────────────────────────────────────────────────────────────────────
def render_model(m, a, fovy: float | None):
    """A copy of the sim model with render-only changes (the simulation keeps its own model untouched)."""
    import mujoco

    rm = copy.deepcopy(m)
    g, q = rm.vis.global_, rm.vis.quality
    g.offwidth, g.offheight = max(g.offwidth, a.W), max(g.offheight, a.H)
    q.shadowsize = int(a.shadow)
    q.offsamples = int(a.samples)
    if fovy:
        g.fovy = float(fovy)
    for gid, _, _, _, mat in logo_decals(rm):  # no brand names in any picture (see logo_decals)
        if mat >= 0:
            rm.geom_matid[gid] = mat
    if a.look == "studio":
        for i in range(rm.ntex):  # the skybox: a uniform background colour (= the fog colour: a seamless horizon)
            if rm.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                n = rm.tex_width[i] * rm.tex_height[i] * rm.tex_nchannel[i]
                px = np.round(BG * 255).astype(np.uint8)
                rm.tex_data[rm.tex_adr[i]:rm.tex_adr[i] + n] = np.resize(px, n) if rm.tex_nchannel[i] == 3 else \
                    np.resize(np.r_[px, 255].astype(np.uint8), n)
        for i in range(rm.ngeom):  # the floor: plain charcoal, a faint reflection
            if rm.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE and rm.geom_matid[i] >= 0:
                mid = rm.geom_matid[i]
                rm.mat_texid[mid, :] = -1
                rm.mat_rgba[mid] = np.r_[FLOOR, 1.0]
                rm.mat_reflectance[mid] = 0.08
                rm.mat_specular[mid] = 0.15
        rm.vis.rgba.fog[:] = np.r_[BG, 1.0]
        rm.vis.rgba.haze[:] = np.r_[BG, 1.0]
        rm.vis.map.fogstart, rm.vis.map.fogend = 1.6, 3.6  # x model extent (1.8 m): fades out beyond ~3 m
        rm.vis.headlight.ambient[:] = 0.22
        rm.vis.headlight.diffuse[:] = 0.42
        rm.vis.headlight.specular[:] = 0.05
    return rm


def logo_decals(m) -> list:
    """No brand names in any picture. The arm's manufacturer lettering is a flat decal mesh (link5_1: white letters,
    43 x 14 x 0.2 mm) filling letter-shaped holes in the dark forearm band (link5_0), with the white link5_2 surface
    underneath: hiding the decal shows white letters through the holes, and darkening it leaves z-fighting ghosts. So
    the decal gets the band's dark material AND, every frame, a 1 mm dark plate is laid over it (painted_decals).
    Returns per decal geom: (geom id, plate centre and axes in the geom frame, plate half-size, dark material id)."""
    import mujoco

    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]) or ""
        if mesh.split("/")[-1] not in LOGO_MESHES:
            continue
        k = m.geom_dataid[g]
        v = np.asarray(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]], float)
        c = v.mean(0)
        _, _, vt = np.linalg.svd(v - c, full_matrices=False)
        R = vt.T * np.array([1, 1, np.sign(np.linalg.det(vt.T))])  # columns: long, short, normal (right-handed)
        q = (v - c) @ R
        lo, hi = q.min(0), q.max(0)
        centre = c + R @ ((lo + hi) / 2)
        half = (hi - lo) / 2 + np.array([0.0015, 0.0028, 0.0005])
        prefix = mesh.rsplit("/", 1)[0] + "/" if "/" in mesh else ""
        mat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, prefix + "dark_grey")
        out.append((g, centre, R, half, int(mat)))
    return out


def paint_decal_plates(scn, m, d, decals):
    import mujoco

    for g, centre, R, half, mat in decals:
        if scn.ngeom >= scn.maxgeom:
            return
        xm = np.asarray(d.geom_xmat[g]).reshape(3, 3)
        geom = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        rgba = np.asarray(m.mat_rgba[mat], np.float32) if mat >= 0 else np.array([0.25, 0.25, 0.25, 1], np.float32)
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, half, np.asarray(d.geom_xpos[g]) + xm @ centre,
                            (xm @ R).ravel(), rgba)
        if mat >= 0:
            geom.specular, geom.shininess = float(m.mat_specular[mat]), float(m.mat_shininess[mat])


_VIG: dict = {}


def vignette(img: np.ndarray, strength: float = 0.16) -> np.ndarray:
    """Darken towards the corners (studio look): smooth radial falloff, centre untouched."""
    h, w = img.shape[:2]
    if (h, w) not in _VIG:
        y, x = np.ogrid[:h, :w]
        r2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
        _VIG[(h, w)] = (1 - strength * np.clip((r2 - 0.25) / 1.75, 0, 1) ** 1.2).astype(np.float32)[..., None]
    return np.clip(img * _VIG[(h, w)], 0, 255).astype(np.uint8)


def set_flags(scn, a):
    import mujoco

    F = mujoco.mjtRndFlag
    scn.flags[F.mjRND_SHADOW] = 1
    scn.flags[F.mjRND_SKYBOX] = 1
    scn.flags[F.mjRND_REFLECTION] = 1
    scn.flags[F.mjRND_FOG] = 1 if a.look == "studio" else 0
    scn.flags[F.mjRND_HAZE] = 0 if a.look == "studio" else 1


KEY_DIR = np.array([-0.55, -0.35, -0.76])  # studio key light: from the front, upper left of the camera


def relight(scn, a, centre):
    """Scene lights after update_scene (render-only): the model's top-down directional light becomes a key light
    from the front-left, the two spots over the arms are softened and cast no shadow (theirs printed robot
    silhouettes on the counter and aliased into moire on the floor).
    A directional light's shadow map is an orthographic box around the light's position: it is moved to look at the
    workspace `centre` along the new direction (left where it was, the box misses the scene: shadow acne)."""
    if a.look != "studio":
        return
    import mujoco

    kd = KEY_DIR / np.linalg.norm(KEY_DIR)
    for i in range(scn.nlight):
        L = scn.lights[i]
        if L.headlight:
            continue
        if L.type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
            L.dir[:] = kd
            L.pos[:] = np.asarray(centre) - 3.0 * kd
            L.diffuse[:] = 0.62
            L.specular[:] = 0.25
            L.ambient[:] = 0.0
            L.castshadow = 1
        else:
            L.diffuse[:] = 0.30
            L.specular[:] = 0.1
            L.castshadow = 0  # their shadow maps alias on the floor far below (moire); the key light casts


# ── painting: play.py's path painter, bolder for big frames, plus a fading fingertip trail ─────────────────────────
def make_painter(play):
    class BoldPainter(play.Painter):
        """play.Painter with every radius scaled by k (paths stay readable at phone size in a wide shot)."""

        def __init__(self, k: float):
            super().__init__()
            self.k = k

        def segment(self, scn, a_, b_, radius, rgba):
            if np.linalg.norm(np.asarray(b_) - np.asarray(a_)) < 1e-6:
                return
            super().segment(scn, a_, b_, radius * self.k, rgba)

        def ball(self, scn, p_, radius, rgba):  # balls grow less than lines (the replan ball would dominate)
            super().ball(scn, p_, radius * (1 + 0.5 * (self.k - 1)), rgba)

        def trail(self, scn, hist: list, n: int):
            """The last n measured fingertip points per arm, as a tapered, fading line in the arm's colour."""
            if len(hist) < 2:
                return
            P = np.asarray(hist[-(n + 1):])  # [T, 2, 3]
            T = len(P) - 1
            for arm in range(2):
                col = play.ARM_RGB[arm]
                for j in range(T):
                    w = (j + 1) / T
                    super().segment(scn, P[j, arm], P[j + 1, arm], 0.0022 * self.k * (0.35 + 0.65 * w),
                                    np.r_[col, 0.10 + 0.55 * w])

    return BoldPainter


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def main(argv=None):
    a = parse_args(argv)
    t_wall = time.perf_counter()
    if a.nice:
        try:
            os.nice(a.nice)
        except OSError:
            pass
    from vla import play

    pa = play.parse_args(["--replay", a.run, "--task", a.task, "--seed", str(a.episode), "--headless",
                          "--viewer-shadow", str(a.shadow)])
    play.setup_process_env(False, True)  # software GL (llvmpipe via EGL), CUDA hidden
    import logging

    logging.getLogger("absl").setLevel(logging.ERROR)
    emit("stage", stage="build", msg="building the scene")
    t0 = time.perf_counter()
    res, rollout, tasks = play.import_sim(a.roboeval_solution)
    if a.task not in tasks.TASK_TO_ID:
        raise SystemExit(f"unknown task {a.task}; one of {', '.join(tasks.TASK_FAMILIES)}")
    rec = play.Recording(play.resolve_run(a.run))
    p = play.ReplayPlayer(pa, rec, rollout, tasks, play.load_instructions())
    seed = p.resolve_seed(a.task, a.episode)
    why = rec.problem(a.task, seed)
    if why:
        raise SystemExit(why)
    if p.blas != "Zen":
        print(f"WARNING: OpenBLAS kernels {p.blas}, not Zen: the replay may drift", flush=True)
    p.load(a.task, seed)
    build_s = time.perf_counter() - t0

    import mujoco

    # ── pass 1: scout (no rendering) ──
    emit("stage", stage="scout", msg=f"replaying {p.N} steps to frame the camera")
    t0 = time.perf_counter()
    robot_bodies = [i for i in range(p.m.nbody)
                    if (mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("panda")]
    tgt = [g for _, ids in (p.gap_probe.targets if p.gap_probe else []) for g in ids]
    hands, objs, robots = [], [], []

    def sample():
        hands.append(p.kin.measured(p.d).copy())
        objs.append(np.asarray(p.d.geom_xpos[tgt]).copy() if tgt else np.zeros((0, 3)))
        robots.append(np.asarray(p.d.xpos[robot_bodies]).copy())

    while not p.done:
        sample()
        p.step()
    sample()
    scout = {"verdict": p.verdict(), **{k: p.dev[k] for k in ("pos_mm", "rot_deg", "grip", "flag_steps",
                                                               "outcome_same")},
             "termination": p.termination, "steps": p.t}
    scout_s = time.perf_counter() - t0
    n_final = p.t  # the final state index (= steps replayed)
    hands = np.asarray(hands)            # [n_final + 1, 2, 3]
    objs = np.asarray(objs)              # [n_final + 1, G, 3]
    robots = np.asarray(robots)          # [n_final + 1, B, 3]
    obj_r = np.asarray(p.m.geom_rbound[tgt]) if tgt else np.zeros(0)

    # frames: the state before each kept step t, and the final state
    if a.only:
        grasp = min((t for t, _ in p.attempts), default=n_final // 2)
        tok = {"end": n_final, "mid": n_final // 2, "grasp": min(n_final, grasp + 4)}
        steps = sorted({tok[s.strip()] if s.strip() in tok else min(int(s), n_final) for s in a.only.split(",")
                        if s.strip()})
    else:
        steps = list(range(0, n_final, a.stride)) + [n_final]
    nF = len(steps)

    # ── camera track ──
    aspect = a.W / a.H
    rob_set = set(robot_bodies)
    obj_bodies = {int(p.m.geom_bodyid[g]) for g in tgt}
    see_through = {g for g in range(p.m.ngeom) if int(p.m.geom_bodyid[g]) in rob_set | obj_bodies}
    visible = make_visibility(p.m, p.d, see_through)
    samp = np.linspace(0, n_final, 6).round().astype(int)
    vis_pts = np.concatenate([hands[samp].reshape(-1, 3)] + ([objs[samp].mean(1)] if objs.shape[1] else []))
    vis_pts = vis_pts + np.array([0, 0, 0.02])  # just above whatever they rest on
    view_note = ""

    named = None
    fovy = None
    track = None  # per frame: (lookat[3], distance, azimuth, elevation)
    every = np.arange(0, n_final + 1)
    cam_label = a.camera
    if a.camera.startswith("cam:"):
        want = a.camera[4:]
        names = [mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_CAMERA, i) or "" for i in range(p.m.ncam)]
        hits = [i for i, n in enumerate(names) if n == want or n.split("/")[-1] == want]
        if not hits:
            raise SystemExit(f"no camera {want!r} in the scene; cameras: {[n.split('/')[-1] for n in names]}")
        named = hits[0]
    elif a.camera == "free":
        cam0 = mujoco.MjvCamera()
        play.default_camera(cam0, hands[0])
        track = [(np.array(cam0.lookat), cam0.distance, cam0.azimuth, cam0.elevation)] * nF
    else:
        # what to keep in frame: the arms (link origins; the joint housings reach ~11 cm past them), the object,
        # the fingertips (the hand reaches ~10 cm behind them)
        sub = every[:: max(1, len(every) // 60)]
        P_rob = robots[sub].reshape(-1, 3)
        # arm links below the work surface (the bases, behind / under the table or counter) are hidden from these
        # views: framing them only adds table. The surface: just under the task object's lowest point.
        z_surf = (float(objs[..., 2].min()) - 0.04) if objs.shape[1] else (float(hands[..., 2].min()) - 0.10)
        P_rob = P_rob[P_rob[:, 2] >= z_surf]
        P_hand = hands[sub].reshape(-1, 3)
        P_obj = objs[sub].reshape(-1, 3) if objs.shape[1] else np.zeros((0, 3))
        R_obj = np.tile(obj_r, len(sub)) if objs.shape[1] else np.zeros(0)
        wide_pts = np.concatenate([P_rob, P_hand, P_obj])
        wide_r = np.concatenate([np.full(len(P_rob), 0.11), np.full(len(P_hand), 0.07), np.minimum(R_obj, 0.25)])
        if a.camera == "orbit":
            fovy, half = 32.0, 35.0

            def sweep(c: float, e0: float, h: float):
                """One framing for the whole sweep c-h .. c+h (elevation e0 .. e0+8): (lookat, distance, min seen)."""
                azs, els = np.linspace(c - h, c + h, 8), np.linspace(e0, e0 + 8, 8)
                L = np.mean([fit(wide_pts, wide_r, x, y, fovy, aspect, margin=1.05)[0] for x, y in zip(azs, els)], 0)
                D = max(fit(wide_pts, wide_r, x, y, fovy, aspect, margin=1.05, lookat=L)[1] for x, y in zip(azs, els))
                seen = min(visible(L - D * 0.97 * cam_basis(x, y)[0], vis_pts) for x, y in zip(azs, els))
                return L, D, seen

            # sweep round the front if nothing blocks it, else round the clearest direction (a shelf in front)
            best = None
            for e0 in (-26.0, -42.0):
                for c in (180.0, 210.0, 150.0, 240.0, 120.0, 270.0, 90.0, 300.0, 60.0, 0.0):
                    for h in (35.0, 20.0):
                        L, D, seen = sweep(c, e0, h)
                        if best is None or seen > best[5] + 1e-9:
                            best = (c, e0, h, L, D, seen)
                        if seen >= 0.9:
                            break
                    if best[5] >= 0.9:
                        break
                if best[5] >= 0.9:
                    break
            c, e0, half, L, D, seen = best
            if (c, e0, half) != (180.0, -26.0, 35.0):
                view_note = f"orbit moved to centre az {c:.0f}, el {e0:.0f}, +-{half:.0f} deg for a clear view ({seen:.0%})"
            u = ease(np.linspace(0, 1, nF)) if nF > 1 else np.array([0.5])
            dolly = 1.03 - 0.07 * u
            track = [(L, D * dolly[i], float(c - half + 2 * half * u[i]), float(e0 + 8 * u[i])) for i in range(nF)]
        elif a.camera in ("front34", "side", "top"):
            fovy = {"front34": 32.0, "side": 30.0, "top": 34.0}[a.camera]
            az0, el0 = {"front34": (212.0, -22.0), "side": (270.0, -10.0), "top": (180.0, -89.5)}[a.camera]
            prefs = [(az0, el0)] if a.camera == "top" else view_prefs(az0, el0)
            azi, eli, L, D, seen = clear_view(visible, vis_pts, prefs,
                                              lambda x, y: fit(wide_pts, wide_r, x, y, fovy, aspect, margin=1.05))
            if (azi, eli) != (az0, el0):
                view_note = f"{a.camera} moved to az {azi:.0f}, el {eli:.0f} for a clear view ({seen:.0%})"
            track = [(L, D, azi, eli)] * nF
        elif a.camera == "close":
            fovy = 30.0
            # the object and the fingertips, smoothed heavily so the camera drifts with the action
            centre = hands.mean(1) if not objs.shape[1] else 0.5 * hands.mean(1) + 0.5 * objs.mean(1)
            centre = smooth(centre, sigma=1.2 * HZ)
            pts = np.concatenate([P_hand, P_obj]) if len(P_obj) else P_hand
            rad = np.concatenate([np.full(len(P_hand), 0.06), np.minimum(R_obj, 0.2)]) if len(P_obj) else \
                np.full(len(P_hand), 0.06)
            # distance: fit the whole episode's action around the mean centre, then come in 10%
            azi, eli, Lc, D, seen = clear_view(
                visible, vis_pts, view_prefs(200.0, -30.0),
                lambda x, y: (centre.mean(0), 0.9 * fit(pts, rad, x, y, fovy, aspect, margin=1.0,
                                                         lookat=centre.mean(0))[1]))
            if (azi, eli) != (200.0, -30.0):
                view_note = f"close-up moved to az {azi:.0f}, el {eli:.0f} for a clear view ({seen:.0%})"
            track = [(centre[s], D, azi, eli) for s in steps]
    if view_note:
        print(view_note, flush=True)

    centre0 = hands[0].mean(0) if not objs.shape[1] else 0.5 * hands[0].mean(0) + 0.5 * objs[0].mean(0)

    # ── pass 2: render ──
    out = Path(a.out).expanduser()
    part = out.with_name(out.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    (part / "frames").mkdir(parents=True)
    (part / "thumbs").mkdir(parents=True)
    import cv2

    rm = render_model(p.m, a, fovy)
    decals = logo_decals(p.m)
    renderer = mujoco.Renderer(rm, a.H, a.W)
    try:
        from OpenGL import GL

        renderer._gl_context.make_current()
        gl = GL.glGetString(GL.GL_RENDERER).decode()
    except Exception as e:  # noqa: BLE001
        gl = f"? ({e!r})"
    if not any(s in gl.lower() for s in ("llvmpipe", "softpipe", "swrast")):
        raise SystemExit(f"refusing to render: GL renderer is {gl!r}, not software GL (the GPU drives the display)")
    emit("stage", stage="render", msg=f"rendering {nF} frames at {a.W}x{a.H} ({gl.split(' (')[0]}, "
                                      f"LP_NUM_THREADS={os.environ.get('LP_NUM_THREADS')})", frames=nF)
    set_flags(renderer.scene, a)
    Painter = make_painter(play)
    k_paint = 1.0
    if track is not None:
        k_paint = float(np.clip(np.median([t[1] for t in track]) * 0.95, 1.0, 2.6))
    painter = Painter(k_paint)
    p.painter = painter  # (ReplayPlayer.draw would use it too)
    vopt = mujoco.MjvOption()  # visible geom groups 0-2 (the robots' visual meshes are group 2), stated explicitly
    vopt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    if named is not None:
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = named
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    p.load(a.task, seed)  # reset: the same episode again
    t_render = time.perf_counter()
    gl_ms, wr_ms, frames, thumbs, shot_steps = [], [], [], [], []
    hist: list = []
    want = {s: i for i, s in enumerate(steps)}
    trail_n = int(1.5 * HZ)

    def shoot(i: int):
        ts = time.perf_counter()
        if track is not None:
            L, D, azi, eli = track[i]
            cam.lookat[:] = L
            cam.distance, cam.azimuth, cam.elevation = float(D), float(azi), float(eli)
        renderer.update_scene(p.d, camera=cam, scene_option=vopt)
        scn = renderer.scene
        relight(scn, a, centre0)
        paint_decal_plates(scn, rm, p.d, decals)
        n0 = scn.ngeom
        if a.paths:
            if a.trail:
                painter.trail(scn, hist, trail_n)
            if p.plan is not None:
                painter.plan(scn, p.plan, len(p.plan.env), p.thr, False)
            for gi in range(n0, scn.ngeom):  # paths glow a little (readable on any background) and, as decor,
                scn.geoms[gi].emission = 0.35  # cast no shadow (theirs read as scribbles on the counter)
                scn.geoms[gi].category = mujoco.mjtCatBit.mjCAT_DECOR
        img = renderer.render()
        if a.look == "studio" and a.vignette > 0:
            img = vignette(img, a.vignette)
        scn.ngeom = n0
        tg = time.perf_counter()
        name = f"{i:04d}"
        cv2.imwrite(str(part / "frames" / f"{name}.png"), img[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
        tw = 320
        th = max(2, int(round(a.H * tw / a.W)))
        cv2.imwrite(str(part / "thumbs" / f"{name}.jpg"),
                    cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        te = time.perf_counter()
        gl_ms.append((tg - ts) * 1000)
        wr_ms.append((te - tg) * 1000)
        frames.append(f"frames/{name}.png")
        thumbs.append(f"thumbs/{name}.jpg")
        shot_steps.append(p.t)
        emit("progress", done=i + 1, total=nF, step=p.t, ms=round(gl_ms[-1] + wr_ms[-1], 1))

    while True:
        hist.append(p.kin.measured(p.d).copy())
        if p.t in want:
            shoot(want[p.t])
        if p.done:
            break
        p.step()
    render_s = time.perf_counter() - t_render
    renderer.close()

    ep = p.ep
    det = {"verdict": p.verdict(), "bit_exact": p.verdict().startswith("REPRODUCED (bit-exact"),
           "max_hand_dev_mm": p.dev["pos_mm"], "max_rot_dev_deg": p.dev["rot_deg"], "max_grip_dev": p.dev["grip"],
           "flag_steps": p.dev["flag_steps"], "outcome_same": p.dev["outcome_same"], "openblas": p.blas,
           "warnings": p.warnings, "scout": scout}
    seq = frames + [frames[-1]] * max(0, a.hold)
    meta = {
        "version": RENDER_VERSION, "complete": True, "id": out.name,
        "run": rec.name, "run_dir": str(rec.dir), "policy": rec.checkpoint(), "task": a.task,
        "episode": a.episode, "seed": seed, "instruction": p.instructions.get(a.task, ""),
        "camera": cam_label, "look": a.look, "size": [a.W, a.H], "paths": a.paths, "trail": a.trail and a.paths,
        "stride": a.stride, "hold": a.hold, "only": a.only or None,
        "frames": seq, "thumbs": thumbs + [thumbs[-1]] * max(0, a.hold), "frame_steps": shot_steps + [shot_steps[-1]] * max(0, a.hold),
        "fps_realtime": HZ / a.stride,
        "recorded": {"termination": ep["termination"], "steps": int(ep["steps"]), "success": bool(ep["success"])},
        "outcome": "SUCCESS" if ep["success"] else "FAIL",
        "replay": {"termination": p.termination, "steps": p.t},
        "grasp_attempts": [{"t": t, "arm": "LR"[arm]} for t, arm in p.attempts],
        "determinism": det,
        "video": str(rec.video(ep)) if rec.video(ep) else None, "video_cams": rec.cameras(),
        "camera_track": ({"lookat0": list(map(float, track[0][0])), "distance0": float(track[0][1]),
                          "azimuth": [float(track[0][2]), float(track[-1][2])],
                          "elevation": [float(track[0][3]), float(track[-1][3])], "fovy": fovy or 45.0,
                          "path_scale": k_paint, "note": view_note or None} if track is not None
                         else {"fixed": cam_label}),
        "timing": {"build_s": round(build_s, 2), "scout_s": round(scout_s, 2), "render_s": round(render_s, 2),
                   "frames": nF, "gl_ms_mean": round(float(np.mean(gl_ms)), 1),
                   "write_ms_mean": round(float(np.mean(wr_ms)), 1),
                   "ms_per_frame": round(float(np.mean(gl_ms) + np.mean(wr_ms)), 1),
                   "env_step_ms": round(float(np.mean(p.timing["step_ms"])), 2) if p.timing["step_ms"] else None,
                   "wall_s": round(time.perf_counter() - t_wall, 2), "gl_renderer": gl,
                   "lp_num_threads": os.environ.get("LP_NUM_THREADS"), "shadow": a.shadow, "samples": a.samples},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (part / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if out.exists():
        shutil.rmtree(out)
    part.rename(out)
    emit("done", out=str(out), frames=nF, verdict=det["verdict"], ms_per_frame=meta["timing"]["ms_per_frame"])
    p.close()


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            emit("error", msg=str(e.code))
        sys.stdout.flush()
        os._exit(0 if e.code in (None, 0) else 2)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        emit("error", msg=f"{type(e).__name__}: {e}")
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # skip the GL teardown (EGL contexts freed after their display: noisy, harmless)
