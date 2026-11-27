"""(d) Flow-matching toy: noise becomes paths around an obstacle under the exact velocity field, 10 Euler steps.

Everything is computed here with numpy, nothing is learned:
  * an "action" is a 13-waypoint path: the sideways offset y at 13 fixed stations from x = -3 to 3
  * the demos come from a 2-component Gaussian mixture: half pass over the obstacle, half under (equal weights,
    shared smooth covariance)
  * the flow uses the nano VLA's convention (vla/model.py): x_t = t*eps + (1 - t)*a, t = 1 is noise, the velocity
    target is eps - a, and sampling runs 10 Euler steps x <- x - v(x, t) / 10 from t = 1 to 0
  * v(x, t) = E[eps - a | x_t = x] is the EXACT marginal velocity of that mixture, in closed form: the field a
    perfectly trained flow-matching network would output
  * the MSE regressor (plain behaviour cloning) predicts E[a], the mean of the two modes: straight through the
    obstacle
"""
from __future__ import annotations

import functools

import numpy as np

from studio import diagrams_style as S

K = 13                      # waypoints
XS = np.linspace(-3, 3, K)  # station positions
R = 0.85                    # obstacle radius, centred at (0, 0)
STEPS = 10
N_SHOW, N_DEMO = 40, 36


@functools.lru_cache(maxsize=1)
def model():
    u = (XS + 3) / 6
    mu = np.stack([1.65 * np.sin(np.pi * u), -1.65 * np.sin(np.pi * u)])
    B = np.stack([0.22 * np.sin(np.pi * u), 0.16 * np.sin(2 * np.pi * u), 0.10 * np.sin(3 * np.pi * u)], 1)
    sig = B @ B.T + 0.04 ** 2 * np.eye(K)
    return mu, sig


def velocity(x: np.ndarray, t: float) -> np.ndarray:
    """Exact E[eps - a | x_t = x] for a ~ 0.5 N(mu_0, Sig) + 0.5 N(mu_1, Sig), eps ~ N(0, I), x_t = t eps + (1-t) a.
    Per component: x_t ~ N((1-t) mu_k, S), S = (1-t)^2 Sig + t^2 I, and
    E[eps - a | x, k] = (t I - (1-t) Sig) S^-1 (x - (1-t) mu_k) - mu_k; mixed by the posterior over k."""
    mu, sig = model()
    eye = np.eye(K)
    Sm = (1 - t) ** 2 * sig + t ** 2 * eye
    Si = np.linalg.inv(Sm)
    M = (t * eye - (1 - t) * sig) @ Si
    logw, vs = [], []
    for k in range(2):
        r = x - (1 - t) * mu[k]
        logw.append(-0.5 * np.einsum("ni,ij,nj->n", r, Si, r))
        vs.append(r @ M.T - mu[k])
    lw = np.stack(logw, 1)
    w = np.exp(lw - lw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return w[:, :1] * vs[0] + w[:, 1:] * vs[1]


@functools.lru_cache(maxsize=4)
def trajectories(n: int = N_SHOW, seed: int = 3) -> np.ndarray:
    """[STEPS + 1, n, K]: the samples after each Euler step (index 0 = the starting noise at t = 1)."""
    x = np.random.default_rng(seed).normal(size=(n, K))
    out = [x]
    for i in range(STEPS):
        x = x - velocity(x, 1 - i / STEPS) / STEPS
        out.append(x)
    return np.stack(out)


@functools.lru_cache(maxsize=1)
def demos() -> tuple:
    mu, sig = model()
    rng = np.random.default_rng(11)
    a = np.concatenate([rng.multivariate_normal(mu[0], sig, N_DEMO // 2), rng.multivariate_normal(mu[1], sig, N_DEMO // 2)])
    return a, np.repeat([0, 1], N_DEMO // 2)


def collides(P: np.ndarray) -> np.ndarray:
    half = np.sqrt(np.clip(R ** 2 - XS ** 2, 0, None))
    return (np.abs(P) < half[None]).any(-1)


@functools.lru_cache(maxsize=1)
def stats() -> dict:
    """Measured on 2,000 flow samples vs 2,000 true mixture samples (the numbers printed on the figure)."""
    mu, sig = model()
    x = trajectories(2000, 0)[-1]
    rng = np.random.default_rng(1)
    true = np.concatenate([rng.multivariate_normal(mu[0], sig, 1000), rng.multivariate_normal(mu[1], sig, 1000)])
    return dict(up=float((x[:, K // 2] > 0).mean()), hit_flow=float(collides(x).mean()),
                hit_true=float(collides(true).mean()), hit_mse=float(collides(mu.mean(0)[None]).mean()))


# ── drawing ──────────────────────────────────────────────────────────────────
def _scene(ax, pal, u, title, sub=None):
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.15, 3.25)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(
        (0, 0), R, fc=pal["obstacle"], ec=pal["obstacle_edge"], lw=2.5 * u, zorder=2))
    S.text(ax, 0, 0.36, "obstacle", 17 * u, pal["obstacle_edge"], ha="center", va="center", zorder=3)
    for xx, lab in ((-3, "start"), (3, "goal")):
        ax.scatter([xx], [0], s=(14 * u) ** 2, color=pal["fg"], zorder=6, edgecolors=pal["bg"], linewidths=2 * u)
        S.text(ax, xx, -0.42, lab, 17 * u, pal["muted"], ha="center", va="center")
    S.text(ax, -3.35, 3.05, title, 22 * u, pal["fg"], "semibold", va="center")
    if sub:
        S.text(ax, -3.35, 2.58, sub, 18 * u, pal["muted"], va="center")


def _final_mode(trj):
    return (trj[-1][:, K // 2] < 0).astype(int)  # 0 = over (y > 0), 1 = under


def draw(fig, pal, W, H, s: float):
    """s in [0, 1]: progress of the flow (0 = noise at t = 1, 1 = after the 10th Euler step)."""
    u = W / 1080
    fg, mu_c = pal["fg"], pal["muted"]
    trj = trajectories()
    mode = _final_mode(trj)
    cols = [pal["modeA"], pal["modeB"]]
    wide = W / H > 1.35
    m = 34 / W * u
    if wide:
        boxes = dict(demo=(m, 0.27, 0.30, 0.70), flow=(0.335, 0.27, 0.30, 0.70), path=(0.70, 0.36, 0.28, 0.50))
    else:
        boxes = dict(demo=(m, 0.47, 0.47, 0.52), flow=(0.515, 0.47, 0.47, 0.52),
                     path=(0.12, 0.165, 0.84, 0.235))
    mu, sig = model()
    st = stats()
    # A: the demos and the MSE answer
    ax = fig.add_axes(boxes["demo"])
    _scene(ax, pal, u, "Demos: two ways around", "plain BC (MSE) predicts their mean")
    a, lab = demos()
    for p, k in zip(a, lab):
        ax.plot(XS, p, color=cols[k], lw=2.0 * u, alpha=0.55, zorder=3, solid_capstyle="round")
    ax.plot(XS, mu.mean(0), color=pal["mse"], lw=4.5 * u, ls=(0, (2.2, 1.4)), zorder=5)
    S.text(ax, 0, -2.45, "MSE fit = the mean path:", 18 * u, pal["mse"], "semibold", ha="center", zorder=7)
    S.text(ax, 0, -2.9, f"through the obstacle ({st['hit_mse']:.0%} hit)", 18 * u, pal["mse"], ha="center",
           zorder=7)
    # B: flow matching
    ax = fig.add_axes(boxes["flow"])
    f = s * STEPS
    k = min(int(f), STEPS - 1)
    fr = f - k
    x = trj[k] + (trj[k + 1] - trj[k]) * fr          # Euler moves in straight lines within a step
    t_now = 1 - f / STEPS
    _scene(ax, pal, u, "Flow matching: noise → paths", f"Euler step {min(int(np.ceil(f)), STEPS)}/10   "
           f"t = {t_now:.2f}")
    for p, kk in zip(x, mode):
        c = S.mix(pal["muted"], cols[kk], min(1.0, s * 1.15))
        ax.plot(XS, p, color=c, lw=2.0 * u, alpha=0.75, zorder=3, solid_capstyle="round")
    if s >= 0.999:
        S.text(ax, 0, -2.45, f"both modes kept: {st['up']:.0%} go over", 18 * u, fg, "semibold", ha="center",
               zorder=7)
        S.text(ax, 0, -2.9, f"{st['hit_flow']:.1%} clip it (true mixture: {st['hit_true']:.1%})", 18 * u, mu_c,
               ha="center", zorder=7)
    # C: the offset at the obstacle over flow time
    ax = fig.add_axes(boxes["path"])
    S.style_axes(ax, pal, 18 * u, grid_axis=None)
    ax.set_xlim(1.0, -0.12)
    ax.set_ylim(-3.1, 3.1)
    ax.axhspan(-R, R, color=pal["obstacle"], zorder=0, lw=0)
    S.text(ax, 0.985, 0.42, "obstacle", 16 * u, pal["obstacle_edge"], ha="right", va="center", zorder=5,
           transform=ax.transAxes)
    ts = 1 - np.arange(STEPS + 1) / STEPS
    mid = trj[:, :, K // 2]
    n_pts = k + 1
    for j in range(trj.shape[1]):
        yy = list(mid[:n_pts, j]) + [x[j, K // 2]]
        tt = list(ts[:n_pts]) + [t_now]
        c = S.mix(pal["muted"], cols[mode[j]], 0.35 + 0.65 * s)
        ax.plot(tt, yy, color=c, lw=1.8 * u, alpha=0.8, zorder=3)
    ax.plot([1.0, 0.0], [0, 0], color=pal["mse"], lw=3.5 * u, ls=(0, (2.2, 1.4)), zorder=4)
    S.text(ax, 0.985, 0.56, "MSE answer", 16 * u, pal["mse"], "semibold", ha="right", va="center", zorder=5,
           transform=ax.transAxes)
    ax.axvline(t_now, color=pal["hilite"], lw=2 * u, zorder=5)
    # the target density at t = 0 (right edge): two bumps
    yg = np.linspace(-3, 3, 200)
    sd = float(np.sqrt(sig[K // 2, K // 2]))
    dens = sum(np.exp(-0.5 * ((yg - mu[i, K // 2]) / sd) ** 2) for i in range(2))
    ax.fill_betweenx(yg, 0, -0.10 * dens / dens.max(), color=S.mix(pal["bg"], fg, 0.25), lw=0, zorder=2)
    ax.set_xticks([1.0, 0.75, 0.5, 0.25, 0.0])
    ax.set_xticklabels(["1  noise", "0.75", "0.5", "0.25", "0  path"])
    ax.set_yticks([-1.65, 0, 1.65])
    ax.set_yticklabels(["under", "0", "over"])
    S.fix_tick_fonts(ax)
    ax.set_xlabel("flow time t", fontsize=18 * u, color=mu_c, family=S.FAMILY)
    S.text(ax, 0.0, 1.07, "offset at the obstacle" if wide else
           "offset where the path passes the obstacle, over the 10 steps", 20 * u, fg, "semibold",
           transform=ax.transAxes)
    if not wide:
        S.text(ax, 1.0, 1.07, "target", 16 * u, mu_c, ha="right", transform=ax.transAxes)
    # the method line
    ax0 = fig.add_axes((0, 0, 1, 1), zorder=-1)
    ax0.set_xlim(0, W)
    ax0.set_ylim(H, 0)
    ax0.axis("off")
    yb = H - (44 * u if not wide else 0.10 * H)
    S.text(ax0, W / 2, yb - 30 * u, r"$x_t=t\,\epsilon+(1-t)\,a,\quad x\ \leftarrow\ x-v(x,t)/10,\quad "
           r"v(x,t)=\mathbb{E}[\,\epsilon-a\mid x_t=x\,]$", 25 * u, fg, ha="center")
    S.text(ax0, W / 2, yb + 4 * u, "v: the exact velocity field of a 2-mode Gaussian mixture, in closed form "
           "(numpy, no network)", 18 * u, mu_c, ha="center")


def render_still(theme: str, W: int, H: int, params: dict | None = None):
    return render_frame(theme, W, H, 1.0)


def render_frame(theme: str, W: int, H: int, s: float):
    pal = S.palette(theme)
    with S.RENDER_LOCK:
        fig = S.new_fig(W, H, pal)
        draw(fig, pal, W, H, float(np.clip(s, 0, 1)))
        return S.to_image(fig)


def frame_times(fps: int = 20) -> list[float]:
    """Hold the noise 1 s, run the 10 Euler steps over 4 s, hold the result 2.5 s."""
    hold0, run, hold1 = int(1.0 * fps), int(4.0 * fps), int(2.5 * fps)
    return [0.0] * hold0 + [(i + 1) / run for i in range(run)] + [1.0] * hold1
