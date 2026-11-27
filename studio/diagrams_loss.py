"""(c) Loss-function cards: the equation typeset with mathtext, what it means in supervised-learning terms, where it is
used, and its key settings.

Each card is written from its source, not from the textbook:
  flow     roborl/vla/model.py VLA.loss + vla/train.py: x_t = t*noise + (1 - t)*a (t = 1 is noise), target
           noise - a, t = 0.001 + 0.999 * Beta(1.5, 1), squared error averaged over the 14 action dims, then over the
           valid (sample, step) pairs (pad = steps past the episode end), actions and state normalised by
           training-set mean/std (actions per step and dim). "Predicting zero scores 2.0": vlapilot explainer, sec. 2.
  reward   reports/rlprimer/tabs/p3_reward.md + roboeval/tabs/t3_reward.md (steps 1-6)
  gae      roboeval/tabs/t3_reward.md steps 7-10 + rlprimer/tabs/p4_values.md
  advcond  roboeval/tabs/t3_reward.md ("How the advantage is used"), t2_model.md (flow loss per-timestep weighted),
           t5_inference.md (CFG scale per task), rlprimer/tabs/p5_improve.md. The token ramp is linear between the
           notes' end points (RoboEvalSolution models/pi_modified.py, neutral probability 0.5 -> 0.1 over A in [0, 2]).
  pg       rlprimer/tabs/p5_improve.md
"""
from __future__ import annotations

from studio import diagrams_style as S

CARDS = {
    "flow": dict(
        kind="LOSS", tag="nano VLA · behaviour cloning", title="Flow matching, exactly as our model trains",
        eqs=[(r"$\mathcal{L}(\theta)=\frac{\sum_{b,h}\ m_{bh}\ \frac{1}{14}\sum_{d=1}^{14}"
              r"\,[\,v_\theta(x_t,t,o)-(\epsilon-a)\,]^{\,2}_{bhd}}{\sum_{b,h}\ m_{bh}}$", 38),
             (r"$x_t=t\,\epsilon+(1-t)\,a,\qquad \epsilon\sim\mathcal{N}(0,I),\qquad "
              r"t=0.001+0.999\,u,\ \ u\sim\mathrm{Beta}(1.5,\,1)$", 26),
             (r"$a$: the next 30 actions $\times$ 14, normalised per (step, dim);   $m_{bh}=0$ past the episode end",
              22)],
        bridge=("Still MSE regression, but on a denoising task: given a noised chunk and its noise level t, regress "
                "the direction from the demo to the noise. The target depends on the noise drawn, so the network "
                "learns the whole distribution of chunks and two different demos are not averaged into one."),
        where=("Our nano VLA, behaviour cloning on the RoboEval demos: VLA.loss in vla/model.py, run by "
               "vla/train.py. Only the expert's 99.3M parameters get gradients; the VLM prefix runs without them."),
        chips=["t = 1 is pure noise", "Beta(1.5, 1) favours noisy t", "mean over 14 dims, then valid steps",
               "predicting 0 scores 2.0", "sampling: 10 Euler steps, t = 1 → 0"]),
    "reward": dict(
        kind="REWARD", tag="1st-place π0.5 recipe · RL", title="From one episode score to a reward per step",
        eqs=[(r"$S(m)\ \approx\ S(\bar m)+g\cdot(m-\bar m),\qquad g=\nabla S(\bar m)$", 36),
             (r"$m=\sum_t\Delta m_t\quad\Rightarrow\quad r_t=g\cdot\Delta m_t$", 36),
             (r"$r'_t=r_t+\Phi_{t+1}-\Phi_t,\qquad \Phi_t=0.3\,\hat C_t,\qquad \Phi_T=0.3\cdot[\mathrm{success}]$",
              26)],
        bridge=("A first-order Taylor expansion of the leaderboard score around the policy's current average "
                "episode. Its 13 metrics are sums of per-step increments, so the score splits into one reward per "
                "step; the constant is the same for every episode and cannot rank one action over another."),
        where=("The 1st-place recipe: data/score_reward.py (step_rewards, completion_rewards). g is re-estimated as "
               "the policy improves (2,000 bootstrap resamples of 50 successes, then an EMA of 0.5)."),
        chips=["13 episode metrics", "g re-centred on the current policy", "failures charged their unused budget",
               "stage weight ×3", "Ĉ = predicted completion"]),
    "gae": dict(
        kind="ADVANTAGE", tag="1st-place π0.5 recipe · RL", title="GAE with a shrunk critic baseline",
        eqs=[(r"$b_t=\alpha\,\hat V_t,\qquad \alpha=\mathrm{clip}(\,\mathrm{Cov}(G,\hat V)\ /\ "
              r"\mathrm{Var}(\hat V),\ 0,\ 1\,)$", 34),
             (r"$\delta_t=r_t+b_{t+1}-b_t,\qquad A_t=\sum_{k\geq 0}\lambda^k\,\delta_{t+k}$", 36),
             (r"$\lambda=0.95,\quad \gamma=1,\quad b_T=0,\qquad "
              r"\tilde A=\mathrm{clip}(\,(A-\mu_{\mathrm{task}})/\sigma_{\mathrm{task}}-0.2,\ -2,\ 2\,)$", 26)],
        bridge=("The advantage is a residual: how much better things went than the critic predicted from here. The "
                "critic is a regression baseline (a control variate); α shrinks it toward zero when its "
                "predictions don't track real returns. λ blends the noisy real label (λ = 1) with the "
                "model's own pseudo-label (λ = 0)."),
        where=("The 1st-place recipe: gae, fit_alpha, value_blocks (data/score_reward.py) and "
               "scripts/compute_advantages.py, recomputed over the whole data pool whenever new rollouts land."),
        chips=["λ = 0.95 ≈ 20 frames = 1 s", "critic values recorded when collected",
               "α per run and task", "good = beats task mean by 0.2 sd"]),
    "advcond": dict(
        kind="OBJECTIVE", tag="1st-place π0.5 recipe · RL", title="Advantage-conditioned flow matching",
        eqs=[(r"$\mathcal{L}(\theta)=\mathbb{E}_{(o,a)\,\sim\,D_{\tilde A}}\ \mathbb{E}_{c}\ "
              r"\sum_h\omega_h\,\Vert\,v_\theta(x_t,t,o,c)_h-(\epsilon-a)_h\,\Vert^2$", 36),
             (r"$D_{\tilde A}$: frames drawn with $P(o,a)\ \propto\ \exp(\tilde A)$", 25),
             (r"$c=\mathrm{good}$ with prob. $1-p_n(\tilde A)$:   $p_n=1$ if $\tilde A<0$,  "
              r"else $p_n=0.5-0.2\,\min(\tilde A,2)$", 25),
             (r"inference:  $v=v_n+w\,(v_{\mathrm{good}}-v_n)$,  $w=2.5$ to $9.4$ per task;  samples "
              r"$\approx p(a\mid s)\,P(\mathrm{good}\mid s,a)^w$", 25)],
        bridge=("No policy gradient: it is conditional generation. Like class-conditional diffusion with label "
                "dropout, one network learns p(a | s) and p(a | s, good) by switching a token on or off, and "
                "guidance extrapolates toward good. Drawing frames in proportion to exp(Ã) is "
                "advantage-weighted regression done by the data loader."),
        where=("The 1st-place π0.5 recipe: the token in models/pi_modified.py, sampling weights in "
               "data/dataset.py, guidance in sample_actions. Scripted demos fixed at Ã = +1, human demos at -1."),
        chips=["n = neutral: token hidden", "good frames drawn up to 7.4× as often", "ω_h: per-step weights",
               "same flow loss as BC otherwise"]),
    "pg": dict(
        kind="WHY NOT PPO", tag="RL primer · policy improvement", title="A policy gradient is a weighted likelihood",
        eqs=[(r"$\nabla_\theta J=\mathbb{E}\,[\ \sum_t A_t\ \nabla_\theta\,\log\,\pi_\theta(a_t\mid s_t)\ ]$", 38),
             (r"AWR:  $\pi_{\mathrm{new}}(a\mid s)\ \propto\ \pi_{\mathrm{data}}(a\mid s)\ \exp(A(s,a)/\beta)$", 30),
             (r"token + CFG:  $p_w(a\mid s)\ \propto\ p(a\mid s)\ P(\mathrm{good}\mid s,a)^{\,w}$", 30)],
        bridge=("The policy gradient is maximum likelihood with a per-sample weight A, valid only on fresh "
                "samples from the current policy, and a flow model has no cheap log π. Both supervised "
                "alternatives keep the ordinary loss: AWR re-weights the data by exp(A/β); conditioning plus "
                "guidance reaches the same shape with P(good)^w."),
        where=("Why the 1st-place recipe trains off-policy on a growing buffer of older rollouts (the newest 6 "
               "collects, recovery and scripted data) with supervised losses only."),
        chips=["PPO needs π_new / π_old on fresh samples", "AWR: weights exp(A/β)",
               "CFG: P(good)^w", "w = 0: unconditional, w = 1: good"]),
}
ORDER = ["flow", "reward", "gae", "advcond", "pg"]
NAMES = {"flow": "Flow matching (nano, BC)", "reward": "Score → reward", "gae": "GAE advantage",
         "advcond": "Advantage-conditioned objective", "pg": "Policy gradient vs AWR / CFG"}


def _fit_math(ax, fig, x, y, s, size, maxw, color, ha="center"):
    """Draw s at the largest size <= size that fits maxw pixels; returns (text, height px)."""
    r = fig.canvas.get_renderer()
    t = S.text(ax, x, y, s, size, color, ha=ha, va="baseline")
    bb = t.get_window_extent(r)
    if bb.width > maxw:
        t.set_fontsize(size * maxw / bb.width * 0.98)
        bb = t.get_window_extent(r)
    return t, bb.height


def render_still(theme: str, W: int, H: int, params: dict | None = None):
    card = CARDS.get((params or {}).get("card", "flow"), CARDS["flow"])
    pal = S.palette(theme)
    with S.RENDER_LOCK:
        fig = S.new_fig(W, H, pal)
        ax = S.board(fig, W, H)
        draw(ax, fig, pal, W, H, card)
        return S.to_image(fig)


def _chip_rows(chips, size, width, pad):
    rows, x = 1, 0.0
    for c in chips:
        tw = S.text_width(c, size) + pad
        if x and x + tw > width:
            rows, x = rows + 1, 0.0
        x += tw + pad * 0.36
    return rows


def draw(ax, fig, pal, W, H, card):
    u = W / 1080
    m = 40 * u
    fg, mu = pal["fg"], pal["muted"]
    accent = pal["trained"] if "nano" in card["tag"] else pal["modeA"]
    r = fig.canvas.get_renderer()
    inner = W - 2 * m - 48 * u
    # measure the equations
    eqs = []
    for s, size in card["eqs"]:
        t = S.text(ax, 0, -2000, s, size * u, fg)
        bb = t.get_window_extent(r)
        t.remove()
        k = min(1.0, inner / max(bb.width, 1))
        eqs.append((s, size * u * k, bb.height * k, size >= 30))
    title_lines = S.wrap(card["title"], 32 * u, W - 2 * m, "semibold")
    bridge_lines = S.wrap(card["bridge"], 23 * u, W - 2 * m)
    where_lines = S.wrap(card["where"], 21 * u, W - 2 * m)
    ch = 38 * u
    nchip = _chip_rows(card["chips"], 19 * u, W - 2 * m, 28 * u)
    eq_gap = 26 * u
    panel_h = sum(e[2] for e in eqs) + eq_gap * (len(eqs) + 1)
    blocks = [62 * u + len(title_lines) * 32 * u * 1.2, panel_h,
              36 * u + len(bridge_lines) * 23 * u * 1.38, 34 * u + len(where_lines) * 21 * u * 1.38,
              nchip * (ch + 10 * u)]
    base_gap = 34 * u
    used = 30 * u + sum(blocks) + base_gap * (len(blocks) - 1)
    extra = max(0.0, H - 30 * u - used)
    gap = base_gap + min(extra / (len(blocks) + 1), 46 * u)
    y = 30 * u + max(0.0, (H - 30 * u - (used - base_gap * (len(blocks) - 1) + gap * (len(blocks) - 1))) / 2 - 14 * u)
    # header and title
    w = S.pill(ax, m, y + 12 * u, card["kind"], 17 * u, "#ffffff", accent)
    S.text(ax, m + w + 14 * u, y + 19 * u, card["tag"], 20 * u, mu)
    yy = y + 62 * u + 30 * u * 0.2
    for i, line in enumerate(title_lines):
        S.text(ax, m, yy + i * 32 * u * 1.2 + 8 * u, line, 32 * u, fg, "semibold")
    y += blocks[0] + gap
    # equation panel
    S.box(ax, m - 12 * u, y, W - 2 * m + 24 * u, panel_h, pal["box"], pal["edge"], lw=1.2, r=16 * u, z=1)
    yy = y + eq_gap
    for s, size, h, main in eqs:
        S.text(ax, W / 2, yy, s, size, fg if main else S.mix(mu, fg, 0.55), ha="center", va="top")
        yy += h + eq_gap
    y += panel_h + gap
    # meaning and use
    S.text(ax, m, y + 14 * u, "IN SUPERVISED TERMS", 17 * u, accent, "bold")
    for i, line in enumerate(bridge_lines):
        S.text(ax, m, y + 50 * u + i * 23 * u * 1.38, line, 23 * u, fg)
    y += blocks[2] + gap
    S.text(ax, m, y + 14 * u, "WHERE IT IS USED", 17 * u, accent, "bold")
    for i, line in enumerate(where_lines):
        S.text(ax, m, y + 48 * u + i * 21 * u * 1.38, line, 21 * u, S.mix(mu, fg, 0.45))
    y += blocks[3] + gap * 0.8
    # chips
    x = m
    for c in card["chips"]:
        tw = S.text_width(c, 19 * u) + 28 * u
        if x > m and x + tw > W - m:
            x = m
            y += ch + 10 * u
        if y + ch > H - 4 * u:
            break
        S.box(ax, x, y, tw, ch, "none", pal["edge"], lw=1.5, r=ch / 2, z=2)
        S.text(ax, x + tw / 2, y + ch / 2 + 7 * u, c, 19 * u, fg, ha="center")
        x += tw + 10 * u
