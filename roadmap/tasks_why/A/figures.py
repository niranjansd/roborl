"""Figures for tasks_why/A (reads cells.csv and _curves.npy written by coverage.py).

Run: python3 -I figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = str(Path.home() / "data/learnrl/reports/roadmap/tasks_why/A")
TASKS = ['LiftTray', 'PackBox', 'LiftPot', 'PickSingleBookFromTable',
         'RotateValve', 'CubeHandover', 'StackSingleBookShelf', 'StackTwoBlocks']
NICK = {'PickSingleBookFromTable': 'PickBook', 'StackSingleBookShelf': 'BookShelf'}
GROUP = {'LiftTray': 'falling', 'PackBox': 'falling', 'LiftPot': 'falling',
         'PickSingleBookFromTable': 'falling', 'RotateValve': 'flat', 'CubeHandover': 'flat',
         'StackSingleBookShelf': 'flat', 'StackTwoBlocks': 'rising'}
MODELS = ['2M', 'cool2M', '6M', 'fin6M', '12M']
MLAB = {'2M': '2M', 'cool2M': '2.4M cool', '6M': '6M', 'fin6M': '6M fin', '12M': '12M'}
MSHORT = {'2M': '2M', 'cool2M': '2.4c', '6M': '6M', 'fin6M': '6Mf', '12M': '12M'}
# ordered models (BC training order): light -> dark
MCOL = {'2M': '#f4a261', 'cool2M': '#e76f51', '6M': '#9d4edd', 'fin6M': '#5a189a', '12M': '#10002b'}
CCOL = {'never': '#d62828', 'sometimes': '#f4a261', 'always': '#277da1'}
CTXT = {'never': '#d62828', 'sometimes': '#c26a1f', 'always': '#277da1'}

plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12})


def repel(ys, gap, lo=0.03, hi=1.0):
    """Spread label y-positions at least `gap` apart, keep order, keep inside [lo, hi]."""
    order = np.argsort(ys, kind='stable')
    out = np.array(ys, float)
    for _ in range(200):
        moved = False
        for i in range(1, len(order)):
            a, b = order[i - 1], order[i]
            if out[b] - out[a] < gap - 1e-9:
                d = (gap - (out[b] - out[a])) / 2
                out[a] -= d
                out[b] += d
                moved = True
        if out.max() > hi:
            out -= out.max() - hi
            moved = True
        if out.min() < lo:
            out += lo - out.min()
            moved = True
        if not moved:
            break
    return out


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig_passk(cells, curves):
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.6), sharey=True)
    xr = 9000
    for ax, task in zip(axes.ravel(), TASKS):
        sub = cells[cells.task == task].set_index('model')
        for m in MODELS:
            c = curves[f'{task}|{m}']
            ax.fill_between(c['k'], c['lo'], c['hi'], color=MCOL[m], alpha=0.07, lw=0)
            ax.plot(c['k'], c['mid'], color=MCOL[m], lw=2)
            # the data behind each curve: observed pass@1 and pass@2 on the 40 test scenes
            ax.plot([1, 2], [sub.loc[m, 'bc_test'], sub.loc[m, 'bc_pass2_emp']], 'o',
                    color=MCOL[m], ms=4.5, mec='white', mew=0.4, zorder=4)
        ys = sub.loc[MODELS, 'rl_max'].values
        for m, y in zip(MODELS, ys):
            ax.plot(xr, y, 'D', color=MCOL[m], ms=8, mec='white', mew=0.8, zorder=5)
        ly = repel(ys, 0.07, hi=1.13)
        for m, y, yl in zip(MODELS, ys, ly):
            ax.annotate(MLAB[m], (xr, y), (xr * 2.2, yl), color=MCOL[m], fontsize=12, va='center',
                        arrowprops=dict(arrowstyle='-', color=MCOL[m], lw=0.6))
        ax.axvline(2600, color='0.6', lw=0.8, ls=':')
        ax.set_xscale('log')
        ax.set_xlim(0.8, 2.2e5)
        ax.set_ylim(0, 1.04)
        ax.set_xticks([1, 10, 100, 1000, xr])
        ax.set_xticklabels(['1', '10', '100', '1000', 'RL\nbest'])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
        ax.grid(alpha=0.25, lw=0.6)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        ax.set_title(f'{NICK.get(task, task)} (RL best {GROUP[task]})', loc='left', pad=16)
    for ax in axes[1]:
        ax.set_xlabel('k = BC tries per scene (log scale)')
    for ax in axes[:, 0]:
        ax.set_ylabel('BC pass@k (beta-binomial fit)')
    fig.suptitle(FIG_A_TITLE, x=0.01, ha='left', fontsize=14, y=0.995)
    fig.text(0.01, 0.004,
             'Lines: BC pass@k = 1 - E[(1-p)^k] from a beta-binomial fit per model (40 test scenes x 2 tries '
             '+ ~100 warm-up scenes x 1 try); bands: 90% bootstrap.\n'
             'Dots at k = 1 and 2: observed on the 40 test scenes (lines start higher because warm-up scenes '
             'succeed ~8 points more often).\n'
             'Diamonds: RL best = best 40-try test in the run. Only k <= 2 is observed; beyond that the curve is '
             'the fit\'s assumption (validated to k = 10 on LiftTray).',
             fontsize=12, color='0.3', va='bottom')
    fig.tight_layout(rect=(0, 0.085, 1, 0.97))
    fig.savefig(f'{OUT}/fig_passk.png', dpi=130)
    plt.close(fig)


def fig_decomp(cells):
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1], hspace=0.62, top=0.9, bottom=0.07, left=0.08, right=0.99)
    ax = fig.add_subplot(gs[0])
    x, xt, xl = 0, [], []
    for task in TASKS:
        sub = cells[cells.task == task].set_index('model')
        x0 = x
        for m in MODELS:
            r = sub.loc[m]
            bottom = 0
            for c in ['never', 'sometimes', 'always']:
                h = r[f'rl_from_{c}_best']
                ax.bar(x, h, bottom=bottom, color=CCOL[c], width=0.82, edgecolor='white', lw=0.5)
                bottom += h
            ax.plot([x - 0.42, x + 0.42], [r.bc_test] * 2, color='black', lw=2.4, solid_capstyle='butt')
            ax.text(x, -0.03, MSHORT[m], rotation=90, ha='center', va='top', fontsize=12)
            x += 1
        xt.append((x0 + x - 1) / 2)
        xl.append(f'{NICK.get(task, task)}\n({GROUP[task]})')
        x += 0.9
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.tick_params(axis='x', length=0, pad=44)
    ax.set_xlim(-0.7, x - 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_ylabel('RL best: share of the\n40 test scenes solved')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', alpha=0.25)
    # direct labels in a row above the bars
    y0 = 1.035
    items = [('never', 'scenes BC solved 0 of 2'), ('sometimes', '1 of 2'), ('always', '2 of 2')]
    xpos = [0.0, 0.33, 0.47]
    for (c, lab), xp in zip(items, xpos):
        ax.text(xp, y0, '■ ' + lab, transform=ax.transAxes, color=CTXT[c], fontsize=12.5,
                fontweight='bold', va='bottom')
    ax.text(0.61, y0, '— BC success on the same 40 scenes (2 tries each)', transform=ax.transAxes,
            fontsize=12.5, va='bottom')
    # bottom: P(RL solves | class), per task, pooled over the 5 models
    ax2 = fig.add_subplot(gs[1])
    off = {'never': -0.2, 'sometimes': 0.05, 'always': 0.25}
    for i, task in enumerate(TASKS):
        sub = cells[cells.task == task]
        for c in ['never', 'sometimes', 'always']:
            n = sub[f'n_{c}'].sum()
            k = (sub[f'P_rl_{c}_best'].fillna(0) * sub[f'n_{c}']).sum()
            p = k / n
            lo, hi = wilson(k, n)
            ax2.plot([i + off[c]] * 2, [lo, hi], color=CCOL[c], lw=1.6)
            ax2.plot(i + off[c], p, 'o', color=CCOL[c], ms=8)
            ax2.text(i + off[c], -0.06, f'{n}', ha='center', va='top', fontsize=12, color=CTXT[c])
        nn = sub.n_never.sum()
        pr = (sub.pass10_never * sub.n_never).sum() / nn
        ax2.plot(i + off['never'] - 0.17, pr, 'o', mfc='white', mec=CCOL['never'], mew=1.8, ms=8)
    ax2.set_xticks(range(8))
    ax2.set_xticklabels([NICK.get(t, t) for t in TASKS])
    ax2.tick_params(axis='x', length=0, pad=24)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlim(-0.6, 7.5)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_yticklabels(['0%', '50%', '100%'])
    ax2.set_ylabel('P(RL solves | BC class),\n5 models pooled')
    for s in ['top', 'right']:
        ax2.spines[s].set_visible(False)
    ax2.grid(axis='y', alpha=0.25)
    ax2.set_title('Filled dots: RL best on scenes BC solved 0, 1, 2 of 2 times (left to right, 95% interval). '
                  'Hollow: BC best-of-10 on the 0-of-2\nscenes, from the beta-binomial fit. '
                  'Numbers under the dots: scenes, pooled over the 5 models.', loc='left', fontsize=12)
    fig.suptitle(FIG_B_TITLE, x=0.01, ha='left', fontsize=14, y=0.995)
    fig.savefig(f'{OUT}/fig_decomp.png', dpi=130)
    plt.close(fig)


FIG_A_TITLE = ('RL best sits below BC\'s fitted best-of-10 in 34 of 40 runs, and BC pass@k does not order '
               'the models the way RL best does')
FIG_B_TITLE = ('Most of RL\'s gain comes from scenes BC failed twice, but RL solves only half of them, '
               'fewer than 10 more BC tries would')

if __name__ == '__main__':
    cells = pd.read_csv(f'{OUT}/cells.csv')
    curves = np.load(f'{OUT}/_curves.npy', allow_pickle=True).item()
    fig_passk(cells, curves)
    fig_decomp(cells)
