"""Is DSRL on a frozen BC generator bounded by what BC can already sometimes do?

Per task x model (40 cells):
  1. BC pass@1 from warm-up training episodes and from base test tries; zero-noise success.
  2. Per test scene: BC class from its 2 base tries (never / sometimes / always); RL success
     at the best round and pooled over actor rounds at >= 1,000 attempts; gain decomposition.
  3. Task-level union of all BC tries (5 models x (2 base + 1 zero)), plus b1's 30 extra
     LiftTray tries on the same 40 scenes.
  4. Beta-binomial pass@k extrapolation, validated on b1 LiftTray (10 tries per scene).
  5. Within-task Spearman between BC pass@k and RL best.

Run: python3 -I coverage.py   (CPU only, reads logs, writes to ~/data/learnrl/reports/roadmap/tasks_why/A)
"""
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

OUT = str(Path.home() / "data/learnrl/reports/roadmap/tasks_why/A")
DSRL = str(Path.home() / 'data/learnrl/dsrl') + '/'
TABLE = str(Path.home() / 'data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv')
B1 = str(Path.home() / 'data/learnrl/reports/roadmap/b1/b1_per_seed.csv')

SHORT = {'LiftPot': 'lpot', 'PickSingleBookFromTable': 'pick', 'CubeHandover': 'cube',
         'PackBox': 'pack', 'RotateValve': 'valve', 'StackTwoBlocks': 'stack2',
         'StackSingleBookShelf': 'shelf'}
TASKS = ['LiftTray', 'PackBox', 'LiftPot', 'PickSingleBookFromTable',
         'RotateValve', 'CubeHandover', 'StackSingleBookShelf', 'StackTwoBlocks']
GROUP = {'LiftTray': 'falling', 'PackBox': 'falling', 'LiftPot': 'falling',
         'PickSingleBookFromTable': 'falling', 'RotateValve': 'flat', 'CubeHandover': 'flat',
         'StackSingleBookShelf': 'flat', 'StackTwoBlocks': 'rising'}
MODELS = ['2M', 'cool2M', '6M', 'fin6M', '12M']
KS = [1, 2, 5, 10, 100, 1000]
SEEDS = list(range(200000, 200040))
NBOOT = 300
RNG = np.random.default_rng(0)


def run_name(task, m):
    return f'dsrl4_{m}' if task == 'LiftTray' else f'dsrl4t_{SHORT[task]}_{m}'


# ---------------------------------------------------------------- beta-binomial
def _agg(c, n):
    """Aggregate (successes, trials) pairs into unique rows with multiplicities."""
    arr = np.stack([np.asarray(c, int), np.asarray(n, int)], 1)
    u, w = np.unique(arr, axis=0, return_counts=True)
    return u[:, 0], u[:, 1], w


def bb_nll(theta, c, n, w, logc):
    a, b = np.exp(theta)
    ll = special.betaln(c + a, n - c + b) - special.betaln(a, b) + logc
    return -np.sum(w * ll)


def fit_bb(c, n):
    """Beta-binomial MLE. c, n: per-scene successes and trials (n may differ per scene)."""
    c, n, w = _agg(c, n)
    logc = np.log([comb(int(ni), int(ci)) for ci, ni in zip(c, n)])
    best = None
    lo, hi = np.log(2e-3), np.log(2e4)
    for a0, b0 in [(0.5, 0.5), (2, 2), (20, 20), (0.5, 3), (3, 0.5)]:
        r = optimize.minimize(bb_nll, np.log([a0, b0]), args=(c, n, w, logc), method='L-BFGS-B',
                              bounds=[(lo, hi), (lo, hi)])
        if best is None or r.fun < best.fun:
            best = r
    a, b = np.exp(best.x)
    at_bound = bool(np.any(np.isclose(best.x, lo, atol=1e-3)) or np.any(np.isclose(best.x, hi, atol=1e-3)))
    return a, b, -best.fun, at_bound


def bb_passk(a, b, k):
    k = np.asarray(k, float)
    return 1.0 - np.exp(special.betaln(a, b + k) - special.betaln(a, b))


def bb_passk_given(a, b, s, f, k):
    """pass@k for a scene with posterior Beta(a+s, b+f) (s successes, f failures seen)."""
    return bb_passk(a + s, b + f, k)


def k_equiv(a, b, target, kmax=1e6):
    """Smallest real k with BC pass@k >= target under the fit (inf if never within kmax)."""
    if target <= bb_passk(a, b, 1):
        return 1.0
    if bb_passk(a, b, kmax) < target:
        return np.inf
    return float(np.exp(optimize.brentq(lambda lk: bb_passk(a, b, np.exp(lk)) - target, 0, np.log(kmax))))


def fit_zibb(c, n):
    """Zero-inflated beta-binomial: share pi0 of scenes with p = 0 exactly."""
    c, n, w = _agg(c, n)
    comb_l = np.log([comb(int(ni), int(ci)) for ci, ni in zip(c, n)])

    def nll(th):
        pi0 = special.expit(th[0])
        a, b = np.exp(th[1:])
        bb = np.exp(special.betaln(c + a, n - c + b) - special.betaln(a, b) + comb_l)
        p = (1 - pi0) * bb + pi0 * (c == 0)
        return -np.sum(w * np.log(np.maximum(p, 1e-300)))

    best = None
    for p0 in [-4, -2, 0]:
        for a0, b0 in [(0.5, 0.5), (1, 1), (2, 2), (1, 5)]:
            r = optimize.minimize(nll, [p0, np.log(a0), np.log(b0)], method='L-BFGS-B',
                                  bounds=[(-12, 12), (np.log(2e-3), np.log(2e4)), (np.log(2e-3), np.log(2e4))])
            if best is None or r.fun < best.fun:
                best = r
    return special.expit(best.x[0]), np.exp(best.x[1]), np.exp(best.x[2]), -best.fun


def passk_unbiased(c, n, k):
    """Chen et al. (2021) unbiased per-scene pass@k from c of n tries (k <= n)."""
    return np.array([1.0 - (comb(ni - ci, k) / comb(ni, k) if ni - ci >= k else 0.0)
                     for ci, ni in zip(c, n)])


# ---------------------------------------------------------------- load runs
def load_run(task, m):
    d = DSRL + run_name(task, m) + '/'
    eps = [json.loads(l) for l in open(d + 'episodes.jsonl')]
    ev = [json.loads(l) for l in open(d + 'evals.jsonl')]
    td = {(x['round'], x['arm']): x['train_done'] for x in ev}
    act_rounds = sorted(r for (r, a) in td if a == 'actor')
    base_rounds = sorted(r for (r, a) in td if a == 'base')
    per = {s: {'base': [], 'zero': [], 'actor': {}} for s in SEEDS}
    warm = []
    for e in eps:
        if e['mode'] == 'eval':
            s = e['seed']
            if e['arm'] == 'base':
                per[s]['base'].append(int(e['success']))
            elif e['arm'] == 'zero':
                per[s]['zero'].append(int(e['success']))
            elif e['arm'] == 'actor':
                per[s]['actor'][e['round']] = int(e['success'])
        elif e['index'] is not None and e['index'] < 100 and e['actor_decisions'] == 0:
            warm.append(int(e['success']))
    return per, warm, {r: td[(r, 'actor')] for r in act_rounds}, base_rounds


def main():
    tab = pd.read_csv(TABLE).set_index(['task', 'model'])
    cells, seeds_rows, curves = [], [], {}
    for task in TASKS:
        for m in MODELS:
            per, warm, act_td, base_rounds = load_run(task, m)
            t = tab.loc[(task, m)]
            assert all(len(per[s]['base']) == 2 and len(per[s]['zero']) == 1 for s in SEEDS)
            # rounds: best = table's rl_max_at; pooled = all actor rounds with >= 1000 attempts
            best_r = [r for r, a in act_td.items() if a == int(t.rl_max_at)]
            assert len(best_r) == 1, (task, m, act_td, t.rl_max_at)
            best_r = best_r[0]
            pool_r = [r for r, a in act_td.items() if a >= 1000]
            base_c = np.array([sum(per[s]['base']) for s in SEEDS])
            zero = np.array([per[s]['zero'][0] for s in SEEDS])
            rl_best = np.array([per[s]['actor'][best_r] for s in SEEDS])
            rl_pool = np.array([np.mean([per[s]['actor'][r] for r in pool_r]) for s in SEEDS])
            rl_any = np.array([max(per[s]['actor'].values()) for s in SEEDS])
            assert abs(rl_best.mean() - t.rl_max) < 1e-9, (task, m, rl_best.mean(), t.rl_max)
            for i, s in enumerate(SEEDS):
                seeds_rows.append(dict(task=task, model=m, seed=s, base_c=base_c[i], base_n=2,
                                       zero=zero[i], rl_best=rl_best[i], rl_pool=rl_pool[i],
                                       rl_pool_n=len(pool_r), rl_any=rl_any[i],
                                       rl_any_n=len(act_td),
                                       **{f'rl_r{r}': per[s]['actor'][r] for r in act_td}))
            warm = np.array(warm)
            row = dict(task=task, group=GROUP[task], model=m, run=run_name(task, m),
                       attempts=int(t.attempts), best_round=best_r, best_at=int(t.rl_max_at),
                       pool_rounds=len(pool_r),
                       bc_warm_k=int(warm.sum()), bc_warm_n=len(warm), bc_warm=warm.mean(),
                       bc_test_k=int(base_c.sum()), bc_test_n=80, bc_test=base_c.mean() / 2,
                       bc_pass1_all=(warm.sum() + base_c.sum()) / (len(warm) + 80),
                       bc_pass2_emp=(base_c > 0).mean(), zero=zero.mean(),
                       rl_max=t.rl_max, rl_pool=rl_pool.mean(), rl_any=rl_any.mean(),
                       table_base=t.base, reach05=t.reach05)
            # 2. never / sometimes / always
            cls = np.where(base_c == 0, 'never', np.where(base_c == 1, 'sometimes', 'always'))
            for name, rl in [('best', rl_best), ('pool', rl_pool)]:
                gain = rl - base_c / 2
                tot = gain.sum()
                for c in ['never', 'sometimes', 'always']:
                    msk = cls == c
                    row[f'n_{c}'] = int(msk.sum())
                    row[f'P_rl_{c}_{name}'] = rl[msk].mean() if msk.any() else np.nan
                    row[f'rl_from_{c}_{name}'] = rl[msk].sum() / 40  # share of the 40 scenes
                    row[f'gain_{c}_{name}'] = gain[msk].sum() / 40
                    row[f'gain_share_{c}_{name}'] = gain[msk].sum() / tot if abs(tot) > 1e-9 else np.nan
                row[f'gain_{name}'] = tot / 40
            # zero-noise on never scenes (noise 0 lies inside RL's box)
            row['zero_on_never'] = zero[cls == 'never'].mean() if (cls == 'never').any() else np.nan
            # 4. beta-binomial fit: 40 scenes x 2 tries + warm-up as 1-try scenes
            c_all = np.concatenate([base_c, warm])
            n_all = np.concatenate([np.full(40, 2), np.ones(len(warm), int)])
            a, b, ll, atb = fit_bb(c_all, n_all)
            row.update(bb_a=a, bb_b=b, bb_mu=a / (a + b), bb_rho=1 / (a + b + 1), bb_ll=ll,
                       bb_at_bound=atb, bb_mass_p_lt_01=stats.beta.cdf(0.01, a, b),
                       bb_mass_p_lt_001=stats.beta.cdf(0.001, a, b))
            for k in KS:
                row[f'pass{k}'] = float(bb_passk(a, b, k))
                row[f'pass{k}_never'] = float(bb_passk_given(a, b, 0, 2, k))
            row['k_equiv_rlmax'] = k_equiv(a, b, t.rl_max)
            at, bt, _, atbt = fit_bb(base_c, np.full(40, 2))
            row.update(bbT_a=at, bbT_b=bt, bbT_mu=at / (at + bt), bbT_rho=1 / (at + bt + 1), bbT_at_bound=atbt)
            for k in KS:
                row[f'passT{k}'] = float(bb_passk(at, bt, k))
            row['k_equivT_rlmax'] = k_equiv(at, bt, t.rl_max)
            # bootstrap over scenes (test seeds and warm-up separately)
            boots = []
            for _ in range(NBOOT):
                i1 = RNG.integers(0, 40, 40)
                i2 = RNG.integers(0, len(warm), len(warm))
                ab = fit_bb(np.concatenate([base_c[i1], warm[i2]]), n_all)
                boots.append(ab[:2])
            boots = np.array(boots)
            for k in KS:
                pk = bb_passk(boots[:, 0], boots[:, 1], k)
                row[f'pass{k}_lo'], row[f'pass{k}_hi'] = np.percentile(pk, [5, 95])
            keq = np.array([k_equiv(x, y, t.rl_max) for x, y in boots])
            row['k_equiv_lo'], row['k_equiv_hi'] = np.percentile(keq, [5, 95])
            kg = np.unique(np.round(np.logspace(0, 3, 60), 3))
            curves[(task, m)] = dict(k=kg, mid=bb_passk(a, b, kg),
                                     lo=np.percentile(bb_passk(boots[:, :1], boots[:, 1:], kg[None]), 5, axis=0),
                                     hi=np.percentile(bb_passk(boots[:, :1], boots[:, 1:], kg[None]), 95, axis=0))
            row['rl_minus_pass2_emp'] = t.rl_max - row['bc_pass2_emp']
            row['rl_minus_pass10'] = t.rl_max - row['pass10']
            row['rl_over_pass10'] = t.rl_max / row['pass10']
            # model-free overdispersion: share of 1-of-2 scenes vs binomial expectation
            mu_t = base_c.mean() / 2
            row['split_obs'] = (base_c == 1).mean()
            row['split_binom'] = 2 * mu_t * (1 - mu_t)
            row['rho_mom'] = 1 - row['split_obs'] / row['split_binom'] if row['split_binom'] > 0 else np.nan
            cells.append(row)
            print(f'{task:24s} {m:6s} warm {row["bc_warm"]:.2f} test {row["bc_test"]:.2f} '
                  f'zero {row["zero"]:.2f} rl {t.rl_max:.3f} | n/s/a {row["n_never"]}/{row["n_sometimes"]}/{row["n_always"]} '
                  f'| bb mu {row["bb_mu"]:.2f} rho {row["bb_rho"]:.2f} p@10 {row["pass10"]:.2f} '
                  f'p@1000 {row["pass1000"]:.2f} keq {row["k_equiv_rlmax"]:.1f}', flush=True)
    cells = pd.DataFrame(cells)
    seeds = pd.DataFrame(seeds_rows)
    cells.to_csv(f'{OUT}/cells.csv', index=False)
    seeds.to_csv(f'{OUT}/seeds.csv', index=False)
    np.save(f'{OUT}/_curves.npy', {f'{k[0]}|{k[1]}': v for k, v in curves.items()}, allow_pickle=True)

    summary = {}
    # ---------------------------------------------- 2. pooled decomposition over 40 cells
    dec = {}
    for name in ['best', 'pool']:
        out = {}
        for c in ['never', 'sometimes', 'always']:
            n_c = cells[f'n_{c}'].sum()
            out[f'n_{c}'] = int(n_c)
            out[f'P_rl_{c}'] = float((cells[f'P_rl_{c}_{name}'].fillna(0) * cells[f'n_{c}']).sum() / n_c)
            out[f'gain_share_{c}'] = float(cells[f'gain_{c}_{name}'].sum() / cells[f'gain_{name}'].sum())
        dec[name] = out
    # by trend group
    for g in ['falling', 'flat', 'rising']:
        sub = cells[cells.group == g]
        dec[f'best_{g}'] = {c: float(sub[f'gain_{c}_best'].sum() / sub['gain_best'].sum())
                            for c in ['never', 'sometimes', 'always']}
    # by model
    for m in MODELS:
        sub = cells[cells.model == m]
        dec[f'best_{m}'] = {**{f'share_{c}': float(sub[f'gain_{c}_best'].sum() / sub['gain_best'].sum())
                               for c in ['never', 'sometimes', 'always']},
                            **{f'P_rl_{c}': float((sub[f'P_rl_{c}_best'].fillna(0) * sub[f'n_{c}']).sum() / sub[f'n_{c}'].sum())
                               for c in ['never', 'sometimes', 'always']}}
    summary['decomposition'] = dec

    # ---------------------------------------------- 3. task-level union
    b1 = pd.read_csv(B1)
    b1t = b1[b1.seed.isin(SEEDS)]
    union_rows = []
    for task in TASKS:
        s = seeds[seeds.task == task]
        g = s.groupby('seed').agg(bc_c=('base_c', 'sum'), zero_c=('zero', 'sum'),
                                  rl_best_any=('rl_best', 'max'), rl_any=('rl_any', 'max'),
                                  rl_pool_any=('rl_pool', lambda x: float((x > 0).any())))
        g['bc_any'] = ((g.bc_c + g.zero_c) > 0)
        row = dict(task=task, group=GROUP[task], n_scenes=40,
                   bc_union_tries=15, bc_union_solved=int(g.bc_any.sum()),
                   bc_base_only_solved=int((g.bc_c > 0).sum()),
                   rl_any_solved=int(g.rl_any.sum()),
                   rl_best_any_solved=int(g.rl_best_any.sum()),
                   rl_any_not_bc=int((g.rl_any.astype(bool) & ~g.bc_any).sum()),
                   rl_best_not_bc=int((g.rl_best_any.astype(bool) & ~g.bc_any).sum()),
                   bc_not_rl_any=int((~g.rl_any.astype(bool) & g.bc_any).sum()),
                   neither=int((~g.rl_any.astype(bool) & ~g.bc_any).sum()))
        if task == 'LiftTray':
            extra = b1t.groupby('seed').agg(c=('bc_c', 'sum'), z=('zero', 'sum'))
            g = g.join(extra)
            g['bc_any_b1'] = (g.bc_c + g.zero_c + g.c + g.z) > 0
            row.update(bc_union_tries_b1=15 + 33, bc_union_solved_b1=int(g.bc_any_b1.sum()),
                       rl_any_not_bc_b1=int((g.rl_any.astype(bool) & ~g.bc_any_b1).sum()),
                       rl_best_not_bc_b1=int((g.rl_best_any.astype(bool) & ~g.bc_any_b1).sum()))
        nb = g.index[(g.rl_any.astype(bool) & ~g.bc_any)]
        row['rl_best_succ_total'] = int(s.rl_best.sum())
        row['rl_best_succ_on_bc_never'] = int(s[s.seed.isin(g.index[~g.bc_any])].rl_best.sum())
        who = s[s.seed.isin(nb)].groupby('model').rl_any.sum().reindex(MODELS).fillna(0).astype(int)
        row['rl_only_by_model'] = ' '.join(f'{m}:{v}' for m, v in who.items())
        wb = s[s.seed.isin(g.index[~g.bc_any])]
        row['bc_never_scenes_rl_tries'] = int(sum(wb[[c for c in wb.columns if c.startswith('rl_r')]].notna().sum()))
        row['bc_never_scenes_rl_succ'] = int(np.nansum(wb[[c for c in wb.columns if c.startswith('rl_r')]].values))
        union_rows.append(row)
    union = pd.DataFrame(union_rows)
    summary['union'] = dict(scenes=int(union.n_scenes.sum()), bc_never=int((union.n_scenes - union.bc_union_solved).sum()),
                            rl_any_not_bc=int(union.rl_any_not_bc.sum()), rl_best_not_bc=int(union.rl_best_not_bc.sum()),
                            bc_not_rl=int(union.bc_not_rl_any.sum()),
                            rl_tries_on_bc_never=int(union.bc_never_scenes_rl_tries.sum()),
                            rl_succ_on_bc_never=int(union.bc_never_scenes_rl_succ.sum()),
                            rl_best_succ_total=int(union.rl_best_succ_total.sum()),
                            rl_best_succ_on_bc_never=int(union.rl_best_succ_on_bc_never.sum()))
    union.to_csv(f'{OUT}/union.csv', index=False)
    print(union.to_string())

    # ---------------------------------------------- 4. validation on b1 LiftTray (10 tries/scene)
    val_rows = []
    gof_rows = []
    for gen in ['2M', '6M', '12M']:
        d = b1[b1.generator == gen].reset_index(drop=True)
        cc, nn = d.bc_c.values, d.bc_n.values
        obs = {k: passk_unbiased(cc, nn, k).mean() for k in [1, 2, 3, 5, 10]}
        obs40 = {k: passk_unbiased(cc[d.seed.isin(SEEDS)], nn[d.seed.isin(SEEDS)], k).mean()
                 for k in [1, 2, 3, 5, 10]}
        # (V3) fit on all 10 tries, goodness of fit, zero inflation
        a10, b10, ll10, _ = fit_bb(cc, nn)
        pi0, za, zb, zll = fit_zibb(cc, nn)
        hist_obs = np.bincount(cc, minlength=11)
        pmf = stats.betabinom.pmf(np.arange(11), 10, a10, b10) * len(cc)
        gof_rows.append(dict(generator=gen, a10=a10, b10=b10, mu10=a10 / (a10 + b10),
                             rho10=1 / (a10 + b10 + 1), zero_obs=int(hist_obs[0]),
                             zero_pred=float(pmf[0]), zi_pi0=pi0, zi_lr=2 * (zll - ll10),
                             zi_p=float(stats.chi2.sf(max(2 * (zll - ll10), 0), 1) / 2),
                             hist_obs=hist_obs.tolist(), hist_pred=np.round(pmf, 1).tolist(),
                             **{f'pass{k}_fit10': float(bb_passk(a10, b10, k)) for k in KS}))
        # (V1) honest out-of-sample: the cell's own fit (DSRL run: 40 scenes x 2 + warm-up)
        cr = cells[(cells.task == 'LiftTray') & (cells.model == gen)].iloc[0]
        for k in [1, 2, 5, 10]:
            val_rows.append(dict(generator=gen, design='V1 run fit -> b1 same 40 scenes', k=k,
                                 pred=float(bb_passk(cr.bb_a, cr.bb_b, k)), pred_sd=np.nan,
                                 obs=obs40[k], err=float(bb_passk(cr.bb_a, cr.bb_b, k)) - obs40[k]))
            val_rows.append(dict(generator=gen, design='V1t run test-only fit -> b1 same 40 scenes', k=k,
                                 pred=float(bb_passk(cr.bbT_a, cr.bbT_b, k)), pred_sd=np.nan,
                                 obs=obs40[k], err=float(bb_passk(cr.bbT_a, cr.bbT_b, k)) - obs40[k]))
        # (V2) subsample b1: 40 scenes x 2 of 10 tries + 80 other scenes x 1 try; predict all-120 pass@k
        for design in ['V2 40x2 + 80x1 (run design)', 'V2b 40x2 only', 'V2c 120x2']:
            preds = {k: [] for k in [1, 2, 3, 5, 10]}
            for _ in range(400):
                perm = RNG.permutation(len(cc))
                if design.startswith('V2c'):
                    i2, i1 = perm, perm[:0]
                else:
                    i2, i1 = perm[:40], perm[40:] if design.startswith('V2 ') else perm[:0]
                c2 = RNG.hypergeometric(cc[i2], nn[i2] - cc[i2], 2)
                c1 = RNG.hypergeometric(cc[i1], nn[i1] - cc[i1], 1) if len(i1) else np.array([], int)
                a, b, _, _ = fit_bb(np.concatenate([c2, c1]),
                                    np.concatenate([np.full(len(i2), 2), np.ones(len(i1), int)]))
                for k in preds:
                    preds[k].append(float(bb_passk(a, b, k)))
            for k in preds:
                p = np.array(preds[k])
                val_rows.append(dict(generator=gen, design=design, k=k, pred=p.mean(), pred_sd=p.std(),
                                     obs=obs[k], err=p.mean() - obs[k],
                                     rmse=float(np.sqrt(np.mean((p - obs[k]) ** 2)))))
    # class calibration: 2-try classes in the DSRL run vs b1's 10 fresh tries on the same 40 scenes
    cal = []
    for gen in ['2M', '6M', '12M']:
        s2 = seeds[(seeds.task == 'LiftTray') & (seeds.model == gen)].set_index('seed')
        bb = b1[(b1.generator == gen) & b1.seed.isin(SEEDS)].set_index('seed')
        j = s2.join(bb[['bc_c', 'bc_n', 'rl_c', 'rl_n']])
        for cname, msk in [('never(2)', j.base_c == 0), ('sometimes(2)', j.base_c == 1),
                           ('always(2)', j.base_c == 2), ('never(2+10)', (j.base_c == 0) & (j.bc_c == 0)),
                           ('never(10, b1 only)', j.bc_c == 0)]:
            sub = j[msk]
            cal.append(dict(generator=gen, cls=cname, n=len(sub), b1_bc_rate=sub.bc_c.sum() / max(sub.bc_n.sum(), 1),
                            b1_zero_of10=int((sub.bc_c == 0).sum()), rl_best=sub.rl_best.mean(),
                            rl_pool=sub.rl_pool.mean(), b1_rl=sub.rl_c.sum() / max(sub.rl_n.sum(), 1)))
    cal = pd.DataFrame(cal)
    cal.to_csv(f'{OUT}/class_calibration_b1.csv', index=False)
    print(cal.to_string())
    val = pd.DataFrame(val_rows)
    gof = pd.DataFrame(gof_rows)
    val.to_csv(f'{OUT}/validation_b1.csv', index=False)
    gof.to_csv(f'{OUT}/validation_b1_fit10.csv', index=False)
    print(val.to_string())
    print(gof.to_string())

    # ---------------------------------------------- 5. Spearman within task, pass@k vs rl_max
    sp_rows = []
    metrics = (['bc_test', 'bc_warm', 'bc_pass1_all', 'bc_pass2_emp', 'zero'] + [f'pass{k}' for k in KS]
               + [f'passT{k}' for k in [10, 100, 1000]])
    for task in TASKS:
        sub = cells[cells.task == task].set_index('model').loc[MODELS]
        r = dict(task=task, group=GROUP[task])
        for mtr in metrics:
            rho = stats.spearmanr(sub[mtr].round(2), sub.rl_max).statistic
            r[mtr] = rho
        r['order_rl'] = ' > '.join(sub.rl_max.sort_values(ascending=False).index)
        r['order_pass1'] = ' > '.join(sub.pass1.sort_values(ascending=False).index)
        r['order_pass1000'] = ' > '.join(sub.pass1000.sort_values(ascending=False).index)
        # crossing: model ranks at k=1 vs k=1000 under the fit
        r['rank_flip_1_1000'] = stats.spearmanr(sub.pass1.round(2), sub.pass1000.round(2)).statistic
        # crossings: pairs (earlier model e, later model l) with l > e at k=1 but l < e at k=K
        for K in [2, 10, 100]:
            col = 'bc_pass2_emp' if K == 2 else f'pass{K}'
            p1 = sub.bc_test if K == 2 else sub.pass1
            cr = []
            for i, e in enumerate(MODELS):
                for l in MODELS[i + 1:]:
                    if p1[l] > p1[e] + 0.005 and round(sub.loc[l, col], 2) < round(sub.loc[e, col], 2):
                        cr.append(f'{l}<{e}')
            r[f'crossings_k{K}'] = ';'.join(cr)
            r[f'n_cross_k{K}'] = len(cr)
        sp_rows.append(r)
    sp = pd.DataFrame(sp_rows)
    mean_row = dict(task='MEAN over 8 tasks', group='', **{mtr: sp[mtr].mean() for mtr in metrics + ['rank_flip_1_1000']})
    sp = pd.concat([sp, pd.DataFrame([mean_row])], ignore_index=True)
    for g in ['falling', 'flat']:
        sub = sp[sp.group == g]
        sp = pd.concat([sp, pd.DataFrame([dict(task=f'MEAN {g}', group=g,
                                                **{mtr: sub[mtr].mean() for mtr in metrics + ['rank_flip_1_1000']})])],
                       ignore_index=True)
    sp.loc[sp.task == 'MEAN over 8 tasks', 'n_tasks_defined_pass1000'] = int(sp.pass1000.iloc[:8].notna().sum())
    sp.to_csv(f'{OUT}/spearman.csv', index=False)
    print(sp.to_string())
    # permutation null for the mean within-task rho (5 models -> rho is coarse)
    null = []
    for _ in range(20000):
        null.append(np.mean([stats.spearmanr(np.arange(5), RNG.permutation(5)).statistic for _ in range(8)]))
    null = np.array(null)
    summary['spearman_null_mean8_sd'] = float(null.std())
    summary['spearman_mean'] = {mtr: float(sp.loc[sp.task == 'MEAN over 8 tasks', mtr].iloc[0]) for mtr in metrics}
    summary['spearman_p_two_sided'] = {mtr: float(np.mean(np.abs(null) >= abs(summary['spearman_mean'][mtr]) - 1e-12))
                                       for mtr in metrics}
    dw = cells.bc_warm - cells.bc_test
    summary['warm_minus_test'] = dict(mean=float(dw.mean()), n_pos=int((dw > 0).sum()),
                                      wilcoxon_p=float(stats.wilcoxon(dw).pvalue))
    summary['by_model'] = cells.groupby('model')[['bc_test', 'bc_warm', 'zero', 'bc_pass2_emp', 'pass10', 'rl_max',
                                                  'rl_minus_pass2_emp', 'rl_minus_pass10', 'rho_mom', 'bb_rho',
                                                  'n_never']].mean().loc[MODELS].to_dict(orient='index')
    summary['by_group_model'] = cells.groupby(['group', 'model'])[['rl_max', 'bc_test', 'bc_pass2_emp', 'pass10',
                                                                   'rl_minus_pass10']].mean().reset_index().to_dict(orient='records')
    summary['P_rl_never_vs_pred'] = dict(
        P_rl_never_best=float((cells.P_rl_never_best.fillna(0) * cells.n_never).sum() / cells.n_never.sum()),
        **{f'bc_pass{k}_never_pred': float((cells[f'pass{k}_never'] * cells.n_never).sum() / cells.n_never.sum())
           for k in KS})
    summary['k_equiv_median'] = float(cells.k_equiv_rlmax.median())
    summary['k_equiv_by_model'] = cells.groupby('model').k_equiv_rlmax.median().to_dict()
    summary['k_equiv_by_group'] = cells.groupby('group').k_equiv_rlmax.median().to_dict()
    summary['cells_rl_above_bc_pass2_emp'] = int((cells.rl_max > cells.bc_pass2_emp).sum())
    summary['cells_rl_above_pass10'] = int((cells.rl_max > cells.pass10).sum())
    summary['cells_rl_above_pass100'] = int((cells.rl_max > cells.pass100).sum())
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main()
