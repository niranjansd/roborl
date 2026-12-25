"""Our "value heads" for advantage-conditioned RL (vla/advantages.py): a small network, separate from the policy, that
reads what the policy sees (pooled image tokens of the frozen backbone, the state, the task) plus the episode clock
and predicts, for every frame of a recorded rollout:

    success      P(the episode succeeds)                                BCE
    completion   t/T on successful episodes, 0 on failed ones           MSE on a sigmoid (so it learns completion x P)
    return       the score-exact return-to-go G_t = sum_{tau >= t} g . dm_tau (per-task standardised)   MSE

The 1st-place solution (RoboEvalSolution) puts these on its policy as heads (success, completion, 5 stage
probabilities, 11 behaviour-to-go metrics) and records the collecting policy's own predictions during the rollout;
its baseline adds them up into the expected return (data/score_reward.py value_blocks). Our backbone is frozen and
our expert is small, so the heads live in their own network, trained after the collect on the collect's frames, and
the return is regressed directly instead of assembled from stage and behaviour heads. The baseline must not have seen
the episode it scores (the winner's predictions are out of sample by construction), so every frame's prediction comes
from a model trained on the other folds: K folds by episode, stratified by task (fit_oof).

Input: 12 pooled tokens (vla/rl_prep.py: 2 x 2 blocks of each camera's 8 x 8 grid, LayerNorm then Linear 960 -> d,
plus a learned position per token), a state token (normalised state, MLP), a clock token (env step / step budget,
MLP: a valid baseline may depend on time; the winner's heads see only images and state), a [CLS] token plus the task
embedding; a pre-norm Transformer encoder; three outputs read off [CLS].
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueNet(nn.Module):
    def __init__(self, width: int = 960, n_tok: int = 12, d: int = 256, layers: int = 3, heads: int = 4,
                 n_tasks: int = 8, state_dim: int = 30, dropout: float = 0.1):
        super().__init__()
        self.tok_norm = nn.LayerNorm(width)
        self.tok = nn.Linear(width, d)
        self.pos = nn.Parameter(torch.randn(n_tok, d) * 0.02)
        self.state = nn.Sequential(nn.Linear(state_dim, d), nn.GELU(), nn.Linear(d, d))
        self.clock = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.task = nn.Embedding(n_tasks, d)
        self.cls = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))

    def forward(self, tok, state_n, clock, task):
        """tok [B, 12, W], state_n [B, 30], clock [B] in [0, 1], task [B] -> [B, 3]: success logit, completion logit,
        standardised return."""
        x = self.tok(self.tok_norm(tok.float())) + self.pos
        head = torch.stack([self.cls + self.task(task), self.state(state_n.float()), self.clock(clock.float()[:, None])], 1)
        h = self.enc(torch.cat([head, x], 1))
        return self.out(h[:, 0])


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Rank AUC (RoboEvalSolution compute_advantages._auc)."""
    pos, neg = score[label > 0.5], score[label <= 0.5]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.r_[pos, neg], kind="stable")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def folds_by_episode(ep_id: np.ndarray, task: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Fold of every row: the episodes of each task shuffled and dealt round-robin into k folds."""
    rng = np.random.default_rng(seed)
    uniq, first = np.unique(ep_id, return_index=True)
    ep_task = task[first]
    fold_of = np.zeros(len(uniq), np.int64)
    for t in np.unique(ep_task):
        idx = np.flatnonzero(ep_task == t)
        idx = idx[rng.permutation(len(idx))]
        fold_of[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
    return fold_of[np.searchsorted(uniq, ep_id)]


def _rows(arr, idx: np.ndarray) -> np.ndarray:
    """arr[idx] read in ascending order (memory-mapped tokens), returned in idx's order."""
    order = np.argsort(idx, kind="stable")
    out = np.empty((len(idx),) + arr.shape[1:], arr.dtype)
    out[order] = arr[idx[order]]
    return out


def fit_oof(tokens, state_n: np.ndarray, clock: np.ndarray, task: np.ndarray, y_succ: np.ndarray,
            y_comp: np.ndarray, y_ret: np.ndarray, ep_id: np.ndarray, *, folds: int = 4, steps: int = 3000,
            batch: int = 256, lr: float = 3e-4, weight_decay: float = 0.05, warmup: int = 200, seed: int = 0,
            device: str = "cuda", log=print, model_kw: dict | None = None) -> tuple[np.ndarray, dict]:
    """Out-of-fold predictions for every row: [N, 3] = (P(success), completion, standardised return), each row
    predicted by the model that did not train on its episode. Rows sample uniformly within the training folds.
    Returns (pred, diagnostics)."""
    N = len(task)
    fold = folds_by_episode(ep_id, task, folds, seed)
    pred = np.full((N, 3), np.nan, np.float32)
    diag = {"folds": folds, "steps": steps, "batch": batch, "lr": lr, "per_fold": []}
    dev = torch.device(device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=dev)  # noqa: E731
    for k in range(folds):
        t0 = time.time()
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        if not len(te):
            continue
        if not len(tr):  # a single episode: nothing to learn from out of sample
            pred[te] = (0.5, 0.0, 0.0)
            diag["per_fold"].append({"fold": k, "train": 0, "test": int(len(te)), "note": "no training rows"})
            continue
        torch.manual_seed(seed * 100 + k)
        net = ValueNet(width=tokens.shape[-1], n_tok=tokens.shape[1], **(model_kw or {})).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
        rng = np.random.default_rng(seed * 100 + k)
        net.train()
        ema_l = None
        for s in range(steps):
            f = min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps))))
            for gr in opt.param_groups:
                gr["lr"] = lr * f
            idx = tr[rng.integers(0, len(tr), batch)]
            with amp:
                o = net(T(_rows(tokens, idx), torch.float16), T(state_n[idx]), T(clock[idx]),
                        T(task[idx], torch.long)).float()
            ls = F.binary_cross_entropy_with_logits(o[:, 0], T(y_succ[idx]))
            lc = F.mse_loss(torch.sigmoid(o[:, 1]), T(y_comp[idx]))
            lr_ = F.mse_loss(o[:, 2], T(y_ret[idx]))
            loss = ls + lc + lr_
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            lv = float(loss.detach()) if s % 50 == 0 else None
            if lv is not None:
                ema_l = lv if ema_l is None else 0.9 * ema_l + 0.1 * lv
        net.eval()
        out = []
        with torch.no_grad(), amp:
            for b in range(0, len(te), 2048):
                idx = te[b:b + 2048]
                o = net(T(_rows(tokens, idx), torch.float16), T(state_n[idx]), T(clock[idx]),
                        T(task[idx], torch.long)).float()
                out.append(torch.stack([torch.sigmoid(o[:, 0]), torch.sigmoid(o[:, 1]), o[:, 2]], 1).cpu().numpy())
        pred[te] = np.concatenate(out)
        p = pred[te]
        bce = float(np.mean(-(y_succ[te] * np.log(np.clip(p[:, 0], 1e-6, 1)) +
                              (1 - y_succ[te]) * np.log(np.clip(1 - p[:, 0], 1e-6, 1)))))
        vr = float(np.var(y_ret[te]))
        row = {"fold": k, "train": int(len(tr)), "test": int(len(te)), "train_loss_end": ema_l, "test_bce": bce,
               "test_auc": auc(p[:, 0], y_succ[te]),
               "test_ret_r2": float(1 - np.mean((p[:, 2] - y_ret[te]) ** 2) / vr) if vr > 0 else None,
               "test_comp_mse": float(np.mean((p[:, 1] - y_comp[te]) ** 2)), "seconds": round(time.time() - t0, 1)}
        diag["per_fold"].append(row)
        log("value fold %d: train %d test %d rows, loss %.3f, test BCE %.3f AUC %.3f return R2 %s (%.0fs)" % (
            k, len(tr), len(te), ema_l or float("nan"), bce, row["test_auc"],
            "nan" if row["test_ret_r2"] is None else f"{row['test_ret_r2']:.3f}", row["seconds"]))
        del net, opt
    return pred, diag
