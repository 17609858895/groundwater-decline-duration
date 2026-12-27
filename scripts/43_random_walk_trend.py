# -*- coding: utf-8 -*-
"""Five-year trend of declines still under way in random walks without drift, beside the observed and trend-free values of 39_trend_free_checks.py.
The walks are generated as in 31_trend_free_series.py (year-to-year changes of each well, centred).
usage: python 43_random_walk_trend.py [repeats]     output: results/random_walk_trend.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from importlib.machinery import SourceFileLoader
ROOT = Path(__file__).resolve().parents[1]; NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 3; tf = SourceFileLoader("tf", str(ROOT / "scripts/31_trend_free_series.py")).load_module(); rows = []
def trends(M, **key):
    b5 = tf.slope5(M); S, _, _ = tf.spells(b5); S = S[S[:, 4] == 0]; w, a, dur = S[:, 0], S[:, 1], S[:, 2] - S[:, 1]; ag, tr = [], []
    for k in range(31): m = dur >= k; v = b5[w[m], a[m] + k]; v = v[np.isfinite(v)]; ag.append(np.full(len(v), k)); tr.append(v)
    ag, tr = np.concatenate(ag), np.concatenate(tr)
    for l, m in (("0-3 yr", ag <= 3), ("4-10 yr", (ag > 3) & (ag <= 10)), (">10 yr", ag > 10)): rows.append(dict(key, what="median trend by elapsed time", group=l, value=float(np.median(tr[m])), n=int(m.sum())))
    q = dur > 10; v = b5[w[q], a[q] + 10]; v = v[np.isfinite(v)]
    for l, z in (("trend above zero in year 10", v > 0), ("trend above 0.1 in year 10", v >= .1)): rows.append(dict(key, what=l, group="all", value=float(z.mean()), n=len(v)))
for tag, cache in (("training", "data_cache"), ("external", "data_cache_ext")):
    M = np.load(ROOT / cache / "panel_depth.npy").astype(np.float32); obs = ~np.isnan(M); nW, nT = M.shape; trends(M, set=tag, series="observed", rep=0)
    x = np.arange(nT, dtype=np.float32)[None, :]; n = obs.sum(1); mx = np.where(obs, x, 0).sum(1) / n; dx = np.where(obs, x - mx[:, None], 0); my = np.nanmean(M, 1); sl = (dx * np.where(obs, M - my[:, None], 0)).sum(1) / (dx ** 2).sum(1); sd = np.nanstd(M - my[:, None] - sl[:, None] * (x - mx[:, None]), 1).astype(np.float32); del dx
    pr = obs[:, 1:] & obs[:, :-1]; m_ = pr.sum(1); few = m_ < 5; E = np.where(pr, M[:, 1:] - M[:, :-1], 0); E = np.where(pr, E - (E.sum(1) / np.maximum(m_, 1))[:, None], 0).astype(np.float32); E = np.take_along_axis(E, np.argsort(~pr, axis=1, kind="stable"), 1)
    for rep in range(NREP):
        rs = np.random.default_rng(100 + rep); ix = (rs.random((nW, nT + 40), dtype=np.float32) * np.maximum(m_, 1)[:, None]).astype(np.int32); I = np.empty((nW, nT + 40), np.float32)
        for c in range(0, nW, 20000): I[c:c + 20000] = np.take_along_axis(E[c:c + 20000], ix[c:c + 20000].astype(np.int64), 1)
        del ix; I[few] = rs.standard_normal((int(few.sum()), nT + 40), dtype=np.float32) * (sd[few] * .3)[:, None]; X = np.cumsum(I, 1, dtype=np.float32)[:, 40:]; del I; X = X.copy(); X[~obs] = np.nan; trends(X, set=tag, series="random walk", rep=rep + 1); print(tag, rep + 1, flush=True)
D = pd.DataFrame(rows); D.to_csv(ROOT / "results/random_walk_trend.csv", index=False); print(D.groupby(["set", "what", "group", "series"], sort=False).value.mean().unstack().round(3).to_string())
