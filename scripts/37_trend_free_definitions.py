# -*- coding: utf-8 -*-
"""
37_trend_free_definitions.py
Observed declines against series without a trend (as in 31_trend_free_series.py, first-order autoregressive series) under other definitions of a decline:
trend thresholds of 0.05, 0.25 and 0.5 m/yr for onset and end, and an end at a trend of zero.   usage: python 37_trend_free_definitions.py [repeats]
"""
import numpy as np, pandas as pd, sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from importlib import import_module
from lifelines import KaplanMeierFitter
sys.path.insert(0, str(Path(__file__).resolve().parent)); T = import_module("31_trend_free_series"); ROOT = T.ROOT; R = T.R; NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DEFS = {"0.1 m/yr, end at -0.1 (main)": (0.10, 0.10), "0.05 m/yr": (0.05, 0.05), "0.25 m/yr": (0.25, 0.25), "0.5 m/yr": (0.5, 0.5), "0.1 m/yr, end at zero": (0.10, 0.0)}
def summ(b5, depth, on, end):
    T.DELTA, T.END = on, end; S, _, _ = T.spells(b5); S = S[S[:, 4] == 0]; d, v, dp = S[:, 2] - S[:, 1], S[:, 3] == 1, depth[S[:, 0]]; r = dict(declines=len(S)); k = KaplanMeierFitter().fit(d, v); r["median"] = k.median_survival_time_
    for y in (5, 10, 20): r[f"S{y}"] = float(k.predict(y))
    for l, m in (("lt15m", dp < 15), ("gt30m", dp > 30)):
        q = KaplanMeierFitter().fit(d[m], v[m]); r[f"S10_{l}"], r[f"S20_{l}"] = float(q.predict(10)), float(q.predict(20))
    return r
if __name__ == "__main__":
    t0 = time.time(); C = ROOT / "data_cache"; M = np.load(C / "panel_depth.npy").astype(np.float32); ab = np.load(C / "panel_absdepth.npy"); depth = np.where(ab, np.nanmedian(M, 1), np.nan); obs = ~np.isnan(M); nW, nT = M.shape; x = np.arange(nT, dtype=np.float32)[None, :]; rows = []
    b5 = T.slope5(M); rows += [dict(definition=k, series="observed", rep=0, **summ(b5, depth, *v)) for k, v in DEFS.items()]; print("observed", "%.0fs" % (time.time() - t0), flush=True)
    n = obs.sum(1); mx = np.where(obs, x, 0).sum(1) / n; my = np.nanmean(M, 1); dx = np.where(obs, x - mx[:, None], 0); sl = (dx * np.where(obs, M - my[:, None], 0)).sum(1) / (dx ** 2).sum(1); r_ = (M - my[:, None] - sl[:, None] * (x - mx[:, None])).astype(np.float32)
    pr = obs[:, 1:] & obs[:, :-1]; p, q = np.where(pr, r_[:, :-1], 0), np.where(pr, r_[:, 1:], 0); ph = (p * q).sum(1) / np.maximum(0.5 * ((p ** 2).sum(1) + (q ** 2).sum(1)), 1e-9); m_ = pr.sum(1); phi = np.clip((ph + 2 / np.maximum(m_, 4)) / (1 - 4 / np.maximum(m_, 8)), 0, 0.98).astype(np.float32); sd = np.nanstd(r_, 1).astype(np.float32); del p, q
    E = np.where(pr, r_[:, 1:] - phi[:, None] * r_[:, :-1], 0); E = np.where(pr, E - (E.sum(1) / np.maximum(m_, 1))[:, None], 0).astype(np.float32); E = np.take_along_axis(E, np.argsort(~pr, axis=1, kind="stable"), 1)
    for rep in range(NREP):
        rs = np.random.default_rng(500 + rep); y = np.zeros(nW, np.float32); X = np.empty((nW, nT), np.float32); few = m_ < 5; s_ = sd * np.sqrt(1 - phi ** 2)
        for t in range(nT + 40):
            i = (rs.random(nW, dtype=np.float32) * np.maximum(m_, 1)).astype(np.int64); e = np.where(few, rs.standard_normal(nW, dtype=np.float32) * s_, E[np.arange(nW), i]); y = phi * y + e
            if t >= 40: X[:, t - 40] = y
        X[~obs] = np.nan; b = T.slope5(X); rows += [dict(definition=k, series="no trend", rep=rep + 1, **summ(b, depth, *v)) for k, v in DEFS.items()]; print(rep + 1, "%.0fs" % (time.time() - t0), flush=True)
    D = pd.DataFrame(rows); D.to_csv(R / "trend_free_definitions.csv", index=False); print(D.groupby(["definition", "series"], sort=False).mean(numeric_only=True).drop(columns="rep").round(3).to_string())
