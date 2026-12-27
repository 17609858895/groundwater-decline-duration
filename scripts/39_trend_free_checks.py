# -*- coding: utf-8 -*-
"""Further comparisons between observed and trend-free series behind the discussion.
 state after ten years: declines not reversed after ten years, share with a level still falling (five-year trend above zero) and share deeper at the last year than in the tenth
 net deepening by recorded duration; return of the initial level at equal loss (trend-free declines weighted to the loss distribution of the observed ones)
 five-year trend by elapsed time; shares not reversed by country and by aquifer system
usage: python 39_trend_free_checks.py [repeats]     output: results/trend_free_checks.csv"""
import sys, time, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore")
from pathlib import Path
from importlib.machinery import SourceFileLoader
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 2; tf = SourceFileLoader("tf", str(ROOT / "scripts/31_trend_free_series.py")).load_module()
rows = []; LB = [0.5, 1, 2, 4, 8, 1e9]
def km(d, e, t): return float(KaplanMeierFitter().fit(d, e).predict(t))
def measure(M, reg, tag, nm, rep, aq=None):
    put = lambda what, group, v, n: rows.append(dict(set=tag, series=nm, rep=rep, what=what, group=group, value=float(v), n=int(n)))
    b5 = tf.slope5(M); S, st, last = tf.spells(b5); S = S[S[:, 4] == 0]; w, a, e, ev = S[:, 0], S[:, 1], S[:, 2], S[:, 3] == 1; dur = e - a; F = pd.DataFrame(M).ffill(axis=1).values.astype(np.float32); base = F[w, np.clip(a - 4, 0, None)]; net = F[w, e] - base
    # declines not reversed after ten years (still under way in the eleventh year)
    q = np.flatnonzero(dur > 10); b = b5[w[q], a[q] + 10]; ok = np.isfinite(b); put("trend above zero in year 10", "all", np.mean(b[ok] > 0), ok.sum()); put("trend above 0.1 in year 10", "all", np.mean(b[ok] >= .1), ok.sum()); put("level at the end deeper than in year 10", "all", np.mean(F[w[q], e[q]] > F[w[q], a[q] + 10]), len(q))
    if aq is not None:
        for i, l in aq[1].items(): z = q[aq[0][w[q]] == i]; v = b5[w[z], a[z] + 10]; v = v[np.isfinite(v)]; put("trend above zero in year 10", l, np.mean(v > 0) if len(v) else np.nan, len(v))
    # net deepening
    for l, m in (("<5 yr", dur < 5), ("5-9 yr", (dur >= 5) & (dur <= 9)), (">=10 yr", dur >= 10)): put("share of net deepening", l, np.nansum(net[m]) / np.nansum(net), m.sum()); put("share of declines", l, m.mean(), m.sum()); put("median net deepening", l, np.nanmedian(net[m]), m.sum())
    # trend by elapsed time, over well-years under way
    ag, tr = [], []
    for k in range(0, 31): m = dur >= k; v = b5[w[m], a[m] + k]; v = v[np.isfinite(v)]; ag.append(np.full(len(v), k)); tr.append(v)
    ag, tr = np.concatenate(ag), np.concatenate(tr)
    for l, m in (("0-3 yr", ag <= 3), ("4-10 yr", (ag > 3) & (ag <= 10)), (">10 yr", ag > 10)): put("median trend by elapsed time", l, np.median(tr[m]), m.sum())
    # trend at onset by final length
    for l, m in (("<5 yr", dur < 5), (">=10 yr", dur >= 10)): v = b5[w[m], np.minimum(a[m] + 2, e[m])]; put("median trend two years after onset", l, np.nanmedian(v), m.sum())
    for r in np.unique(reg): 
        m = reg[w] == r
        if m.sum() >= 200: put("not reversed after 5 yr", r, km(dur[m], ev[m], 5), m.sum()); put("not reversed after 10 yr", r, km(dur[m], ev[m], 10), m.sum())
    # return of the initial level, declines of >= 10 yr and < 5 yr
    g = np.flatnonzero(ev & (last[w] - e >= 1)); W, A, E, D = w[g], a[g], e[g], dur[g]; col = np.arange(M.shape[1])[None, :]; B = F[W, np.clip(A - 4, 0, None)]; pk = np.full(len(g), np.nan); t = np.zeros(len(g)); hit = np.zeros(len(g), bool)
    for c in range(0, len(g), 40000):
        s = slice(c, c + 40000); Y = F[W[s]]; pk[s] = np.nanmax(np.where((col >= A[s][:, None] - 4) & (col <= E[s][:, None]), Y, np.nan), 1) - B[s]; Z = (M[W[s]] <= B[s][:, None]) & (col > E[s][:, None]) & (col <= last[W[s]][:, None]); h = Z.any(1); d0 = Y[np.arange(len(Y)), E[s]] <= B[s]; t[s] = np.where(d0, 0, np.where(h, np.argmax(Z, 1) - E[s], last[W[s]] - E[s])); hit[s] = h | d0
    out = {}
    for l, m in ((">=10 yr", D >= 10), ("<5 yr", D < 5)):
        k = np.digitize(pk, LB); v = {}
        for i in range(1, len(LB)):
            z = m & (k == i); v[i] = (1 - km(t[z] + .5, hit[z], 10.75) if z.sum() > 20 else np.nan, int(z.sum())); put("level regained within 10 yr, " + l, f"loss {LB[i-1]:g}-{LB[i]:g} m", *v[i])
        out[l] = v
        if nm == "observed" and l == ">=10 yr":
            la = blocks[W[m & (k > 0)]]; tt, hh, kk = t[m & (k > 0)], hit[m & (k > 0)], k[m & (k > 0)]; ub, ib = np.unique(la, return_inverse=True); rg = np.random.default_rng(1); bs = []
            for _ in range(200): cnt = np.bincount(rg.integers(0, len(ub), len(ub)), minlength=len(ub))[ib]; j = np.repeat(np.arange(len(ib)), cnt); bs.append(np.average([1 - km(tt[j][kk[j] == i] + .5, hh[j][kk[j] == i], 10.75) for i in range(1, len(LB))], weights=[(kk == i).sum() for i in range(1, len(LB))]))
            for q_, nq in ((2.5, "lower limit"), (97.5, "upper limit")): put("level regained within 10 yr, >=10 yr", "all, by classes, " + nq, np.percentile(bs, q_), len(ib))
    return out
for tag, cache in (("training", "data_cache"), ("external", "data_cache_ext")):
    C = ROOT / cache; M = np.load(C / "panel_depth.npy").astype(np.float32); obs = ~np.isnan(M); nW, nT = M.shape; ids = np.load(C / "panel_ids.npy", allow_pickle=True); reg = pd.read_parquet(C / "well_region.parquet").set_index("StnID").region.loc[ids].values.astype(str); aq = None
    if tag == "training": T = pd.read_csv(R / "typology_aquifers.csv"); T = T[T.aquifer.isin(["Santa Clara-Calleguas Basin", "Central Basin", "Southern High Plains", "Central High Plains", "Northern High Plains", "Eastern San Joaquin Basin"])]; aq = (pd.read_parquet(C / "wells_meta.parquet").set_index("StnID").loc[ids].aq_idx.values, dict(zip(T.aq.astype(int), T.aquifer)))
    _m = pd.read_parquet(C / "wells_meta.parquet").set_index("StnID").loc[ids]; blocks = (np.floor(_m.lat.values / 2) * 1000 + np.floor(_m.lon.values / 2)).astype(int)
    n = obs.sum(1); put_n = rows.append(dict(set=tag, series="observed", rep=0, what="median annual values per well", group="all", value=float(np.median(n)), n=nW)); O = measure(M, reg, tag, "observed", 0, aq); x = np.arange(nT, dtype=np.float32)[None, :]
    mx = np.where(obs, x, 0).sum(1) / n; my = np.nanmean(M, 1); dx = np.where(obs, x - mx[:, None], 0); sl = (dx * np.where(obs, M - my[:, None], 0)).sum(1) / (dx ** 2).sum(1); r_ = (M - my[:, None] - sl[:, None] * (x - mx[:, None])).astype(np.float32)
    pr = obs[:, 1:] & obs[:, :-1]; p, q = np.where(pr, r_[:, :-1], 0), np.where(pr, r_[:, 1:], 0); ph = (p * q).sum(1) / np.maximum(.5 * ((p ** 2).sum(1) + (q ** 2).sum(1)), 1e-9); m_ = pr.sum(1); phi = np.clip((ph + 2 / np.maximum(m_, 4)) / (1 - 4 / np.maximum(m_, 8)), 0, .98).astype(np.float32); sd = np.nanstd(r_, 1).astype(np.float32)
    pack = lambda E: np.take_along_axis(E, np.argsort(~pr, axis=1, kind="stable"), 1); Ea = np.where(pr, r_[:, 1:] - phi[:, None] * r_[:, :-1], 0); Ea = pack(np.where(pr, Ea - (Ea.sum(1) / np.maximum(m_, 1))[:, None], 0).astype(np.float32)); few = m_ < 5; del p, q, dx, r_
    for rep in range(NREP):
        rs = np.random.default_rng(700 + rep); ix = (rs.random((nW, nT + 40), dtype=np.float32) * np.maximum(m_, 1)[:, None]).astype(np.int32); I = np.take_along_axis(Ea, ix.astype(np.int64), 1); del ix; I[few] = rs.standard_normal((int(few.sum()), nT + 40), dtype=np.float32) * (sd * np.sqrt(1 - phi ** 2))[few][:, None]; y = np.zeros(nW, np.float32); X = np.empty((nW, nT), np.float32)
        for t in range(nT + 40):
            y = phi * y + I[:, t]
            if t >= 40: X[:, t - 40] = y
        del I; X[~obs] = np.nan; V = measure(X, reg, tag, "trend-free", rep + 1, aq)
        for l in V: k = [i for i in V[l] if np.isfinite(V[l][i][0]) and np.isfinite(O[l][i][0])]; wt = np.array([O[l][i][1] for i in k]); rows.append(dict(set=tag, series="trend-free, weighted to the observed losses", rep=rep + 1, what="level regained within 10 yr, " + l, group="all", value=float((wt * [V[l][i][0] for i in k]).sum() / wt.sum()), n=int(sum(V[l][i][1] for i in k)))); rows.append(dict(set=tag, series="observed", rep=0, what="level regained within 10 yr, " + l, group="all, by classes", value=float((wt * [O[l][i][0] for i in k]).sum() / wt.sum()), n=int(wt.sum())))
        print(tag, rep + 1, flush=True)
D = pd.DataFrame(rows).drop_duplicates(["set", "series", "rep", "what", "group"]); D.to_csv(R / "trend_free_checks.csv", index=False); print(D.groupby(["set", "what", "group", "series"], sort=False)[["value", "n"]].mean().round(3).to_string())
