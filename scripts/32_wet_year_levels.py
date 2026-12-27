# -*- coding: utf-8 -*-
"""
32_wet_year_levels.py
(1) Level response to a wet year without any trend window: change of the water level h years after the forecast year (rise positive, m) and chance that the level stands above
    that of the forecast year, per SD of the water balance of year t+1, partialled out as in the main analysis (residual exposure of 15_causal_wet_year.py, year folds).
(2) Restoration after all declines whose deepest level was more than 0.5 m below the start, including those already restored when the reversal is detected, by the wetness of
    the two and five years up to the reversal and of the five years after it.
"""
import numpy as np, pandas as pd, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from lifelines import KaplanMeierFitter
import statsmodels.api as sm
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; C = ROOT / "data_cache"; sys.path.insert(0, str(ROOT / "scripts"))
from climate_utils import Climate
M = np.load(C / "panel_depth.npy"); ids = np.load(C / "panel_ids.npy"); nT = M.shape[1]; ab = np.load(C / "panel_absdepth.npy")
# --- 1
Q = pd.read_parquet(R / "causal_yfdecade_rows.parquet", columns=["StnID", "lat", "lon", "year", "depth", "age", "Dt"]); w = pd.Series(np.arange(len(ids)), index=ids).loc[Q.StnID].values; t = Q.year.values - 1940; blk = pd.factorize(np.floor(Q.lat / 2).astype(int) * 1000 + np.floor(Q.lon / 2).astype(int))[0]
def lag(j): k = t + j; v = np.full(len(t), np.nan, np.float32); g = (k >= 0) & (k < nT); v[g] = M[w[g], k[g]]; return v
L0 = lag(0); P = np.column_stack([L0 - lag(-j) for j in (1, 2, 3, 4)] + [Q.age.values, np.log1p(np.clip(Q.depth.values, 0, None))]).astype(np.float32); dec = pd.get_dummies(Q.year // 5 * 5, drop_first=True).values.astype(np.float32); P = np.where(np.isfinite(P), P, 0); rows = []
def eff(y, m, dt):
    X = np.column_stack([np.ones(m.sum()), P[m], dec[m]]); d = dt[m] - X @ np.linalg.lstsq(X, dt[m], rcond=None)[0]; y = y[m] - X @ np.linalg.lstsq(X, y[m], rcond=None)[0]; th = (d * y).sum() / (d * d).sum(); u = d * (y - th * d)
    se = max(np.sqrt((np.bincount(blk[m], u) ** 2).sum()), np.sqrt((np.bincount(Q.year.values[m] - 1900, u) ** 2).sum())) / (d * d).sum(); return th, se
dt = Q["Dt"].values.astype(float); G = {"all": np.ones(len(Q), bool), "<15 m": (Q.depth < 15).values, "15-60 m": Q.depth.between(15, 60).values, ">60 m": (Q.depth > 60).values}
bal = np.isfinite(np.column_stack([lag(h) for h in range(1, 9)])).all(1) & np.isfinite(L0); print("rows", len(Q), "with levels in all of years 1-8", int(bal.sum()))
for h in range(1, 9):
    rise = L0 - lag(h); lo, hi = np.nanpercentile(rise, [1, 99]); r1 = np.clip(rise, lo, hi).astype(float)
    for g, mk in G.items():
        for nm, m in (("available", mk & np.isfinite(rise)), ("same wells", mk & bal)):
            for o, y in (("rise (m)", r1), ("above forecast-year level", np.where(np.isfinite(rise), rise > 0, np.nan).astype(float))): th, se = eff(y, m, dt); rows.append(dict(outcome=o, sample=nm, group=g, h=h, effect=th, lo=th - 1.96 * se, hi=th + 1.96 * se, n=int(m.sum()), base=float(np.nanmean(y[m]))))
D = pd.DataFrame(rows); D.to_csv(R / "wet_year_level_response.csv", index=False); q = D[(D.group == "all")]; print(q.pivot_table(index="h", columns=["outcome", "sample"], values="effect").round(4).to_string()); print(q[(q["sample"] == "same wells")].round(4).to_string())
# --- 2
cl = Climate(); sp = pd.read_parquet(C / "spells_d010.parquet"); s = sp[(sp.left_trunc == 0) & (sp.event == 1)].reset_index(drop=True); st = np.load(C / "panel_state_d010.npy"); Mf = pd.DataFrame(M).ffill(axis=1).values; last = np.where((st > 0).any(1), nT - 1 - np.argmax((st > 0)[:, ::-1], 1), -1); w, a, e = s.w.values, s.t_on.values, s.t_end.values; dur = e - a; fu = last[w] - e
Z5 = np.nanmean(np.column_stack([cl.at(cl.zWB, w, e, -j) for j in range(5)]), 1); Z2 = np.nanmean(np.column_stack([cl.at(cl.zWB, w, e, -j) for j in range(2)]), 1); A5 = np.nanmean(np.column_stack([cl.at(cl.zWB, w, e, j) for j in range(1, 6)]), 1); col = np.arange(nT)[None, :]; aft = (col > e[:, None]) & (col <= last[w][:, None])
base = Mf[w, np.clip(a - 4, 0, None)]; drop = Mf[w, e] - base; pk = np.nanmax(np.where((col >= a[:, None] - 4) & (col <= e[:, None]), Mf[w], np.nan), 1) - base; Y = (M[w] <= base[:, None]) & aft; e2 = Y.any(1) | (drop <= 0); t2 = np.where(drop <= 0, 0, np.where(Y.any(1), np.argmax(Y, 1) - e, fu)); N = (st[w] == 1) & aft; e1 = N.any(1); t1 = np.where(e1, np.argmax(N, 1) - e, fu); big = (pk > 0.5) & (fu >= 1); out = []
for l, m0 in (("all", np.ones(len(s), bool)), (">=10 yr", dur >= 10)):
    for zn, Z in (("5 yr", Z5), ("2 yr", Z2)):
        c = np.nanpercentile(Z, [25, 75])
        for g, m in (("dry", Z <= c[0]), ("middle", (Z > c[0]) & (Z < c[1])), ("wet", Z >= c[1])):
            m = m & m0 & np.isfinite(Z); q = m & big; k = KaplanMeierFitter().fit(t2[q] + 0.5, e2[q]); k1 = KaplanMeierFitter().fit(t1[m & (fu >= 1)], e1[m & (fu >= 1)]); out.append(dict(lasted=l, window=zn, group=g, n=int(q.sum()), at_reversal=1 - float(k.predict(0.75)), in5=1 - float(k.predict(5.75)), in10=1 - float(k.predict(10.75)), new_decline5=1 - float(k1.predict(5)), anomaly=float(Z[q].mean()), after=float(np.nanmean(A5[q]))))
O = pd.DataFrame(out); O.to_csv(R / "restoration_by_wetness.csv", index=False); print(O.round(3).to_string()); dep = np.where(ab[w], M[w, a], np.nan); bk = pd.factorize(np.floor(s.lat / 2).astype(int) * 1000 + np.floor(s.lon / 2).astype(int))[0]; o2 = []
for l, m0 in (("all", np.ones(len(s), bool)), (">=10 yr", dur >= 10)):
    for nm, y, q in (("restored at reversal", drop <= 0, big), ("restored within 5 yr", e2 & (t2 <= 5), big & (fu >= 5)), ("new decline within 5 yr", e1 & (t1 <= 5), fu >= 5)):
        X = pd.DataFrame({"before": Z5, "after": A5, "ld": np.log1p(np.clip(dep, 0, None)), "dur": np.log(dur), "size": np.log(np.clip(pk, 0.05, None)), "ai": cl.ai[cl.wcell[w]]}); X = X.drop(columns="after") if "at rev" in nm else X; X = pd.concat([X, pd.get_dummies(s.year_end // 10 * 10, prefix="d", drop_first=True).astype(float)], axis=1); k = q & m0 & X.notna().all(1).values
        m = sm.OLS(y[k].astype(float), sm.add_constant(X[k])).fit(cov_type="cluster", cov_kwds={"groups": bk[k]}); o2 += [dict(lasted=l, outcome=nm, term=v, coef=m.params[v], lo=m.conf_int().loc[v, 0], hi=m.conf_int().loc[v, 1], n=int(k.sum()), base=float(y[k].mean())) for v in ("before", "after") if v in X]
O2 = pd.DataFrame(o2); O2.to_csv(R / "restoration_adjusted.csv", index=False); print(O2.round(4).to_string())
