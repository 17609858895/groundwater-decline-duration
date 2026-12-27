# -*- coding: utf-8 -*-
"""
33_definition_checks.py
(a) what happens inside declines of different length (falling, nearly flat, slightly rising years; net change of the level); (b) declines already under way in the first year
with a trend, added with their minimum length; (c) current declines with a long lower bound: still falling or levelled off, and number of separate sites (wells at the same
place count once); (d) rate against persistence.
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; C = ROOT / "data_cache"; out = []
def rec(part, item, **v): out.append(dict(part=part, item=item, **v)); print(part, "|", item, "|", {k: round(float(x), 3) for k, x in v.items()})
M = np.load(C / "panel_depth.npy"); b5 = np.load(C / "panel_b5.npy"); sp = pd.read_parquet(C / "spells_d010.parquet"); Mf = pd.DataFrame(M).ffill(axis=1).values; nT = M.shape[1]; col = np.arange(nT)[None, :]
s = sp[sp.left_trunc == 0]; w, a, e, d = s.w.values, s.t_on.values, s.t_end.values, s.dur.values
for l, m in (("all", d >= 1), ("5-9 yr", (d >= 5) & (d <= 9)), (">=10 yr", d >= 10), (">=20 yr", d >= 20)):
    B = b5[w[m]]; I = (col >= a[m][:, None]) & (col < e[m][:, None] + (s.event.values[m] == 0)[:, None]) & np.isfinite(B); n = I.sum(); net = Mf[w[m], e[m]] - Mf[w[m], np.clip(a[m] - 4, 0, None)]; pk = np.nanmax(np.where((col >= a[m][:, None] - 4) & (col <= e[m][:, None]), Mf[w[m]], np.nan), 1) - Mf[w[m], np.clip(a[m] - 4, 0, None)]
    rec("inside", l, n=m.sum(), falling_ge01=((B >= 0.1) & I).sum() / n, falling_lt01=((B < 0.1) & (B > 0) & I).sum() / n, flat_or_rising=((B <= 0) & I).sum() / n, net_deepening_m=np.nanmedian(net), max_deepening_m=np.nanmedian(pk))
for l, q in (("known onset", s), ("with unknown onset, minimum length", sp)):
    k = KaplanMeierFitter().fit(q.dur, q.event); rec("onset", l, n=len(q), median=k.median_survival_time_, S5=float(k.predict(5)), S10=float(k.predict(10)), S20=float(k.predict(20)))
W = pd.read_csv(R / "outlook_sensitivity_wells.csv"); F = pd.read_csv(R / "snapshot_forecast_wells.csv"); W = W.merge(F[["StnID", "lat", "lon", "b5", "age"]], on="StnID", how="left"); W["site"] = pd.factorize(W.lat.round(3) * 1e4 + W.lon.round(3))[0]
for nm, c in (("TIDE", "LPB90"), ("anchored", "LPB90_ar")):
    L = W[c] >= 5; rec("outlook", nm + ": long bound", wells=L.sum(), falling_ge01=(W.b5[L] >= 0.1).mean(), falling_lt01=((W.b5[L] < 0.1) & (W.b5[L] > 0)).mean(), flat_or_rising=(W.b5[L] <= 0).mean(), sites=W.site[L].nunique())
rec("outlook", "other declines", wells=(W.LPB90 < 5).sum(), falling_ge01=(W.b5[W.LPB90 < 5] >= 0.1).mean(), falling_lt01=((W.b5 < 0.1) & (W.b5 > 0))[W.LPB90 < 5].mean(), flat_or_rising=(W.b5[W.LPB90 < 5] <= 0).mean(), sites=W.site[W.LPB90 < 5].nunique())
A = W.dropna(subset=["aquifer"]); g = A.groupby("aquifer").apply(lambda x: pd.Series(dict(wells=len(x), sites=x.site.nunique(), long=(x.LPB90 >= 5).sum(), long_sites=x.site[x.LPB90 >= 5].nunique(), long_falling=((x.LPB90 >= 5) & (x.b5 > 0)).sum(), long_falling_sites=x.site[(x.LPB90 >= 5) & (x.b5 > 0)].nunique(), long_falling_ar=((x.LPB90_ar >= 5) & (x.b5 > 0)).sum(), median_trend=x.b5.median(), depth=x.depth.median(), age=x.age.median())))
g.to_csv(R / "outlook_aquifers_sites.csv"); print("wells inside mapped systems", len(A), "long", int(g.long.sum()), "all wells long", int((W.LPB90 >= 5).sum()))
for c in ("long", "long_sites", "long_falling", "long_falling_sites", "long_falling_ar"):
    t = g[c].sort_values(ascending=False); rec("concentration", c, total=t.sum(), systems=(t > 0).sum(), top10=t.iloc[:10].sum() / t.sum(), top20=t.iloc[:20].sum() / t.sum())
print(g.sort_values("long_falling_sites", ascending=False).head(14).round(2).to_string()); print(g.sort_values("long", ascending=False).head(12).round(2).to_string())
T = pd.read_csv(R / "typology_aquifers.csv").dropna(subset=["rate"]); hi = T.S10 > T.S10.median(); rec("rate", "trend below 0.1", persistent=(T.rate[hi] < 0.1).mean(), other=(T.rate[~hi] < 0.1).mean(), n=len(T)); f = T.rate >= 0.2; rec("rate", "systems with trend >= 0.2: above median persistence", share=hi[f].mean(), n=f.sum())
pd.DataFrame(out).to_csv(R / "definition_checks.csv", index=False)
