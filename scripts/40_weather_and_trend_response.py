# -*- coding: utf-8 -*-
"""Weather after each forecast year, change of a five-year trend caused by the level response to a wet year, and declines still under way after ten years by aquifer system.
Output: results/weather_after_forecasts.csv, trend_response.csv, aquifer_at_risk.csv"""
import numpy as np, pandas as pd, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; C, R = ROOT / "data_cache", ROOT / "results"; sys.path.insert(0, str(ROOT / "scripts"))
from climate_utils import Climate
c = Climate(); L = pd.read_parquet(C / "landmarks_d010.parquet", columns=["w", "t", "year", "Cpot"]); rows = []
for y in (1985, 1990, 1995, 2000, 2005, 2010, 2012):
    q = L[(L.year == y) & (L.Cpot >= 5)]; v = [np.nanmean(c.at(c.zWB, q.w.values, q.t.values, j)) for j in range(1, 6)]; rows.append(dict(year=y, forecasts=len(q), **{f"year_{j}": v[j - 1] for j in range(1, 6)}, mean_1_3=np.mean(v[:3]), mean_1_5=np.mean(v)))
W = pd.DataFrame(rows); F = pd.concat([pd.read_csv(R / f) for f in ("formal_forward_metrics.csv", "formal_forward_native_metrics.csv")]).drop_duplicates(["model", "origin"]); f = F[F.model == "Own + antecedent climate"].set_index("origin"); W["error5"] = W.year.map(f.pred5 - f.obs5); W.to_csv(R / "weather_after_forecasts.csv", index=False)
print(W.round(3).to_string()); print("correlation of the error with the mean anomaly", round(W.error5.corr(W.mean_1_5), 2), "first three years", round(W.error5.corr(W.mean_1_3), 2))
Q = pd.read_csv(R / "level_response_checks.csv"); q = Q[Q.check == "level rise, later water balance held fixed"].sort_values("h"); r = dict(zip(q.h.astype(int), q.effect)); x = np.arange(-2, 3) / 10
o = pd.DataFrame([dict(h=h, rise=r[h], trend_change=float(sum(x[i] * (r.get(h - 4 + i, 0) if h - 4 + i > 0 else 0) for i in range(5)))) for h in sorted(r)]); o.to_csv(R / "trend_response.csv", index=False); print(o.round(3).to_string())
s = pd.read_parquet(C / "spells_d010.parquet"); s = s[s.left_trunc == 0]; a = pd.read_parquet(C / "wells_meta.parquet").set_index("StnID").loc[np.load(C / "panel_ids.npy", allow_pickle=True)].aq_idx.values; g = s.assign(aq=a[s.w.values]); g = g[g.aq >= 0]
pd.DataFrame(dict(at_risk10=g[g.dur >= 10].groupby("aq").size())).reindex(np.unique(g.aq), fill_value=0).rename_axis("aq").reset_index().to_csv(R / "aquifer_at_risk.csv", index=False)
