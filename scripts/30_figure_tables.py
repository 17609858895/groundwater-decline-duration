# -*- coding: utf-8 -*-
"""30: tables behind Figs 1 and 2 - share of declines not reversed after 5 yr by one-degree cell (training panel and external countries), an example hydrograph."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
def km_at(T, E, t):
    s = 1.0
    for k in range(1, t + 1):
        n = (T >= k).sum()
        if n == 0: return np.nan
        s *= 1 - ((T == k) & (E == 1)).sum() / n
    return s
rows = []
for tag, cache in (("training", "data_cache"), ("external", "data_cache_ext")):
    sp = pd.read_parquet(ROOT / cache / "spells_d010.parquet"); s = sp[sp.left_trunc == 0]; s = s.assign(cell=np.floor(s.lat).astype(int) * 1000 + np.floor(s.lon).astype(int))
    for k, g in s.groupby("cell"):
        if len(g) >= 20: rows.append(dict(set=tag, lat=np.floor(g.lat.iloc[0]) + 0.5, lon=np.floor(g.lon.iloc[0]) + 0.5, spells=len(g), wells=g.w.nunique(), S5=km_at(g.dur.values, g.event.values, 5)))
D = pd.DataFrame(rows).dropna(); D.to_csv(R / "cells_S5.csv", index=False); print(D.groupby("set").agg(cells=("S5", "size"), spells=("spells", "sum"), S5=("S5", "median")).round(3))
C = ROOT / "data_cache"; sp = pd.read_parquet(C / "spells_d010.parquet"); M = np.load(C / "panel_depth.npy"); b5 = np.load(C / "panel_b5.npy"); obs = ~np.isnan(M)
c = sp[(sp.left_trunc == 0) & (sp.event == 1) & sp.dur.between(11, 16) & (sp.n_prev_spell == 0) & sp.year_on.between(1965, 1995)].copy(); sc = []
for r in c.itertuples():
    y = M[r.w]; o = obs[r.w]
    if o[25:80].sum() < 48: sc.append(-9); continue
    d = np.diff(pd.Series(y).interpolate().values[20:82]); lev = np.nanmax(y) - np.nanmin(y); rec = b5[r.w][r.t_end:min(r.t_end + 6, 82)]
    sc.append((3 < lev < 15) * 1.0 - np.nanstd(d) / (lev + 1e-6) * 3 + (np.nanmean(rec) < -0.15) * 0.5)
c["score"] = sc; b = c.sort_values("score", ascending=False).head(5); print(b[["w", "StnID", "year_on", "year_end", "dur", "lat", "lon", "score"]].to_string())
b.to_csv(R / "example_wells.csv", index=False)
