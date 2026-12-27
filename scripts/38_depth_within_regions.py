# -*- coding: utf-8 -*-
"""Share of declines not reversed after ten years by depth class within each region of the training panel, observed and trend-free
(trend-free: first repeat of 31_trend_free_series.py is not stored, so only the observed shares are split by region).
Depth: median depth of the well over its record.  Output: results/depth_within_regions.csv"""
import numpy as np, pandas as pd, warnings
from pathlib import Path
from lifelines import KaplanMeierFitter
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
s = pd.read_parquet(C / "spells_d010.parquet"); s = s[s.left_trunc == 0].copy(); M = np.load(C / "panel_depth.npy"); ab = np.load(C / "panel_absdepth.npy")
s["dep"] = np.where(ab[s.w.values], np.nanmedian(M, 1)[s.w.values], np.nan); info = pd.read_parquet(C / "well_region.parquet"); ids = np.load(C / "panel_ids.npy", allow_pickle=True); key = [c for c in info.columns if "reg" in c.lower()][0]
s["reg"] = info.set_index(info.columns[0])[key].reindex(ids).values[s.w.values] if info.index.name is None and info.columns[0] != key else info[key].reindex(ids).values[s.w.values]
rows = []
for r, g in list(s.groupby("reg")) + [("All", s)]:
    for lab, lo, hi in (("<5 m", -1e9, 5), ("5-15 m", 5, 15), ("15-30 m", 15, 30), ("30-60 m", 30, 60), (">60 m", 60, 1e9)):
        q = g[(g.dep >= lo) & (g.dep < hi)]
        if len(q) < 150: continue
        k = KaplanMeierFitter().fit(q.dur, q.event); rows.append(dict(region=r, depth=lab, declines=len(q), S10=float(k.predict(10)), S20=float(k.predict(20))))
d = pd.DataFrame(rows); d.to_csv(R / "depth_within_regions.csv", index=False); print(d.pivot(index="region", columns="depth", values="S10").round(3).to_string()); print(d.pivot(index="region", columns="depth", values="declines").to_string())
