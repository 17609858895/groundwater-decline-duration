# -*- coding: utf-8 -*-
"""02c: is the fall of the recovery hazard with spell age real duration dependence, or a mixture of fast and slow wells?
Frailty proxy for a spell = mean duration of the OTHER spells of the same well (leave-one-out). Hazard by age band within proxy terciles,
and hazard by age band x depth class."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sp = pd.read_parquet(C / "spells_d010.parquet"); s0 = sp[sp.left_trunc == 0].copy()
M = np.load(C / "panel_depth.npy"); absd = np.load(C / "panel_absdepth.npy"); s0["depth_on"] = np.where(absd[s0.w.values], M[s0.w.values, s0.t_on.values], np.nan)
g = s0.groupby("w").dur.agg(["sum", "count"]); s0["n_sp"] = s0.w.map(g["count"]); s0["loo"] = (s0.w.map(g["sum"]) - s0.dur) / (s0.n_sp - 1)
bands = [(1, 4), (5, 10), (11, 20), (21, 30)]
def haz(d):
    out = {}
    for a, b in bands:
        ev = ((d.dur.between(a, b)) & (d.event == 1)).sum(); risk = sum((d.dur >= x).sum() for x in range(a, b + 1))
        out[f"{a}-{b} yr"] = ev / risk if risk > 200 else np.nan
    out["n_spells"] = len(d); return pd.Series(out)
m = s0[s0.n_sp >= 3].copy(); m["frailty"] = pd.qcut(m.loo, 3, labels=["other spells short", "middle", "other spells long"])
A = m.groupby("frailty").apply(haz); print("annual recovery hazard by spell-age band, wells with >= 3 spells, by duration of the well's OTHER spells:\n", A.round(3).to_string())
s0["dclass"] = pd.cut(s0.depth_on, [-1e9, 5, 15, 30, 60, 1e9], labels=["<5 m", "5-15 m", "15-30 m", "30-60 m", ">60 m"])
B = s0.groupby("dclass").apply(haz); print("\nby depth class:\n", B.round(3).to_string())
s0["first"] = np.where(s0.n_prev_spell == 0, "first observed spell", "later spell")
D = s0.groupby("first").apply(haz); print("\nfirst vs later spells:\n", D.round(3).to_string())
pd.concat({"frailty_proxy": A, "depth": B, "order": D}).to_csv(R / "lockin_hazard_by_age_band.csv")
