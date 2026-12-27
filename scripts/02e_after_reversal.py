# -*- coding: utf-8 -*-
"""
02e_after_reversal.py
What a reversal is worth: (1) time from the reversal to the next decline of the same well (5-yr trend back at >= +0.1 m/yr), censored when the record ends;
(2) time until the level is back at its position before the decline (4 yr before onset, the first year of the first trend window), counted from the reversal.
Reported for spells of different length and depth, training panel and external countries.
"""
import numpy as np, pandas as pd
from pathlib import Path
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; rows = []; curves = []
for tag, cache in (("training", "data_cache"), ("external", "data_cache_ext")):
    C = ROOT / cache; sp = pd.read_parquet(C / "spells_d010.parquet"); s = sp[(sp.left_trunc == 0) & (sp.event == 1)].reset_index(drop=True)
    st = np.load(C / "panel_state_d010.npy"); M = np.load(C / "panel_depth.npy"); Mf = pd.DataFrame(M).ffill(axis=1).values; nT = st.shape[1]; last = np.where((st > 0).any(1), nT - 1 - np.argmax((st > 0)[:, ::-1], 1), -1); ab = np.load(C / "panel_absdepth.npy")
    w, a, e = s.w.values, s.t_on.values, s.t_end.values; col = np.arange(nT)[None, :]; aft = (col > e[:, None]) & (col <= last[w][:, None]); fu = last[w] - e
    Z = (st[w] == 1) & aft; ev1 = Z.any(1); t1 = np.where(ev1, np.argmax(Z, 1) - e, fu)
    base = Mf[w, np.clip(a - 4, 0, None)]; drop = Mf[w, e] - base; ok = np.isfinite(base) & (drop > 0.5)                     # declines that cost at least 0.5 m
    Y = (M[w] <= base[:, None]) & aft; ev2 = Y.any(1); t2 = np.where(ev2, np.argmax(Y, 1) - e, fu); s["depth_on"] = np.where(ab[w], M[w, a], np.nan)
    G = {"all": np.ones(len(s), bool), "lasted <5 yr": s.dur.values < 5, "lasted 5-9 yr": s.dur.between(5, 9).values, "lasted >=10 yr": s.dur.values >= 10, "depth <15 m": (s.depth_on < 15).values, "depth 15-60 m": s.depth_on.between(15, 60).values, "depth >60 m": (s.depth_on > 60).values}
    for g, mk in G.items():
        q = mk & (fu >= 1); k1 = KaplanMeierFitter().fit(t1[q], ev1[q]); q2 = q & ok; k2 = KaplanMeierFitter().fit(t2[q2], ev2[q2])
        rows.append(dict(set=tag, group=g, reversals=int(q.sum()), new_decline_5yr=1 - float(k1.predict(5)), new_decline_10yr=1 - float(k1.predict(10)), n_level=int(q2.sum()), level_back_5yr=1 - float(k2.predict(5)), level_back_10yr=1 - float(k2.predict(10)), median_loss_m=float(np.median(drop[q2]))))
        if g in ("all", "lasted >=10 yr"):
            for nm, k in (("new decline", k1), ("level regained", k2)): curves += [dict(set=tag, group=g, outcome=nm, t=t, p=1 - float(k.predict(t))) for t in range(0, 16)]
D = pd.DataFrame(rows); D.to_csv(R / "after_reversal.csv", index=False); pd.DataFrame(curves).to_csv(R / "after_reversal_curves.csv", index=False); print(D.round(3).to_string(index=False))
