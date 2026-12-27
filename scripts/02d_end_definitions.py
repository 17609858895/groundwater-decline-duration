# -*- coding: utf-8 -*-
"""
02d_end_definitions.py
How much do durations depend on what counts as the end of a decline?  Onset as in 01 (trailing 5-yr slope reaches +0.1 m/yr).
  reversal    first later year with slope <= -0.1 m/yr   (definition of the study)
  any rise    first later year with slope <= 0
  pause       first of two consecutive years with slope < +0.1 m/yr
Also: what wells do inside a spell (share of years still falling at >= 0.1 m/yr, net change of level between onset and end).
"""
import numpy as np, pandas as pd
from pathlib import Path
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sp = pd.read_parquet(C / "spells_d010.parquet"); s0 = sp[sp.left_trunc == 0].reset_index(drop=True)
b5 = np.load(C / "panel_b5.npy"); M = pd.DataFrame(np.load(C / "panel_depth.npy")).ffill(axis=1).values; nT = b5.shape[1]
w, a, e = s0.w.values, s0.t_on.values, s0.t_end.values; col = np.arange(nT)[None, :]; B = b5[w]; inside = (col > a[:, None]) & (col <= e[:, None])
first = lambda Z: np.where((Z & inside).any(1), np.argmax(Z & inside, 1) - a, -1); below = B < 0.1; two = below.copy(); two[:, :-1] &= below[:, 1:]; two[:, -1] = False
rows = []
for nm, f in (("reversal (trend <= -0.1 m/yr)", np.where(s0.event == 1, s0.dur, -1)), ("any rise (trend <= 0)", first(B <= 0)), ("pause (trend < 0.1 m/yr in two consecutive years)", first(two))):
    ev = f > 0; T = np.where(ev, f, s0.dur); k = KaplanMeierFitter().fit(T, ev); h = lambda p, q: ((T >= p) & (T <= q) & ev).sum() / sum((T >= x).sum() for x in range(p, q + 1))
    rows.append(dict(end=nm, spells=len(s0), ended=ev.mean(), median=k.median_survival_time_, S5=float(k.predict(5)), S10=float(k.predict(10)), S20=float(k.predict(20)), hazard_5_10=h(5, 10), hazard_11_20=h(11, 20), hazard_21_30=h(21, 30)))
D = pd.DataFrame(rows); D.to_csv(R / "end_definitions.csv", index=False); print(D.round(3).to_string(index=False))
ins = inside & (col < e[:, None]) & ~np.isnan(B); fall = (ins & (B >= 0.1)).sum() / ins.sum(); stab = (ins & (B < 0.1) & (B > -0.1)).sum() / ins.sum()
net = M[w, e] - M[w, np.clip(a - 4, 0, None)]; long = s0.dur >= 10
print(f"years strictly inside a spell: falling at >= 0.1 m/yr {fall:.3f}, between -0.1 and 0.1 {stab:.3f}")
q = lambda v: np.nanpercentile(v, [25, 50, 75]).round(2)
print("net deepening from 4 yr before onset to the end (m): all", q(net), "| spells >= 10 yr", q(net[long]), "| share deeper at the end:", round(float(np.nanmean(net > 0)), 3), round(float(np.nanmean(net[long] > 0)), 3))
pd.Series(dict(share_falling=fall, share_flat=stab, net_median=np.nanmedian(net), net_median_long=np.nanmedian(net[long]), share_deeper=np.nanmean(net > 0), share_deeper_long=np.nanmean(net[long] > 0))).to_csv(R / "inside_spells.csv")
