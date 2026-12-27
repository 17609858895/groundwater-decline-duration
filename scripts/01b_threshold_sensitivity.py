# -*- coding: utf-8 -*-
"""01b: spell statistics under alternative trend thresholds (run 01_build_panel.py for each threshold first)."""
import pandas as pd
from pathlib import Path
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
rows = []
for tag, d in (("d005", 0.05), ("d010", 0.10), ("d025", 0.25), ("d050", 0.50)):
    sp = pd.read_parquet(C / f"spells_{tag}.parquet"); s0 = sp[sp.left_trunc == 0]
    k = KaplanMeierFitter().fit(s0.dur, s0.event)
    h = lambda a, b: ((s0.dur.between(a, b)) & (s0.event == 1)).sum() / sum((s0.dur >= x).sum() for x in range(a, b + 1))
    rows.append(dict(delta_m_per_yr=d, spells=len(s0), wells=s0.w.nunique(), event_frac=s0.event.mean(), KM_median=k.median_survival_time_, S5=float(k.predict(5)), S10=float(k.predict(10)),
                     S20=float(k.predict(20)), hazard_5_10=h(5, 10), hazard_11_20=h(11, 20), hazard_21_30=h(21, 30)))
df = pd.DataFrame(rows); df.to_csv(R / "sensitivity_threshold_descriptives.csv", index=False); print(df.round(3).to_string(index=False))
