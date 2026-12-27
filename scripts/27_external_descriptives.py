# -*- coding: utf-8 -*-
"""27: durations of declines in countries absent from the training data (GROW), by country, next to the training panel."""
import numpy as np, pandas as pd
from pathlib import Path
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; rows = []; bands = []
for tag, cache in (("training", "data_cache"), ("external", "data_cache_ext")):
    C = ROOT / cache; sp = pd.read_parquet(C / "spells_d010.parquet"); s = sp[sp.left_trunc == 0].copy(); s["region"] = pd.read_parquet(C / "well_region.parquet").set_index("StnID").region.loc[s.StnID.values].values
    M = np.load(C / "panel_depth.npy"); ab = np.load(C / "panel_absdepth.npy"); s["depth_on"] = np.where(ab[s.w.values], M[s.w.values, s.t_on.values], np.nan)
    G = [("all", s)] + [(k, g) for k, g in s.groupby("region") if len(g) >= 150]
    for k, g in G:
        f = KaplanMeierFitter().fit(g.dur, g.event); ci = f.confidence_interval_
        S = lambda t: float(f.predict(t)) if (g.dur >= t).sum() >= 20 else np.nan
        h = lambda a, b: ((g.dur.between(a, b)) & (g.event == 1)).sum() / max(sum((g.dur >= x).sum() for x in range(a, b + 1)), 1)
        rows.append(dict(set=tag, region=k, spells=len(g), wells=g.w.nunique(), ended=g.event.mean(), median=f.median_survival_time_, S5=S(5), S10=S(10), S15=S(15), h1_4=h(1, 4), h5_10=h(5, 10), h11_20=h(11, 20), n_risk10=int((g.dur >= 10).sum())))
        if k == "all": f.survival_function_.assign(set=tag).to_csv(R / f"km_curve_{tag}.csv")
    s["dc"] = pd.cut(s.depth_on, [-1e9, 5, 15, 30, 60, 1e9], labels=["<5", "5-15", "15-30", "30-60", ">60"])
    for k, g in s.groupby("dc", observed=True):
        f = KaplanMeierFitter().fit(g.dur, g.event); bands.append(dict(set=tag, depth=k, spells=len(g), S5=float(f.predict(5)), S10=float(f.predict(10))))
D = pd.DataFrame(rows); D.to_csv(R / "external_durations.csv", index=False); print(D.round(3).to_string(index=False)); B = pd.DataFrame(bands); B.to_csv(R / "external_durations_by_depth.csv", index=False); print(B.round(3).to_string(index=False))
