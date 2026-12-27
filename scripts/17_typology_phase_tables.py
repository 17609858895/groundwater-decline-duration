# -*- coding: utf-8 -*-
"""
17_typology_phase_tables.py   (data for the upgraded figure system)
 (1) rate x persistence typology by 1-degree cell and by aquifer system:
       rate        = median 2000-2022 trend of the wells (m/yr, OLS slope, >= 8 annual values)
       persistence = Kaplan-Meier share of decline spells lasting more than 10 years
 (2) phase portrait of water-table dynamics: mean one-year displacement in the plane
       (5-yr trend, 2-yr change of the trend), with the share of declining wells that recover within 5 years
 (3) sample of spells for a Lexis / swimmer panel
 (4) concentration curve: how few aquifer systems hold the wells certified to keep declining
"""
import numpy as np, pandas as pd, warnings
from pathlib import Path
from lifelines import KaplanMeierFitter
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
M = np.load(C / "panel_depth.npy"); b5 = np.load(C / "panel_b5.npy"); ids = np.load(C / "panel_ids.npy")
meta = pd.read_parquet(C / "wells_meta.parquet").set_index("StnID").loc[ids]
sp = pd.read_parquet(C / "spells_d010.parquet"); s0 = sp[sp.left_trunc == 0]
aqn = pd.read_csv(C / "aquifer_attrs.csv", index_col=0)
Y0 = 1940
# ---- (1) typology ----
t0, t1 = 2000 - Y0, 2022 - Y0
A = M[:, t0:t1 + 1]; x = np.arange(A.shape[1], dtype=float); ok = ~np.isnan(A); n = ok.sum(1)
xm = (ok * x).sum(1) / np.maximum(n, 1); ym = np.nansum(A, 1) / np.maximum(n, 1)
sxy = np.nansum((x[None, :] - xm[:, None]) * (A - ym[:, None]) * ok, 1); sxx = (((x[None, :] - xm[:, None]) ** 2) * ok).sum(1)
rate = np.where((n >= 8) & (sxx > 0), sxy / np.where(sxx > 0, sxx, 1), np.nan)
W = pd.DataFrame({"w": np.arange(len(ids)), "lat": meta.lat.values, "lon": meta.lon.values, "aq": meta.aq_idx.values, "rate": rate})
W["cell"] = np.floor(W.lat).astype(int) * 1000 + np.floor(W.lon).astype(int)
s0 = s0.assign(cell=np.floor(s0.lat).astype(int) * 1000 + np.floor(s0.lon).astype(int))


def table(key_w, key_s, min_spells):
    r = W.dropna(subset=["rate"]).groupby(key_w).agg(n_wells=("w", "size"), rate=("rate", "median"), frac_declining=("rate", lambda v: (v > 0.1).mean()), lat=("lat", "mean"), lon=("lon", "mean"))
    rows = []
    for k, g in s0.groupby(key_s):
        if len(g) >= min_spells:
            km = KaplanMeierFitter().fit(g.dur, g.event)
            rows.append((k, len(g), float(km.predict(10)), float(km.predict(5)), km.median_survival_time_))
    p = pd.DataFrame(rows, columns=[key_w, "n_spells", "S10", "S5", "km_median"]).set_index(key_w)
    return r.join(p, how="inner").reset_index()


Tc = table("cell", "cell", 30); Ta = table("aq", "aq_idx", 50); Ta["aquifer"] = Ta.aq.map(aqn.Aquifer)
for T in (Tc, Ta):
    T["rate_class"] = np.digitize(T.rate, [0.0, 0.1])                       # 0: not declining, 1: 0-0.1 m/yr, 2: > 0.1 m/yr (rapid)
    T["pers_class"] = np.digitize(T.S10, list(Tc.S10.quantile([1 / 3, 2 / 3])))
Tc.to_csv(R / "typology_cells.csv", index=False); Ta.to_csv(R / "typology_aquifers.csv", index=False)
print("cells:", len(Tc), "| aquifer systems:", len(Ta), "| Spearman rate vs S10 (cells): %.2f, (aquifers): %.2f" % (Tc[["rate", "S10"]].corr("spearman").iloc[0, 1], Ta[["rate", "S10"]].corr("spearman").iloc[0, 1]))
print("cell typology counts (rows = rate class 0/1/2, cols = persistence tercile):\n", pd.crosstab(Tc.rate_class, Tc.pers_class).to_string())
print("aquifer typology counts:\n", pd.crosstab(Ta.rate_class, Ta.pers_class).to_string())
# ---- (2) phase portrait ----
acc = np.full_like(b5, np.nan); acc[:, 2:] = b5[:, 2:] - b5[:, :-2]
x0 = b5[:, :-1].ravel(); y0 = acc[:, :-1].ravel(); dx = (b5[:, 1:] - b5[:, :-1]).ravel(); dy = (acc[:, 1:] - acc[:, :-1]).ravel()
okp = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(dx) & np.isfinite(dy) & (np.abs(x0) <= 1.2) & (np.abs(y0) <= 1.0)
xb = np.linspace(-1.2, 1.2, 25); yb = np.linspace(-1.0, 1.0, 21)
ix = np.digitize(x0[okp], xb) - 1; iy = np.digitize(y0[okp], yb) - 1
g = pd.DataFrame({"ix": ix, "iy": iy, "dx": dx[okp], "dy": dy[okp]}).groupby(["ix", "iy"]).agg(n=("dx", "size"), dx=("dx", "median"), dy=("dy", "median")).reset_index()
g["x"] = (xb[g.ix.clip(0, len(xb) - 2)] + xb[g.ix.clip(0, len(xb) - 2) + 1]) / 2; g["y"] = (yb[g.iy.clip(0, len(yb) - 2)] + yb[g.iy.clip(0, len(yb) - 2) + 1]) / 2
L = pd.read_parquet(C / "landmarks_d010.parquet", columns=["b5", "db5_2y", "y5"]).dropna()
L["ix"] = np.digitize(L.b5, xb) - 1; L["iy"] = np.digitize(L.db5_2y, yb) - 1
rec = L.groupby(["ix", "iy"]).y5.agg(["mean", "size"]).reset_index().rename(columns={"mean": "p_recover5", "size": "n_spellyears"})
g = g.merge(rec, on=["ix", "iy"], how="left"); g.to_csv(R / "phase_portrait.csv", index=False)
print("phase portrait bins:", len(g), "| well-years:", int(okp.sum()))
# ---- (3) Lexis sample ----
ls = s0[(s0.year_on >= 1960)].sample(360, random_state=7)[["year_on", "dur", "event", "pref"]].sort_values("dur"); ls.to_csv(R / "lexis_sample.csv", index=False)
# ---- (4) concentration curve ----
S = pd.read_csv(R / "snapshot_forecast_wells.csv"); S["cert"] = (S.LPB90 >= 5).astype(int); S["aquifer"] = S.aquifer.fillna("outside mapped aquifer systems")
a = S[S.aquifer != "outside mapped aquifer systems"].groupby("aquifer").agg(n=("cert", "size"), cert=("cert", "sum")).sort_values("cert", ascending=False)
tot = a.cert.sum(); curve = pd.DataFrame({"k": np.arange(1, len(a) + 1), "greedy": a.cert.cumsum().values / tot, "largest_first": a.sort_values("n", ascending=False).cert.cumsum().values / tot})
rng = np.random.RandomState(3); sims = np.array([a.cert.values[rng.permutation(len(a))].cumsum() / tot for _ in range(500)])
curve["random_median"] = np.median(sims, 0); curve["random_lo"] = np.percentile(sims, 2.5, 0); curve["random_hi"] = np.percentile(sims, 97.5, 0)
curve.to_csv(R / "concentration_curve.csv", index=False)
print("certified wells in mapped aquifer systems:", int(tot), "of", int(S.cert.sum()), "| aquifer systems:", len(a), "| top 10 hold %.1f%%, top 20 hold %.1f%%" % (100 * curve.greedy[9], 100 * curve.greedy[19]))
print(a.head(10).to_string())
