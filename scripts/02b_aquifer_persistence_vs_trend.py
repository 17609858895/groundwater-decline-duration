# -*- coding: utf-8 -*-
"""02b: aquifer-level persistence of decline spells (KM) vs the Theil-Sen trend reported by Jasechko et al. (Suppl. Table 16)."""
import numpy as np, pandas as pd, warnings, re
from pathlib import Path
from lifelines import KaplanMeierFitter
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sp = pd.read_parquet(C / "spells_d010.parquet"); sp = sp[(sp.left_trunc == 0) & sp.aq_idx.notna()]
aq = pd.read_csv(C / "aquifer_attrs.csv", index_col=0)
t16 = pd.read_excel(ROOT / "data_jasechko2023/Jasechko_et_al_2024_SupplementaryTables/Supplementary_Table_16.xlsx", header=0)
t16.columns = ["aquifer", "area_km2", "n_wells_paper", "density", "median_slope", "frac_pos", "frac_gt05"]
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
t16["key"] = t16.aquifer.map(norm); aq["key"] = aq.Aquifer.map(norm)
rows = []
for a, g in sp.groupby("aq_idx"):
    if len(g) < 50: continue
    km = KaplanMeierFitter().fit(g.dur, g.event)
    rows.append(dict(aq_idx=int(a), n_spells=len(g), n_wells=g.w.nunique(), km_median=km.median_survival_time_, S5=float(km.predict(5)), S10=float(km.predict(10)), S20=float(km.predict(20)),
                     lat=g.lat.mean(), lon=g.lon.mean()))
A = pd.DataFrame(rows); A["aquifer"] = A.aq_idx.map(aq.Aquifer); A["key"] = A.aq_idx.map(aq.key)
A = A.merge(t16[["key", "area_km2", "n_wells_paper", "median_slope", "frac_pos", "frac_gt05"]].drop_duplicates("key"), on="key", how="left")
for c in ("median_slope", "frac_pos", "frac_gt05", "area_km2"): A[c] = pd.to_numeric(A[c], errors="coerce")
A.to_csv(R / "aquifer_persistence_vs_trend.csv", index=False)
m = A.dropna(subset=["median_slope"])
print("aquifer systems with >= 50 onset-observed spells:", len(A), "| matched to Suppl. Table 16:", len(m))
print("S10 across aquifers: quantiles", A.S10.quantile([.05, .25, .5, .75, .95]).round(3).to_dict())
for c in ("median_slope", "frac_pos", "frac_gt05"):
    r = spearmanr(m[c], m.S10); print(f"Spearman S10 vs {c}: rho = {r[0]:.3f}, p = {r[1]:.1e}")
# 2x2: declining in the paper (median slope > 0.1 m/yr) vs persistent (S10 above the median)
dec = m.median_slope > 0.1; per = m.S10 > A.S10.median()
print(pd.crosstab(dec.rename("paper: declining > 0.1 m/yr"), per.rename("spells persistent (S10 > median)")))
print("most persistent aquifer systems:\n", A.sort_values("S10", ascending=False).head(12)[["aquifer", "n_spells", "km_median", "S10", "S20", "median_slope"]].round(3).to_string(index=False))
print("fast paper trend but short spells:\n", m[(m.median_slope > 0.1)].sort_values("S10").head(8)[["aquifer", "n_spells", "km_median", "S10", "median_slope"]].round(3).to_string(index=False))
