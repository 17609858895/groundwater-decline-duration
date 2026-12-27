# -*- coding: utf-8 -*-
"""36_text_numbers.py: numbers quoted in the text that are not columns of another result table."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; C = ROOT / "data_cache"; o = {}
M = np.load(C / "panel_depth.npy"); Mf = pd.DataFrame(M).ffill(axis=1).values; s = pd.read_parquet(C / "spells_d010.parquet"); s = s[s.left_trunc == 0]; w, a, e = s.w.values, s.t_on.values, s.t_end.values; net = Mf[w, e] - Mf[w, np.clip(a - 4, 0, None)]; d = s.dur.values; ok = np.isfinite(net)
for l, m in (("lt5", d < 5), ("5to9", (d >= 5) & (d < 10)), ("ge10", d >= 10)): o[f"share_of_declines_{l}"] = (m & ok).sum() / ok.sum(); o[f"share_of_net_deepening_{l}"] = net[m & ok].sum() / net[ok].sum(); cl = np.clip(net, *np.nanpercentile(net, [0.5, 99.5])); o[f"share_clipped_{l}"] = cl[m & ok].sum() / cl[ok].sum(); o[f"median_net_{l}"] = np.median(net[m & ok])
cen = s.event.values == 0; o["share_net_ge10_or_open"] = net[(ok) & ((d >= 10) | cen)].sum() / net[ok].sum()
L = pd.read_parquet(C / "landmarks_d010.parquet", columns=["year"]); o["rows_to_1985_over_2012"] = (L.year <= 1985).sum() / (L.year <= 2012).sum(); o["rows_to_1985_over_all"] = (L.year <= 1985).mean()
T = pd.read_csv(R / "typology_cells.csv"); f = T[T.lat.between(47, 51) & T.lon.between(-2, 5)]; o["n_france_cells"] = len(f); o["n_france_rate_median"] = f.rate.median(); o["n_france_S10_median"] = f.S10.median(); o["all_rate_median"] = T.rate.median(); o["all_S10_median"] = T.S10.median(); o["n_france_fast_short"] = ((f.rate > T.rate.median()) & (f.S10 < T.S10.median())).mean()
W = pd.read_csv(R / "outlook_wells_sites.csv"); q = W[(W.LPB90 >= 5) & ~W.falling]; o["levelled_off_wells"] = len(q); print(q.aquifer.value_counts().head(5)); o["levelled_top5"] = q.aquifer.value_counts().head(5).sum() / len(q); o["b5_age_rho"] = W[["b5", "age"]].corr("spearman").iloc[0, 1]; o["b5_young"] = W.b5[W.age <= 3].median(); o["b5_old"] = W.b5[W.age >= 10].median(); o["median_P10"] = W.P_decline_10y.median()
for k, v in o.items(): print(k, round(float(v), 4))
pd.Series(o).to_csv(R / "text_numbers.csv")
