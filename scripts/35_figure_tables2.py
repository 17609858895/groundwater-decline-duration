# -*- coding: utf-8 -*-
"""35_figure_tables2.py: small tables behind the revised Figs 1, 2 and 6 (trend-free comparison by aquifer system; outlook for wells still falling, by site)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
T = pd.read_csv(R / "typology_aquifers.csv"); F = pd.read_csv(R / "trend_free_aquifers.csv"); key = "aq" if "aq" in T.columns else "aq_idx"; J = T.merge(F.rename(columns={"aq_idx": key, "S10": "S10_obs", "n": "n_obs"}), on=key, how="inner"); J["ratio"] = J.S10_obs / J.S10_free
rep = J[[f"r{i}" for i in range(1, 6)]]; J["z"] = (J.S10_obs - J.S10_free) / np.sqrt(J.S10_free * (1 - J.S10_free) / J.n_obs); J.to_csv(R / "persistence_excess_aquifers.csv", index=False)
print("systems", len(J), "above", (J.ratio > 1).sum(), "above twice", (J.ratio > 2).sum(), "z>2", (J.z > 2).sum(), "z<-2", (J.z < -2).sum()); print(J.sort_values("ratio", ascending=False)[["aquifer", "n_obs", "S10_obs", "S10_free", "ratio", "rate"]].head(25).round(2).to_string()); L = J[J.n_obs >= 300]; print("large systems", len(L)); print(L.sort_values("ratio", ascending=False)[["aquifer", "n_obs", "S10_obs", "S10_free", "ratio", "rate"]].head(12).round(2).to_string())
from scipy.stats import spearmanr; print("rho rate~S10", spearmanr(J.rate, J.S10_obs, nan_policy="omit")[0], "rate~ratio", spearmanr(J.rate, J.ratio, nan_policy="omit")[0])
W = pd.read_csv(R / "outlook_sensitivity_wells.csv"); S = pd.read_csv(R / "snapshot_forecast_wells.csv"); W = W.merge(S[["StnID", "lat", "lon", "b5", "age"]], on="StnID", how="left"); W["site"] = pd.factorize(W.lat.round(3) * 1e4 + W.lon.round(3))[0]; W["falling"] = W.b5 > 0; W.to_csv(R / "outlook_wells_sites.csv", index=False)
A = W.dropna(subset=["aquifer"]); us = lambda m: A[m].groupby("aquifer").site.nunique()
G = pd.DataFrame(dict(wells=A.groupby("aquifer").size(), sites=A.groupby("aquifer").site.nunique(), t=us((A.LPB90 >= 5) & A.falling), a=us((A.LPB90_ar >= 5) & A.falling), t_all=us(A.LPB90 >= 5), rate=A.groupby("aquifer").b5.median())).fillna(0); G.to_csv(R / "outlook_aquifers_falling_sites.csv"); rs = np.random.RandomState(3)
for c in ("t", "a"):
    v = G[c].sort_values(ascending=False); print(c, "sites", int(G[c].sum()), "systems with", int((v > 0).sum()), "of", len(G), "top10", round(v.iloc[:10].sum() / v.sum(), 3), "top20", round(v.iloc[:20].sum() / v.sum(), 3), list(v.index[:12])); q = [rs.permutation(G[c].values)[:10].sum() / v.sum() for _ in range(2000)]; print("random ten 97.5%", round(np.percentile(q, 97.5), 3), "sites share of top10", round(G.loc[v.index[:10], "sites"].sum() / G.sites.sum(), 3))
print("wells falling & bound", int(((W.LPB90 >= 5) & W.falling).sum()), int(((W.LPB90_ar >= 5) & W.falling).sum()), "share of all", ((W.LPB90 >= 5) & W.falling).mean(), ((W.LPB90_ar >= 5) & W.falling).mean(), "median age/rate falling long", W[(W.LPB90 >= 5) & W.falling][["age", "b5", "depth"]].median().to_dict(), "others", W[W.LPB90 < 5][["age", "b5", "depth"]].median().to_dict(), "sites total", W.site.nunique())
X = pd.read_csv(R / "external_durations.csv"); print(X.sort_values("S5")[["set", "region", "spells", "S5", "S10"]].round(3).to_string())
H = pd.read_csv(R / "lockin_hazard_by_age_band.csv"); print(H.columns.tolist()); print(H.iloc[-4:].to_string())
C = pd.read_csv(R / "trend_free_curves.csv"); q = C[(C.what == "open") & (C.group == "all") & (C.t == 0)]; print(q.groupby(["set", "series"]).n.mean())
