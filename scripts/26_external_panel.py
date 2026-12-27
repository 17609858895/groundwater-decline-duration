# -*- coding: utf-8 -*-
"""
26_external_panel.py
Inventory of external wells (GROW 1.0, countries absent from the training data) in the format of 00_build_wells_meta.py, so that 01 and 03 build
their decline spells and landmark rows with exactly the same code:  W17_CACHE=data_cache_ext python 01_build_panel.py 0.10 ; ... 03_build_landmarks.py
Levels given as depth below ground keep their absolute depth; levels given as elevation are turned into a relative depth.
Duplicated records are removed with the rule of 00b.  Country codes become the region.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; X = ROOT / "data_cache_ext"; X.mkdir(exist_ok=True)
W = pd.read_parquet(C / "grow_wells.parquet").reset_index(drop=True); L = pd.read_parquet(C / "grow_annual.parquet"); L = L[L.year.between(1940, 2022)]
W["StnID"] = 900_000_000 + np.arange(len(W)); L = L.merge(W[["GROW_ID", "StnID", "reference_point"]], on="GROW_ID")
L["elev"] = L.reference_point.str.contains("elevation"); L["DepthToWater_m"] = L["level"] - np.where(L.elev, L.groupby("StnID")["level"].transform("min"), 0)
n = L.groupby("StnID").size(); keep = n.index[n >= 10]; L = L[L.StnID.isin(keep)]
ids = np.sort(L.StnID.unique()); ix = pd.Series(np.arange(len(ids)), index=ids); M = np.full((len(ids), 83), np.nan, np.float32); M[ix.loc[L.StnID].values, L.year.values - 1940] = L.DepthToWater_m.values
m = W.set_index("StnID").loc[ids]; obs = ~np.isnan(M)
xy = np.column_stack([m.latitude.values, m.longitude.values * np.cos(np.radians(m.latitude.values))]); pr = cKDTree(xy).query_pairs(0.02, output_type="ndarray"); drop = set()
for c in range(0, len(pr), 400000):
    a, b = pr[c:c + 400000].T; k = obs[a] & obs[b]; q = k.sum(1) >= 8; a, b, k = a[q], b[q], k[q]
    h = ((np.abs(np.where(k, M[a] - M[b], 0)) < 0.02) & k).sum(1) / k.sum(1) > 0.8
    for i, j in zip(a[h], b[h]): drop.add(ids[i] if obs[i].sum() < obs[j].sum() else ids[j])
dup = pd.DataFrame({"StnID": sorted(drop)}); dup.to_parquet(X / "duplicate_wells.parquet")
L.rename(columns={"year": "IntegerYear"})[["StnID", "IntegerYear", "DepthToWater_m"]].to_parquet(X / "depth.parquet")
meta = pd.DataFrame({"StnID": ids, "lat": m.latitude.values, "lon": m.longitude.values, "n": obs.sum(1), "dmed": np.nanmedian(M, 1), "pref": pd.factorize(m.country)[0], "src": "depth", "aq_idx": np.nan})
el = L.groupby("StnID").elev.first().loc[ids].values; np.save(X / "is_elev.npy", np.array(list(zip(ids, el)), dtype=np.int64))
meta.loc[el, "src"] = "elevation_rel"; meta.to_parquet(X / "wells_meta.parquet"); pd.DataFrame({"StnID": ids, "region": m.country.values}).to_parquet(X / "well_region.parquet")
print("external wells with >= 10 annual values:", len(ids), "| duplicated records removed:", len(drop)); print(pd.Series(m.country.values).value_counts().to_dict())
