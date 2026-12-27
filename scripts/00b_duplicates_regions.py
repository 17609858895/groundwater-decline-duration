# -*- coding: utf-8 -*-
"""
00b_duplicates_regions.py
1. The public tables list some wells twice, under the station numbers of two agencies (mostly USGS and the Texas Water Development Board).
   Two records are treated as one well when (i) the whole annual series is identical, or (ii) the stations lie within 0.02 degrees and at least
   eight common years agree to 2 cm in more than 80% of cases.  Of every linked group only the longest record is kept.
2. Regions are assigned by location (state polygons), not by reporting agency: USGS wells inside California or Texas belong to those states.
Outputs: data_cache/duplicate_wells.parquet (StnID removed, StnID kept), data_cache/well_region.parquet
"""
import numpy as np, pandas as pd, geopandas as gpd, warnings
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.ops import polygonize, unary_union
from shapely.geometry import Point
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; NE = ROOT / "data_external" / "NaturalEarth_50m"
Y0, Y1 = 1940, 2022
meta = pd.read_parquet(C / "wells_meta.parquet").set_index("StnID")
d = pd.concat([pd.read_parquet(C / "depth.parquet"), pd.read_parquet(C / "elev_only_reldepth.parquet")], ignore_index=True)
d = d[d.StnID.isin(meta.index[meta.n >= 10]) & d.IntegerYear.between(Y0, Y1)]
ids = np.sort(d.StnID.unique()); ix = pd.Series(np.arange(len(ids)), index=ids)
M = np.full((len(ids), Y1 - Y0 + 1), np.nan, np.float32); M[ix.loc[d.StnID].values, d.IntegerYear.values - Y0] = d.DepthToWater_m.values
obs = ~np.isnan(M); m = meta.loc[ids]
key = pd.util.hash_array(pd.Series([np.where(o, np.round(r, 2), -999).astype(np.float32).tobytes() for r, o in zip(M, obs)]).astype(object).values)
g = pd.Series(np.arange(len(key))).groupby(key).apply(lambda v: v.values); g = g[g.map(len) > 1]
E = [np.column_stack([np.full(len(v) - 1, v[0]), v[1:]]) for v in g]; n_exact = sum(len(e) for e in E)
xy = np.column_stack([m.lat.values, m.lon.values * np.cos(np.radians(m.lat.values))]); pr = cKDTree(xy).query_pairs(0.02, output_type="ndarray")
for c in range(0, len(pr), 400000):
    a, b = pr[c:c + 400000].T; k = obs[a] & obs[b]; n = k.sum(1); q = n >= 8; a, b, k, n = a[q], b[q], k[q], n[q]
    h = ((np.abs(np.where(k, M[a] - M[b], 0)) < 0.02) & k).sum(1) / n > 0.8; E.append(np.column_stack([a[h], b[h]]))
E = np.vstack(E); _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(ids),) * 2), directed=False)
t = pd.DataFrame({"StnID": ids, "lab": lab, "n": obs.sum(1), "pref": m.pref.values}).sort_values(["lab", "n", "StnID"], ascending=[True, False, True])
t["kept"] = t.groupby("lab").StnID.transform("first"); dup = t[t.StnID != t.kept]
dup[["StnID", "kept", "pref"]].to_parquet(C / "duplicate_wells.parquet")
print(f"records with >= 10 values {len(ids)} | identical series {n_exact} | removed in total {len(dup)} | by source {dup.pref.value_counts().head(6).to_dict()}")
# regions by location
cn = gpd.read_file(f"zip://{NE / 'ne_50m_admin_0_countries.zip'}"); st = gpd.read_file(f"zip://{NE / 'ne_50m_admin_1_states_provinces_lines.zip'}")
us = cn[cn.ADM0_A3 == "USA"].geometry.iloc[0]; P = list(polygonize(unary_union([us.boundary] + list(st[st.ADM0_A3 == "USA"].geometry))))
P = [p for p in P if p.within(us.buffer(0.05))]
def state(lines_pt):
    q = sorted([p for p in P if p.contains(Point(lines_pt))], key=lambda p: p.area); return q[0]
print("polygon areas (deg2): California %.1f, Texas %.1f" % (state((-119.5, 37)).area, state((-99, 31.2)).area))
pts = gpd.GeoSeries(gpd.points_from_xy(meta.lon, meta.lat)); inU = meta.pref.isin([100, 103, 104]).values
ca, tx = (pts.within(state(p).buffer(0.06)).values & inU for p in ((-119.5, 37), (-99, 31.2)))      # 0.06 deg: the 1:50m outline cuts coastal wells off
reg = np.where(ca | (meta.pref.values == 103), "California", np.where(tx | (meta.pref.values == 104), "Texas", np.where(inU, "Other USA", "Other countries")))
pd.DataFrame({"StnID": meta.index, "region": reg}).to_parquet(C / "well_region.parquet")
k = meta.index.isin(ids) & ~meta.index.isin(dup.StnID); print(pd.crosstab(pd.Series(meta.pref.values[k], name="source").map({100: "USGS", 103: "GAMA", 104: "TWDB"}).fillna("other"), reg[k]).to_string())
