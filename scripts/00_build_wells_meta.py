# -*- coding: utf-8 -*-
"""
00_build_wells_meta.py
Well inventory for the analysis panel.
  depth table      : every well of AnnualDepthToGroundwater.csv
  elevation table  : wells that appear ONLY in AnnualGroundwaterElevation.csv (the two tables agree exactly on shared wells).
                     Their levels are turned into a relative depth = (highest elevation on record) - elevation, so trends keep the
                     same sign and unit (m/yr, positive = deepening). Absolute depth to water is unknown for these wells.
Set MERGE_ELEV=0 to rebuild the depth-only inventory of the first analysis round.
"""
import os, numpy as np, pandas as pd, geopandas as gpd, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; Z = ROOT / "data_jasechko2023"
MERGE = os.environ.get("MERGE_ELEV", "1") == "1"
if not (C / "depth.parquet").exists():
    pd.read_csv(Z / "Jasechko_et_al_2024_GroundwaterLevelData" / "AnnualDepthToGroundwater.csv").to_parquet(C / "depth.parquet")
    pd.read_csv(Z / "Jasechko_et_al_2024_GroundwaterLevelData" / "AnnualGroundwaterElevation.csv").to_parquet(C / "elev.parquet")
d = pd.read_parquet(C / "depth.parquet"); e = pd.read_parquet(C / "elev.parquet")
g = d.groupby("StnID").agg(n=("IntegerYear", "size"), y0=("IntegerYear", "min"), y1=("IntegerYear", "max"), lat=("Lat", "first"), lon=("Lon", "first"), dmed=("DepthToWater_m", "median"))
g["src"] = "depth"
eo = e[~e.StnID.isin(g.index)].copy()
eo["DepthToWater_m"] = eo.groupby("StnID").GroundwaterElevation_masl.transform("max") - eo.GroundwaterElevation_masl
eo[["StnID", "Lat", "Lon", "IntegerYear", "DepthToWater_m"]].to_parquet(C / "elev_only_reldepth.parquet")
if MERGE:
    ge = eo.groupby("StnID").agg(n=("IntegerYear", "size"), y0=("IntegerYear", "min"), y1=("IntegerYear", "max"), lat=("Lat", "first"), lon=("Lon", "first"))
    ge["dmed"] = np.nan; ge["src"] = "elevation"; g = pd.concat([g, ge])
g["pref"] = g.index // 10_000_000
aq = gpd.read_file(Z / "Jasechko_et_al_2024_AquiferSpatialData" / "jasechko_et_al_2024_aquifers.shp")
pts = gpd.GeoDataFrame(g.reset_index().rename(columns={"index": "StnID"}), geometry=gpd.points_from_xy(g.lon, g.lat), crs="EPSG:4326")
j = gpd.sjoin(pts, aq.to_crs("EPSG:4326"), how="left", predicate="within"); j = j[~j.StnID.duplicated()]
j[["StnID", "lat", "lon", "n", "y0", "y1", "dmed", "pref", "src", "index_right"]].rename(columns={"index_right": "aq_idx"}).to_parquet(C / "wells_meta.parquet")
aq.drop(columns="geometry").to_csv(C / "aquifer_attrs.csv", index=True)
print("wells in inventory:", len(j), "| from the elevation table:", int((j.src == "elevation").sum()), "| with >= 10 annual values:", int((j.n >= 10).sum()),
      "of which elevation-only:", int(((j.n >= 10) & (j.src == "elevation")).sum()), "| inside an aquifer polygon (>=10 values):", int(((j.n >= 10) & j.index_right.notna()).sum()))
