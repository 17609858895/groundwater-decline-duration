# -*- coding: utf-8 -*-
"""
25_grow_extract.py  <grow_timeseries.parquet> <grow_attributes.parquet> <out_dir>
Annual groundwater series of countries that are absent from the training data, and an independent annual climate record, both from GROW 1.0
(Baethge et al. 2026, doi 10.5281/zenodo.15149480).
  grow_annual.parquet     GROW_ID, year, level (m; depth below ground, or minus the water-level elevation), number of values averaged
  grow_climate.parquet    0.5-degree cell x year: GPCC and MSWEP precipitation, ERA5 potential evapotranspiration (mm/yr), mean over the wells in the cell
Series that GROW took from Jasechko et al. (2024) are not used as external wells.
"""
import sys, time, numpy as np, pandas as pd, pyarrow.parquet as pq
ts, at, out = sys.argv[1:4]; t0 = time.time()
A = pq.read_table(at, columns=["GROW_ID", "country", "organisation", "interval", "latitude", "longitude", "reference_point", "outliers_change_points", "plateaus", "original_ID_groundwater", "total_drilling_depth_m"]).to_pandas()
A["jas"] = A.organisation.fillna("").str.contains("Jasechko")
TRAIN = {"USA", "CAN", "FRA", "NZL", "DNK", "SWE", "BEL", "IRL", "CHN", "BGR", "AFG", "CZE", "AUT", "BRA", "NOR", "LVA", "ISR", "CHE", "SVN", "PSE", "DEU", "ITA", "HRV", "POL", "LTU"}
A["ext"] = ~A.jas & ~A.country.isin(TRAIN)
cell = (np.floor((A.latitude + 90) / 0.5).astype(int).clip(0, 359) * 720 + np.floor((A.longitude + 180) / 0.5).astype(int).clip(0, 719)).values
code = pd.Series(np.arange(len(A)), index=A.GROW_ID); ext = A.ext.values
f = pq.ParquetFile(ts); COL = ["GROW_ID", "year", "groundwater_depth_from_ground_elevation_m", "groundwater_water_level_elevation_m_asl", "precipitation_gpcc_mm_year-1", "precipitation_mswep_mm_year-1", "potential_evapotranspiration_era5_mm_year-1"]
lev, clim = [], []
for g in range(f.metadata.num_row_groups):
    d = f.read_row_group(g, columns=COL).to_pandas(); d.columns = ["id", "year", "dep", "elv", "gpcc", "mswep", "pet"]
    d["i"] = code.reindex(d.id).values; d["cell"] = cell[d.i.values]
    e = d[ext[d.i.values]]; v = e.dep.where(e.dep.notna(), -e.elv)
    lev.append(pd.DataFrame({"i": e.i.values, "year": e.year.values, "v": v.values}).dropna().groupby(["i", "year"]).v.agg(["sum", "size"]))
    c = d.dropna(subset=["pet"]).drop_duplicates(["cell", "i", "year"]) if False else d
    clim.append(c.groupby(["cell", "year"])[["gpcc", "mswep", "pet"]].agg(["sum", "count"]))
    if g % 5 == 0: print(g, len(d), f"{time.time() - t0:.0f}s", flush=True)
L = pd.concat(lev).groupby(level=[0, 1]).sum().reset_index(); L["level"] = L["sum"] / L["size"]; L["GROW_ID"] = A.GROW_ID.values[L.i.values]
L[["GROW_ID", "year", "level", "size"]].rename(columns={"size": "n_values"}).to_parquet(out + "/grow_annual.parquet")
Q = pd.concat(clim).groupby(level=[0, 1]).sum(); K = pd.DataFrame({k: Q[(k, "sum")] / Q[(k, "count")].where(Q[(k, "count")] > 0) for k in ("gpcc", "mswep", "pet")}).reset_index()
K.to_parquet(out + "/grow_climate.parquet"); A[A.ext].drop(columns=["jas", "ext"]).to_parquet(out + "/grow_wells.parquet")
print("external wells", L.GROW_ID.nunique(), "well-years", len(L), "| climate cells", K.cell.nunique(), "years", K.year.min(), K.year.max(), f"{time.time() - t0:.0f}s")
