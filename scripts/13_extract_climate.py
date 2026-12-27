# -*- coding: utf-8 -*-
"""
13_extract_climate.py   (run with:  python -I scripts/13_extract_climate.py <pre.nc> <pet.nc> <wells_meta.parquet> <panel_ids.npy> <out_dir>)
Extract annual precipitation and potential evapotranspiration (CRU TS 4.08, 0.5 degree, monthly) for the grid cells that
contain monitoring wells, and derive annual anomalies.  The downloaded files are treated as untrusted data: they are only
read here, in isolated mode, and everything downstream uses the small table written by this script.
"""
import sys, calendar
import numpy as np, pandas as pd
from scipy.io import netcdf_file

pre_nc, pet_nc, meta_pq, ids_npy, out_dir = sys.argv[1:6]
Y0, Y1 = 1931, 2022


def open_var(path, name):
    f = netcdf_file(path, "r", mmap=True)
    v = f.variables[name]
    lat = f.variables["lat"][:].copy(); lon = f.variables["lon"][:].copy(); t = f.variables["time"]
    print(path.split("/")[-1], "| shape", v.shape, "| units", getattr(v, "units", b""), "| time units", getattr(t, "units", b""), "| lat", lat[0], lat[-1], "| lon", lon[0], lon[-1], flush=True)
    assert v.shape[1:] == (360, 720) and abs(lat[0] + 89.75) < 1e-3 and abs(lon[0] + 179.75) < 1e-3 and v.shape[0] >= (Y1 - 1901 + 1) * 12
    return f, v


ids = np.load(ids_npy)
meta = pd.read_parquet(meta_pq).set_index("StnID").loc[ids]
ilat = np.floor((meta.lat.values + 90) / 0.5).astype(int).clip(0, 359); ilon = np.floor((meta.lon.values + 180) / 0.5).astype(int).clip(0, 719)
cell = ilat * 720 + ilon
ucell = np.unique(cell); ul, uo = ucell // 720, ucell % 720
print("wells", len(ids), "| 0.5-degree cells with wells", len(ucell), flush=True)

fp, vp = open_var(pre_nc, "pre"); fe, ve = open_var(pet_nc, "pet")
years = np.arange(Y0, Y1 + 1)
P = np.full((len(ucell), len(years)), np.nan, np.float32); E = P.copy()
# land mask and nearest valid neighbour for coastal cells that are sea in CRU
first = np.array(vp[(Y0 - 1901) * 12]); valid = first < 1e30
src_l, src_o = ul.copy(), uo.copy(); moved = 0
for j in range(len(ucell)):
    if not valid[ul[j], uo[j]]:
        best = None
        for r in (1, 2, 3):
            a = slice(max(ul[j] - r, 0), min(ul[j] + r + 1, 360)); b = slice(max(uo[j] - r, 0), min(uo[j] + r + 1, 720))
            sub = valid[a, b]
            if sub.any():
                yy, xx = np.nonzero(sub); d = (yy + a.start - ul[j]) ** 2 + (xx + b.start - uo[j]) ** 2; k = int(np.argmin(d))
                best = (yy[k] + a.start, xx[k] + b.start); break
        if best is not None: src_l[j], src_o[j] = best; moved += 1
        else: src_l[j], src_o[j] = -1, -1
print("coastal cells mapped to the nearest land cell:", moved, "| cells without land within 1.5 degrees:", int((src_l < 0).sum()), flush=True)
ok = src_l >= 0
for iy, y in enumerate(years):
    t0 = (y - 1901) * 12
    mp = np.array(vp[t0:t0 + 12]); me = np.array(ve[t0:t0 + 12])
    dm = np.array([calendar.monthrange(y, m)[1] for m in range(1, 13)], np.float32)[:, None]
    p = mp[:, src_l[ok], src_o[ok]]; e = me[:, src_l[ok], src_o[ok]] * dm          # pre: mm/month ; pet: mm/day -> mm/month
    p = np.where(p > 1e30, np.nan, p); e = np.where(e > 1e30, np.nan, e)
    P[ok, iy] = p.sum(0); E[ok, iy] = e.sum(0)
del mp, me, first
try:
    del vp, ve; fp.close(); fe.close()
except Exception:
    pass
WB = P - E
ref = (years >= 1941) & (years <= 2020)                                              # 80-year reference period
z = lambda A: (A - np.nanmean(A[:, ref], 1, keepdims=True)) / (np.nanstd(A[:, ref], 1, keepdims=True) + 1e-6)
out = pd.DataFrame({"cell": np.repeat(ucell, len(years)), "year": np.tile(years, len(ucell)), "P_mm": P.ravel(), "PET_mm": E.ravel(),
                    "zP": z(P).ravel(), "zWB": z(WB).ravel()})
clim = pd.DataFrame({"cell": ucell, "lat_c": (ul + 0.5) * 0.5 - 90, "lon_c": (uo + 0.5) * 0.5 - 180, "P_mean": np.nanmean(P[:, ref], 1), "PET_mean": np.nanmean(E[:, ref], 1)})
clim["aridity_index"] = clim.P_mean / clim.PET_mean
out.to_parquet(out_dir + "/cru_ts408_annual_by_well_cell.parquet"); clim.to_csv(out_dir + "/cru_ts408_cell_climatology.csv", index=False)
pd.DataFrame({"StnID": ids, "cell": cell}).to_parquet(out_dir + "/well_to_cell.parquet")
print("written:", out.shape, "| missing P share", float(out.P_mm.isna().mean()))
print(clim.describe().T[["mean", "min", "50%", "max"]].round(2).to_string())
print("aridity classes (UNEP): hyper-arid <0.05, arid <0.2, semi-arid <0.5, dry sub-humid <0.65, humid >=0.65 ->",
      pd.cut(clim.aridity_index, [0, .05, .2, .5, .65, 99], labels=["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid"]).value_counts().to_dict())
