# -*- coding: utf-8 -*-
"""
13b_extract_climate_monthly.py   (run with:  python -I scripts/13b_extract_climate_monthly.py <pre.nc> <pet.nc> <out_dir>)
Monthly precipitation and potential evapotranspiration (CRU TS 4.08, 0.5 degree) for the grid cells that contain monitoring
wells, 1930-2023.  Same cells and the same coastal mapping as 13_extract_climate.py; the annual sums are checked against the
annual table written by that script.  The downloaded files are untrusted data: they are only read here, in isolated mode.
Output: <out_dir>/cru_ts408_monthly_by_well_cell.npz   (cells, first_year, P [cell x month, mm/month], PET [cell x month, mm/month])
"""
import sys, calendar
import numpy as np, pandas as pd
from scipy.io import netcdf_file

pre_nc, pet_nc, out_dir = sys.argv[1:4]
Y0, Y1 = 1930, 2023


def open_var(path, name):
    f = netcdf_file(path, "r", mmap=True)
    v = f.variables[name]
    lat = f.variables["lat"][:].copy(); lon = f.variables["lon"][:].copy()
    print(path.split("/")[-1], "| shape", v.shape, "| units", getattr(v, "units", b""), flush=True)
    assert v.shape[1:] == (360, 720) and abs(lat[0] + 89.75) < 1e-3 and abs(lon[0] + 179.75) < 1e-3 and v.shape[0] >= (Y1 - 1901 + 1) * 12
    return f, v


ann = pd.read_parquet(out_dir + "/cru_ts408_annual_by_well_cell.parquet")
ucell = np.sort(ann.cell.unique()); ul, uo = ucell // 720, ucell % 720
fp, vp = open_var(pre_nc, "pre"); fe, ve = open_var(pet_nc, "pet")
first = np.array(vp[(1931 - 1901) * 12]); valid = first < 1e30                      # same land mask as script 13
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
ok = src_l >= 0
print("cells", len(ucell), "| coastal cells mapped to the nearest land cell:", moved, "| without land:", int((~ok).sum()), flush=True)
nm = (Y1 - Y0 + 1) * 12
P = np.full((len(ucell), nm), np.nan, np.float32); E = P.copy()
for iy, y in enumerate(range(Y0, Y1 + 1)):
    t0 = (y - 1901) * 12
    mp = np.array(vp[t0:t0 + 12]); me = np.array(ve[t0:t0 + 12])
    dm = np.array([calendar.monthrange(y, m)[1] for m in range(1, 13)], np.float32)[:, None]
    p = mp[:, src_l[ok], src_o[ok]]; e = me[:, src_l[ok], src_o[ok]] * dm            # pre: mm/month ; pet: mm/day -> mm/month
    P[ok, iy * 12:iy * 12 + 12] = np.where(p > 1e30, np.nan, p).T; E[ok, iy * 12:iy * 12 + 12] = np.where(e > 1e30, np.nan, e).T
del mp, me, first
try:
    del vp, ve; fp.close(); fe.close()
except Exception:
    pass
# check against the annual table of script 13 (1931-2022)
A = ann.pivot(index="cell", columns="year", values="P_mm").loc[ucell]; B = ann.pivot(index="cell", columns="year", values="PET_mm").loc[ucell]
i0 = (A.columns.min() - Y0) * 12; ny = A.shape[1]
Pa = P[:, i0:i0 + ny * 12].reshape(len(ucell), ny, 12).sum(2); Ea = E[:, i0:i0 + ny * 12].reshape(len(ucell), ny, 12).sum(2)
dp = float(np.nanmax(np.abs(Pa - A.values))); de = float(np.nanmax(np.abs(Ea - B.values)))
print("largest difference from the annual table (mm): precipitation %.4f, PET %.4f" % (dp, de)); assert dp < 0.5 and de < 0.5
np.savez_compressed(out_dir + "/cru_ts408_monthly_by_well_cell.npz", cells=ucell, first_year=np.array(Y0), P=P, PET=E)
print("written:", P.shape, "| missing share", float(np.isnan(P).mean()))
mon = np.nanmean(P.reshape(len(ucell), -1, 12), axis=1); print("mean monthly precipitation over well cells (Jan..Dec, mm):", np.round(np.nanmean(mon, 0), 1))
