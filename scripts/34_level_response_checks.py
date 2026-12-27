# -*- coding: utf-8 -*-
"""
34_level_response_checks.py
Checks of the level response to a wet year (32_wet_year_levels.py): (a) wetness of later years that follows a wet year t+1; (b) response with the water balance of years t+2..t+8
held fixed; (c) placebo: change of the level 5-8 yr BEFORE the forecast year, which a later wet year cannot cause; (d) placebo exposure: water balance of year t+9 on the level up to t+8.
"""
import numpy as np, pandas as pd, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; C = ROOT / "data_cache"; sys.path.insert(0, str(ROOT / "scripts"))
from climate_utils import Climate
M = np.load(C / "panel_depth.npy"); ids = np.load(C / "panel_ids.npy"); nT = M.shape[1]; cl = Climate()
Q = pd.read_parquet(R / "causal_yfdecade_rows.parquet", columns=["StnID", "lat", "lon", "year", "depth", "age", "D", "Dt"]); w = pd.Series(np.arange(len(ids)), index=ids).loc[Q.StnID].values; t = Q.year.values - 1940; blk = pd.factorize(np.floor(Q.lat / 2).astype(int) * 1000 + np.floor(Q.lon / 2).astype(int))[0]; yr = Q.year.values - 1900
def lag(j): k = t + j; v = np.full(len(t), np.nan, np.float32); g = (k >= 0) & (k < nT); v[g] = M[w[g], k[g]]; return v
L0 = lag(0); P = np.column_stack([L0 - lag(-j) for j in (1, 2, 3, 4)] + [Q.age.values, np.log1p(np.clip(Q.depth.values, 0, None))]); P = np.where(np.isfinite(P), P, 0).astype(float); dec = pd.get_dummies(Q.year // 5 * 5, drop_first=True).values.astype(float); fut = np.column_stack([cl.at(cl.zWB, w, t, j) for j in range(2, 10)]).astype(float); dt = Q["Dt"].values.astype(float); out = []
def eff(y, m, d, extra=None):
    X = np.column_stack([np.ones(m.sum()), P[m], dec[m]] + ([extra[m]] if extra is not None else [])); a = d[m] - X @ np.linalg.lstsq(X, d[m], rcond=None)[0]; y = y[m] - X @ np.linalg.lstsq(X, y[m], rcond=None)[0]; th = (a * y).sum() / (a * a).sum(); u = a * (y - th * a); se = max(np.sqrt((np.bincount(blk[m], u) ** 2).sum()), np.sqrt((np.bincount(yr[m], u) ** 2).sum())) / (a * a).sum(); return th, th - 1.96 * se, th + 1.96 * se, int(m.sum())
def add(p, h, y, m, d, extra=None): lo_, hi_ = np.nanpercentile(y, [1, 99]); r = eff(np.clip(y, lo_, hi_).astype(float), m, d, extra); out.append(dict(check=p, h=h, effect=r[0], lo=r[1], hi=r[2], n=r[3]))
ff = np.isfinite(fut).all(1)
for j in range(2, 10): add("later wetness (SD) after a wet year", j, fut[:, j - 2], np.isfinite(fut[:, j - 2]), dt)
for h in range(1, 9):
    y = L0 - lag(h); add("level rise, years with later climate", h, y, np.isfinite(y) & ff, dt); add("level rise, later water balance held fixed", h, y, np.isfinite(y) & ff, dt, fut[:, :7]); g = np.isfinite(y) & np.isfinite(fut[:, 7]); add("placebo exposure: water balance of year 9", h, y, g, fut[:, 7])
for h in (5, 6, 7, 8): y = lag(-h) - L0; add("placebo outcome: level change before the forecast year", -h, y, np.isfinite(y), dt)
D = pd.DataFrame(out); D.to_csv(R / "level_response_checks.csv", index=False); print(D.round(3).to_string())
