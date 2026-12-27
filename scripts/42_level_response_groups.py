# -*- coding: utf-8 -*-
"""Rise of the level after a wet year by depth to water and by elapsed time (same specification as 34_level_response_checks.py, later water balance held fixed), and
block-bootstrap interval of the difference between observed and trend-free return of the initial level at equal loss.
Output: results/level_response_groups.csv"""
import numpy as np, pandas as pd, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R, C = ROOT / "results", ROOT / "data_cache"; sys.path.insert(0, str(ROOT / "scripts"))
from climate_utils import Climate
M = np.load(C / "panel_depth.npy"); ids = np.load(C / "panel_ids.npy"); nT = M.shape[1]; cl = Climate()
Q = pd.read_parquet(R / "causal_yfdecade_rows.parquet", columns=["StnID", "lat", "lon", "year", "depth", "age", "Dt"]); w = pd.Series(np.arange(len(ids)), index=ids).loc[Q.StnID].values; t = Q.year.values - 1940; blk = pd.factorize(np.floor(Q.lat / 2).astype(int) * 1000 + np.floor(Q.lon / 2).astype(int))[0]; yr = Q.year.values - 1900
def lag(j): k = t + j; v = np.full(len(t), np.nan, np.float32); g = (k >= 0) & (k < nT); v[g] = M[w[g], k[g]]; return v
L0 = lag(0); P = np.column_stack([L0 - lag(-j) for j in (1, 2, 3, 4)] + [Q.age.values, np.log1p(np.clip(Q.depth.values, 0, None))]); P = np.where(np.isfinite(P), P, 0).astype(float); dec = pd.get_dummies(Q.year // 5 * 5, drop_first=True).values.astype(float); fut = np.column_stack([cl.at(cl.zWB, w, t, j) for j in range(2, 10)]).astype(float); dt = Q["Dt"].values.astype(float); ff = np.isfinite(fut).all(1); out = []
def eff(y, m):
    X = np.column_stack([np.ones(m.sum()), P[m], dec[m], fut[m][:, :7]]); a = dt[m] - X @ np.linalg.lstsq(X, dt[m], rcond=None)[0]; y = y[m] - X @ np.linalg.lstsq(X, y[m], rcond=None)[0]; th = (a * y).sum() / (a * a).sum(); u = a * (y - th * a); se = max(np.sqrt((np.bincount(blk[m], u) ** 2).sum()), np.sqrt((np.bincount(yr[m], u) ** 2).sum())) / (a * a).sum(); return th, th - 1.96 * se, th + 1.96 * se, int(m.sum())
d, a = Q.depth.values, Q.age.values; G = [("all", "all", np.ones(len(Q), bool))] + [("depth", l, (d >= u) & (d < v)) for l, u, v in (("<5 m", -1e9, 5), ("5-15 m", 5, 15), ("15-30 m", 15, 30), ("30-60 m", 30, 60), (">60 m", 60, 1e9))] + [("elapsed time", l, (a >= u) & (a <= v)) for l, u, v in (("0-3 yr", 0, 3), ("4-10 yr", 4, 10), (">10 yr", 11, 999))]
for h in (2, 5, 8):
    y0 = L0 - lag(h); lo_, hi_ = np.nanpercentile(y0[np.isfinite(y0) & ff], [1, 99]); y = np.clip(y0, lo_, hi_).astype(float)
    for k, l, g in G: r = eff(y, np.isfinite(y0) & ff & g); out.append(dict(kind=k, group=l, h=h, effect=r[0], lo=r[1], hi=r[2], n=r[3]))
D = pd.DataFrame(out); D.to_csv(R / "level_response_groups.csv", index=False); print(D.pivot_table(index=["kind", "group"], columns="h", values=["effect", "lo", "hi", "n"], sort=False).round(2).to_string())
