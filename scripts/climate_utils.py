# -*- coding: utf-8 -*-
"""Shared helpers: annual climate anomalies (CRU TS 4.08, extracted by 13_extract_climate.py) attached to landmark rows."""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIM = ROOT / "data_external" / "cru_ts_4.08"
CY0 = 1931                      # first climate year
PANEL_Y0 = 1940                 # first panel year (index t = year - 1940)


class Climate:
    def __init__(self, clim=None, cache=None):
        CLIM = clim or globals()["CLIM"]; cache = cache or ROOT / "data_cache"
        a = pd.read_parquet(CLIM / "cru_ts408_annual_by_well_cell.parquet")
        w2c = pd.read_parquet(CLIM / "well_to_cell.parquet").set_index("StnID").loc[np.load(cache / "panel_ids.npy")]      # order of the panel
        cl = pd.read_csv(CLIM / "cru_ts408_cell_climatology.csv")
        cells = np.sort(a.cell.unique()); self.years = np.sort(a.year.unique()); pos = pd.Series(np.arange(len(cells)), index=cells)
        self.zP = a.pivot(index="cell", columns="year", values="zP").loc[cells].values.astype(np.float32)
        self.zWB = a.pivot(index="cell", columns="year", values="zWB").loc[cells].values.astype(np.float32)
        self.wcell = pos.loc[w2c.cell.values].values                       # panel well index -> row of the climate matrices
        cl = cl.set_index("cell").loc[cells]
        self.ai = cl.aridity_index.values.astype(np.float32); self.pmean = cl.P_mean.values.astype(np.float32)
        self.nY = len(self.years); self.cells = cells; self.lat_c = cl.lat_c.values.astype(np.float32)

    def at(self, M, w, t, off=0):
        """value of matrix M for panel wells w in panel-year index t + off (NaN outside the climate record)."""
        yi = np.asarray(t) + off + (PANEL_Y0 - CY0)
        ok = (yi >= 0) & (yi < self.nY)
        out = np.full(len(w), np.nan, np.float32); out[ok] = M[self.wcell[np.asarray(w)[ok]], yi[ok]]
        return out

    def antecedent(self, w, t):
        """climate known at the landmark year t: this year, last year, 3- and 5-year means, plus climate type."""
        d = {}
        for nm, M in (("zP", self.zP), ("zWB", self.zWB)):
            lag = [self.at(M, w, t, -j) for j in range(5)]
            d[f"{nm}_0"] = lag[0]; d[f"{nm}_1"] = lag[1]; d[f"{nm}_m3"] = np.nanmean(lag[:3], axis=0); d[f"{nm}_m5"] = np.nanmean(lag, axis=0)
        d["aridity_index"] = self.ai[self.wcell[np.asarray(w)]]; d["P_mean"] = self.pmean[self.wcell[np.asarray(w)]]
        return pd.DataFrame(d)

    def future(self, w, t, k, M=None):
        """water-balance anomaly in year t+k, running mean and running maximum over t+1..t+k (k may be an array)."""
        M = self.zWB if M is None else M
        kk = np.broadcast_to(np.asarray(k), (len(w),)).astype(int)
        vk = np.full(len(w), np.nan, np.float32); s = np.zeros(len(w), np.float32); n = np.zeros(len(w), np.float32); mx = np.full(len(w), -np.inf, np.float32)
        for j in range(1, int(kk.max()) + 1):
            v = self.at(M, w, t, j); act = (kk >= j) & ~np.isnan(v)
            s[act] += v[act]; n[act] += 1; mx[act] = np.maximum(mx[act], v[act]); vk[kk == j] = v[kk == j]
        return np.column_stack([vk, np.where(n > 0, s / np.maximum(n, 1), np.nan), np.where(np.isfinite(mx), mx, np.nan)]).astype(np.float32)


class Seasonal:
    """Indices for other 12-, 6- and 3-month windows, from the monthly table of 13b_extract_climate_monthly.py.
    Every index is a cell x year matrix on the grid of Climate (so Climate.at works on it) and is standardised per cell on 1941-2020.
    The window of "year y" starts `first` months after January of y (first < 0 reaches into the year before)."""
    WINDOWS = {"cal": (0, 12), "wy": (-3, 12),                       # calendar year ; water year Oct(y-1)-Sep(y)
               "h1": (-3, 6), "h2": (3, 6),                          # Oct(y-1)-Mar(y) ; Apr(y)-Sep(y)
               "q1": (0, 3), "q2": (3, 3), "q3": (6, 3), "q4": (9, 3)}

    def __init__(self, cl):
        z = np.load(CLIM / "cru_ts408_monthly_by_well_cell.npz"); assert np.array_equal(z["cells"], cl.cells)
        self.cl = cl; self.y0 = int(z["first_year"]); self.P = z["P"]; self.WB = z["P"] - z["PET"]; self.south = cl.lat_c < 0

    def total(self, A, first, n):
        out = np.full((A.shape[0], self.cl.nY), np.nan, np.float32)
        for iy, y in enumerate(self.cl.years):
            a = (int(y) - self.y0) * 12 + first
            if a >= 0 and a + n <= A.shape[1]: out[:, iy] = A[:, a:a + n].sum(1)
        return out

    def index(self, kind, var="WB"):
        """standardised anomaly; kind in WINDOWS, or 'cold' / 'warm' (half-years swapped south of the equator)."""
        if kind in ("cold", "warm"):
            a, b = self.index("h1", var), self.index("h2", var)
            return np.where(self.south[:, None], b, a) if kind == "cold" else np.where(self.south[:, None], a, b)
        M = self.total(self.WB if var == "WB" else self.P, *self.WINDOWS[kind]); ref = (self.cl.years >= 1941) & (self.cl.years <= 2020)
        return ((M - np.nanmean(M[:, ref], 1, keepdims=True)) / (np.nanstd(M[:, ref], 1, keepdims=True) + 1e-6)).astype(np.float32)


FUT_NAMES = ["zWB_lead", "zWB_mean_to_lead", "zWB_max_to_lead"]
ANT_NAMES = ["zP_0", "zP_1", "zP_m3", "zP_m5", "zWB_0", "zWB_1", "zWB_m3", "zWB_m5", "aridity_index", "P_mean"]
OWN = ["age", "b5", "b10", "b3", "accel35", "accel510", "db5_2y", "depth", "ldepth", "cum_decline", "dz1", "rel_pos", "hist_range", "vol", "snr",
       "own_fD", "own_fR", "n_prev_spell", "n_prev_rec", "proj1", "proj2", "proj3", "proj4"]
