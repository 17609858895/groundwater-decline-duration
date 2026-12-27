# -*- coding: utf-8 -*-
"""
03_build_landmarks.py
Landmark (well, year) rows for wells that are inside an ongoing decline spell.
Every feature uses data observed up to and including the landmark year t.
Targets: time from t to recovery detection (T, event) and fixed-horizon labels y3 / y5 / y10.
"""
import numpy as np, pandas as pd, time, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; C = ROOT / os.environ.get("W17_CACHE", "data_cache")
TAG = sys.argv[1] if len(sys.argv) > 1 else "d010"
Y0 = 1940
t0 = time.time()
M = np.load(C / "panel_depth.npy"); b5 = np.load(C / "panel_b5.npy"); b10 = np.load(C / "panel_b10.npy"); b3 = np.load(C / "panel_b3.npy")
state = np.load(C / f"panel_state_{TAG}.npy"); ids = np.load(C / "panel_ids.npy")
meta = pd.read_parquet(C / "wells_meta.parquet").set_index("StnID").loc[ids]
sp = pd.read_parquet(C / f"spells_{TAG}.parquet")
nW, nT = M.shape
obs = ~np.isnan(M)

# ---------- well-history arrays (expanding, causal) ----------
Mf = pd.DataFrame(M).ffill(axis=1).values                       # last observed depth <= t
hist_max = np.fmax.accumulate(np.where(obs, M, -np.inf), axis=1)
hist_min = np.fmin.accumulate(np.where(obs, M, np.inf), axis=1)
nobs = np.cumsum(obs, axis=1)
first_obs = np.argmax(obs, axis=1)
dz = np.full_like(M, np.nan); dz[:, 1:] = M[:, 1:] - M[:, :-1]
dzm = ~np.isnan(dz); dz0 = np.where(dzm, dz, 0)
cn = np.cumsum(dzm, 1); cs = np.cumsum(dz0, 1); cs2 = np.cumsum(dz0 ** 2, 1)
with np.errstate(invalid="ignore", divide="ignore"):
    vol = np.sqrt(np.clip(cs2 / cn - (cs / cn) ** 2, 0, None)); vol[cn < 3] = np.nan
    # history of the well's own trend states (share of defined years in D / R so far)
    cdef = np.cumsum(state > 0, 1); cD = np.cumsum(state == 1, 1) / cdef; cR = np.cumsum(state == 3, 1) / cdef

# ---------- spatial context (leave-one-out, same year, trailing trends only) ----------
lat = meta.lat.values; lon = meta.lon.values


def loo_context(group, name):
    g = pd.factorize(group)[0]; G = g.max() + 1
    out = {}
    for arr_name, arr in (("b5", b5),):
        dfn = ~np.isnan(arr)
        W, T = np.nonzero(dfn); key = g[W] * nT + T
        n = np.bincount(key, minlength=G * nT).astype(np.float32)
        s = np.bincount(key, weights=arr[W, T], minlength=G * nT).astype(np.float32)
        sD = np.bincount(key, weights=(state[W, T] == 1), minlength=G * nT).astype(np.float32)
        sR = np.bincount(key, weights=(state[W, T] == 3), minlength=G * nT).astype(np.float32)
        full = (g[:, None] * nT + np.arange(nT)[None, :])
        N = n[full]; S = s[full]; SD = sD[full]; SR = sR[full]
        self_def = dfn.astype(np.float32)
        nl = N - self_def
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{name}_n"] = nl
            out[f"{name}_b5"] = np.where(nl > 0, (S - np.where(dfn, arr, 0)) / nl, np.nan)
            out[f"{name}_fD"] = np.where(nl > 0, (SD - (state == 1)) / nl, np.nan)
            out[f"{name}_fR"] = np.where(nl > 0, (SR - (state == 3)) / nl, np.nan)
    return out


c025 = np.floor(lat / 0.25).astype(np.int64) * 100000 + np.floor(lon / 0.25).astype(np.int64)
c1 = np.floor(lat).astype(np.int64) * 1000 + np.floor(lon).astype(np.int64)
c2 = np.floor(lat / 2).astype(np.int64) * 1000 + np.floor(lon / 2).astype(np.int64)
aq = meta.aq_idx.values
aq_grp = np.where(np.isnan(aq), -1 - pd.factorize(c1)[0], aq).astype(np.int64)      # aquifer, else 1-degree cell
ctx = {}
ctx.update(loo_context(c025, "nb25")); ctx.update(loo_context(c1, "nb1")); ctx.update(loo_context(aq_grp, "aq"))

# ---------- landmark rows ----------
s0 = sp[(sp.left_trunc == 0)].reset_index(drop=True)
rep = s0.dur.values + (1 - s0.event.values)         # landmarks t_on .. t_end-1 (+ the last year of ongoing spells: snapshot rows, T = 0)
sid = np.repeat(np.arange(len(s0)), rep)
off = np.concatenate([np.arange(k) for k in rep])
w = s0.w.values[sid]; t = s0.t_on.values[sid] + off
ok = state[w, t] > 0                                # trend defined at the landmark
sid, off, w, t = sid[ok], off[ok], w[ok], t[ok]
T = s0.t_end.values[sid] - t; ev = s0.event.values[sid]
last_def = np.where((state > 0).any(1), nT - 1 - np.argmax((state > 0)[:, ::-1], axis=1), -1)
L = pd.DataFrame({"StnID": ids[w], "w": w, "t": t, "year": Y0 + t, "spell": sid, "T": T, "event": ev, "Cpot": np.where(ev == 1, last_def[w] - t, T)})      # potential follow-up: to the end of the record, or to the gap that ends an open spell
for h in (3, 5, 10):                                # known when the record of the well goes on for h years, whether or not the decline ended
    y = np.where((ev == 1) & (T <= h), 1.0, 0.0); L[f"y{h}"] = np.where(L.Cpot >= h, y, np.nan)
ton = s0.t_on.values[sid]
tm2 = np.clip(t - 2, 0, None)
L["age"] = off
L["b5"] = b5[w, t]; L["b10"] = b10[w, t]; L["b3"] = b3[w, t]
L["accel35"] = L.b3 - L.b5; L["accel510"] = L.b5 - L.b10
L["db5_2y"] = b5[w, t] - b5[w, tm2]
absd = np.load(C / "panel_absdepth.npy")
L["depth"] = np.where(absd[w], Mf[w, t], np.nan); L["ldepth"] = np.sign(L.depth) * np.log1p(np.abs(L.depth))   # NaN where only a relative depth is known
L["cum_decline"] = Mf[w, t] - Mf[w, np.clip(ton - 4, 0, None)]
L["dz1"] = dz[w, t]
rng_ = hist_max[w, t] - hist_min[w, t]
L["rel_pos"] = np.where(rng_ > 0, (Mf[w, t] - hist_min[w, t]) / rng_, np.nan)
L["hist_range"] = rng_
L["vol"] = vol[w, t]; L["snr"] = L.b5 / (L.vol + 1e-3)
L["rec_years"] = t - first_obs[w]; L["n_obs"] = nobs[w, t]
L["own_fD"] = cD[w, t]; L["own_fR"] = cR[w, t]
L["n_prev_spell"] = s0.n_prev_spell.values[sid]; L["n_prev_rec"] = s0.n_prev_rec.values[sid]
for k, v in ctx.items():
    L[k] = v[w, t]
    if k.endswith("_fR") or k.endswith("_b5"):
        L[k + "_d2"] = v[w, t] - v[w, tm2]            # 2-yr momentum of the neighbourhood
L["rel_b5_nb1"] = L.b5 - L.nb1_b5
L["lat"] = lat[w]; L["lon"] = lon[w]
L["pref"] = meta.pref.values[w]; L["aq_idx"] = aq[w]; L["aq_grp"] = aq_grp[w]; L["blk2"] = c2[w]
L["region"] = pd.read_parquet(C / "well_region.parquet").set_index("StnID").region.loc[L.StnID.values].values      # by location, not by agency
L = L[L.year >= 1950].reset_index(drop=True)
SNAP = L[L["T"] == 0].reset_index(drop=True)        # wells still inside a decline spell when their record ends (no follow-up)
SNAP.to_parquet(C / f"snapshot_{TAG}.parquet")
L = L[L["T"] >= 1].reset_index(drop=True)
L.to_parquet(C / f"landmarks_{TAG}.parquet")
print("snapshot rows (ongoing spells at record end):", len(SNAP), "| with last year >= 2020:", int((SNAP.year >= 2020).sum()))
print(L.shape, "rows; wells", L.w.nunique(), "spells", L.spell.nunique(), "blocks", L.blk2.nunique(), "aquifer groups", L.aq_grp.nunique())
print("label availability / positive rate:", {h: (int(L[f'y{h}'].notna().sum()), round(float(L[f'y{h}'].mean()), 3)) for h in (3, 5, 10)})
print(L.region.value_counts().to_dict())
print(L.describe().T[["count", "mean", "min", "50%", "max"]].round(3).to_string())
print("done %.1fs" % (time.time() - t0))
