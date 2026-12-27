# -*- coding: utf-8 -*-
"""
01_build_panel.py
Build the well x year panel, trailing trends and decline spells.

Definitions (all trailing, i.e. knowable in year t):
  b5(t)  = OLS slope of depth-to-water over years [t-4, t]  (>=4 observed years), m/yr; + = deepening
  state  = D (b5 >= +DELTA), R (b5 <= -DELTA), S otherwise
  decline spell   : starts the first year a well is D after not being D; time origin = that year
  recovery event  : first later year with state R  (the 5-yr trend flips from falling to rising)
  censoring       : last year with a defined b5 before the record ends
Outputs: data_cache/panel_*.npy, data_cache/spells.parquet
"""
import numpy as np, pandas as pd, time, sys, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / os.environ.get("W17_CACHE", "data_cache")          # W17_CACHE=data_cache_ext builds the external panel
DELTA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10   # m/yr, Jasechko et al. "rapid" threshold
MIN_OBS = 10
Y0, Y1 = 1940, 2022
TAG = f"d{int(DELTA*100):03d}"

t0 = time.time()
d = pd.read_parquet(CACHE / "depth.parquet")
meta = pd.read_parquet(CACHE / "wells_meta.parquet").set_index("StnID")
if "src" in meta.columns and (meta.src == "elevation").any():          # wells known only from the elevation table (relative depth)
    d = pd.concat([d, pd.read_parquet(CACHE / "elev_only_reldepth.parquet")], ignore_index=True)
keep = meta.index[meta.n >= MIN_OBS]
if (CACHE / "duplicate_wells.parquet").exists():                      # one record per well (00b_duplicates_regions.py)
    keep = keep.difference(pd.read_parquet(CACHE / "duplicate_wells.parquet").StnID)
d = d[d.StnID.isin(keep) & d.IntegerYear.between(Y0, Y1)]
ids = np.sort(d.StnID.unique())
idx = pd.Series(np.arange(len(ids)), index=ids)
years = np.arange(Y0, Y1 + 1)
M = np.full((len(ids), len(years)), np.nan, dtype=np.float32)
M[idx.loc[d.StnID].values, d.IntegerYear.values - Y0] = d.DepthToWater_m.values.astype(np.float32)

# ---- QC: drop wells with implausible jumps (unit / datum errors) ----
dif = np.abs(np.diff(M, axis=1))
maxjump = np.nanmax(np.where(np.isnan(dif), 0, dif), axis=1)
ok = maxjump <= 30.0
print(f"wells >= {MIN_OBS} obs: {len(ids)}; dropped for |annual jump| > 30 m: {(~ok).sum()}")
M, ids = M[ok], ids[ok]
nW, nT = M.shape


def trailing_slope(M, w, min_n):
    """OLS slope over trailing window of w years with NaN handling."""
    out = np.full(M.shape, np.nan, dtype=np.float32)
    n = np.zeros(M.shape, np.float32); sx = n.copy(); sy = n.copy(); sxx = n.copy(); sxy = n.copy()
    for k in range(w):                      # k years back, x = -k
        sh = np.full(M.shape, np.nan, np.float32)
        if k == 0: sh[:] = M
        else: sh[:, k:] = M[:, :-k]
        m = ~np.isnan(sh); y = np.where(m, sh, 0)
        n += m; sx += m * (-k); sy += y; sxx += m * (k * k); sxy += y * (-k)
    den = n * sxx - sx * sx
    good = (n >= min_n) & (den > 0)
    out[good] = ((n * sxy - sx * sy)[good] / den[good])
    return out


b5 = trailing_slope(M, 5, 4)
b10 = trailing_slope(M, 10, 7)
b3 = trailing_slope(M, 3, 3)
state = np.zeros(M.shape, np.int8)                 # 0 undefined, 1 D, 2 S, 3 R
state[~np.isnan(b5)] = 2
state[b5 >= DELTA] = 1
state[b5 <= -DELTA] = 3
print("state share (defined well-years): D %.3f S %.3f R %.3f | defined well-years %d"
      % tuple([(state == k).sum() / (state > 0).sum() for k in (1, 2, 3)] + [(state > 0).sum()]))

# ---- spells ----
rows = []
for i in range(nW):
    s = state[i]
    defined = np.flatnonzero(s > 0)
    if defined.size == 0: continue
    last_def = defined[-1]
    t = defined[0]
    prev = 0
    n_prev_spell = 0; n_prev_rec = 0
    in_spell = False; onset = -1
    while t <= last_def:
        st = s[t]
        if not in_spell:
            if st == 1 and prev != 1 and prev != 0:      # entered D from S/R (onset observed, not left-truncated)
                in_spell = True; onset = t; lt = 0
            elif st == 1 and prev == 0 and t == defined[0]:
                in_spell = True; onset = t; lt = 1       # left-truncated: already declining at first defined year
        else:
            if st == 3:                                    # recovery detected
                rows.append((i, onset, t, 1, lt, n_prev_spell, n_prev_rec))
                n_prev_spell += 1; n_prev_rec += 1; in_spell = False
            elif st == 0:
                # gap in defined trend: look ahead; if gap > 3 yrs censor at last defined year
                nxt = defined[defined > t]
                if nxt.size == 0 or nxt[0] - t > 3:
                    rows.append((i, onset, t - 1, 0, lt, n_prev_spell, n_prev_rec))
                    n_prev_spell += 1; in_spell = False
        if st != 0: prev = st
        elif not in_spell: prev = 0
        t += 1
    if in_spell:
        rows.append((i, onset, last_def, 0, lt, n_prev_spell, n_prev_rec))

sp = pd.DataFrame(rows, columns=["w", "t_on", "t_end", "event", "left_trunc", "n_prev_spell", "n_prev_rec"])
sp["StnID"] = ids[sp.w]
sp["year_on"] = years[sp.t_on]; sp["year_end"] = years[sp.t_end]
sp["dur"] = sp.t_end - sp.t_on
sp = sp[sp.dur >= 1].reset_index(drop=True)
m2 = meta.loc[sp.StnID]
sp["lat"] = m2.lat.values; sp["lon"] = m2.lon.values; sp["aq_idx"] = m2.aq_idx.values; sp["pref"] = m2.pref.values
print(f"spells: {len(sp)} from {sp.w.nunique()} wells; events {sp.event.sum()} ({sp.event.mean():.3f}); "
      f"left-truncated {sp.left_trunc.mean():.3f}; median dur {sp.dur.median()}")

absd = (meta.loc[ids, "src"].values == "depth") if "src" in meta.columns else np.ones(len(ids), bool)
np.save(CACHE / "panel_absdepth.npy", absd)                           # False: only a relative depth is known
print("panel wells:", nW, "| with relative depth only:", int((~absd).sum()))
np.save(CACHE / f"panel_depth.npy", M); np.save(CACHE / "panel_ids.npy", ids)
np.save(CACHE / f"panel_b5.npy", b5); np.save(CACHE / "panel_b10.npy", b10); np.save(CACHE / "panel_b3.npy", b3)
np.save(CACHE / f"panel_state_{TAG}.npy", state)
sp.to_parquet(CACHE / f"spells_{TAG}.parquet")
json.dump({"DELTA": DELTA, "MIN_OBS": MIN_OBS, "Y0": Y0, "Y1": Y1, "n_wells": int(nW), "n_spells": int(len(sp)),
           "event_rate": float(sp.event.mean())}, open(CACHE / f"panel_info_{TAG}.json", "w"), indent=1)
print("done in %.1fs" % (time.time() - t0))
