# -*- coding: utf-8 -*-
"""
15c_later_year_checks.py
Why do the anomalies of the years just after the outcome window carry small negative coefficients (lead profile of script 15)?

Two checks on the main specification (cross-fitting over calendar years + decade control), same sample as the lead profile:
  (1) exposure measured with error: the cell-level annual anomaly does not fully describe the recharge conditions inside the window.
      If a drought that has not broken by t+3 tends to break later, later wetness carries information about in-window dryness.
      Check: add the regional (5-degree) mean anomalies of the window years to the controls of the later-year tests.
  (1b) the wells themselves measure the recharge conditions of the window better than a precipitation index does.  Check: add the
      share of OTHER declining wells of the same region (2-degree block and 5-degree box, the row's own well left out) whose
      decline ended inside the window.  Everything in this control is realised by t+3, so it is admissible for a test of year t+4
      and later; it would be a bad control for the main effect and is not used there.
  (2) sampling variability of an "unrelated year": the weather field of a year is spatially coherent, so a row-wise shuffled year
      understates it.  Check: shift the whole climate record by 10-59 years (circularly) and re-estimate; the spread of these
      estimates is the null distribution for a year that cannot have caused the outcome.
Outputs: later_year_regional_controls.csv, later_year_shift_null.csv
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES, PANEL_Y0, CY0
add_mech = import_module("06_forward_and_transfer").add_mech
m15 = import_module("15_causal_wet_year"); oof = m15.oof; shrink = m15.shrink; plr = m15.plr; PC = m15.PC; SEED = m15.SEED; NALL = m15.NALL; JMAX = m15.JMAX
BOX = float(os.environ.get("BOX", 5.0)); PARTS = os.environ.get("PARTS", "regional,neighbour,shift").split(",")

if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    t00 = time.time(); pd.set_option("display.width", 230)
    cl = Climate(); L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet")); w = L.w.values; t = L.t.values
    A = cl.antecedent(w, t)
    for c in ANT_NAMES: L[c] = A[c].values
    # regional mean anomaly: all well cells inside the same BOX-degree box, by calendar year
    crow = cl.wcell[w]; cc_ = pd.DataFrame({"c": crow, "lat": L.lat.values, "lon": L.lon.values}).groupby("c").mean()
    box = (np.floor(cc_.lat / BOX) * 1000 + np.floor(cc_.lon / BOX)).astype(int); ZR = np.full(cl.zWB.shape, np.nan, np.float32)
    for b, ix in box.groupby(box).groups.items(): ZR[np.asarray(ix)] = np.nanmean(cl.zWB[np.asarray(ix)], axis=0)
    print(f"{box.nunique()} boxes of {BOX:g} degrees, median {int(box.value_counts().median())} cells per box")
    for j in range(1, JMAX + 1): L[f"z{j}"] = cl.at(cl.zWB, w, t, j)
    for j in range(0, 4): L[f"zr{j}"] = cl.at(ZR, w, t, j)
    L["Y3"] = np.where((L.event == 1) & (L["T"] <= 3), 1.0, np.where(L["T"] >= 3, 0.0, np.nan))
    L["adm_end"] = (L.year + L["T"]).groupby(L.pref).transform("max"); L["decade"] = (L.year // 10) * 10
    # share of the other declining wells of the region whose decline ended in t+1..t+3 (leave-one-out, all rows with a known outcome)
    L["box5"] = box.reindex(crow).values
    for nm, key in (("rr2", "blk2"), ("rr5", "box5")):
        g = L[L.Y3.notna()].groupby([key, "year"]).Y3.agg(["sum", "count"]); k = pd.MultiIndex.from_arrays([L[key].values, L.year.values])
        sm = g["sum"].reindex(k).values; n = g["count"].reindex(k).values; own = np.where(L.Y3.notna(), L.Y3.values, 0.0); n_own = L.Y3.notna().values.astype(float)
        L[nm] = np.where(n - n_own >= 5, (sm - own) / np.maximum(n - n_own, 1), np.nan)
    ALL = L[L.z1.notna() & L.zWB_0.notna() & (L.Cpot >= 3)]
    ALL = (ALL.sample(NALL, random_state=SEED) if len(ALL) > NALL else ALL).reset_index(drop=True)          # same rows as script 15
    S = ALL[ALL.Y3.notna()].reset_index(drop=True); Pf = S[S[f"z{JMAX}"].notna()].reset_index(drop=True)
    XN = OWN + ANT_NAMES + ["lat", "lon", "decade"]; reg = lambda: lgb.LGBMRegressor(**PC); clf = lambda: lgb.LGBMClassifier(**PC)
    blk = Pf.blk2.values; year = Pf.year.values; Y = Pf.Y3.values
    print(f"lead-profile sample {len(Pf)} rows, landmark years {year.min()}-{year.max()}", flush=True)

    def est(dcol, extra):
        X = Pf[XN + list(extra)].astype(np.float32).values; fo = list(GroupKFold(5).split(X, groups=year)); D = Pf[dcol].values.astype(float)
        mD, aD = shrink(D, oof(reg, X, D, fo), fo); mY, _ = shrink(Y, oof(clf, X, Y, fo, proba=True), fo)
        th, se_b, se_y, n = plr(D - mD, Y - mY, blk, year); se = max(se_b, se_y)
        return dict(effect=th, se=se, ci_lo=th - 1.96 * se, ci_hi=th + 1.96 * se, n=n, shrink_weight_treatment=aD), Y - mY

    # ---------- (1) regional exposure in the window added to the controls ----------
    rows = []; RES = {}
    RG = ["zr0", "zr1", "zr2", "zr3"]; NB = ["rr2", "rr5"]
    print("neighbour recovery share known for %.3f (2-degree) / %.3f (5-degree) of rows; correlation with own outcome %.3f / %.3f"
          % (Pf.rr2.notna().mean(), Pf.rr5.notna().mean(), Pf[["rr2", "Y3"]].corr().iloc[0, 1], Pf[["rr5", "Y3"]].corr().iloc[0, 1]), flush=True)
    if "regional" in PARTS:
        r, _ = est("z1", ["zr0"]); rows.append(dict(lead=1, controls="X + regional anomaly of year t", **r))
        print("  lead 1 | + regional antecedent      %+.4f (%+.4f to %+.4f) [%.0fs]" % (r["effect"], r["ci_lo"], r["ci_hi"], time.time() - t00), flush=True)
    for j in range(4, JMAX + 1):
        prev = [f"z{i}" for i in range(1, j)]
        r0, RES[j] = est(f"z{j}", prev); rows.append(dict(lead=j, controls="X + cell anomalies of earlier years", **r0)); msg = "  lead %d | cell only %+.4f (%+.4f to %+.4f)" % (j, r0["effect"], r0["ci_lo"], r0["ci_hi"])
        if "regional" in PARTS:
            r1, _ = est(f"z{j}", prev + RG); rows.append(dict(lead=j, controls="X + cell anomalies of earlier years + regional anomalies of t..t+3", **r1)); msg += " | + regional weather %+.4f (%+.4f to %+.4f)" % (r1["effect"], r1["ci_lo"], r1["ci_hi"])
        if "neighbour" in PARTS:
            r2, _ = est(f"z{j}", prev + NB); rows.append(dict(lead=j, controls="X + cell anomalies of earlier years + recovery share of other wells of the region in t+1..t+3", **r2)); msg += " | + neighbours' recovery %+.4f (%+.4f to %+.4f)" % (r2["effect"], r2["ci_lo"], r2["ci_hi"])
        print(msg + " [%.0fs]" % (time.time() - t00), flush=True)
        pd.DataFrame(rows).to_csv(R / ("later_year_regional_controls.csv" if "regional" in PARTS else "later_year_neighbour_controls.csv"), index=False)

    # ---------- (2) circular shifts of the climate record: null distribution for an unrelated year ----------
    crow = cl.wcell[Pf.w.values]; base = Pf.t.values + (PANEL_Y0 - CY0); null = []
    for j in ((4, 5) if "shift" in PARTS else ()):
        Yt = RES[j]
        for k in list(range(10, 60)) + [0]:
            D = cl.zWB[crow, (base + j + k) % cl.nY].astype(float); ok = np.isfinite(D); Dt = np.where(ok, D - np.nanmean(D), 0.0)
            th, se_b, se_y, n = plr(Dt, Yt, blk, year, ok); null.append(dict(lead=j, shift=k, effect=th, se=max(se_b, se_y)))
    N = pd.DataFrame(null) if null else pd.read_csv(R / "later_year_shift_null.csv")
    if null: N.to_csv(R / "later_year_shift_null.csv", index=False)
    for j in (4, 5):
        q = N[(N.lead == j) & (N["shift"] > 0)].effect; o = N[(N.lead == j) & (N["shift"] == 0)].effect.iloc[0]
        print("lead %d | observed (unshrunk treatment mean) %+.4f | shifted years: mean %+.4f, SD %.4f, 2.5-97.5%% %+.4f to %+.4f | share of |shifted| >= |observed| %.3f | mean clustered SE %.4f"
              % (j, o, q.mean(), q.std(), q.quantile(.025), q.quantile(.975), (q.abs() >= abs(o)).mean(), N[(N.lead == j) & (N["shift"] > 0)].se.mean()))
    print(f"total {time.time() - t00:.0f}s")
