# -*- coding: utf-8 -*-
"""
07_conformal_bounds.py
Conformal lower predictive bounds (LPB) on the remaining decline duration:  P( T >= LPB(X) ) >= 1 - alpha.

The potential follow-up C of every landmark is known (record end - landmark year), also for spells that ended in recovery,
so the fixed-threshold construction of conformalized survival analysis applies: restrict calibration to C >= c0, where
T0 = min(T, c0) is fully observed, and reweight by 1 / P(C >= c0 | X).
Score:  s_i = S_hat(T0_i | x_i).  For a threshold tau, LPB_tau(x) = 1 + max{k : S_hat(k | x) >= tau}  (capped at c0),
and  T < LPB_tau(x)  <=>  S_hat(T | x) >= tau, so tau = weighted (1 - alpha) quantile of the calibration scores.
Naive (uncalibrated) rule: tau = 1 - alpha.
Three rules are compared: naive, one pooled threshold, and one threshold per depth class (group-conditional calibration;
wells without an absolute depth use the pooled threshold).
Evaluated (i) across spatial-block folds, (ii) forward in time: calibrate on spells resolved before the origin year.
"""
import numpy as np, pandas as pd, warnings, json, sys, os
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
K = 10; C0 = 10
ALPHAS = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
DEPTH_EDGES = [-1e9, 5, 15, 30, 60, 1e9]; DEPTH_LABELS = ["<5", "5-15", "15-30", "30-60", ">60"]
NAIVE, POOLED, BYDEPTH = "naive (tau = 1 - alpha)", "conformal", "conformal by depth class"


def lpb(S, tau):
    """S: (n, K) survival at leads 1..K. LPB = 1 + number of leading leads with S >= tau, capped at C0."""
    ok = S >= tau[:, None] if np.ndim(tau) else S >= tau
    k = np.where(ok.all(1), S.shape[1], np.argmin(ok, axis=1))
    return np.minimum(1 + k, C0)


def wquantile(v, w, q):
    o = np.argsort(v); v = v[o]; w = w[o] / w.sum(); c = np.cumsum(w)
    return v[min(np.searchsorted(c, q), len(v) - 1)]


def score(S, T0):
    return S[np.arange(len(S)), np.clip(T0, 1, K) - 1]


def depth_class(d):
    return np.asarray(pd.cut(d, DEPTH_EDGES, labels=DEPTH_LABELS).astype(object))


def thresholds(s_cal, d_cal, alpha, min_n=300):
    """pooled threshold and one threshold per depth class (falls back to the pooled one when the class has few calibration rows)"""
    pooled = max(wquantile(s_cal, np.ones(len(s_cal)), 1 - alpha), 1e-9); by = {}
    for lev in DEPTH_LABELS:
        mk = d_cal == lev
        by[lev] = max(wquantile(s_cal[mk], np.ones(mk.sum()), 1 - alpha), 1e-9) if mk.sum() >= min_n else pooled
    return pooled, by


def tau_vector(dcl, pooled, by):
    return np.array([by[d] if isinstance(d, str) else pooled for d in dcl], float)


def summarise(lb, T0e, reg, dcl, base):
    row = dict(base, coverage=np.mean(T0e >= lb), mean_LPB=lb.mean(), frac_LPB_ge3=(lb >= 3).mean(), frac_LPB_ge5=(lb >= 5).mean(), frac_LPB_ge10=(lb >= 10).mean(), n=int(len(lb)))
    for r in ("California", "Texas", "Other USA", "Other countries"):
        mk = reg == r
        if mk.sum() > 200: row[f"cov_{r}"] = np.mean(T0e[mk] >= lb[mk])
    for lev in DEPTH_LABELS:
        mk = dcl == lev
        if mk.sum() > 200: row[f"cov_depth_{lev}"] = np.mean(T0e[mk] >= lb[mk]); row[f"n_depth_{lev}"] = int(mk.sum())
    return row


if __name__ == "__main__":
    O = pd.read_parquet(R / "survival_oof.parquet")
    L = pd.read_parquet(C / "landmarks_d010.parquet", columns=["w", "t", "depth", "region", "age", "Cpot"])
    state = np.load(C / "panel_state_d010.npy")
    last_def = np.where((state > 0).any(1), state.shape[1] - 1 - np.argmax((state > 0)[:, ::-1], axis=1), -1)
    O["C"] = L.Cpot.values                    # potential follow-up, known for every landmark
    O["depth"] = L.depth.values
    TAG = os.environ.get("TAG", "")                               # output suffix, e.g. "_ar" for the anchored variant (OOF=A, FWDIN=forward_conformal_inputs_ar.parquet)
    PX = os.environ.get("OOF", "S")                               # S: formal model; A: anchored variant; M: mechanical anchor
    S = O[[f"{PX}{j}" for j in range(1, K + 1)]].values
    from sklearn.model_selection import GroupKFold
    fold = np.empty(len(O), int)
    for f, (_, te) in enumerate(GroupKFold(5).split(S, groups=O.blk2)): fold[te] = f
    elig = (O.C.values >= C0)
    T0 = np.minimum(O["T"].values, C0); ev0 = (O.event.values == 1) & (O["T"].values <= C0)
    T0e = np.where(ev0, T0, C0 + 1)                                # no recovery within c0 -> beyond the cap
    s = np.where(ev0, score(S, T0), -1.0)                          # never mis-covered if no recovery by c0
    dcl = depth_class(O.depth.values); reg = O.region.values
    res = []; taus = []
    avail = [f for f in range(5) if np.isfinite(S[fold == f]).all()]           # folds with out-of-fold forecasts
    print('folds with forecasts:', avail)
    for alpha in ALPHAS:
        for q_, f in enumerate(avail):
            cal = elig & (fold == avail[(q_ + 1) % len(avail)]); te = elig & (fold == f)
            pooled, by = thresholds(s[cal], dcl[cal], alpha)              # C known and block-exchangeable -> unit weights
            taus.append(dict(alpha=alpha, fold=f, group="pooled", tau=pooled)); taus += [dict(alpha=alpha, fold=f, group=f"depth {lev}", tau=v) for lev, v in by.items()]
            for nm, tau in ((NAIVE, 1 - alpha), (POOLED, pooled), (BYDEPTH, tau_vector(dcl[te], pooled, by))):
                res.append(summarise(lpb(S[te], tau), T0e[te], reg[te], dcl[te], dict(design="spatial-block", alpha=alpha, fold=f, method=nm, tau=float(np.mean(tau)))))
    df = pd.DataFrame(res); df.to_csv(R / f"conformal_spatial{TAG}.csv", index=False)
    tt = pd.DataFrame(taus).groupby(["alpha", "group"], sort=False).tau.mean().reset_index(); tt.to_csv(R / f"conformal_tau{TAG}.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["coverage", "mean_LPB", "frac_LPB_ge5", "frac_LPB_ge10"] + [c for c in df.columns if c.startswith("cov_")]
    print(df.groupby(["alpha", "method"], sort=False)[show].mean().round(3).to_string())
    print("thresholds at 90%:", tt[tt.alpha == 0.10].set_index("group").tau.round(3).to_dict())

    # ---- forward in time: model fitted and calibrated only with information available before the origin year ----
    fs = R / os.environ.get("FWDIN", "forward_conformal_inputs.parquet")
    if fs.exists():
        F = pd.read_parquet(fs); res2 = []
        for Y0, g in F.groupby("origin"):
            if Y0 + C0 > 2021: continue
            Sg = g[[f"S{j}" for j in range(1, K + 1)]].values
            evg = (g.event.values == 1) & (g["T"].values <= C0); T0g = np.where(evg, g["T"].values, C0 + 1)
            sg = np.where(evg, score(Sg, np.minimum(g["T"].values, C0)), -1.0)
            cal = (g.role.values == "cal"); te = (g.role.values == "test") & (g.C.values >= C0); dg = depth_class(g.depth.values); rg = g.region.values
            for alpha in ALPHAS:
                pooled, by = thresholds(sg[cal], dg[cal], alpha)
                for nm, tau in ((NAIVE, 1 - alpha), (POOLED, pooled), (BYDEPTH, tau_vector(dg[te], pooled, by))):
                    res2.append(summarise(lpb(Sg[te], tau), T0g[te], rg[te], dg[te], dict(design="forward", origin=Y0, alpha=alpha, method=nm, tau=float(np.mean(tau)), n_cal=int(cal.sum()))))
        d2 = pd.DataFrame(res2); d2.to_csv(R / f"conformal_forward{TAG}.csv", index=False)
        print(d2[d2.alpha.isin([0.05, 0.10, 0.20])][["origin", "alpha", "method", "coverage", "mean_LPB", "frac_LPB_ge5", "n", "n_cal"]].round(3).to_string(index=False))
