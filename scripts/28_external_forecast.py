# -*- coding: utf-8 -*-
"""
28_external_forecast.py
Forecasts for countries that contributed no well to training (GROW 1.0).  The models of 20_formal_model_runs.py are fitted once on all landmark rows of
the training panel and applied unchanged.  Skill is computed on rows whose record goes on for at least h years (potential follow-up), overall and by
country; intervals resample wells.  Lower bounds use the thresholds calibrated on the training panel (conformal_tau.csv).
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
from scipy.stats import rankdata
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; X_ = ROOT / "data_cache_ext"; R = ROOT / "results"; sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
m = import_module("20_formal_model_runs"); m7 = import_module("07_conformal_bounds"); K = m.K; HOR = (3, 5, 10); SEEDS = [int(v) for v in os.environ.get("SEEDS", "1,2,3").split(",")]
def auc(y, p):
    n1 = float(y.sum()); n0 = float(len(y) - n1); return np.nan if min(n1, n0) == 0 else (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
if __name__ == "__main__":
    t0 = time.time(); FE2 = m.FEATS + ["proj1", "proj2", "proj3", "proj4"]; ix = lambda q: [FE2.index(c) for c in q]
    L = m.add_mech(pd.read_parquet(C / "landmarks_d010.parquet")); E = m.add_mech(pd.read_parquet(X_ / "landmarks_d010.parquet"), X_)
    ce = Climate(clim=ROOT / "data_external" / "cru_ts_4.08" / "external", cache=X_)
    mat = lambda D, cl: np.column_stack([D[FE2].astype(np.float32).values, cl.antecedent(D.w.values, D.t.values)[ANT_NAMES].values.astype(np.float32)])
    X, Z = mat(L, Climate()), mat(E, ce); iM = ix(m.MECH); iO = ix(OWN); iC = iO + [len(FE2) + j for j in range(len(ANT_NAMES))]
    T, ev = L["T"].values.astype(int), L.event.values.astype(int); acc = {}
    for sd in SEEDS:
        rng = np.random.RandomState(sd); i, kf, y = m.pp_rows(T, ev, rng); Xi = X[i]; P = {**m.P, "random_state": sd}; Pa = {**m.Pa, "random_state": sd}; Ps = {**m.Ps, "random_state": sd}
        ma = m.fit_plain(Xi, kf, y, iM, Pa); S = {"anchor": m.pred_plain(ma, Z, iM), "own": m.pred_plain(m.fit_plain(Xi, kf, y, iO, P), Z, iO), "tide": m.pred_plain(m.fit_plain(Xi, kf, y, iC, P), Z, iC),
             "anchored": m.pred_resid(ma, m.fit_resid(Xi, kf, y, ma, iM, iC, Ps), Z, iM, iC), "life": m.pred_plain(m.fit_plain(Xi, kf, y, ix(["age"]), Pa), Z, ix(["age"]))}
        for k, v in S.items(): acc.setdefault(k, []).append(v)
        print("seed", sd, f"{time.time() - t0:.0f}s", flush=True)
    S = {k: np.mean(v, 0) for k, v in acc.items()}; Te, ee, Cp, reg = E["T"].values, E.event.values, E.Cpot.values, E.region.values; rows = []; rb = np.random.RandomState(5)
    for c in ["all"] + [k for k, n in pd.Series(reg).value_counts().items() if n >= 500]:
        mk = np.ones(len(E), bool) if c == "all" else reg == c
        for h in HOR:
            ok = mk & (Cp >= h); y = ((ee == 1) & (Te <= h))[ok].astype(int); w = E.w.values[ok]
            if len(y) < 200 or min(y.sum(), len(y) - y.sum()) < 30: continue
            grp = list(pd.Series(np.arange(len(y))).groupby(w).apply(np.asarray)); bs = {k: [] for k in ("tide", "anchor", "d")}
            for _ in range(100):
                ii = np.concatenate([grp[j] for j in rb.randint(0, len(grp), len(grp))]); a, b = auc(y[ii], 1 - S["tide"][ok][ii, h - 1]), auc(y[ii], 1 - S["anchor"][ok][ii, h - 1]); bs["tide"].append(a); bs["anchor"].append(b); bs["d"].append(a - b)
            q = lambda v: np.nanpercentile(v, [2.5, 97.5])
            r = dict(region=c, h=h, n=len(y), wells=len(grp), observed=y.mean())
            for k in S: r[f"auc_{k}"] = auc(y, 1 - S[k][ok, h - 1]); r[f"pred_{k}"] = (1 - S[k][ok, h - 1]).mean(); r[f"brier_{k}"] = ((1 - S[k][ok, h - 1] - y) ** 2).mean()
            r.update(tide_lo=q(bs["tide"])[0], tide_hi=q(bs["tide"])[1], anchor_lo=q(bs["anchor"])[0], anchor_hi=q(bs["anchor"])[1], d_lo=q(bs["d"])[0], d_hi=q(bs["d"])[1]); rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(R / "external_forecast.csv", index=False); pd.set_option("display.width", 250)
    print(D[["region", "h", "n", "wells", "observed", "pred_tide", "auc_life", "auc_anchor", "auc_own", "auc_tide", "auc_anchored", "tide_lo", "tide_hi", "d_lo", "d_hi", "brier_anchor", "brier_tide"]].round(3).to_string(index=False))
    # lower bounds with the thresholds of the training panel
    out = []; dc = m7.depth_class(E.depth.values); el = Cp >= 10; end = np.where((ee == 1) & (Te <= 10), Te, 11)
    for k, tag in (("tide", ""), ("anchored", "_ar")):
        f = R / f"conformal_tau{tag}.csv"
        if not f.exists(): continue
        tau = pd.read_csv(f)
        for al in (0.05, 0.10, 0.20):
            q = tau[np.isclose(tau.alpha, al)].set_index("group").tau; tv = np.array([q.get(f"depth {d}", q["pooled"]) if isinstance(d, str) else q["pooled"] for d in dc], float); lb = m7.lpb(S[k], tv)
            for c in ["all"] + [c_ for c_ in pd.unique(reg) if (el & (reg == c_)).sum() >= 200]:
                mk = el if c == "all" else el & (reg == c); out.append(dict(model=k, nominal=1 - al, region=c, n=int(mk.sum()), coverage=(end[mk] >= lb[mk]).mean(), mean_bound=lb[mk].mean(), share_ge5=(lb[mk] >= 5).mean()))
    B = pd.DataFrame(out); B.to_csv(R / "external_coverage.csv", index=False); print(B[B.model == "tide"].round(3).to_string(index=False))
    pd.concat([E[["StnID", "w", "lat", "lon", "region", "year", "age", "depth", "b5", "T", "event", "Cpot"]], pd.DataFrame({f"{k}_S{j + 1}": S[k][:, j].astype(np.float32) for k in ("tide", "anchor", "anchored") for j in range(K)})], axis=1).to_parquet(R / "external_pred.parquet"); print(f"total {time.time() - t0:.0f}s")
