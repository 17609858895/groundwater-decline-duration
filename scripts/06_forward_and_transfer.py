# -*- coding: utf-8 -*-
"""
06_forward_and_transfer.py
(A) Forward-in-time forecasts: for origin year Y0, train only on person-period outcomes observed by Y0
    (follow-up administratively censored at Y0), then forecast every well that is in a decline spell in Y0.
(B) Out-of-country transfer: train on USA sources, test on the other countries.
(C) Leave-one-region-out inside the USA (California / Texas / other USGS).
Models: landmark hazard LightGBM (full features) vs life table (spell age) vs mechanical window extrapolation.
"""
import numpy as np, pandas as pd, time, sys, warnings, json
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
FEATS = import_module("04_benchmark_20models").FEATS
m5 = import_module("05_survival_models"); person_period = m5.person_period; surv_from_hazard = m5.surv_from_hazard
import os
SEED = 20261204; K = 10; NT = int(os.environ.get('NT', 12)); HOR = [3, 5, 10]; MAXPP = int(os.environ.get('MAXPP', 900000))
ORIGINS = [int(v) for v in os.environ.get('ORIGINS', '1985,1990,1995,2000,2005,2010,2012').split(',')]
COUNTRY = {3: "Brazil", 4: "Canada", 10: "New Zealand", 15: "Germany", 17: "Belgium", 18: "Guam", 19: "Ireland", 21: "Italy", 22: "Norway", 24: "Sweden",
           27: "Croatia", 33: "France", 39: "Afghanistan", 41: "Paraguay", 42: "China", 70: "Czech Republic", 89: "Latvia", 90: "Denmark", 92: "Austria",
           93: "Bulgaria", 95: "Slovenia", 96: "Switzerland", 97: "Poland", 98: "Lithuania", 99: "Israel", 100: "USA", 103: "USA", 104: "USA"}   # by coordinate range; to be confirmed against Suppl. Table 1


def add_mech(L, cache=None):
    Mf = pd.DataFrame(np.load((cache or C) / "panel_depth.npy")).ffill(axis=1).values
    w_, t_ = L.w.values, L.t.values
    last5 = np.column_stack([Mf[w_, np.clip(t_ - j, 0, None)] for j in (4, 3, 2, 1, 0)])
    xx = np.arange(5) - 2.0
    for kk in (1, 2, 3, 4):
        win = np.column_stack([last5[:, kk:], np.repeat(last5[:, [4]], kk, axis=1)])
        L[f"proj{kk}"] = ((win * xx).sum(1) / (xx ** 2).sum()).astype(np.float32)
    return L


def fit_predict(Xtr, Ttr, etr, Xte, cols, params):
    import lightgbm as lgb
    i, k, y = person_period(Ttr, etr)
    if len(i) > MAXPP:                                   # cap the person-period table to keep the many refits tractable
        s_ = np.random.RandomState(SEED).choice(len(i), MAXPP, replace=False); i, k, y = i[s_], k[s_], y[s_]
    m = lgb.LGBMClassifier(**params).fit(np.column_stack([Xtr[i][:, cols], k.astype(np.float32)]), y)
    H = np.column_stack([m.predict_proba(np.column_stack([Xte[:, cols], np.full(len(Xte), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
    return surv_from_hazard(H), m


def metrics(S, Tte, ete, Ttr, etr, tag, extra, Cp=None):
    """complete-case AUC / Brier at each horizon + IPCW Brier; observed vs predicted fraction recovered."""
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from sksurv.metrics import brier_score, cumulative_dynamic_auc
    from sksurv.util import Surv
    row = dict(tag=tag, n=len(Tte), **extra)
    ytr = Surv.from_arrays(etr.astype(bool), np.minimum(Ttr, 40).astype(float)); yte = Surv.from_arrays(ete.astype(bool), np.minimum(Tte, 40).astype(float))
    for h in HOR:
        lab = np.where((ete == 1) & (Tte <= h), 1, np.where(Tte > h, 0, -1)); ok = lab >= 0
        if Cp is not None: lab = np.where((ete == 1) & (Tte <= h), 1, 0); ok = Cp >= h        # potential follow-up of at least h years
        p = 1 - S[:, h - 1]
        if ok.sum() > 50 and 0 < lab[ok].mean() < 1:
            row[f"AUC{h}"] = roc_auc_score(lab[ok], p[ok]); row[f"obs{h}"] = lab[ok].mean(); row[f"pred{h}"] = p[ok].mean(); row[f"n{h}"] = int(ok.sum())
            row[f"BScc{h}"] = brier_score_loss(lab[ok], p[ok])
        try:
            if Tte.max() > h and Ttr.max() > h:
                row[f"BS{h}"] = float(brier_score(ytr, yte, S[:, h - 1], h)[1][0])
        except Exception:
            pass
    return row


if __name__ == "__main__":
    L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet"))
    FE2 = FEATS + ["proj1", "proj2", "proj3", "proj4"]
    from climate_utils import Climate, ANT_NAMES
    A_ = Climate().antecedent(L.w.values, L.t.values)
    X = np.column_stack([L[FE2].astype(np.float32).values, A_[ANT_NAMES].values.astype(np.float32)])
    T = L["T"].values.astype(int); ev = L["event"].values.astype(int); yr = L.year.values
    iALL = list(range(len(FE2))); iAGE = [FE2.index("age")]; iM = [FE2.index(c) for c in ("proj1", "proj2", "proj3", "proj4", "age")]
    P = dict(n_estimators=300, learning_rate=0.08, num_leaves=63, min_child_samples=200, subsample=0.7, subsample_freq=1,
             colsample_bytree=0.7, reg_lambda=2.0, n_jobs=NT, random_state=SEED, verbose=-1)
    Pb = {**P, "n_estimators": 200, "num_leaves": 15}
    OWN = ["age", "b5", "b10", "b3", "accel35", "accel510", "db5_2y", "depth", "ldepth", "cum_decline", "dz1", "rel_pos", "hist_range", "vol", "snr",
           "own_fD", "own_fR", "n_prev_spell", "n_prev_rec", "proj1", "proj2", "proj3", "proj4"]
    iOWN = [FE2.index(c) for c in OWN]                    # own-well history only: the forward-robust feature set (script 12)
    iFORMAL = iOWN + [len(FE2) + j for j in range(len(ANT_NAMES))]          # formal model: own-well history + antecedent climate
    MODELS = (("Landmark hazard LightGBM (TIDE formal)", iFORMAL, P), ("Own-well features only", iOWN, P), ("Full-feature hazard LightGBM", iALL, P),
              ("Life table (spell age)", iAGE, Pb), ("Mechanical window extrapolation", iM, Pb))
    out = []; snaps = []; conf = []
    state = np.load(C / "panel_state_d010.npy")
    last_def = np.where((state > 0).any(1), state.shape[1] - 1 - np.argmax((state > 0)[:, ::-1], axis=1), -1)
    Cpot = last_def[L.w.values] - L.t.values                                   # potential follow-up of each landmark
    calblk = (pd.util.hash_array(L.blk2.values.astype(np.int64)) % 5 == 0)
    # ---------------- (A) forward-in-time ----------------
    for Y0 in ORIGINS:
        tr = np.flatnonzero(yr < Y0)                       # landmarks before the origin
        Ttr = T[tr].copy(); etr = ev[tr].copy()
        fu = Y0 - yr[tr]                                   # follow-up available by the origin year
        cens = Ttr > fu
        Ttr[cens] = fu[cens]; etr[cens] = 0                # administrative censoring at the forecast origin
        te = np.flatnonzero(yr == Y0)
        for nm, cols, pr in MODELS:
            S, _ = fit_predict(X[tr], Ttr, etr, X[te], cols, pr)
            out.append(metrics(S, T[te], ev[te], Ttr, etr, "forward", dict(model=nm, origin=Y0)))
            if nm.startswith("Landmark"):
                sn = L.iloc[te][["StnID", "w", "lat", "lon", "region", "aq_idx", "age", "depth", "b5", "T", "event"]].copy(); sn["origin"] = Y0
                for j in range(K): sn[f"S{j + 1}"] = S[:, j]
                snaps.append(sn)
        # conformal split that only uses pre-origin information: fit on 80% of blocks, calibrate on the other 20%
        mfit = ~calblk[tr]
        ca = tr[calblk[tr] & (yr[tr] + 10 <= Y0) & (Cpot[tr] >= 10)]
        if len(ca) > 300:
            Sc, mm = fit_predict(X[tr][mfit], Ttr[mfit], etr[mfit], np.vstack([X[ca], X[te]]), iFORMAL, P)
            cf = pd.DataFrame({"origin": Y0, "role": ["cal"] * len(ca) + ["test"] * len(te), "T": np.r_[T[ca], T[te]], "event": np.r_[ev[ca], ev[te]],
                               "C": np.r_[Cpot[ca], Cpot[te]], "region": np.r_[L.region.values[ca], L.region.values[te]], "depth": np.r_[L.depth.values[ca], L.depth.values[te]]})
            for j in range(K): cf[f"S{j + 1}"] = Sc[:, j]
            conf.append(cf)
        print(pd.DataFrame(out).query("origin == @Y0")[["model", "origin", "n", "AUC3", "AUC5", "AUC10", "obs5", "pred5", "obs10", "pred10"]].round(3).to_string(index=False), flush=True)
    pd.concat(snaps).to_parquet(R / "forward_snapshots.parquet")
    pd.concat(conf).to_parquet(R / "forward_conformal_inputs.parquet")
    # ---------------- (B) out-of-country ----------------
    us = L.pref.isin([100, 103, 104]).values
    tr = np.flatnonzero(us); te = np.flatnonzero(~us)
    ctry = L.pref.map(COUNTRY).values
    for nm, cols, pr in MODELS:
        S, _ = fit_predict(X[tr], T[tr], ev[tr], X[te], cols, pr)
        out.append(metrics(S, T[te], ev[te], T[tr], ev[tr], "external_nonUS", dict(model=nm, origin="all non-US")))
        for c in pd.unique(ctry[te]):
            mk = ctry[te] == c
            if mk.sum() >= 300:
                out.append(metrics(S[mk], T[te][mk], ev[te][mk], T[tr], ev[tr], "external_country", dict(model=nm, origin=c)))
        if nm.startswith("Landmark"):
            ex = L.iloc[te][["StnID", "lat", "lon", "pref", "age", "T", "event", "year"]].copy()
            for j in range(K): ex[f"S{j + 1}"] = S[:, j]
            ex.to_parquet(R / "external_nonUS_pred.parquet")
    print(pd.DataFrame(out).query("tag != 'forward'")[["tag", "model", "origin", "n", "AUC3", "AUC5", "AUC10", "obs5", "pred5", "BS5"]].round(3).to_string(index=False), flush=True)
    # ---------------- (C) leave-one-region-out (USA) ----------------
    for reg in ("California", "Texas", "Other USA"):
        te = np.flatnonzero((L.region == reg).values); tr = np.flatnonzero(us & (L.region != reg).values)
        for nm, cols, pr in MODELS:
            S, _ = fit_predict(X[tr], T[tr], ev[tr], X[te], cols, pr)
            out.append(metrics(S, T[te], ev[te], T[tr], ev[tr], "leave_region_out", dict(model=nm, origin=reg)))
    df = pd.DataFrame(out); df.to_csv(R / "forward_transfer_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.query("tag == 'leave_region_out'")[["tag", "model", "origin", "n", "AUC3", "AUC5", "AUC10", "obs5", "pred5", "BS5"]].round(3).to_string(index=False))
