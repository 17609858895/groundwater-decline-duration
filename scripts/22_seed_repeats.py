# -*- coding: utf-8 -*-
"""
22_seed_repeats.py
Repeats of the main models with other random seeds. A seed changes (i) which person-period rows enter the capped training table and
(ii) the row and column subsampling of the boosters. Data, origins, folds, features and settings stay fixed, so the spread between
seeds is the noise of the fitting procedure alone (sampling uncertainty is handled by block bootstraps in 23_seed_benchmark_digest.py).
PARTS (env, comma separated):
  forward   seven rolling origins (training censored at the origin); per-row forecasts are saved for every seed
  spatial   five folds of 2-degree blocks; IPCW AUC on an evaluation subsample that is the same for every seed
  transfer  USA -> other countries (overall and per country) and leave-one-region-out inside the USA
SEEDS (env) e.g. "1,2,3,4,5". A seed that already has its output file is skipped, so the script can be restarted.
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"; RS = R / "seeds"; RS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
m20 = import_module("20_formal_model_runs")
fit_plain, pred_plain, fit_resid, pred_resid = m20.fit_plain, m20.pred_plain, m20.fit_resid, m20.pred_resid
person_period, surv_from_hazard, add_mech, metrics, COUNTRY, FEATS = m20.person_period, m20.surv_from_hazard, m20.add_mech, m20.metrics, m20.COUNTRY, m20.FEATS
SEED0 = m20.SEED; K = m20.K; NT = m20.NT; MECH = m20.MECH; ARV = m20.ARV; HOR = [3, 5, 10]
SEEDS = [int(v) for v in os.environ.get("SEEDS", "1,2,3,4,5").split(",")]; PARTS = os.environ.get("PARTS", "forward,spatial,transfer").split(",")
ORIGINS = [1985, 1990, 1995, 2000, 2005, 2010, 2012]
SMOKE = os.environ.get("SMOKE") == "1"                                   # quick check of the code path: few trees, one origin / fold / run, separate output folder
if SMOKE:
    RS = RS / "smoke"; RS.mkdir(exist_ok=True); ORIGINS = [1985]
    for d_ in (m20.P, m20.Pa, m20.Ps): d_["n_estimators"] = 15
ANCHOR, OWNM, TIDE, FULL = "Mechanical anchor", "Own-well history", "Own + antecedent climate", "Full (regional state + network size)"
CC, XCOX = "Complete-case LightGBM (per horizon)", "XGBoost Cox"
KEY = {ANCHOR: "mech", OWNM: "own", TIDE: "plain", FULL: "full", ARV: "ar", CC: "cc", XCOX: "xcox"}


def pp(T, ev, rng, maxpp):
    i, k, y = person_period(T, ev)
    if len(i) > maxpp: s_ = rng.choice(len(i), maxpp, replace=False); i, k, y = i[s_], k[s_], y[s_]
    return i, k.astype(np.float32), y


def xgb_cox(Xtr, Ttr, etr, Xte, rng, seed):
    """XGBoost with the Cox loss and a Breslow baseline estimated on 60,000 training rows"""
    import xgboost as xgb
    k_ = Ttr >= 1; Xtr, Ttr, etr = Xtr[k_], Ttr[k_], etr[k_]
    bx = xgb.train(dict(objective="survival:cox", eta=0.05, max_depth=6, min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, nthread=NT, verbosity=0, seed=seed),
                   xgb.DMatrix(Xtr, label=np.where(etr == 1, Ttr, -Ttr).astype(float)), 400)
    ss = rng.choice(len(Xtr), min(60000, len(Xtr)), replace=False); r_tr = bx.predict(xgb.DMatrix(Xtr[ss])); r_te = bx.predict(xgb.DMatrix(Xte))
    o = np.argsort(Ttr[ss]); tt_ = Ttr[ss][o]; ee_ = etr[ss][o]; risk_at = np.cumsum(r_tr[o][::-1])[::-1]
    H0 = np.array([np.sum(ee_[tt_ <= j] / risk_at[tt_ <= j]) for j in range(1, K + 1)])
    return np.exp(-np.outer(r_te, H0))


def complete_case(Xtr, Ttr, etr, Xte, par, Ck):
    """one classifier per horizon on the rows whose status at that horizon is known"""
    import lightgbm as lgb
    S = np.ones((len(Xte), K), np.float32)
    for h in HOR:
        lab = np.where((etr == 1) & (Ttr <= h), 1, 0); ok = Ck >= h
        S[:, h - 1] = 1 - lgb.LGBMClassifier(**par).fit(Xtr[ok], lab[ok]).predict_proba(Xte)[:, 1] if (ok.sum() > 500 and 0 < lab[ok].mean() < 1) else 0.5
    return S


def all_models(Xtr, Ttr, etr, Xte, rng, seed, maxpp, P, Pa, Ps, which, Ck=None):
    """fits the hazard learners on one capped person-period table and the other learners on the landmark rows; returns {name: S}"""
    sp = lambda d: {**d, "random_state": seed}; i, kf, y = pp(Ttr, etr, rng, maxpp); Xi = Xtr[i]; res = {}
    ma = fit_plain(Xi, kf, y, iM, sp(Pa)); res[ANCHOR] = pred_plain(ma, Xte, iM)
    for nm, cols in ((OWNM, iOWN), (TIDE, iCLIM), (FULL, iALL)):
        if nm in which: res[nm] = pred_plain(fit_plain(Xi, kf, y, cols, sp(P)), Xte, cols)
    if ARV in which: res[ARV] = pred_resid(ma, fit_resid(Xi, kf, y, ma, iM, iCLIM, sp(Ps)), Xte, iM, iCLIM)
    del Xi
    if CC in which: res[CC] = complete_case(Xtr[:, iCLIM], Ttr, etr, Xte[:, iCLIM], sp(P), Ck)
    if XCOX in which: res[XCOX] = xgb_cox(Xtr[:, iCLIM], Ttr, etr, Xte[:, iCLIM], rng, seed)
    return res


def cc_metrics(S, Tte, ete, extra, Cp):
    """complete-case AUC and Brier score, observed and predicted share ended (the columns of 06.metrics without the IPCW Brier score)"""
    from sklearn.metrics import roc_auc_score, brier_score_loss
    row = dict(n=len(Tte), **extra)
    for h in HOR:
        lab = np.where((ete == 1) & (Tte <= h), 1, 0); ok = Cp >= h; p = 1 - S[:, h - 1]
        if ok.sum() > 50 and 0 < lab[ok].mean() < 1:
            row.update({f"AUC{h}": roc_auc_score(lab[ok], p[ok]), f"obs{h}": lab[ok].mean(), f"pred{h}": p[ok].mean(), f"n{h}": int(ok.sum()), f"BScc{h}": brier_score_loss(lab[ok], p[ok])})
    return row


def spatial_metrics(S, ytr, yte, sub):
    """IPCW Brier score on all test rows and IPCW cumulative-dynamic AUC on the evaluation subsample (as in 05_survival_models.py)"""
    from sksurv.metrics import brier_score, cumulative_dynamic_auc
    row = {f"BS{h}": float(brier_score(ytr, yte, S[:, h - 1], h)[1][0]) for h in HOR}
    auc, _ = cumulative_dynamic_auc(ytr, yte[sub], np.column_stack([1 - S[sub, h - 1] for h in HOR]), HOR)
    row.update({f"AUC{h}": float(a) for h, a in zip(HOR, auc)}); return row


if __name__ == "__main__":
    from sklearn.model_selection import GroupKFold
    from sksurv.util import Surv
    cl = Climate(); T0_ = time.time()
    L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet")); FE2 = FEATS + ["proj1", "proj2", "proj3", "proj4"]
    A_ = cl.antecedent(L.w.values, L.t.values)
    X = np.column_stack([L[FE2].astype(np.float32).values, A_[ANT_NAMES].values.astype(np.float32)]); iANT = [len(FE2) + j for j in range(len(ANT_NAMES))]
    T = L["T"].values.astype(int); ev = L["event"].values.astype(int); yr = L.year.values; w = L.w.values; Cpot = L.Cpot.values
    ix = lambda names: [FE2.index(c) for c in names]
    iM = ix(MECH); iOWN = ix(OWN); iCLIM = iOWN + iANT; iALL = list(range(len(FE2)))
    us = L.pref.isin([100, 103, 104]).values; ctry = L.pref.map(COUNTRY).fillna("other").values; reg = L.region.values
    pd.set_option("display.width", 250); SHOW = ["model", "AUC3", "AUC5", "AUC10"]
    print(f"seeds {SEEDS} | parts {PARTS} | rows {len(L)} | threads {NT}", flush=True)

    for seed in SEEDS:
        # ---------------- forward ----------------
        f_met = RS / f"forward_metrics_seed{seed}.csv"; f_pred = RS / f"forward_pred_seed{seed}.parquet"
        if "forward" in PARTS and not f_pred.exists():
            out = []; preds = []
            for Y0 in ORIGINS:
                t0 = time.time(); rng = np.random.RandomState(1000 * seed + Y0)
                tr = np.flatnonzero(yr < Y0); Ttr = T[tr].copy(); etr = ev[tr].copy(); fu = Y0 - yr[tr]; c = Ttr > fu; Ttr[c] = fu[c]; etr[c] = 0      # censored at the origin
                te = np.flatnonzero(yr == Y0)
                res = all_models(X[tr], Ttr, etr, X[te], rng, seed, 900000, m20.P, m20.Pa, m20.Ps, (OWNM, TIDE, FULL, ARV, CC, XCOX), np.minimum(fu, Cpot[tr]))
                d = pd.DataFrame({"origin": Y0, "seed": seed, "w": w[te], "T": T[te], "event": ev[te], "C": Cpot[te], "blk2": L.blk2.values[te]})
                for nm, S in res.items():
                    out.append(cc_metrics(S, T[te], ev[te], dict(tag="forward", model=nm, origin=Y0, seed=seed), Cpot[te]))
                    for h in HOR: d[f"{KEY[nm]}_p{h}"] = (1 - S[:, h - 1]).astype(np.float32)
                preds.append(d); pd.DataFrame(out).to_csv(f_met, index=False)
                print(f"seed {seed} origin {Y0} | {time.time() - t0:.0f}s\n", pd.DataFrame(out).query("origin == @Y0")[SHOW].round(3).to_string(index=False), flush=True)
            pd.concat(preds, ignore_index=True).to_parquet(f_pred)
        # ---------------- spatial blocks ----------------
        s_met = RS / f"spatial_metrics_seed{seed}.csv"
        if "spatial" in PARTS and not s_met.exists():
            P4 = {**m20.P, "n_estimators": 15 if SMOKE else 400, "learning_rate": 0.07}; Pa4 = {**P4, "n_estimators": 15 if SMOKE else 300, "num_leaves": 15}        # the settings of 05_survival_models.py
            Ps4 = {**P4, "n_estimators": 15 if SMOKE else 150, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 1000, "reg_lambda": 20.0}
            ysurv = Surv.from_arrays((ev == 1) & (T <= K + 2), np.minimum(T, K + 3).astype(float)); out = []
            for f, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, groups=L.blk2)):
                t0 = time.time(); rng = np.random.RandomState(1000 * seed + f)
                sub = np.random.RandomState(SEED0 + f).choice(len(te), min(20000, len(te)), replace=False)                       # the same evaluation rows for every seed
                res = all_models(X[tr], T[tr], ev[tr], X[te], rng, seed, 600000, P4, Pa4, Ps4, (OWNM, TIDE, FULL, ARV, CC, XCOX), Cpot[tr])
                for nm, S in res.items(): out.append(dict(model=nm, fold=f, seed=seed, **spatial_metrics(S, ysurv[tr], ysurv[te], sub)))
                print(f"seed {seed} fold {f} | {time.time() - t0:.0f}s\n", pd.DataFrame(out).query("fold == @f")[SHOW].round(3).to_string(index=False), flush=True)
                if SMOKE: break
            pd.DataFrame(out).to_csv(s_met, index=False)
        # ---------------- transfer ----------------
        t_met = RS / f"transfer_metrics_seed{seed}.csv"
        if "transfer" in PARTS and not t_met.exists():
            out = []; runs = [("external_nonUS", "all non-US", np.flatnonzero(us), np.flatnonzero(~us))]
            runs += [("leave_region_out", r_, np.flatnonzero(us & (reg != r_)), np.flatnonzero(reg == r_)) for r_ in ("California", "Texas", "Other USA")]
            for j, (tag, label, tr, te) in enumerate(runs[:1] if SMOKE else runs):
                t0 = time.time(); rng = np.random.RandomState(1000 * seed + 50 + j)
                res = all_models(X[tr], T[tr], ev[tr], X[te], rng, seed, 900000, m20.P, m20.Pa, m20.Ps, (OWNM, TIDE, FULL, ARV))
                for nm, S in res.items():
                    out.append(cc_metrics(S, T[te], ev[te], dict(tag=tag, model=nm, origin=label, seed=seed), Cpot[te]))
                    if tag == "external_nonUS":
                        for c_ in pd.unique(ctry[te]):
                            mk = ctry[te] == c_
                            if mk.sum() >= 300: out.append(cc_metrics(S[mk], T[te][mk], ev[te][mk], dict(tag="external_country", model=nm, origin=c_, seed=seed), Cpot[te][mk]))
                print(f"seed {seed} {label} | {time.time() - t0:.0f}s\n", pd.DataFrame(out).query("origin == @label")[SHOW].round(3).to_string(index=False), flush=True)
            pd.DataFrame(out).to_csv(t_met, index=False)
        print(f"seed {seed} finished | total {time.time() - T0_:.0f}s", flush=True)
