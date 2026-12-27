# -*- coding: utf-8 -*-
"""
05_survival_models.py
Censoring-aware models of time-to-recovery from each landmark, compared with
 (i) actuarial life-table baselines, (ii) complete-case horizon classifiers (drop rows censored before the horizon),
 (iii) survival-native learners (Cox elastic net, RSF, GB-survival, XGBoost Cox / AFT),
 (iv) discrete-time landmark hazard learner: one booster on (landmark, lead k) person-period rows,
      S(k|x_t) = prod_{j<=k} (1 - h_j(x_t)).
Same 5 spatial-block folds for every model. Metrics: IPCW Brier score at 3/5/10 yr, cumulative-dynamic AUC, Uno C.
"""
import numpy as np, pandas as pd, time, sys, warnings, json
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
import os
RUN_SKSURV_ENSEMBLES = os.environ.get('RUN_SKSURV', '0') == '1'
SEED = 20261204; K = 10; NT = int(os.environ.get('NT', 10))
NFOLDS = int(os.environ.get('NFOLDS', 5)); MAXPP = int(os.environ.get('MAXPP', 0)); FAST = os.environ.get('FAST', '0') == '1'
HOR = [3, 5, 10]
from importlib import import_module
FEATS = import_module("04_benchmark_20models").FEATS


def person_period(T, ev, K=K):
    """rows (i, k) for k = 1..min(T, K); label 1 only at k == T with an event."""
    n = np.minimum(T, K)
    i = np.repeat(np.arange(len(T)), n)
    k = np.concatenate([np.arange(1, m + 1) for m in n])
    y = ((k == T[i]) & (ev[i] == 1)).astype(np.int8)
    return i, k, y


def surv_from_hazard(h):                      # h: (n, K) -> S at 1..K
    return np.cumprod(1 - h, axis=1)


def evaluate(name, S, risk, ytr, yte, sub, out, fold):
    """S: (n_test, K) survival at leads 1..K ; risk: higher = earlier recovery."""
    from sksurv.metrics import brier_score, cumulative_dynamic_auc, concordance_index_ipcw
    row = dict(model=name, fold=fold)
    for h in HOR:
        _, bs = brier_score(ytr, yte, S[:, h - 1], h); row[f"BS{h}"] = float(bs[0])
    auc, _ = cumulative_dynamic_auc(ytr, yte[sub], np.column_stack([1 - S[sub, h - 1] for h in HOR]), HOR)
    for h, a in zip(HOR, auc): row[f"AUC{h}"] = float(a)
    row["UnoC"] = float(concordance_index_ipcw(ytr, yte[sub], risk[sub], tau=K)[0])
    # skill beyond the 5-yr window overlap: recovery in leads 5..10 among spells still declining after lead 4
    from sksurv.util import Surv as _S
    a = ytr["time"] > 4; b = yte["time"] > 4
    ytr4 = _S.from_arrays(ytr["event"][a], ytr["time"][a] - 4); yte4 = _S.from_arrays(yte["event"][b], yte["time"][b] - 4)
    r4 = 1 - S[b, 9] / np.clip(S[b, 3], 1e-6, None)
    if np.nanstd(r4) > 0:
        sb = np.random.RandomState(1).choice(b.sum(), min(20000, b.sum()), replace=False)
        row["AUC_5to10_given4"] = float(cumulative_dynamic_auc(ytr4, yte4[sb], r4[sb], [6])[0][0])
        _, bs4 = brier_score(ytr4, yte4, np.clip(S[b, 9] / np.clip(S[b, 3], 1e-6, None), 0, 1), 6); row["BS_5to10_given4"] = float(bs4[0])
    out.append(row); print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    import lightgbm as lgb, xgboost as xgb
    from sklearn.model_selection import GroupKFold
    from sksurv.util import Surv
    from sksurv.nonparametric import kaplan_meier_estimator
    L = pd.read_parquet(C / "landmarks_d010.parquet")
    X = L[FEATS].astype(np.float32).values; T = L["T"].values.astype(int); ev = L["event"].values.astype(int)
    age = L["age"].values.astype(int)
    # mechanical window extrapolation: trailing 5-yr slope k years ahead if depth simply stays at its current value
    Mf = pd.DataFrame(np.load(C / "panel_depth.npy")).ffill(axis=1).values
    w_, t_ = L.w.values, L.t.values
    last5 = np.column_stack([Mf[w_, np.clip(t_ - j, 0, None)] for j in (4, 3, 2, 1, 0)])       # y_{t-4..t}
    xx = np.arange(5) - 2.0
    proj = []
    for kk in (1, 2, 3, 4):
        win = np.column_stack([last5[:, kk:], np.repeat(last5[:, [4]], kk, axis=1)])
        proj.append((win * xx).sum(1) / (xx ** 2).sum())
    MECH = np.column_stack(proj).astype(np.float32)                                              # proj slope at t+1..t+4
    X = np.column_stack([X, MECH]); FE2 = FEATS + ["proj1", "proj2", "proj3", "proj4"]
    iM = [FE2.index(c) for c in ("proj1", "proj2", "proj3", "proj4", "age")]
    iB = [FE2.index(c) for c in ("b5", "age")]
    iBase = list(range(len(FEATS)))
    from climate_utils import Climate, OWN, ANT_NAMES
    A_ = Climate().antecedent(L.w.values, L.t.values)                      # climate known at the landmark year
    XF = np.column_stack([X[:, [FE2.index(c) for c in OWN]], A_[ANT_NAMES].values.astype(np.float32)])   # formal model: own-well history + antecedent climate
    folds = list(GroupKFold(n_splits=5).split(X, groups=L.blk2))
    ysurv = Surv.from_arrays((ev == 1) & (T <= K + 2), np.minimum(T, K + 3).astype(float))   # administrative truncation so that IPCW weights stay finite
    out = []; oofS = np.full((len(L), K), np.nan, np.float32); oofCC = {h: np.full(len(L), np.nan, np.float32) for h in HOR}
    oofA = oofS.copy(); oofM = oofS.copy()                                   # anchored variant; mechanical anchor
    rng = np.random.RandomState(SEED)
    P = dict(n_estimators=400, learning_rate=0.07, num_leaves=63, min_child_samples=200, subsample=0.7, subsample_freq=1,
             colsample_bytree=0.7, reg_lambda=2.0, n_jobs=NT, random_state=SEED, verbose=-1)
    PS = {**P, "n_estimators": 150, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 1000, "reg_lambda": 20.0}     # shrunken residual of TIDE
    for f, (tr, te) in enumerate(folds):
        if f >= NFOLDS: break
        t0 = time.time(); print(f"fold {f}: train {len(tr)} test {len(te)}", flush=True)
        ytr, yte = ysurv[tr], ysurv[te]
        sub = rng.choice(len(te), min(20000, len(te)), replace=False)
        # ---- (i) life table by spell age: hazard(age + k) from training person-period counts ----
        i, k, y = person_period(T[tr], ev[tr])
        a = np.minimum(age[tr][i] + k, 40)
        lt = pd.DataFrame({"a": a, "y": y}).groupby("a").y.agg(["sum", "count"]).reindex(range(0, 41), fill_value=0)
        haz_age = ((lt["sum"] + 1) / (lt["count"] + 10)).values
        Hte = np.column_stack([haz_age[np.minimum(age[te] + j, 40)] for j in range(1, K + 1)])
        S = surv_from_hazard(Hte); evaluate("Life table (spell age)", S, 1 - S[:, 4], ytr, yte, sub, out, f)
        # marginal KM (no covariates)
        tt, ss = kaplan_meier_estimator(ev[tr].astype(bool), T[tr].astype(float))
        Sk = np.array([ss[np.searchsorted(tt, j, side="right") - 1] if j >= tt[0] else 1.0 for j in range(1, K + 1)])
        S = np.tile(Sk, (len(te), 1)); evaluate("Kaplan-Meier (no covariates)", S, rng.rand(len(te)), ytr, yte, sub, out, f)
        if MAXPP and len(i) > MAXPP:                     # cap the person-period table used to fit the boosters
            s_ = rng.choice(len(i), MAXPP, replace=False); i, k, y = i[s_], k[s_], y[s_]
        # ---- (ii) complete-case horizon classifiers (one LightGBM per horizon) ----
        Scc = np.ones((len(te), K), np.float32)
        for h in HOR:
            lab = np.nan_to_num(L[f"y{h}"].values[tr], nan=-1).astype(int)
            m = lgb.LGBMClassifier(**P).fit(XF[tr][lab >= 0], lab[lab >= 0])
            p = m.predict_proba(XF[te])[:, 1]; oofCC[h][te] = p
            Scc[:, h - 1] = 1 - p
        evaluate("Complete-case LightGBM (per horizon)", Scc, 1 - Scc[:, 4], ytr, yte, sub, out, f)
        # ---- naive baselines on the hazard scale ----
        for nm, cols in (("Trend-only hazard (b5 + spell age)", iB), ("Mechanical window extrapolation (hold last level)", iM)):
            mb = lgb.LGBMClassifier(**{**P, "n_estimators": 300, "num_leaves": 15}).fit(np.column_stack([X[tr][i][:, cols], k.astype(np.float32)]), y)
            Hb = np.column_stack([mb.predict_proba(np.column_stack([X[te][:, cols], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
            Sb = surv_from_hazard(Hb); evaluate(nm, Sb, 1 - Sb[:, 4], ytr, yte, sub, out, f)
        if not FAST:
            mo = lgb.LGBMClassifier(**P).fit(np.column_stack([X[tr][i][:, iBase], k.astype(np.float32)]), y)
            Ho = np.column_stack([mo.predict_proba(np.column_stack([X[te][:, iBase], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
            So = surv_from_hazard(Ho); evaluate("Landmark hazard LightGBM - without projected slopes", So, 1 - So[:, 4], ytr, yte, sub, out, f)
        # ---- (iv) discrete-time landmark hazard booster ----
        Xpp = np.column_stack([X[tr][i], k.astype(np.float32)])
        m = lgb.LGBMClassifier(**P).fit(Xpp, y)
        Hte = np.column_stack([m.predict_proba(np.column_stack([X[te], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
        S = surv_from_hazard(Hte)
        evaluate("Landmark hazard LightGBM", S, 1 - S[:, 4], ytr, yte, sub, out, f)
        mF = lgb.LGBMClassifier(**P).fit(np.column_stack([XF[tr][i], k.astype(np.float32)]), y)
        HF = np.column_stack([mF.predict_proba(np.column_stack([XF[te], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
        nO = len(OWN)                                        # own-well history only (the same columns as in the forward tests)
        mO = lgb.LGBMClassifier(**P).fit(np.column_stack([XF[tr][i][:, :nO], k.astype(np.float32)]), y)
        SO = surv_from_hazard(np.column_stack([mO.predict_proba(np.column_stack([XF[te][:, :nO], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)]))
        evaluate("Own-well history (free booster)", SO, 1 - SO[:, 4], ytr, yte, sub, out, f)
        SF = surv_from_hazard(HF); oofS[te] = SF                           # formal model: its forecasts feed the conformal step
        evaluate("Own-well history + antecedent climate (free booster)", SF, 1 - SF[:, 4], ytr, yte, sub, out, f)
        # anchored variant (ablation): the mechanical anchor (mb, fitted above) as an offset plus a shrunken residual booster on the same information
        kf_ = k.astype(np.float32); lead_ = lambda A, j: np.column_stack([A, np.full(len(A), j, np.float32)])
        mr = lgb.LGBMClassifier(**PS).fit(np.column_stack([XF[tr][i], kf_]), y, init_score=mb.predict(np.column_stack([X[tr][i][:, iM], kf_]), raw_score=True))
        HT = np.column_stack([1 / (1 + np.exp(-(mb.predict(lead_(X[te][:, iM], j), raw_score=True) + mr.predict(lead_(XF[te], j), raw_score=True)))) for j in range(1, K + 1)])
        ST = surv_from_hazard(HT); oofA[te] = ST; oofM[te] = Sb             # Sb is the mechanical anchor
        evaluate("Anchor offset + shrunken residual, own + climate", ST, 1 - ST[:, 4], ytr, yte, sub, out, f)
        # same hazard learner without neighbourhood context (ablation) and with spell age only
        own = [j for j, c in enumerate(FE2) if not (c.startswith("nb") or c.startswith("aq_") or c == "rel_b5_nb1")]
        m2 = lgb.LGBMClassifier(**P).fit(np.column_stack([X[tr][i][:, own], k.astype(np.float32)]), y)
        H2 = np.column_stack([m2.predict_proba(np.column_stack([X[te][:, own], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
        S2 = surv_from_hazard(H2); evaluate("Landmark hazard LightGBM - no neighbourhood", S2, 1 - S2[:, 4], ytr, yte, sub, out, f)
        if not FAST:
            nbc = [j for j, c in enumerate(FE2) if (c.startswith("nb") or c.startswith("aq_"))]
            m3 = lgb.LGBMClassifier(**P).fit(np.column_stack([X[tr][i][:, nbc + [0]], k.astype(np.float32)]), y)
            H3 = np.column_stack([m3.predict_proba(np.column_stack([X[te][:, nbc + [0]], np.full(len(te), j, np.float32)]))[:, 1] for j in range(1, K + 1)])
            S3 = surv_from_hazard(H3); evaluate("Landmark hazard LightGBM - neighbourhood + age only", S3, 1 - S3[:, 4], ytr, yte, sub, out, f)
        # ---- (iii) survival-native learners ----
        XN = XF                                           # same information as the formal model for every other learner
        med = np.nanmedian(XN[tr], axis=0)
        fill = lambda A: np.where(np.isnan(A), med, A)
        q1, q99 = np.nanpercentile(XN[tr], [1, 99], axis=0)
        prep = lambda A: (np.clip(fill(A), q1, q99) - med) / (np.nanstd(np.clip(fill(XN[tr]), q1, q99), axis=0) + 1e-9)
        Xtr_s, Xte_s = prep(XN[tr]), prep(XN[te])
        ssub = rng.choice(len(tr), 60000, replace=False)
        times = np.arange(1, K + 1, dtype=float)
        try:
            from sksurv.linear_model import CoxnetSurvivalAnalysis
            cx = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[1e-3], fit_baseline_model=True, max_iter=2000).fit(Xtr_s[ssub], ytr[ssub])
            S = np.vstack([fn(times) for fn in cx.predict_survival_function(Xte_s)])
            evaluate("Cox elastic net", S, cx.predict(Xte_s), ytr, yte, sub, out, f)
        except Exception as e: print("coxnet failed", e)
        try:
            if not RUN_SKSURV_ENSEMBLES or f > 0: raise RuntimeError("skipped (slow; run on fold 0 only with RUN_SKSURV=1)")
            from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
            s2 = ssub[:30000]
            rsf = RandomSurvivalForest(n_estimators=100, min_samples_leaf=40, max_features=0.33, max_samples=0.5, n_jobs=NT, random_state=SEED).fit(Xtr_s[s2], ytr[s2])
            S = np.vstack([np.vstack([fn(times) for fn in rsf.predict_survival_function(Xte_s[c:c + 20000])]) for c in range(0, len(te), 20000)])
            evaluate("Random survival forest", S, 1 - S[:, 4], ytr, yte, sub, out, f)
            gb = GradientBoostingSurvivalAnalysis(n_estimators=120, learning_rate=0.1, max_depth=3, subsample=0.5, min_samples_leaf=50, random_state=SEED).fit(Xtr_s[s2], ytr[s2])
            S = np.vstack([fn(times) for fn in gb.predict_survival_function(Xte_s)])
            evaluate("Gradient-boosted survival (Cox loss)", S, gb.predict(Xte_s), ytr, yte, sub, out, f)
        except Exception as e: print("sksurv ensemble failed", e)
        # XGBoost Cox with Breslow baseline
        dtr = xgb.DMatrix(XN[tr], label=np.where(ev[tr] == 1, T[tr], -T[tr]).astype(float))
        bx = xgb.train(dict(objective="survival:cox", eta=0.05, max_depth=6, min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, nthread=NT, verbosity=0), dtr, 400)
        etr = bx.predict(xgb.DMatrix(XN[tr][ssub])); ete = bx.predict(xgb.DMatrix(XN[te]))       # exp(margin) hazard ratios
        o = np.argsort(T[tr][ssub]); tt_ = T[tr][ssub][o]; ee_ = ev[tr][ssub][o]; rr_ = etr[o]
        risk_at = np.cumsum(rr_[::-1])[::-1]
        H0 = np.array([np.sum((ee_[tt_ <= j]) / risk_at[tt_ <= j]) for j in times])
        S = np.exp(-np.outer(ete, H0)); evaluate("XGBoost Cox", S, ete, ytr, yte, sub, out, f)
        # XGBoost AFT (log-logistic)
        lo = T[tr].astype(float); hi = np.where(ev[tr] == 1, T[tr], np.inf).astype(float)
        da = xgb.DMatrix(XN[tr]); da.set_float_info("label_lower_bound", lo); da.set_float_info("label_upper_bound", hi)
        sc = 0.6
        ba = xgb.train(dict(objective="survival:aft", aft_loss_distribution="logistic", aft_loss_distribution_scale=sc, eta=0.05, max_depth=6, min_child_weight=50,
                            subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, nthread=NT, verbosity=0), da, 400)
        mu = np.log(ba.predict(xgb.DMatrix(XN[te])))
        S = 1 / (1 + np.exp((np.log(times)[None, :] - mu[:, None]) / sc)); evaluate("XGBoost AFT (log-logistic)", S, -mu, ytr, yte, sub, out, f)
        print(f"  fold {f} done in {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(out).to_csv(R / "survival_metrics_folds.csv", index=False)
    met = pd.DataFrame(out)
    summ = met.groupby("model").mean(numeric_only=True).drop(columns="fold").sort_values("BS5")
    summ.to_csv(R / "survival_summary.csv"); pd.set_option("display.width", 220); print(summ.round(4).to_string())
    O = L[["w", "t", "year", "spell", "T", "event", "age", "blk2", "region", "y3", "y5", "y10"]].copy()
    for j in range(K): O[f"S{j + 1}"] = oofS[:, j]
    for j in range(K): O[f"A{j + 1}"] = oofA[:, j]; O[f"M{j + 1}"] = oofM[:, j]
    for h in HOR: O[f"cc{h}"] = oofCC[h]
    O.to_parquet(R / "survival_oof.parquet")
