# -*- coding: utf-8 -*-
"""
04_benchmark_20models.py
20-algorithm benchmark for "recovery detected within H years" on landmark rows of the merged panel.
FEATSET (env)  formal: own-well history + antecedent climate, the information of the formal model (default)
               all:    the 40 state features of the first benchmark (own-well, neighbourhood and aquifer state, network size)
PART (env)     spatial: 5-fold spatial-block cross-validation (2-degree blocks; no well or block is shared between folds).
                        Out-of-fold predictions are saved so that stacking reuses exactly the same folds.
               forward: the same classifiers trained on rows whose H-yr status is known at the origin and tested on the rows of
                        the origin year (seven origins plus 1980, which only feeds the stacking weights of 1985).
"""
import numpy as np, pandas as pd, time, sys, warnings, json, os
from pathlib import Path
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"; R.mkdir(exist_ok=True)
H = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5
NMAX = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 200_000
SEED = 20261204
FEATSET = os.environ.get("FEATSET", "formal"); PART = os.environ.get("PART", "spatial"); NJ = int(os.environ.get("NJ", 7))
NTRAIN = int(os.environ.get("NTRAIN", 160_000))                      # forward: cap of the training rows, the size of a spatial training fold
ORIGINS_F = [1980, 1985, 1990, 1995, 2000, 2005, 2010, 2012]
FEATS = ["age", "b5", "b10", "b3", "accel35", "accel510", "db5_2y", "depth", "ldepth", "cum_decline", "dz1", "rel_pos",
         "hist_range", "vol", "snr", "rec_years", "n_obs", "own_fD", "own_fR", "n_prev_spell", "n_prev_rec",
         "nb25_n", "nb25_b5", "nb25_b5_d2", "nb25_fD", "nb25_fR", "nb25_fR_d2",
         "nb1_n", "nb1_b5", "nb1_b5_d2", "nb1_fD", "nb1_fR", "nb1_fR_d2",
         "aq_n", "aq_b5", "aq_b5_d2", "aq_fD", "aq_fR", "aq_fR_d2", "rel_b5_nb1"]


def make_models(nthread=4):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, QuantileTransformer, SplineTransformer
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier, AdaBoostClassifier,
                                  GradientBoostingClassifier, HistGradientBoostingClassifier)
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.kernel_approximation import Nystroem
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)
    qt = lambda: QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=50_000, random_state=SEED)
    lin = lambda est: make_pipeline(imp(), qt(), StandardScaler(), est)
    return {
        "Logistic (L2)": lin(LogisticRegression(C=1.0, max_iter=400)),
        "Elastic-net logistic": lin(SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=1e-4, l1_ratio=0.5, max_iter=30, tol=1e-4, random_state=SEED)),
        "LDA": lin(LinearDiscriminantAnalysis()),
        "QDA": lin(QuadraticDiscriminantAnalysis(reg_param=0.1)),
        "Gaussian NB": lin(GaussianNB()),
        "GAM (spline logistic)": make_pipeline(imp(), qt(), SplineTransformer(n_knots=7, degree=3), LogisticRegression(C=0.3, max_iter=400)),
        "Linear SVM": lin(CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=2000), cv=3)),
        "RBF SVM (Nystroem)": make_pipeline(imp(), qt(), StandardScaler(), Nystroem(gamma=0.02, n_components=400, random_state=SEED), LogisticRegression(C=1.0, max_iter=400)),
        "kNN": lin(KNeighborsClassifier(n_neighbors=75, weights="distance", n_jobs=nthread)),
        "MLP": lin(MLPClassifier(hidden_layer_sizes=(96, 48), alpha=1e-3, batch_size=1024, early_stopping=True, max_iter=60, random_state=SEED)),
        "Decision tree": make_pipeline(imp(), DecisionTreeClassifier(max_depth=9, min_samples_leaf=200, random_state=SEED)),
        "Bagged trees": make_pipeline(imp(), BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=50), n_estimators=60, max_samples=0.3, n_jobs=nthread, random_state=SEED)),
        "Random forest": make_pipeline(imp(), RandomForestClassifier(n_estimators=300, min_samples_leaf=25, max_features=0.3, max_samples=0.5, n_jobs=nthread, random_state=SEED)),
        "Extra trees": make_pipeline(imp(), ExtraTreesClassifier(n_estimators=300, min_samples_leaf=25, max_features=0.5, n_jobs=nthread, random_state=SEED)),
        "AdaBoost": make_pipeline(imp(), AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=150, learning_rate=0.5, random_state=SEED)),
        "GBDT (sklearn)": make_pipeline(imp(), GradientBoostingClassifier(n_estimators=150, max_depth=4, subsample=0.3, learning_rate=0.1, min_samples_leaf=100, random_state=SEED)),
        "HistGB": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, tree_method="hist", n_jobs=nthread, random_state=SEED, verbosity=0),
        "LightGBM": LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=47, min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, n_jobs=nthread, random_state=SEED, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=600, learning_rate=0.06, depth=7, l2_leaf_reg=5, thread_count=nthread, random_seed=SEED, verbose=0, allow_writing_files=False),
    }


def run_one(name, fold, Xtr, ytr, Xte, yte, idx_te):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
    t0 = time.time()
    m = make_models()[name]
    m.fit(Xtr, ytr)
    p = np.clip(m.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
    sub = np.random.RandomState(0).choice(len(Xtr), min(30000, len(Xtr)), replace=False)
    ptr = m.predict_proba(Xtr.iloc[sub])[:, 1]
    return dict(model=name, fold=fold, auc=roc_auc_score(yte, p), auc_train=roc_auc_score(ytr.iloc[sub], ptr),
                ap_persist=average_precision_score(1 - yte, 1 - p), brier=brier_score_loss(yte, p), logloss=log_loss(yte, p),
                sec=time.time() - t0), idx_te, p


def run_fwd(name, Y0, Xtr, ytr, Xte, yte):
    from sklearn.metrics import roc_auc_score, brier_score_loss
    t0 = time.time()
    m = make_models()[name]
    m.fit(Xtr, ytr)
    p = np.clip(m.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
    return dict(model=name, origin=Y0, n_train=len(Xtr), n=len(Xte), auc=roc_auc_score(yte, p), brier=brier_score_loss(yte, p), sec=time.time() - t0), p


def load_rows():
    """landmark rows of the merged panel with the feature set of the benchmark"""
    L = pd.read_parquet(C / "landmarks_d010.parquet")
    if FEATSET != "formal": return L, FEATS
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    from climate_utils import Climate, OWN, ANT_NAMES
    L = import_module("06_forward_and_transfer").add_mech(L)
    A_ = Climate().antecedent(L.w.values, L.t.values)
    for c in ANT_NAMES: L[c] = A_[c].values
    return L, OWN + ANT_NAMES


if __name__ == "__main__":
    from sklearn.model_selection import GroupKFold
    L, FE = load_rows(); names = list(make_models().keys()); pd.set_option("display.width", 200)
    print(f"feature set: {FEATSET} ({len(FE)} features) | part: {PART} | landmark rows {len(L)} wells {L.w.nunique()}", flush=True)

    if PART == "spatial":
        L = L[L[f"y{H}"].notna()].reset_index(drop=True)
        rng = np.random.RandomState(SEED)
        wells = L.w.unique(); rng.shuffle(wells)
        cnt = L.w.value_counts().loc[wells].cumsum()
        keep = set(cnt.index[cnt <= NMAX]) if len(L) > NMAX else set(wells)
        D = L[L.w.isin(keep)].reset_index(drop=True)
        X = D[FE].astype(np.float32); y = D[f"y{H}"].astype(int)
        print(f"H={H}: benchmark rows {len(D)} wells {D.w.nunique()} blocks {D.blk2.nunique()} positive rate {y.mean():.3f} | non-US rows {(~D.pref.isin([100, 103, 104])).sum()}", flush=True)
        folds = list(GroupKFold(n_splits=5).split(X, y, groups=D.blk2))
        D[["w", "t", "spell", "blk2", "region", f"y{H}"]].assign(fold=-1).to_parquet(R / f"bench_rows_H{H}.parquet")
        tasks = [(n, k) for n in names for k in range(5)]
        res = Parallel(n_jobs=NJ, verbose=5)(delayed(run_one)(n, k, X.iloc[folds[k][0]], y.iloc[folds[k][0]], X.iloc[folds[k][1]], y.iloc[folds[k][1]], folds[k][1]) for n, k in tasks)
        met = pd.DataFrame([r[0] for r in res])
        oof = pd.DataFrame(index=np.arange(len(D)), columns=names, dtype=np.float32)
        fold_id = np.full(len(D), -1)
        for r, idx, p in res:
            oof.loc[idx, r["model"]] = p; fold_id[idx] = r["fold"]
        oof["y"] = y.values; oof["fold"] = fold_id; oof["blk2"] = D.blk2.values; oof["w"] = D.w.values; oof["t"] = D.t.values
        oof["region"] = D.region.values; oof["age"] = D.age.values
        oof.to_parquet(R / f"bench_oof_H{H}.parquet"); met.to_csv(R / f"bench_metrics_folds_H{H}.csv", index=False)
        summ = met.groupby("model").agg(AUC=("auc", "mean"), AUC_sd=("auc", "std"), AUC_min=("auc", "min"), AUC_train=("auc_train", "mean"),
                                        AP_persist=("ap_persist", "mean"), Brier=("brier", "mean"), LogLoss=("logloss", "mean"), sec=("sec", "mean"))
        summ["gap"] = summ.AUC_train - summ.AUC
        summ = summ.sort_values("AUC", ascending=False); summ.to_csv(R / f"bench_summary_H{H}.csv")
        print(summ.round(4).to_string())

    if PART == "forward":
        T = L["T"].values.astype(int); ev = L["event"].values.astype(int); yr = L.year.values; X = L[FE].astype(np.float32); sets = {}
        for Y0 in ORIGINS_F:
            tr = np.flatnonzero(yr < Y0); Ttr = T[tr].copy(); etr = ev[tr].copy(); fu = Y0 - yr[tr]; c = Ttr > fu; Ttr[c] = fu[c]; etr[c] = 0      # censored at the origin
            lab = np.where((etr == 1) & (Ttr <= H), 1, 0); ok = np.minimum(fu, L.Cpot.values[tr]) >= H; tr = tr[ok]; lab = lab[ok]      # status at H known at the origin
            if len(tr) > NTRAIN: s_ = np.random.RandomState(SEED + Y0).choice(len(tr), NTRAIN, replace=False); tr = tr[s_]; lab = lab[s_]
            te = np.flatnonzero(yr == Y0); lt = np.where((ev[te] == 1) & (T[te] <= H), 1, 0); kk = L.Cpot.values[te] >= H; te = te[kk]; lt = lt[kk]
            sets[Y0] = (tr, pd.Series(lab), te, lt)
            print(f"origin {Y0}: train {len(tr)} (positive {lab.mean():.3f}) | test {len(te)} (positive {lt.mean():.3f})", flush=True)
        tasks = [(n, Y0) for Y0 in ORIGINS_F for n in names]
        res = Parallel(n_jobs=NJ, verbose=5)(delayed(run_fwd)(n, Y0, X.iloc[sets[Y0][0]], sets[Y0][1], X.iloc[sets[Y0][2]], sets[Y0][3]) for n, Y0 in tasks)
        met = pd.DataFrame([r[0] for r in res]); met.to_csv(R / f"bench_forward_metrics_H{H}.csv", index=False)
        out = []
        for Y0 in ORIGINS_F:
            te, lt = sets[Y0][2], sets[Y0][3]
            d = pd.DataFrame({"origin": Y0, "w": L.w.values[te], "t": L.t.values[te], "blk2": L.blk2.values[te], "region": L.region.values[te], "y": lt})
            for r, p in res:
                if r["origin"] == Y0: d[r["model"]] = p.astype(np.float32)
            out.append(d)
        pd.concat(out, ignore_index=True).to_parquet(R / f"bench_forward_pred_H{H}.parquet")
        rep = met[met.origin > ORIGINS_F[0]]
        print(rep.groupby("model").agg(AUC=("auc", "mean"), AUC_min=("auc", "min"), Brier=("brier", "mean"), sec=("sec", "mean")).sort_values("AUC", ascending=False).round(4).to_string())
