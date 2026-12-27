# -*- coding: utf-8 -*-
"""
04b_stacking_topsis.py
Stacking on the out-of-fold predictions of the 20-model benchmark + entropy-weight TOPSIS ranking
+ spatial-block bootstrap of AUC differences (stack vs best single learner; formal model vs both).
The formal model (hazard learner, which also uses censored rows) and the mechanical anchor enter as reference rows:
their out-of-block forecasts of the same landmark rows are read from survival_oof.parquet (05_survival_models.py).
Caveat: meta-weights for outer fold f are learned on the out-of-fold predictions of the other folds, whose base models had
seen fold f as training data. Base predictions on fold f itself are clean. The forward version (04c) has no such overlap.
"""
import numpy as np, pandas as pd, sys, warnings
from pathlib import Path
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TIDE = "TIDE (hazard learner)"; ANCH = "Mechanical anchor"
O = pd.read_parquet(R / f"bench_oof_H{H}.parquet")
meta_cols = ["y", "fold", "blk2", "w", "t", "region", "age"]
models = [c for c in O.columns if c not in meta_cols]
P = O[models].values.astype(float); y = O.y.values.astype(int); fold = O.fold.values
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
stack = {k: np.full(len(O), np.nan) for k in ("Stack: NNLS convex", "Stack: logistic on logits", "Stack: mean of top-5", "Stack: greedy selection")}
wts = []
for f in range(5):
    tr = fold != f; te = fold == f
    w, _ = nnls(P[tr], y[tr].astype(float)); w = w / w.sum(); stack["Stack: NNLS convex"][te] = P[te] @ w
    wts.append(pd.Series(w, index=models, name=f))
    lr = LogisticRegression(C=0.1, max_iter=500).fit(logit(P[tr]), y[tr]); stack["Stack: logistic on logits"][te] = lr.predict_proba(logit(P[te]))[:, 1]
    auc_tr = np.array([roc_auc_score(y[tr], P[tr][:, j]) for j in range(len(models))])
    top = np.argsort(-auc_tr)[:5]; stack["Stack: mean of top-5"][te] = P[te][:, top].mean(1)
    # Caruana greedy forward selection with replacement on Brier score
    sub = np.random.RandomState(0).choice(np.flatnonzero(tr), 60000, replace=False)
    cur = np.zeros(len(sub)); chosen = []
    for it in range(15):
        sc = [brier_score_loss(y[sub], (cur * len(chosen) + P[sub][:, j]) / (len(chosen) + 1)) for j in range(len(models))]
        j = int(np.argmin(sc)); cur = (cur * len(chosen) + P[sub][:, j]) / (len(chosen) + 1); chosen.append(j)
    stack["Stack: greedy selection"][te] = P[te][:, chosen].mean(1)
W = pd.concat(wts, axis=1); W["mean"] = W.mean(1); W.sort_values("mean", ascending=False).to_csv(R / f"stack_weights_H{H}.csv")
print("NNLS weights (mean over folds, > 0.01):\n", W["mean"][W["mean"] > 0.01].sort_values(ascending=False).round(3).to_string())

allp = {**{m: P[:, j] for j, m in enumerate(models)}, **stack}
# reference rows: out-of-block forecasts of the same landmark rows by the formal model and by the mechanical anchor
SO = pd.read_parquet(R / "survival_oof.parquet", columns=["w", "t", f"S{H}", f"M{H}"])
ref = O[["w", "t"]].merge(SO, on=["w", "t"], how="left"); assert len(ref) == len(O)
print("rows with a formal-model forecast: %d of %d" % (ref[f"S{H}"].notna().sum(), len(O)))
allp[TIDE] = 1 - ref[f"S{H}"].values.astype(float); allp[ANCH] = 1 - ref[f"M{H}"].values.astype(float)
rows = []
for nm, p in allp.items():
    p = np.clip(p, 1e-6, 1 - 1e-6)
    per = [(roc_auc_score(y[fold == f], p[fold == f]), brier_score_loss(y[fold == f], p[fold == f]), log_loss(y[fold == f], p[fold == f]),
            average_precision_score(1 - y[fold == f], 1 - p[fold == f])) for f in range(5)]
    a = np.array(per)
    rows.append(dict(model=nm, AUC=a[:, 0].mean(), AUC_sd=a[:, 0].std(ddof=1), AUC_min=a[:, 0].min(), Brier=a[:, 1].mean(), LogLoss=a[:, 2].mean(), AP_persist=a[:, 3].mean()))
S = pd.DataFrame(rows).set_index("model")
bs = pd.read_csv(R / f"bench_summary_H{H}.csv").set_index("model")
S["gap"] = bs["gap"].reindex(S.index); S["sec"] = bs["sec"].reindex(S.index)
# entropy-weight TOPSIS on AUC(+), AP(+), AUC_min(+), Brier(-), LogLoss(-)
crit = S[["AUC", "AP_persist", "AUC_min", "Brier", "LogLoss"]].copy()
for c in ("Brier", "LogLoss"): crit[c] = -crit[c]
Z = (crit - crit.min()) / (crit.max() - crit.min() + 1e-12)
Pm = (Z + 1e-9) / (Z + 1e-9).sum(); e = -(Pm * np.log(Pm)).sum() / np.log(len(Z)); wgt = (1 - e) / (1 - e).sum()
V = Z * wgt; dpos = np.sqrt(((V - V.max()) ** 2).sum(1)); dneg = np.sqrt(((V - V.min()) ** 2).sum(1))
S["TOPSIS"] = dneg / (dpos + dneg); S = S.sort_values("TOPSIS", ascending=False)
S.to_csv(R / f"bench_with_stack_H{H}.csv"); pd.set_option("display.width", 220); print(S.round(4).to_string())
print("entropy weights:", wgt.round(3).to_dict())

# spatial-block bootstrap of AUC differences
single = [i for i in S.sort_values("AUC", ascending=False).index if i in models]; best_single = single[0]
best_stack = [i for i in S.sort_values("AUC", ascending=False).index if i.startswith("Stack")][0]
blocks = O.blk2.values; ub = np.unique(blocks); idx_by = {b: np.flatnonzero(blocks == b) for b in ub}
rng = np.random.RandomState(1); D = {k: [] for k in ("stack_minus_best", "best_minus_logistic", "tide_minus_best", "tide_minus_stack")}
for b in range(300):
    ii = np.concatenate([idx_by[k] for k in rng.choice(ub, len(ub))]); A = lambda nm: roc_auc_score(y[ii], allp[nm][ii])
    a_stack, a_best, a_lr, a_tide = A(best_stack), A(best_single), A("Logistic (L2)"), A(TIDE)
    D["stack_minus_best"].append(a_stack - a_best); D["best_minus_logistic"].append(a_best - a_lr); D["tide_minus_best"].append(a_tide - a_best); D["tide_minus_stack"].append(a_tide - a_stack)
q = lambda v: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
print(f"block-bootstrap dAUC {best_stack} - {best_single}: %.4f [%.4f, %.4f]" % q(D["stack_minus_best"]))
print(f"block-bootstrap dAUC {best_single} - Logistic (L2): %.4f [%.4f, %.4f]" % q(D["best_minus_logistic"]))
print(f"block-bootstrap dAUC {TIDE} - {best_single}: %.4f [%.4f, %.4f]" % q(D["tide_minus_best"]))
print(f"block-bootstrap dAUC {TIDE} - {best_stack}: %.4f [%.4f, %.4f]" % q(D["tide_minus_stack"]))
B = pd.DataFrame(D); B.attrs = {}; B.to_csv(R / f"bench_block_bootstrap_H{H}.csv", index=False)
pd.Series({"best_single": best_single, "best_stack": best_stack}).to_csv(R / f"bench_best_names_H{H}.csv", header=False)
