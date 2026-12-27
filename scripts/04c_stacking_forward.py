# -*- coding: utf-8 -*-
"""
04c_stacking_forward.py
Forward version of the 20-model benchmark and of stacking (reads the forecasts written by 04_benchmark_20models.py, PART=forward).
Meta-learners for origin Y use only forecasts issued at earlier origins Y' with Y' + H <= Y: their base learners were trained
before Y', and the H-yr outcome of those rows is known at Y. Nothing after an origin enters either layer.
Reference rows: the formal model (hazard learner on the full training table, censored rows included), the anchored variant,
the own-well model and the mechanical anchor, read from formal_forward_pred.parquet for the same landmark rows.
Outputs: bench_forward_summary_H5.csv, bench_forward_by_origin_H5.csv, stack_weights_forward_H5.csv, bench_forward_bootstrap_H5.csv
"""
import numpy as np, pandas as pd, sys, warnings
from pathlib import Path
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TIDE = "TIDE (hazard learner)"; ANCH = "Mechanical anchor"; AR = "Anchored variant of TIDE"; OWNM = "Own-well hazard learner"
O = pd.read_parquet(R / f"bench_forward_pred_H{H}.parquet").reset_index(drop=True)
_f = pd.read_parquet(R / "formal_forward_pred.parquet", columns=["origin", "w", "C"]).drop_duplicates(["origin", "w"]); O = O.merge(_f, on=["origin", "w"], how="left"); O = O[(O.C >= H) | O.C.isna()].drop(columns="C").reset_index(drop=True)      # forecasts followed for the whole horizon, as in the table of forecast models; the earliest forecast year only trains the combinations
meta_cols = ["origin", "w", "t", "blk2", "region", "y"]; models = [c for c in O.columns if c not in meta_cols]
P = O[models].values.astype(float); y = O.y.values.astype(int); org = O.origin.values; ORG = sorted(np.unique(org)); REP = ORG[1:]      # the first origin only feeds the meta-learners
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
STK = ("Stack: NNLS convex", "Stack: logistic on logits", "Stack: mean of top-5", "Stack: greedy selection", "Single learner selected on earlier origins")
stack = {k: np.full(len(O), np.nan) for k in STK}; stack["Mean of all 20 learners"] = P.mean(1); wts = []; picked = {}
for Y0 in REP:
    tr = org + H <= Y0; te = org == Y0
    w, _ = nnls(P[tr], y[tr].astype(float)); w = w / w.sum(); stack["Stack: NNLS convex"][te] = P[te] @ w; wts.append(pd.Series(w, index=models, name=Y0))
    lr = LogisticRegression(C=0.1, max_iter=500).fit(logit(P[tr]), y[tr]); stack["Stack: logistic on logits"][te] = lr.predict_proba(logit(P[te]))[:, 1]
    # ranking of the learners on earlier origins: mean of the per-origin AUC, so that large origins do not dominate
    auc_tr = np.mean([[roc_auc_score(y[org == o], P[org == o][:, j]) for j in range(len(models))] for o in ORG if o + H <= Y0], axis=0)
    top = np.argsort(-auc_tr)[:5]; stack["Stack: mean of top-5"][te] = P[te][:, top].mean(1)
    stack["Single learner selected on earlier origins"][te] = P[te][:, top[0]]; picked[Y0] = models[top[0]]
    idx = np.flatnonzero(tr); sub = np.random.RandomState(0).choice(idx, min(60000, len(idx)), replace=False); cur = np.zeros(len(sub)); chosen = []
    for it in range(15):                                                    # Caruana greedy selection with replacement on the Brier score
        sc = [brier_score_loss(y[sub], (cur * len(chosen) + P[sub][:, j]) / (len(chosen) + 1)) for j in range(len(models))]
        j = int(np.argmin(sc)); cur = (cur * len(chosen) + P[sub][:, j]) / (len(chosen) + 1); chosen.append(j)
    stack["Stack: greedy selection"][te] = P[te][:, chosen].mean(1)
    print(Y0, "meta rows", int(tr.sum()), "| single learner selected on earlier origins:", picked[Y0], flush=True)
W = pd.concat(wts, axis=1); W["mean"] = W.mean(1); W.sort_values("mean", ascending=False).to_csv(R / f"stack_weights_forward_H{H}.csv")
print("NNLS weights (mean over origins, > 0.01):\n", W["mean"][W["mean"] > 0.01].sort_values(ascending=False).round(3).to_string())

FP = pd.read_parquet(R / "formal_forward_pred.parquet", columns=["origin", "w", f"plain_S{H}", f"mech_S{H}", f"ar_S{H}", f"own_S{H}"])
ref = O[["origin", "w"]].merge(FP, on=["origin", "w"], how="left"); assert len(ref) == len(O)
allp = {**{m: P[:, j] for j, m in enumerate(models)}, **stack, TIDE: 1 - ref[f"plain_S{H}"].values.astype(float), AR: 1 - ref[f"ar_S{H}"].values.astype(float),
        OWNM: 1 - ref[f"own_S{H}"].values.astype(float), ANCH: 1 - ref[f"mech_S{H}"].values.astype(float)}
rows = []
for nm, p in allp.items():
    for Y0 in REP:
        te = org == Y0
        if np.isnan(p[te]).any(): continue
        rows.append(dict(model=nm, origin=Y0, n=int(te.sum()), auc=roc_auc_score(y[te], p[te]), brier=brier_score_loss(y[te], np.clip(p[te], 1e-6, 1 - 1e-6))))
BO = pd.DataFrame(rows); BO.to_csv(R / f"bench_forward_by_origin_H{H}.csv", index=False)
S = BO.groupby("model").agg(n_origins=("origin", "size"), AUC=("auc", "mean"), AUC_sd=("auc", "std"), AUC_min=("auc", "min"), Brier=("brier", "mean"))
S["kind"] = ["reference" if i in (TIDE, AR, OWNM, ANCH) else "stack" if (i.startswith("Stack") or i.startswith("Mean of") or i.startswith("Single")) else "single" for i in S.index]
sp = pd.read_csv(R / f"bench_with_stack_H{H}.csv").set_index("model"); S["AUC_spatial"] = sp.AUC.reindex(S.index); S["Brier_spatial"] = sp.Brier.reindex(S.index)
S = S.sort_values("AUC", ascending=False); S["rank_forward"] = np.arange(1, len(S) + 1); S["rank_spatial"] = S.AUC_spatial.rank(ascending=False)
S.to_csv(R / f"bench_forward_summary_H{H}.csv"); pd.set_option("display.width", 220); print(S.round(4).to_string())
one = S[S.kind == "single"]; rho = spearmanr(one.AUC, one.AUC_spatial)[0]
print(f"20 single learners: Spearman correlation of the spatial and forward AUC {rho:.3f}; spatial range {one.AUC_spatial.min():.3f}-{one.AUC_spatial.max():.3f}, forward range {one.AUC.min():.3f}-{one.AUC.max():.3f}")
print("AUC drop from spatial blocks to forward: 20 learners mean %.3f (min %.3f, max %.3f) | %s %.3f" % ((one.AUC_spatial - one.AUC).mean(), (one.AUC_spatial - one.AUC).min(),
      (one.AUC_spatial - one.AUC).max(), TIDE, S.loc[TIDE, "AUC_spatial"] - S.loc[TIDE, "AUC"]))

# block bootstrap over 2-degree blocks (the same draw of blocks at every origin), mean AUC over the seven origins
best_single = one.index[0]; best_stack = S[S.index.str.startswith("Stack")].index[0]; SEL = "Single learner selected on earlier origins"
blocks = O.blk2.values; ub = np.unique(blocks[org > ORG[0]]); by = {Y0: {b: np.flatnonzero((org == Y0) & (blocks == b)) for b in np.unique(blocks[org == Y0])} for Y0 in REP}
rng = np.random.RandomState(1); names = [TIDE, best_single, best_stack, SEL, "Logistic (L2)", AR, ANCH]; draws = []
for b in range(300):
    pick = rng.choice(ub, len(ub)); acc = {nm: [] for nm in names}
    for Y0 in REP:
        ii = [by[Y0][k] for k in pick if k in by[Y0]]
        if not ii: continue
        ii = np.concatenate(ii)
        if y[ii].min() == y[ii].max(): continue
        for nm in names: acc[nm].append(roc_auc_score(y[ii], allp[nm][ii]))
    draws.append({nm: np.mean(v) for nm, v in acc.items()})
Dd = pd.DataFrame(draws); Bq = []
for a, b_ in ((best_stack, best_single), (best_stack, SEL), (TIDE, best_single), (TIDE, best_stack), (TIDE, SEL), (TIDE, AR), (best_single, "Logistic (L2)"), (TIDE, ANCH)):
    d = Dd[a] - Dd[b_]; Bq.append(dict(a=a, b=b_, diff=S.loc[a, "AUC"] - S.loc[b_, "AUC"], boot_mean=d.mean(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
Bq = pd.DataFrame(Bq); Bq.to_csv(R / f"bench_forward_bootstrap_H{H}.csv", index=False); print(Bq.round(4).to_string(index=False))
pd.Series({"best_single": best_single, "best_stack": best_stack, "spearman_spatial_forward": rho, **{f"picked_{k}": v for k, v in picked.items()}}).to_csv(R / f"bench_forward_names_H{H}.csv", header=False)
