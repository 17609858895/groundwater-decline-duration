# -*- coding: utf-8 -*-
"""
08_snapshot_and_shap.py   (formal model: own-well history + antecedent climate)
(A) Grouped SHAP attribution of the landmark hazard model by forecast lead (held-out spatial blocks).
(B) Forecast for wells that were still inside a decline spell when their record ended in 2020-2022,
    with conformal lower bounds on the remaining decline duration, and aquifer-level summaries.
"""
import numpy as np, pandas as pd, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
m5 = import_module("05_survival_models"); person_period = m5.person_period; surv_from_hazard = m5.surv_from_hazard
add_mech = import_module("06_forward_and_transfer").add_mech
lpb = import_module("07_conformal_bounds").lpb
SEED = 20261204; K = 10; NT = int(os.environ.get("NT", 16)); MAXPP = int(os.environ.get("MAXPP", 900000))
FEAT = OWN + ANT_NAMES
GROUPS = {
    "Window mechanics": ["proj1", "proj2", "proj3", "proj4", "b3", "dz1", "accel35", "db5_2y"],
    "Current trend": ["b5", "b10", "accel510", "snr"],
    "Spell duration": ["age", "cum_decline"],
    "Water-table depth": ["depth", "ldepth", "rel_pos", "hist_range"],
    "Well history": ["vol", "own_fD", "own_fR", "n_prev_spell", "n_prev_rec"],
    "Antecedent climate": ["zP_0", "zP_1", "zP_m3", "zP_m5", "zWB_0", "zWB_1", "zWB_m3", "zWB_m5"],
    "Climate type": ["aridity_index", "P_mean"],
    "Lead time": ["lead"],
}


def features(L, cl):
    A = cl.antecedent(L.w.values, L.t.values)
    return np.column_stack([L[OWN].astype(np.float32).values, A[ANT_NAMES].values.astype(np.float32)])


if __name__ == "__main__":
    import lightgbm as lgb, shap
    from sklearn.model_selection import GroupKFold
    cl = Climate()
    L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet")); X = features(L, cl); cols = FEAT + ["lead"]
    T = L["T"].values.astype(int); ev = L["event"].values.astype(int)
    P = dict(n_estimators=400, learning_rate=0.07, num_leaves=63, min_child_samples=200, subsample=0.7, subsample_freq=1,
             colsample_bytree=0.7, reg_lambda=2.0, n_jobs=NT, random_state=SEED, verbose=-1)
    rs = np.random.RandomState(SEED)
    # ---------- (A) SHAP on a held-out fold ----------
    tr, te = next(iter(GroupKFold(5).split(X, groups=L.blk2)))
    i, k, y = person_period(T[tr], ev[tr]); s_ = rs.choice(len(i), min(MAXPP, len(i)), replace=False); i, k, y = i[s_], k[s_], y[s_]
    m = lgb.LGBMClassifier(**P).fit(np.column_stack([X[tr][i], k.astype(np.float32)]), y)
    sub = rs.choice(te, 6000, replace=False); ex = shap.TreeExplainer(m); rows = []; dep = []
    for lead in range(1, K + 1):
        Xs = np.column_stack([X[sub], np.full(len(sub), lead, np.float32)])
        sv = ex.shap_values(Xs); sv = sv[1] if isinstance(sv, list) else sv
        tot = np.abs(sv).mean(0)
        for g, fs in GROUPS.items():
            idx = [cols.index(f) for f in fs]
            rows.append(dict(lead=lead, group=g, mean_abs_shap=float(np.abs(sv[:, idx].sum(1)).mean())))
        if lead in (1, 3, 5, 8):
            d = pd.DataFrame(sv, columns=[f"shap_{c}" for c in cols]); d[cols] = Xs; d["lead"] = lead; dep.append(d)
        if lead == 5: pd.Series(tot, index=cols).sort_values(ascending=False).to_csv(R / "shap_feature_importance_lead5.csv")
    G = pd.DataFrame(rows); G2 = G[G.group != "Lead time"].copy(); G2["share"] = G2.mean_abs_shap / G2.groupby("lead").mean_abs_shap.transform("sum")
    G.to_csv(R / "shap_group_by_lead.csv", index=False); pd.concat(dep).astype(np.float32).to_parquet(R / "shap_values_sample.parquet")
    pd.set_option("display.width", 220)
    print("share of attribution by group and lead (lead-time term removed):\n", G2.pivot(index="group", columns="lead", values="share").round(3).to_string())
    print("top features at lead 5:\n", pd.read_csv(R / "shap_feature_importance_lead5.csv", index_col=0).head(12).round(4).to_string())

    if os.environ.get("SHAP_ONLY", "1") == "1": sys.exit(0)      # the outlook is written by 20_formal_model_runs.py (PARTS=snapshot)
    # ---------- (B) snapshot forecast ----------
    S0 = add_mech(pd.read_parquet(C / "snapshot_d010.parquet")); S0 = S0[S0.year >= 2020].reset_index(drop=True)
    i, k, y = person_period(T, ev); s_ = rs.choice(len(i), min(MAXPP, len(i)), replace=False); i, k, y = i[s_], k[s_], y[s_]
    mf = lgb.LGBMClassifier(**P).fit(np.column_stack([X[i], k.astype(np.float32)]), y)
    Xs = features(S0, cl)
    Sv = surv_from_hazard(np.column_stack([mf.predict_proba(np.column_stack([Xs, np.full(len(Xs), j, np.float32)]))[:, 1] for j in range(1, K + 1)]))
    cs = pd.read_csv(R / "conformal_spatial.csv"); tau = cs[(cs.method == "conformal") & (cs.alpha == 0.10)].tau.mean()
    S0["P_decline_5y"] = Sv[:, 4]; S0["P_decline_10y"] = Sv[:, 9]; S0["LPB90"] = lpb(Sv, float(tau))
    aqn = pd.read_csv(C / "aquifer_attrs.csv", index_col=0); S0["aquifer"] = S0.aq_idx.map(aqn["Aquifer"]); S0["broader"] = S0.aq_idx.map(aqn["Broader"])
    S0[["StnID", "lat", "lon", "year", "region", "pref", "aquifer", "broader", "age", "depth", "b5", "cum_decline", "P_decline_5y", "P_decline_10y", "LPB90"]].to_csv(R / "snapshot_forecast_wells.csv", index=False)
    print(f"\nsnapshot wells: {len(S0)} | conformal tau(90%) = {tau:.3f}")
    print("P(still declining after 5 y) quantiles:", S0.P_decline_5y.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
    print("P(still declining after 10 y) quantiles:", S0.P_decline_10y.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
    print("share with P10 > 0.5: %.3f | share with 90%% LPB >= 5 y: %.3f | >= 10 y: %.3f" % ((S0.P_decline_10y > .5).mean(), (S0.LPB90 >= 5).mean(), (S0.LPB90 >= 10).mean()))
    print(S0.groupby("region").agg(n=("StnID", "size"), P5=("P_decline_5y", "mean"), P10=("P_decline_10y", "mean"), lpb5=("LPB90", lambda s: (s >= 5).mean())).round(3).to_string())
    A = S0.dropna(subset=["aquifer"]).groupby("aquifer").agg(n=("StnID", "size"), broader=("broader", "first"), lat=("lat", "mean"), lon=("lon", "mean"), depth=("depth", "median"),
                                                              rate=("b5", "median"), age=("age", "median"), P5=("P_decline_5y", "mean"), P10=("P_decline_10y", "mean"), lpb5=("LPB90", lambda s: (s >= 5).mean()))
    A = A[A.n >= 15].sort_values("P10", ascending=False); A.to_csv(R / "snapshot_forecast_aquifers.csv")
    print("\naquifer systems (>= 15 declining wells) with the most persistent predicted decline:\n", A.head(12).round(3).to_string())
