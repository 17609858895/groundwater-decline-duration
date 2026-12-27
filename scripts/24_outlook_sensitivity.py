# -*- coding: utf-8 -*-
"""
24_outlook_sensitivity.py
Does the current outlook (Fig. 6) depend on the choice between the formal model and its anchored variant?
The seed repeats show that the anchored variant (mechanical anchor as an offset + shrunken residual booster) is steadily better at
5 and 10 yr for the 2005 and 2010 origins, which are the origins closest to the outlook. This script refits the anchored variant
on all landmark rows, calibrates its lower bound on its own out-of-block forecasts (the rule of 07_conformal_bounds.py) and
compares wells and aquifer systems with the outlook of the formal model (snapshot_forecast_wells.csv). Nothing is overwritten.
Outputs: results/outlook_sensitivity_wells.csv, outlook_sensitivity_summary.csv, outlook_sensitivity_aquifers.csv
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
m20 = import_module("20_formal_model_runs"); m7 = import_module("07_conformal_bounds")
K = m20.K; SEED = m20.SEED; MECH = m20.MECH; FEATS = m20.FEATS

if __name__ == "__main__":
    from sklearn.model_selection import GroupKFold
    t0 = time.time(); cl = Climate(); L = m20.add_mech(pd.read_parquet(C / "landmarks_d010.parquet")); FE2 = FEATS + ["proj1", "proj2", "proj3", "proj4"]
    X = np.column_stack([L[FE2].astype(np.float32).values, cl.antecedent(L.w.values, L.t.values)[ANT_NAMES].values.astype(np.float32)])
    ix = lambda names: [FE2.index(c) for c in names]; iM = ix(MECH); iCLIM = ix(OWN) + [len(FE2) + j for j in range(len(ANT_NAMES))]
    T = L["T"].values.astype(int); ev = L["event"].values.astype(int)
    S0 = m20.add_mech(pd.read_parquet(C / "snapshot_d010.parquet")); S0 = S0[S0.year >= 2020].reset_index(drop=True)
    Xs = np.column_stack([S0[FE2].astype(np.float32).values, cl.antecedent(S0.w.values, S0.t.values)[ANT_NAMES].values.astype(np.float32)])
    rng = np.random.RandomState(SEED); i, kf, y = m20.pp_rows(T, ev, rng); Xi = X[i]                         # the training rows of the formal outlook
    ma = m20.fit_plain(Xi, kf, y, iM, m20.Pa); mr = m20.fit_resid(Xi, kf, y, ma, iM, iCLIM); Sa = m20.pred_resid(ma, mr, Xs, iM, iCLIM)
    print(f"anchored variant fitted | {time.time() - t0:.0f}s", flush=True)

    # thresholds of the anchored variant from its own out-of-block forecasts (columns A1..A10), the rule of 07
    O = pd.read_parquet(R / "survival_oof.parquet"); state = np.load(C / "panel_state_d010.npy")
    last_def = np.where((state > 0).any(1), state.shape[1] - 1 - np.argmax((state > 0)[:, ::-1], axis=1), -1)
    Cpot = L.Cpot.values; dcl = m7.depth_class(L.depth.values); fold = np.empty(len(O), int)
    for f, (_, te) in enumerate(GroupKFold(5).split(O, groups=O.blk2)): fold[te] = f
    elig = Cpot >= 10; T0 = np.minimum(O["T"].values, 10); ev0 = (O.event.values == 1) & (O["T"].values <= 10); T0e = np.where(ev0, T0, 11); cov = []; taus = {}
    for key, lab in (("S", "formal model"), ("A", "anchored variant")):
        Sx = O[[f"{key}{j}" for j in range(1, K + 1)]].values; s = np.where(ev0, m7.score(Sx, T0), -1.0); pl = []; by_ = []
        for f in range(5):
            cal = elig & (fold == (f + 1) % 5); te = elig & (fold == f); pooled, by = m7.thresholds(s[cal], dcl[cal], 0.10); pl.append(pooled); by_.append(by)
            lb = m7.lpb(Sx[te], m7.tau_vector(dcl[te], pooled, by)); deep = dcl[te] == ">60"
            cov.append(dict(model=lab, fold=f, coverage=np.mean(T0e[te] >= lb), coverage_deep=np.mean(T0e[te][deep] >= lb[deep]), mean_LPB=lb.mean(), frac_ge5=(lb >= 5).mean()))
        taus[key] = (float(np.mean(pl)), {lev: float(np.mean([b[lev] for b in by_])) for lev in m7.DEPTH_LABELS})
    cv = pd.DataFrame(cov).groupby("model", sort=False)[["coverage", "coverage_deep", "mean_LPB", "frac_ge5"]].mean()
    print("spatial blocks, nominal 90%, thresholds by depth class:\n", cv.round(3).to_string()); print("pooled thresholds:", {k_: round(v[0], 3) for k_, v in taus.items()})

    W = pd.read_csv(R / "snapshot_forecast_wells.csv"); assert (W.StnID.values == S0.StnID.values).all()
    ds = m7.depth_class(S0.depth.values); W["P10_ar"] = Sa[:, 9]; W["P5_ar"] = Sa[:, 4]; W["LPB90_ar"] = m7.lpb(Sa, m7.tau_vector(ds, *taus["A"]))
    W[["StnID", "region", "aquifer", "depth", "P_decline_5y", "P_decline_10y", "LPB90", "P5_ar", "P10_ar", "LPB90_ar"]].to_csv(R / "outlook_sensitivity_wells.csv", index=False)
    a, b = W.LPB90 >= 5, W.LPB90_ar >= 5; hi_a, hi_b = W.P_decline_10y > 0.5, W.P10_ar > 0.5

    def aq(col):
        g = W.dropna(subset=["aquifer"]).groupby("aquifer")[col].apply(lambda s_: int((s_ >= 5).sum())).sort_values(ascending=False)
        c = g.cumsum() / g.sum(); return g, c
    ga, ca = aq("LPB90"); gb, cb = aq("LPB90_ar"); AQ = pd.DataFrame({"n_cert_formal": ga, "n_cert_anchored": gb}).fillna(0); AQ.to_csv(R / "outlook_sensitivity_aquifers.csv")
    rows = [("wells in decline", len(W), len(W)), ("median P(still declining after 10 yr)", W.P_decline_10y.median(), W.P10_ar.median()),
            ("share with P10 > 0.5", hi_a.mean(), hi_b.mean()), ("share with 90% bound >= 5 yr", a.mean(), b.mean()), ("share with 90% bound >= 10 yr", (W.LPB90 >= 10).mean(), (W.LPB90_ar >= 10).mean()),
            ("top 10 aquifer systems hold", ca.iloc[9], cb.iloc[9]), ("top 20 aquifer systems hold", ca.iloc[19], cb.iloc[19]),
            ("aquifer systems holding half", int((ca < 0.5).sum() + 1), int((cb < 0.5).sum() + 1)), ("aquifer systems with certified wells", int((ga > 0).sum()), int((gb > 0).sum()))]
    for r_ in ("California", "Texas", "Other USA", "Other countries"): rows.append((f"share with 90% bound >= 5 yr, {r_}", a[W.region == r_].mean(), b[W.region == r_].mean()))
    SM = pd.DataFrame(rows, columns=["quantity", "formal_model", "anchored_variant"])
    ag = [("Spearman correlation of P10 between the two models", spearmanr(W.P_decline_10y, W.P10_ar)[0]), ("wells certified by both / by either", (a & b).sum() / max((a | b).sum(), 1)),
          ("share of formal-model certified wells also certified by the anchored variant", (a & b).sum() / max(a.sum(), 1)),
          ("top-10 aquifer systems in common", len(set(ga.index[:10]) & set(gb.index[:10]))), ("Spearman correlation of certified wells per aquifer system", spearmanr(AQ.n_cert_formal, AQ.n_cert_anchored)[0])]
    SM = pd.concat([SM, pd.DataFrame([(q, v, np.nan) for q, v in ag], columns=SM.columns)], ignore_index=True); SM.to_csv(R / "outlook_sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90); print(SM.round(3).to_string(index=False)); print(f"total {time.time() - t0:.0f}s")
