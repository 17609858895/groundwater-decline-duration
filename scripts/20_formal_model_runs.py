# -*- coding: utf-8 -*-
"""
20_formal_model_runs.py
One formal model behind every forecast figure (Figs 3, 4, 6), chosen on the forward tests of this script:
    the landmark hazard booster on own-well history (which contains the projected window slopes) and antecedent climate (FORMAL=plain).
    The variant that fixes the mechanical anchor as an offset and adds a shrunken residual booster is kept as an ablation (FORMAL=ar).
PARTS (env, comma separated):
  forward   seven rolling origins; twelve information schemes from the life table to the realised-climate hindcast;
            per-well forecasts of the main schemes; inputs for conformal calibration that only uses pre-origin information
  confwd    only the inputs of the forward conformal calibration, for the model named by FORMAL
  native    forward tests of other learners (Cox elastic net, XGBoost Cox / AFT, complete-case classifiers) on the same information
  transfer  USA -> other countries (overall, per country, per-row forecasts) and leave-one-region-out inside the USA
  snapshot  wells still declining at record end (2020-2022): forecast, conformal lower bound, aquifer summaries, concentration curve
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
FEATS = import_module("04_benchmark_20models").FEATS
m5 = import_module("05_survival_models"); person_period = m5.person_period; surv_from_hazard = m5.surv_from_hazard
m6 = import_module("06_forward_and_transfer"); add_mech = m6.add_mech; metrics = m6.metrics; COUNTRY = m6.COUNTRY
lpb = import_module("07_conformal_bounds").lpb
SEED = 20261204; K = 10; NT = int(os.environ.get("NT", 8)); MAXPP = int(os.environ.get("MAXPP", 900000))
ORIGINS = [int(v) for v in os.environ.get("ORIGINS", "1985,1990,1995,2000,2005,2010,2012").split(",")]
PARTS = os.environ.get("PARTS", "forward,transfer").split(","); FORMAL = os.environ.get("FORMAL", "plain")
CONF_OUT = os.environ.get("CONF_OUT", "forward_conformal_inputs.parquet")            # PARTS=confwd: output name (keep the formal model's file when FORMAL=ar)
MECH = ["proj1", "proj2", "proj3", "proj4", "age"]
P = dict(n_estimators=300, learning_rate=0.08, num_leaves=63, min_child_samples=200, subsample=0.7, subsample_freq=1,
         colsample_bytree=0.7, reg_lambda=2.0, n_jobs=NT, random_state=SEED, verbose=-1)
Pa = {**P, "n_estimators": 200, "num_leaves": 15}                                              # anchor and life table
Ps = {**P, "n_estimators": 150, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 1000, "reg_lambda": 20.0}   # shrunken residual
ARV = "Anchor offset + shrunken residual, own + climate"
lead = lambda A, j: np.column_stack([A, np.full(len(A), j, np.float32)])


def pp_rows(T, ev, rng):
    i, k, y = person_period(T, ev)
    if len(i) > MAXPP: s_ = rng.choice(len(i), MAXPP, replace=False); i, k, y = i[s_], k[s_], y[s_]
    return i, k.astype(np.float32), y


def fit_plain(Xi, kf, y, cols, par):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**par).fit(np.column_stack([Xi[:, cols], kf]), y)


def pred_plain(m, Xte, cols):
    return surv_from_hazard(np.column_stack([m.predict_proba(lead(Xte[:, cols], j))[:, 1] for j in range(1, K + 1)]))


def fit_resid(Xi, kf, y, ma, cm, cols, par=Ps):
    """residual booster started from the raw score of the anchor ma (fitted on columns cm)"""
    import lightgbm as lgb
    a = ma.predict(np.column_stack([Xi[:, cm], kf]), raw_score=True)
    return lgb.LGBMClassifier(**par).fit(np.column_stack([Xi[:, cols], kf]), y, init_score=a)


def pred_resid(ma, mr, Xte, cm, cols):
    H = [1 / (1 + np.exp(-(ma.predict(lead(Xte[:, cm], j), raw_score=True) + mr.predict(lead(Xte[:, cols], j), raw_score=True)))) for j in range(1, K + 1)]
    return surv_from_hazard(np.column_stack(H))


def add_S(df, key, S):
    for j in range(K): df[f"{key}_S{j + 1}"] = S[:, j].astype(np.float32)


if __name__ == "__main__":
    import lightgbm as lgb
    cl = Climate(); T0_ = time.time()
    L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet"))
    FE2 = FEATS + ["proj1", "proj2", "proj3", "proj4"]
    A_ = cl.antecedent(L.w.values, L.t.values)
    X = np.column_stack([L[FE2].astype(np.float32).values, A_[ANT_NAMES].values.astype(np.float32)]); iANT = [len(FE2) + j for j in range(len(ANT_NAMES))]
    T = L["T"].values.astype(int); ev = L["event"].values.astype(int); yr = L.year.values; w = L.w.values; t = L.t.values
    ix = lambda names: [FE2.index(c) for c in names]
    iM = ix(MECH); iOWN = ix(OWN); iCLIM = iOWN + iANT
    REGIONAL = [c for c in FE2 if (c.startswith("nb") or c.startswith("aq_")) and not c.endswith("_n")] + ["rel_b5_nb1"]
    SETS = {"Life table (spell age)": ix(["age"]), "Mechanical anchor": iM, "Own-well history": iOWN, "Own + relative to neighbours": ix(OWN + ["rel_b5_nb1"]),
            "Own + regional state (no network size)": ix(OWN + REGIONAL), "Full (regional state + network size)": list(range(len(FE2))),
            "Own + antecedent climate": iCLIM}
    RESID = {ARV: iCLIM, "Anchor offset + shrunken residual, own-well": iOWN, "Anchor offset + shrunken residual, full": list(range(len(FE2)))}
    KEEP = {"Life table (spell age)": "life", "Mechanical anchor": "mech", "Own-well history": "own", "Own + antecedent climate": "plain", ARV: "ar",
            "Own + climate + realised future climate": "real", "Full (regional state + network size)": "full"}
    state = np.load(C / "panel_state_d010.npy")
    last_def = np.where((state > 0).any(1), state.shape[1] - 1 - np.argmax((state > 0)[:, ::-1], axis=1), -1)
    Cpot = L.Cpot.values                                                     # potential follow-up of every landmark (known also after recovery)
    calblk = (pd.util.hash_array(L.blk2.values.astype(np.int64)) % 5 == 0)     # 20% of the spatial blocks reserved for calibration
    ID = ["StnID", "w", "lat", "lon", "region", "pref", "aq_idx", "age", "depth", "b5", "year", "T", "event"]
    pd.set_option("display.width", 250)


    def conformal_inputs(Y0, tr, te, i, kf, y, Xi):
        """formal model fitted on 80% of the blocks, calibrated on pre-origin spells of the other 20% whose 10-yr outcome is known at the origin"""
        fitrow = ~calblk[tr][i]; ca = tr[calblk[tr] & (yr[tr] + 10 <= Y0) & (Cpot[tr] >= 10)]
        if len(ca) <= 300: return None
        Z = np.vstack([X[ca], X[te]])
        if FORMAL == "ar":
            mac = fit_plain(Xi[fitrow], kf[fitrow], y[fitrow], iM, Pa); Sc = pred_resid(mac, fit_resid(Xi[fitrow], kf[fitrow], y[fitrow], mac, iM, iCLIM), Z, iM, iCLIM)
        else: Sc = pred_plain(fit_plain(Xi[fitrow], kf[fitrow], y[fitrow], iCLIM, P), Z, iCLIM)
        both = np.r_[ca, te]
        cf = pd.DataFrame({"origin": Y0, "role": ["cal"] * len(ca) + ["test"] * len(te), "T": T[both], "event": ev[both], "C": Cpot[both],
                           "region": L.region.values[both], "depth": L.depth.values[both], "age": L.age.values[both]})
        for j in range(K): cf[f"S{j + 1}"] = Sc[:, j].astype(np.float32)
        return cf

    def origin_rows(Y0):
        rng = np.random.RandomState(SEED + Y0)
        tr = np.flatnonzero(yr < Y0); Ttr = T[tr].copy(); etr = ev[tr].copy(); fu = Y0 - yr[tr]; c = Ttr > fu; Ttr[c] = fu[c]; etr[c] = 0   # censored at the origin
        te = np.flatnonzero(yr == Y0); i, kf, y = pp_rows(Ttr, etr, rng)
        return tr, te, Ttr, etr, i, kf, y

    if "confwd" in PARTS:
        conf = []
        for Y0 in ORIGINS:
            t0 = time.time(); tr, te, Ttr, etr, i, kf, y = origin_rows(Y0); cf = conformal_inputs(Y0, tr, te, i, kf, y, X[tr][i])
            if cf is not None: conf.append(cf)
            print(Y0, "conformal inputs:", None if cf is None else cf.role.value_counts().to_dict(), f"| {time.time() - t0:.0f}s", flush=True)
        pd.concat(conf).to_parquet(R / CONF_OUT); print("formal model:", FORMAL, "->", CONF_OUT)

    # ============================ forward in time ============================
    if "forward" in PARTS:
        out = []; snaps = []; conf = []
        for Y0 in ORIGINS:
            t0 = time.time(); tr, te, Ttr, etr, i, kf, y = origin_rows(Y0); Xi = X[tr][i]; Xte = X[te]
            sn = L.iloc[te][ID].copy(); sn["origin"] = Y0; sn["C"] = Cpot[te]
            for nm, cols in SETS.items():
                m = fit_plain(Xi, kf, y, cols, Pa if nm in ("Life table (spell age)", "Mechanical anchor") else P)
                S = pred_plain(m, Xte, cols); out.append(metrics(S, T[te], ev[te], Ttr, etr, "forward", dict(model=nm, origin=Y0), Cpot[te]))
                if nm in KEEP: add_S(sn, KEEP[nm], S)
                if nm == "Mechanical anchor": ma = m
            for nm, cols in RESID.items():
                mr = fit_resid(Xi, kf, y, ma, iM, cols); S = pred_resid(ma, mr, Xte, iM, cols)
                out.append(metrics(S, T[te], ev[te], Ttr, etr, "forward", dict(model=nm, origin=Y0), Cpot[te]))
                if nm in KEEP: add_S(sn, KEEP[nm], S)
            # hindcast with the climate that actually followed (anomaly of the lead year, running mean and maximum since the origin)
            nm = "Own + climate + realised future climate"
            m2 = lgb.LGBMClassifier(**P).fit(np.column_stack([Xi[:, iCLIM], kf, cl.future(w[tr][i], t[tr][i], kf.astype(int))]), y)
            S = surv_from_hazard(np.column_stack([m2.predict_proba(np.column_stack([lead(Xte[:, iCLIM], j), cl.future(w[te], t[te], j)]))[:, 1] for j in range(1, K + 1)]))
            out.append(metrics(S, T[te], ev[te], Ttr, etr, "forward", dict(model=nm, origin=Y0), Cpot[te])); add_S(sn, KEEP[nm], S); snaps.append(sn)
            cf = conformal_inputs(Y0, tr, te, i, kf, y, Xi)
            if cf is not None: conf.append(cf)
            print(pd.DataFrame(out).query("origin == @Y0")[["model", "origin", "n", "AUC3", "AUC5", "AUC10", "obs5", "pred5", "BScc5", "BScc10"]].round(3).to_string(index=False),
                  f"| {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(out).to_csv(R / "formal_forward_metrics.csv", index=False)
        df = pd.DataFrame(out); pd.concat(snaps).to_parquet(R / "formal_forward_pred.parquet"); pd.concat(conf).to_parquet(R / "forward_conformal_inputs.parquet")
        df["e5"] = (df.obs5 - df.pred5).abs(); df["e10"] = (df.obs10 - df.pred10).abs()
        g = df.groupby("model", sort=False).agg(AUC3=("AUC3", "mean"), AUC5=("AUC5", "mean"), AUC10=("AUC10", "mean"), AUC5_min=("AUC5", "min"), AUC10_min=("AUC10", "min"),
                                                 BS5=("BScc5", "mean"), BS10=("BScc10", "mean"), e5=("e5", "mean"), e10=("e10", "mean"))
        print(f"\nmean over {len(ORIGINS)} origins:\n", g.round(3).to_string())
        mech = df[df.model == "Mechanical anchor"].set_index("origin")
        for nm in df.model.unique():
            d = df[df.model == nm].set_index("origin")
            print(f"{nm:52s} beats the anchor: AUC3 {(d.AUC3 > mech.AUC3).sum()}/{len(d)}, AUC5 {(d.AUC5 > mech.AUC5).sum()}/{len(d)}, "
                  f"AUC10 {(d.AUC10 > mech.AUC10).sum()}/{d.AUC10.notna().sum()}, Brier5 {(d.BScc5 < mech.BScc5).sum()}/{len(d)}")

    # ============================ forward, other learners on the same information ============================
    if "native" in PARTS:
        import xgboost as xgb
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.util import Surv
        XN = X[:, iCLIM]; out = []; times = np.arange(1, K + 1, dtype=float)
        PX = dict(eta=0.05, max_depth=6, min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, nthread=NT, verbosity=0)
        for Y0 in ORIGINS:
            t0 = time.time(); rng = np.random.RandomState(SEED + Y0)
            tr = np.flatnonzero(yr < Y0); Ttr = T[tr].copy(); etr = ev[tr].copy(); fu = Y0 - yr[tr]; c = Ttr > fu; Ttr[c] = fu[c]; etr[c] = 0
            te = np.flatnonzero(yr == Y0); keep = Ttr >= 1; tr, Ttr, etr = tr[keep], Ttr[keep], etr[keep]
            rec = lambda nm, S: out.append(metrics(S, T[te], ev[te], Ttr, etr, "forward", dict(model=nm, origin=Y0), Cpot[te]))
            # complete-case horizon classifiers: rows whose status at the horizon is known at the origin
            Scc = np.ones((len(te), K), np.float32)
            for h in (3, 5, 10):
                lab = np.where((etr == 1) & (Ttr <= h), 1, 0); ok = np.minimum(Y0 - yr[tr], Cpot[tr]) >= h          # status at the horizon known at the origin
                if ok.sum() > 500 and 0 < lab[ok].mean() < 1:
                    Scc[:, h - 1] = 1 - lgb.LGBMClassifier(**P).fit(XN[tr][ok], lab[ok]).predict_proba(XN[te])[:, 1]
                else: Scc[:, h - 1] = 0.5
            rec("Complete-case LightGBM (per horizon)", Scc)
            # Cox elastic net on standardised, winsorised inputs
            med = np.nanmedian(XN[tr], axis=0); fill = lambda A: np.where(np.isnan(A), med, A); q1, q99 = np.nanpercentile(XN[tr], [1, 99], axis=0)
            sd = np.nanstd(np.clip(fill(XN[tr]), q1, q99), axis=0) + 1e-9; prep = lambda A: (np.clip(fill(A), q1, q99) - med) / sd
            ss = rng.choice(len(tr), min(60000, len(tr)), replace=False)
            ytr = Surv.from_arrays(etr[ss].astype(bool), Ttr[ss].astype(float))
            try:
                cx = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[1e-3], fit_baseline_model=True, max_iter=2000).fit(prep(XN[tr][ss]), ytr)
                rec("Cox elastic net", np.vstack([np.clip(fn(times), 0, 1) for fn in cx.predict_survival_function(prep(XN[te]))]))
            except Exception as e: print("coxnet failed", e)
            # XGBoost Cox with a Breslow baseline
            bx = xgb.train(dict(objective="survival:cox", **PX), xgb.DMatrix(XN[tr], label=np.where(etr == 1, Ttr, -Ttr).astype(float)), 400)
            r_tr = bx.predict(xgb.DMatrix(XN[tr][ss])); r_te = bx.predict(xgb.DMatrix(XN[te]))
            o = np.argsort(Ttr[ss]); tt_ = Ttr[ss][o]; ee_ = etr[ss][o]; risk_at = np.cumsum(r_tr[o][::-1])[::-1]
            H0 = np.array([np.sum(ee_[tt_ <= j] / risk_at[tt_ <= j]) for j in times]); rec("XGBoost Cox", np.exp(-np.outer(r_te, H0)))
            # XGBoost accelerated failure time (log-logistic)
            da = xgb.DMatrix(XN[tr]); da.set_float_info("label_lower_bound", Ttr.astype(float)); da.set_float_info("label_upper_bound", np.where(etr == 1, Ttr, np.inf).astype(float)); sc = 0.6
            ba = xgb.train(dict(objective="survival:aft", aft_loss_distribution="logistic", aft_loss_distribution_scale=sc, **PX), da, 400)
            mu = np.log(ba.predict(xgb.DMatrix(XN[te]))); rec("XGBoost AFT (log-logistic)", 1 / (1 + np.exp((np.log(times)[None, :] - mu[:, None]) / sc)))
            print(pd.DataFrame(out).query("origin == @Y0")[["model", "origin", "n", "AUC3", "AUC5", "AUC10", "obs5", "pred5", "BScc5", "BScc10"]].round(3).to_string(index=False),
                  f"| {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(out).to_csv(R / "formal_forward_native_metrics.csv", index=False)
        print(pd.DataFrame(out).groupby("model", sort=False)[["AUC3", "AUC5", "AUC10", "BScc5", "BScc10"]].mean().round(3).to_string())

    # ============================ transfer ============================
    if "transfer" in PARTS:
        out = []; us = L.pref.isin([100, 103, 104]).values; ctry = L.pref.map(COUNTRY).fillna("other").values
        TS = {k_: SETS[k_] for k_ in ("Life table (spell age)", "Mechanical anchor", "Own-well history", "Own + antecedent climate", "Full (regional state + network size)")}

        def run(tr, te, tag, label, keep=None):
            rng = np.random.RandomState(SEED + len(te)); i, kf, y = pp_rows(T[tr], ev[tr], rng); Xi = X[tr][i]; res = {}
            for nm, cols in TS.items():
                m = fit_plain(Xi, kf, y, cols, Pa if nm in ("Life table (spell age)", "Mechanical anchor") else P); res[nm] = pred_plain(m, X[te], cols)
                if nm == "Mechanical anchor": ma = m
            res[ARV] = pred_resid(ma, fit_resid(Xi, kf, y, ma, iM, iCLIM), X[te], iM, iCLIM)
            for nm, S in res.items():
                out.append(metrics(S, T[te], ev[te], T[tr], ev[tr], tag, dict(model=nm, origin=label), Cpot[te]))
                if keep is not None:
                    for c_ in pd.unique(keep):
                        mk = keep == c_
                        if mk.sum() >= 300: out.append(metrics(S[mk], T[te][mk], ev[te][mk], T[tr], ev[tr], "external_country", dict(model=nm, origin=c_), Cpot[te][mk]))
            return res

        tr = np.flatnonzero(us); te = np.flatnonzero(~us); t0 = time.time()
        res = run(tr, te, "external_nonUS", "all non-US", keep=ctry[te])
        ex = L.iloc[te][ID].copy(); ex["country"] = ctry[te]; ex["C"] = Cpot[te]
        for nm, key in ((ARV, "ar"), ("Mechanical anchor", "mech"), ("Own + antecedent climate", "plain")): add_S(ex, key, res[nm])
        ex.to_parquet(R / "formal_transfer_nonUS_pred.parquet"); print(f"non-US done | {time.time() - t0:.0f}s", flush=True)
        for reg in ("California", "Texas", "Other USA"):
            t0 = time.time(); run(np.flatnonzero(us & (L.region != reg).values), np.flatnonzero((L.region == reg).values), "leave_region_out", reg); print(reg, f"| {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(out); df.to_csv(R / "formal_transfer_metrics.csv", index=False)
        print(df[["tag", "model", "origin", "n", "AUC3", "AUC5", "AUC10", "obs5", "pred5", "BScc5"]].round(3).to_string(index=False))

    # ============================ snapshot ============================
    if "snapshot" in PARTS:
        rng = np.random.RandomState(SEED)
        S0 = add_mech(pd.read_parquet(C / "snapshot_d010.parquet")); S0 = S0[S0.year >= 2020].reset_index(drop=True)
        Xs = np.column_stack([S0[FE2].astype(np.float32).values, cl.antecedent(S0.w.values, S0.t.values)[ANT_NAMES].values.astype(np.float32)])
        i, kf, y = pp_rows(T, ev, rng); Xi = X[i]
        if FORMAL == "ar": ma = fit_plain(Xi, kf, y, iM, Pa); mr = fit_resid(Xi, kf, y, ma, iM, iCLIM); Sv = pred_resid(ma, mr, Xs, iM, iCLIM)
        else: Sv = pred_plain(fit_plain(Xi, kf, y, iCLIM, P), Xs, iCLIM)                     # free booster on own-well history and antecedent climate
        print("formal model:", FORMAL)
        tau = pd.read_csv(R / "conformal_tau.csv"); tau = tau[tau.alpha == 0.10].set_index("group").tau               # written by 07: pooled and per depth class
        dcl = pd.cut(S0.depth, [-1e9, 5, 15, 30, 60, 1e9], labels=["<5", "5-15", "15-30", "30-60", ">60"]).astype(object)
        tv = np.array([tau.get(f"depth {d}", tau["pooled"]) if isinstance(d, str) else tau["pooled"] for d in dcl], float)
        S0["P_decline_5y"] = Sv[:, 4]; S0["P_decline_10y"] = Sv[:, 9]; S0["LPB90"] = lpb(Sv, tv); S0["LPB90_pooled"] = lpb(Sv, float(tau["pooled"]))
        for j in range(K): S0[f"S{j + 1}"] = Sv[:, j]
        aqn = pd.read_csv(C / "aquifer_attrs.csv", index_col=0); S0["aquifer"] = S0.aq_idx.map(aqn["Aquifer"]); S0["broader"] = S0.aq_idx.map(aqn["Broader"])
        S0[["StnID", "lat", "lon", "year", "region", "pref", "aquifer", "broader", "age", "depth", "b5", "cum_decline", "P_decline_5y", "P_decline_10y", "LPB90", "LPB90_pooled"]
           + [f"S{j + 1}" for j in range(K)]].to_csv(R / "snapshot_forecast_wells.csv", index=False)
        print(f"snapshot wells: {len(S0)} | tau(90%):", tau.round(3).to_dict())
        print("P(still declining after 5 y) quantiles:", S0.P_decline_5y.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
        print("P(still declining after 10 y) quantiles:", S0.P_decline_10y.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
        print("share with P10 > 0.5: %.3f | 90%% bound >= 5 y: %.3f (pooled calibration %.3f) | >= 10 y: %.3f" % ((S0.P_decline_10y > .5).mean(), (S0.LPB90 >= 5).mean(), (S0.LPB90_pooled >= 5).mean(), (S0.LPB90 >= 10).mean()))
        print(S0.groupby("region").agg(n=("StnID", "size"), P5=("P_decline_5y", "mean"), P10=("P_decline_10y", "mean"), lpb5=("LPB90", lambda s: (s >= 5).mean())).round(3).to_string())
        A = S0.dropna(subset=["aquifer"]).groupby("aquifer").agg(n=("StnID", "size"), broader=("broader", "first"), lat=("lat", "mean"), lon=("lon", "mean"), depth=("depth", "median"),
                                                                  rate=("b5", "median"), age=("age", "median"), P5=("P_decline_5y", "mean"), P10=("P_decline_10y", "mean"),
                                                                  lpb5=("LPB90", lambda s: (s >= 5).mean()), n_cert=("LPB90", lambda s: int((s >= 5).sum())))
        A.to_csv(R / "snapshot_forecast_aquifers_all.csv"); A15 = A[A.n >= 15].sort_values("P10", ascending=False); A15.to_csv(R / "snapshot_forecast_aquifers.csv")
        print("\naquifer systems (>= 15 declining wells) with the most persistent predicted decline:\n", A15.head(12).round(3).to_string())
        a = A.sort_values("n_cert", ascending=False); tot = a.n_cert.sum()
        curve = pd.DataFrame({"k": np.arange(1, len(a) + 1), "greedy": a.n_cert.cumsum().values / tot, "largest_first": a.sort_values("n", ascending=False).n_cert.cumsum().values / tot})
        r3 = np.random.RandomState(3); sims = np.array([a.n_cert.values[r3.permutation(len(a))].cumsum() / tot for _ in range(500)])
        curve["random_median"] = np.median(sims, 0); curve["random_lo"] = np.percentile(sims, 2.5, 0); curve["random_hi"] = np.percentile(sims, 97.5, 0)
        curve.to_csv(R / "concentration_curve.csv", index=False)
        print("certified wells in mapped aquifer systems: %d of %d | systems with declining wells: %d | top 10 hold %.1f%%, top 20 hold %.1f%%"
              % (tot, (S0.LPB90 >= 5).sum(), len(a), 100 * curve.greedy[9], 100 * curve.greedy[19]))
    print(f"total {time.time() - T0_:.0f}s")
