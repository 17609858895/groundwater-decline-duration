# -*- coding: utf-8 -*-
"""
15_causal_wet_year.py
Does a wet year end a groundwater decline, and for which wells does it not?

  unit       landmark = a well-year inside a decline spell (year t)
  treatment  D = water-balance anomaly (P - PET, SD units, CRU TS 4.08) of the NEXT year t+1
  outcome    Y_h = 1{the 5-yr trend flips to rising within h years after t},  h = 3 (main), 1, 2 and 5 (sensitivity)
  controls   own-well history at t, antecedent climate at t, climate type, location, and a time control that depends on SPEC
Identification: next year's weather anomaly is taken as exogenous given location, climate type, the decade and what was known at t.

Specifications (SPEC)
  yfdecade  cross-fitting over calendar years + decade as a control                       (main)
  yearfold  cross-fitting over calendar years, no time control
  decade    cross-fitting over spatial blocks + decade
  year      cross-fitting over spatial blocks + calendar year
Cross-fitting over calendar years keeps the nuisance models from learning the climate field of the year they predict from wells
elsewhere.  The decade control removes slow drift shared by climate and recovery rates; without it weather of ANY year, including
years after the outcome window, picks up that drift (see 15b_placebo_diagnostics.py).

Sample rules
  * a row enters only if its data source was still reporting h years later (administrative end of each source), so that no row is
    "complete" merely because it recovered before the source stopped;
  * a row whose record ends exactly at t+h without recovery is a known non-recovery (Y_h = 0);
  * rows lost before t+h for other reasons are handled three ways: complete cases (main), inverse-probability-of-censoring weights,
    and a variant that counts every lost row as not recovered (the effect on recoveries that were actually observed; it lowers the
    base rate and therefore the absolute effect).  The outcome within 1 yr needs no follow-up and uses every row.
Estimators (LightGBM nuisances, out-of-fold predictions linearly shrunk towards the mean with a weight chosen on the other folds)
  PLR-DML   theta = sum(D~ Y~) / sum(D~^2)            (effect of +1 SD on the probability of recovery)
  AIPW      doubly-robust effect of a wet year (D >= 1 vs not)
Checks: predictability of the treatment from the controls; placebo treatments (anomaly of year t+5 given years t+1..t+4; the same
cell's anomaly from a random other year); lead profile of the anomalies of years t+1..t+8, each given the weather of the earlier
years; dose-response by g-computation;
pre-specified subgroups; R-learner CATE with sorted-group effects (GATES).  Standard errors clustered by spatial block and by year.
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
add_mech = import_module("06_forward_and_transfer").add_mech
SEED = 20261204; NT = int(os.environ.get("NT", 6)); NALL = int(os.environ.get("NALL", 600000)); JMAX = 8
SPECS = {"yfdecade": ("year", "decade", "_yfdecade"), "yearfold": ("year", None, "_yearfold"), "decade": ("block", "decade", "_decade"), "year": ("block", "year", "")}
SPEC = os.environ.get("SPEC", "yfdecade"); FOLD, TIME, SFX = SPECS[SPEC]
FULL = int(os.environ.get("FULL", 1 if SPEC == "yfdecade" else 0))        # censoring weights, bound and lead profile
PC = dict(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
          n_jobs=NT, random_state=SEED, verbose=-1)


def cluster_se(psi, g, denom):
    s = pd.Series(psi).groupby(np.asarray(g)).sum().values
    G = len(s); return float(np.sqrt(G / (G - 1) * (s ** 2).sum()) / denom)


def oof(make, X, y, folds, proba=False, w=None):
    out = np.full(len(y), np.nan)
    for tr, te in folds:
        m = make().fit(X[tr], y[tr], sample_weight=None if w is None else w[tr])
        out[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    return out


def shrink(y, p, folds, w=None):
    """linear shrinkage of out-of-fold predictions towards the mean; the weight for a fold is chosen on the other folds."""
    w = np.ones(len(y)) if w is None else w; out = np.empty(len(y)); al = []
    for _, te in folds:
        o = np.ones(len(y), bool); o[te] = False; mu = np.average(y[o], weights=w[o])
        a = float(np.clip((w[o] * (y[o] - mu) * (p[o] - mu)).sum() / max((w[o] * (p[o] - mu) ** 2).sum(), 1e-12), 0, 1))
        out[te] = mu + a * (p[te] - mu); al.append(a)
    return out, float(np.mean(al))


def plr(Dt, Yt, blk, year, mask=None, w=None):
    w = np.ones(len(Dt)) if w is None else w
    if mask is not None: Dt, Yt, blk, year, w = Dt[mask], Yt[mask], blk[mask], year[mask], w[mask]
    den = (w * Dt ** 2).sum(); th = (w * Dt * Yt).sum() / den; psi = w * Dt * (Yt - th * Dt)
    return th, cluster_se(psi, blk, den), cluster_se(psi, year, den), len(Dt)


def multi_plr(Dt, Yt, clusters):
    """several treatments at once: OLS of the outcome residual on the treatment residuals, cluster-robust sandwich (largest of the clusterings)."""
    B = Dt.T @ Dt; th = np.linalg.solve(B, Dt.T @ Yt); e = Yt - Dt @ th; Bi = np.linalg.inv(B); ses = []
    for g in clusters:
        S = pd.DataFrame(Dt * e[:, None]).groupby(np.asarray(g)).sum().values; G = len(S)
        ses.append(np.sqrt(np.diag(Bi @ (G / (G - 1) * S.T @ S) @ Bi)))
    return th, np.max(ses, axis=0)


if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score, r2_score
    t00 = time.time(); pd.set_option("display.width", 230)
    cl = Climate(); L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet"))
    w = L.w.values; t = L.t.values
    A = cl.antecedent(w, t)
    for c in ANT_NAMES: L[c] = A[c].values
    for j in range(1, JMAX + 1): L[f"z{j}"] = cl.at(cl.zWB, w, t, j)
    L["D"] = L.z1; L["D_P"] = cl.at(cl.zP, w, t, 1)
    for h in (1, 2, 3, 5): L[f"Y{h}"] = np.where((L.event == 1) & (L["T"] <= h), 1.0, np.where(L["T"] >= h, 0.0, np.nan))
    L["Y3c"] = ((L.event == 1) & (L["T"] <= 3)).astype(float)                      # lost rows counted as "not recovered"
    L["adm_end"] = (L.year + L["T"]).groupby(L.pref).transform("max")              # last year in which the source still reported
    L["decade"] = (L.year // 10) * 10
    print("administrative end of each data source:", L.groupby("pref").adm_end.first().astype(int).to_dict())
    base = L.D.notna() & L.zWB_0.notna()
    print(f"rows with climate {int(base.sum())} | record goes on for 3 yr: {int((base & (L.Cpot >= 3)).sum())}")
    ALL = L[base & (L.Cpot >= 3)]                                                    # the record goes on for 3 yr, whether or not the decline ended
    ALL = (ALL.sample(NALL, random_state=SEED) if len(ALL) > NALL else ALL).reset_index(drop=True)
    cc = ALL.Y3.notna().values; S = ALL[cc].reset_index(drop=True)                 # complete cases for the 3-yr outcome
    XN = OWN + ANT_NAMES + ["lat", "lon"] + ([TIME] if TIME else [])
    design = lambda F, extra=(): F[XN + list(extra)].astype(np.float32).values
    folds_of = lambda F, X: list(GroupKFold(5).split(X, groups=F.year.values if FOLD == "year" else F.blk2.values))
    reg = lambda: lgb.LGBMRegressor(**PC); clf = lambda: lgb.LGBMClassifier(**PC)

    def est(F, dcol, ycol, extra=(), wt=None):
        """cross-fitted residuals and the PLR estimate for one treatment / outcome pair on frame F."""
        X = design(F, extra); fo = folds_of(F, X); D = F[dcol].values.astype(float); Y = F[ycol].values.astype(float)
        pD = oof(reg, X, D, fo, w=wt); mD, aD = shrink(D, pD, fo, wt); pY = oof(clf, X, Y, fo, proba=True, w=wt); mY, aY = shrink(Y, pY, fo, wt)
        th, se_b, se_y, n = plr(D - mD, Y - mY, F.blk2.values, F.year.values, w=wt)
        return dict(effect=th, se_block=se_b, se_year=se_y, n=n, base_rate=float(np.average(Y, weights=wt))), dict(D=D, Y=Y, X=X, fo=fo, pD=pD, mD=mD, mY=mY, aD=aD, aY=aY)

    X = design(S); D = S.D.values.astype(float); W = (D >= 1).astype(int); blk = S.blk2.values; year = S.year.values
    print(f"SPEC {SPEC}: folds over {FOLD}, time control {TIME} | all rows {len(ALL)}, complete for 3 yr {len(S)} ({cc.mean():.3f}), {S.w.nunique()} wells, "
          f"{len(np.unique(blk))} blocks, years {year.min()}-{year.max()} | wet-year share {W.mean():.3f} | recovery within 1/2/3 yr: {S.Y1.mean():.3f}/{S.Y2.mean():.3f}/{S.Y3.mean():.3f}", flush=True)
    res = []
    add = lambda outcome, estimator, d: res.append(dict(outcome=outcome, estimator=estimator, **d))
    naive = lambda d, y: dict(effect=float(np.polyfit(d, y, 1)[0]), se_block=np.nan, se_year=np.nan, n=len(y), base_rate=float(y.mean()))
    # ---------- main: recovery within 3 yr ----------
    r3, n3 = est(S, "D", "Y3"); folds = n3["fo"]; Y = n3["Y"]; Dt = D - n3["mD"]; Yt = {3: Y - n3["mY"]}
    add("recovery within 3 yr", "PLR-DML, +1 SD", r3); add("recovery within 3 yr", "naive slope, +1 SD", naive(D, Y))
    pW = oof(clf, X, W, folds, proba=True); eW = np.clip(shrink(W.astype(float), pW, folds)[0], 0.02, 0.98)
    diag = dict(R2_treatment_from_controls=r2_score(D, n3["mD"]), R2_treatment_unshrunk=r2_score(D, n3["pD"]), shrink_weight_treatment=n3["aD"], shrink_weight_outcome=n3["aY"],
                AUC_outcome_from_controls=roc_auc_score(Y, n3["mY"]), AUC_wet_from_controls=roc_auc_score(W, pW),
                propensity_q01=float(np.quantile(eW, .01)), propensity_q50=float(np.quantile(eW, .5)), propensity_q99=float(np.quantile(eW, .99)),
                share_trimmed=float(((eW <= 0.02) | (eW >= 0.98)).mean()), n=len(S), n_all=len(ALL), share_complete_3yr=float(cc.mean()), corr_D_Dlag=float(np.corrcoef(D, S.zWB_0)[0, 1]))
    print("treatment diagnostics:", {k: round(v, 3) for k, v in diag.items()}, flush=True)
    XW = np.column_stack([X, W]); mu1 = np.full(len(Y), np.nan); mu0 = mu1.copy()
    for tr, te in folds:
        m = clf().fit(XW[tr], Y[tr]); mu1[te] = m.predict_proba(np.column_stack([X[te], np.ones(len(te))]))[:, 1]; mu0[te] = m.predict_proba(np.column_stack([X[te], np.zeros(len(te))]))[:, 1]
    sc = mu1 - mu0 + W * (Y - mu1) / eW - (1 - W) * (Y - mu0) / (1 - eW); ate = sc.mean()
    add("recovery within 3 yr", "AIPW, wet year (>= +1 SD) vs not", dict(effect=ate, se_block=cluster_se(sc - ate, blk, len(Y)), se_year=cluster_se(sc - ate, year, len(Y)), n=len(Y), base_rate=Y.mean()))
    add("recovery within 3 yr", "naive difference, wet year vs not", dict(effect=Y[W == 1].mean() - Y[W == 0].mean(), se_block=np.nan, se_year=np.nan, n=len(Y), base_rate=Y.mean()))
    print(pd.DataFrame(res).round(4).to_string(index=False), f"[{time.time() - t00:.0f}s]", flush=True)
    # ---------- other horizons ----------
    Y2 = S.Y2.values; Yt[2] = Y2 - shrink(Y2, oof(clf, X, Y2, folds, proba=True), folds)[0]
    th, se_b, se_y, n = plr(Dt, Yt[2], blk, year); add("recovery within 2 yr", "PLR-DML, +1 SD", dict(effect=th, se_block=se_b, se_year=se_y, n=n, base_rate=Y2.mean())); add("recovery within 2 yr", "naive slope, +1 SD", naive(D, Y2))
    r1, _ = est(ALL, "D", "Y1"); add("recovery within 1 yr", "PLR-DML, +1 SD (every row, no follow-up needed)", r1)
    S5 = ALL[ALL.Cpot >= 5].reset_index(drop=True); S5["Y5"] = ((S5.event == 1) & (S5["T"] <= 5)).astype(float); r5, _ = est(S5, "D", "Y5")
    add("recovery within 5 yr", "PLR-DML, +1 SD", r5); add("recovery within 5 yr", "naive slope, +1 SD", naive(S5.D.values.astype(float), S5.Y5.values))
    DP = S.D_P.values.astype(float); DPt = DP - shrink(DP, oof(reg, X, DP, folds), folds)[0]; th, se_b, se_y, n = plr(DPt, Yt[3], blk, year)
    add("recovery within 3 yr", "PLR-DML, precipitation anomaly +1 SD", dict(effect=th, se_block=se_b, se_year=se_y, n=n, base_rate=Y.mean()))
    print(pd.DataFrame(res).tail(6).round(4).to_string(index=False), f"[{time.time() - t00:.0f}s]", flush=True)
    # ---------- placebos (h = 3) ----------
    Pb = S[S.z5.notna()].reset_index(drop=True); rp, npb = est(Pb, "z5", "Y3", extra=["z1", "z2", "z3", "z4"])
    add("recovery within 3 yr", "placebo: anomaly of year t+5 (after the outcome window)", rp); diag["R2_placebo_treatment_from_controls"] = r2_score(npb["D"], npb["mD"])
    rng = np.random.RandomState(SEED); perm_year = rng.randint(0, cl.nY, len(S)); Dr = cl.zWB[cl.wcell[S.w.values], perm_year].astype(float); okr = np.isfinite(Dr); Dr = np.where(okr, Dr, 0.0)
    Drt = Dr - shrink(Dr, oof(reg, X, Dr, folds), folds)[0]; th, se_b, se_y, n = plr(Drt, Yt[3], blk, year, okr)
    add("recovery within 3 yr", "placebo: same cell, anomaly of a random other year", dict(effect=th, se_block=se_b, se_year=se_y, n=n, base_rate=Y.mean()))
    print(pd.DataFrame(res).tail(2).round(4).to_string(index=False), f"[{time.time() - t00:.0f}s]", flush=True)
    if FULL and cc.mean() < 1:
        # ---------- rows lost before t+3: bound and inverse-probability-of-censoring weights ----------
        rb, _ = est(ALL, "D", "Y3c"); add("recovery within 3 yr", "PLR-DML, rows lost before t+3 counted as not recovered", rb)
        XA = design(ALL); Ta = ALL["T"].values; ea = ALL.event.values; parts = []
        for m in (1, 2):                                                           # hazard of leaving the record at lead m, among rows still followed and not recovered at m
            at = np.flatnonzero((Ta >= m) & ~((ea == 1) & (Ta == m)))
            Xm = np.column_stack([XA[at], ALL.z1.values[at], ALL.z2.values[at] if m >= 2 else np.full(len(at), np.nan), np.full(len(at), m), ALL.year.values[at] + m]).astype(np.float32)
            parts.append((at, Xm, ((ea[at] == 0) & (Ta[at] == m)).astype(int)))
        ix = np.concatenate([p[0] for p in parts]); XX = np.vstack([p[1] for p in parts]); lost = np.concatenate([p[2] for p in parts])
        lam = oof(clf, XX, lost, list(GroupKFold(5).split(XX, groups=ALL.blk2.values[ix])), proba=True)
        Gc = np.ones(len(ALL)); np.multiply.at(Gc, ix[lost == 0], 1 - lam[lost == 0]); wc = (1 / np.clip(Gc, 0.2, 1))[cc]
        diag.update(censor_model_AUC=roc_auc_score(lost, lam), ipcw_weight_q50=float(np.quantile(wc, .5)), ipcw_weight_q99=float(np.quantile(wc, .99)), ipcw_weight_max=float(wc.max()))
        rw, _ = est(S, "D", "Y3", wt=wc); add("recovery within 3 yr", "PLR-DML, inverse-probability-of-censoring weights", rw)
        print(pd.DataFrame(res).tail(2).round(4).to_string(index=False), f"[{time.time() - t00:.0f}s]", flush=True)
    if FULL:
        # ---------- lead profile: the anomaly of each year t+1 ... t+8, given the weather of all earlier years ----------
        # years t+1..t+3 lie inside the outcome window; years t+4..t+8 cannot have caused the outcome and serve as falsification tests
        Pf = S[S[f"z{JMAX}"].notna()].reset_index(drop=True); prof = []
        for j in range(1, JMAX + 1):
            rj, nj = est(Pf, f"z{j}", "Y3", extra=[f"z{i}" for i in range(1, j)]); se = max(rj["se_block"], rj["se_year"])
            prof.append(dict(lead=j, effect=rj["effect"], se=se, ci_lo=rj["effect"] - 1.96 * se, ci_hi=rj["effect"] + 1.96 * se, n=rj["n"], in_outcome_window=j <= 3,
                             R2_treatment_from_controls=r2_score(nj["D"], nj["mD"])))
            print("  lead %d  %+.4f (%+.4f to %+.4f)  [%.0fs]" % (j, rj["effect"], prof[-1]["ci_lo"], prof[-1]["ci_hi"], time.time() - t00), flush=True)
        prof = pd.DataFrame(prof); prof.to_csv(R / f"causal{SFX}_lead_profile.csv", index=False)
        print("lead profile (effect of the anomaly of year t+j on recovery within 3 yr, given earlier years):"); print(prof.round(4).to_string(index=False), flush=True)
    RES = pd.DataFrame(res); RES["ci_lo"] = RES.effect - 1.96 * RES[["se_block", "se_year"]].max(1); RES["ci_hi"] = RES.effect + 1.96 * RES[["se_block", "se_year"]].max(1)
    RES.to_csv(R / f"causal{SFX}_effects.csv", index=False); pd.Series(diag).to_csv(R / f"causal{SFX}_treatment_diagnostics.csv")
    print("\n", RES.round(4).to_string(index=False), flush=True)
    # ---------- dose-response by g-computation (cross-fitted outcome model with D as an input) ----------
    grid = np.array([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2.0]); G = np.zeros((len(S), len(grid)))
    XD = np.column_stack([X, D])
    for tr, te in folds:
        m = clf().fit(XD[tr], Y[tr])
        for j, d in enumerate(grid): G[te, j] = m.predict_proba(np.column_stack([X[te], np.full(len(te), d)]))[:, 1]
    bm = pd.DataFrame(G).groupby(blk).mean().values; bn = pd.Series(1, index=blk).groupby(level=0).sum().values
    boots = np.array([np.average(bm[ix_], axis=0, weights=bn[ix_]) for ix_ in (rng.randint(0, len(bm), len(bm)) for _ in range(400))])
    dose = pd.DataFrame({"anomaly_SD": grid, "p_recover_3yr": G.mean(0), "lo": np.percentile(boots, 2.5, 0), "hi": np.percentile(boots, 97.5, 0)})
    obs = S.groupby(pd.cut(S.D, [-9, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 9])).Y3.agg(["mean", "size"]).reset_index(drop=True)
    dose["observed_raw"] = obs["mean"].values; dose["n_raw"] = obs["size"].values
    dose.to_csv(R / f"causal{SFX}_dose_response.csv", index=False); print("\ndose-response:\n", dose.round(3).to_string(index=False), flush=True)
    # ---------- pre-specified subgroups ----------
    S["depth class"] = pd.cut(S.depth, [-1e9, 5, 15, 30, 60, 1e9], labels=["<5 m", "5-15 m", "15-30 m", "30-60 m", ">60 m"])
    S["spell age"] = pd.cut(S.age, [-1, 2, 5, 10, 100], labels=["0-2 yr", "3-5 yr", "6-10 yr", ">10 yr"])
    S["aridity"] = pd.cut(S.aridity_index, [0, .2, .5, .65, 99], labels=["arid", "semi-arid", "dry sub-humid", "humid"])
    S["antecedent 5 yr"] = pd.cut(S.zWB_m5, [-9, -0.5, 0.5, 9], labels=["dry", "normal", "wet"])
    S["decline rate"] = pd.cut(S.b5, [-9, 0.1, 0.25, 0.5, 1, 99], labels=["<0.1", "0.1-0.25", "0.25-0.5", "0.5-1", ">1 m/yr"])
    sub = []
    for g in ("depth class", "spell age", "aridity", "antecedent 5 yr", "decline rate", "region"):
        for lev in pd.unique(S[g].dropna()):
            mk = (S[g] == lev).values
            if mk.sum() < 3000: continue
            th, se_b, se_y, n = plr(Dt, Yt[3], blk, year, mk); se = max(se_b, se_y)
            sub.append(dict(group=g, level=str(lev), effect=th, se=se, ci_lo=th - 1.96 * se, ci_hi=th + 1.96 * se, n=n, base_rate=Y[mk].mean(), relative=th / Y[mk].mean()))
    SUB = pd.DataFrame(sub); SUB.to_csv(R / f"causal{SFX}_subgroups.csv", index=False); print("\nsubgroup effects of +1 SD (recovery within 3 yr):\n", SUB.round(4).to_string(index=False), flush=True)
    # depth x spell-age grid
    grid2 = []
    for dl in S["depth class"].cat.categories:
        for al in S["spell age"].cat.categories:
            mk = ((S["depth class"] == dl) & (S["spell age"] == al)).values
            if mk.sum() >= 1500:
                th, se_b, se_y, n = plr(Dt, Yt[3], blk, year, mk); grid2.append(dict(depth=dl, age=al, effect=th, se=max(se_b, se_y), n=n, base_rate=Y[mk].mean()))
    pd.DataFrame(grid2).to_csv(R / f"causal{SFX}_depth_x_age.csv", index=False)
    # ---------- R-learner CATE and sorted-group effects ----------
    ZN = ["depth", "age", "cum_decline", "b5", "vol", "rel_pos", "own_fR", "n_prev_rec", "zWB_m5", "zWB_0", "aridity_index", "P_mean", "lat", "lon"]
    Z = S[ZN].astype(np.float32).values; keep = np.abs(Dt) > 0.05
    tau = np.full(len(S), np.nan)
    PR = {**PC, "n_estimators": 150, "num_leaves": 15, "min_child_samples": 1000, "reg_lambda": 20.0}
    for tr, te in folds:
        trk = tr[keep[tr]]
        m = lgb.LGBMRegressor(**PR).fit(Z[trk], np.clip(Yt[3][trk] / Dt[trk], -20, 20), sample_weight=Dt[trk] ** 2); tau[te] = m.predict(Z[te])
    S["tau"] = tau; q = pd.qcut(tau, 5, labels=False, duplicates="drop"); gates = []
    for g in np.unique(q):
        mk = q == g; th, se_b, se_y, n = plr(Dt, Yt[3], blk, year, mk); se = max(se_b, se_y)
        gates.append(dict(quintile=int(g) + 1, predicted_cate=float(tau[mk].mean()), effect=th, ci_lo=th - 1.96 * se, ci_hi=th + 1.96 * se, n=n, base_rate=Y[mk].mean(),
                          depth_median=float(S.depth[mk].median()), age_median=float(S.age[mk].median()), aridity_median=float(S.aridity_index[mk].median())))
    GT = pd.DataFrame(gates); GT.to_csv(R / f"causal{SFX}_gates.csv", index=False); print("\nsorted-group effects (quintiles of predicted CATE):\n", GT.round(4).to_string(index=False))
    S[["StnID", "lat", "lon", "year", "depth", "age", "aridity_index", "region", "D", "Y3", "tau"]].assign(Dt=Dt, Yt=Yt[3], e=eW).to_parquet(R / f"causal{SFX}_rows.parquet")
    print(f"total {time.time() - t00:.0f}s")
