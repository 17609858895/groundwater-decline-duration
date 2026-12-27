# -*- coding: utf-8 -*-
"""
15d_water_year_checks.py
Is the negative coefficient of the year just after the outcome window (lead profile of script 15, year t+4) produced by the
calendar-year climate index?  A calendar year cuts the recharge season in two, so an annual index may describe the conditions
inside the window poorly, and later weather can then carry information about what the index missed.

Same rows and same specification as the main analysis (cross-fitting over calendar years + decade control).  Indices come from
the monthly CRU TS 4.08 table (13b_extract_climate_monthly.py); nothing new is downloaded.

PARTS
  diag      how the indices relate: calendar year vs water year (Oct-Sep), serial correlation by lag
  main      main effect with other definitions of "next year": water year t+1; cold and warm half-year jointly
  wy        lead profile in water years t+1..t+8 (water-year antecedent controls).  Water year t+4 starts in Oct of t+3, so three
            of its months lie inside the window; water years t+5..t+8 lie wholly after it
  quarters  calendar-year tests of t+4..t+8 again, with the quarterly P-PET and P anomalies of the window years added to the
            controls (within-year timing), and with their 5-degree regional means added as well
  half      lead profile in half-years (Oct-Mar, Apr-Sep) from Oct of year t to Sep of t+6
  shift     spread of the estimate for an unrelated water year (whole record shifted by 10-59 years)
  where     mean effect of the cold and of the warm half-years, inside and after the window: overall, with the recovery share of
            neighbouring wells added (after the window only), and by region, precipitation regime, aridity and period
  period    the main effect and the calendar-year tests of t+4 and t+5, split by landmark period and region (not run by default)
Output: results/water_year_checks.csv, water_year_index_diagnostics.csv, water_year_shift_null.csv, water_year_where.csv,
        later_year_by_period_region.csv
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, Seasonal, OWN, ANT_NAMES, PANEL_Y0, CY0
add_mech = import_module("06_forward_and_transfer").add_mech
m15 = import_module("15_causal_wet_year"); oof = m15.oof; shrink = m15.shrink; plr = m15.plr; multi_plr = m15.multi_plr
PC = m15.PC; SEED = m15.SEED; NALL = m15.NALL; JMAX = m15.JMAX
PARTS = os.environ.get("PARTS", "diag,main,wy,quarters,half,shift").split(","); BOX = 5.0; OUT = R / "water_year_checks.csv"

if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    t00 = time.time(); pd.set_option("display.width", 230)
    cl = Climate(); se = Seasonal(cl); L = add_mech(pd.read_parquet(C / "landmarks_d010.parquet")); w = L.w.values; t = L.t.values
    A = cl.antecedent(w, t)
    for c in ANT_NAMES: L[c] = A[c].values
    cal = se.index("cal"); print("calendar-year index rebuilt from monthly data: largest difference from the stored one %.5f" % float(np.nanmax(np.abs(cal - cl.zWB))))
    WY = se.index("wy"); WYP = se.index("wy", "P"); H1 = se.index("h1"); H2 = se.index("h2"); COLD = se.index("cold"); WARM = se.index("warm")
    for j in range(1, JMAX + 1): L[f"z{j}"] = cl.at(cl.zWB, w, t, j); L[f"wy{j}"] = cl.at(WY, w, t, j)
    # water-year antecedent controls: water years t, t-1 and the 3- and 5-year means (water year t ends in Sep of the landmark year)
    WANT = []
    for nm, M in (("wyP", WYP), ("wyWB", WY)):
        lag = [cl.at(M, w, t, -j) for j in range(5)]
        L[f"{nm}_0"] = lag[0]; L[f"{nm}_1"] = lag[1]; L[f"{nm}_m3"] = np.nanmean(lag[:3], axis=0); L[f"{nm}_m5"] = np.nanmean(lag, axis=0); WANT += [f"{nm}_0", f"{nm}_1", f"{nm}_m3", f"{nm}_m5"]
    WANT += ["aridity_index", "P_mean"]
    HK = []                                                                             # half-years in time order: k = 1 is Oct(t)-Mar(t+1)
    for j in range(1, 7):
        L[f"hy{2 * j - 1}"] = cl.at(H1, w, t, j); L[f"hy{2 * j}"] = cl.at(H2, w, t, j); HK += [f"hy{2 * j - 1}", f"hy{2 * j}"]
    L["cold1"] = cl.at(COLD, w, t, 1); L["warm1"] = cl.at(WARM, w, t, 1)
    L["Y3"] = np.where((L.event == 1) & (L["T"] <= 3), 1.0, np.where(L["T"] >= 3, 0.0, np.nan))
    L["adm_end"] = (L.year + L["T"]).groupby(L.pref).transform("max"); L["decade"] = (L.year // 10) * 10
    QN = []; QR = []
    crow = cl.wcell[w]; cc_ = pd.DataFrame({"c": crow, "lat": L.lat.values, "lon": L.lon.values}).groupby("c").mean()
    box = (np.floor(cc_.lat / BOX) * 1000 + np.floor(cc_.lon / BOX)).astype(int); groups = [np.asarray(ix) for ix in box.groupby(box).groups.values()]
    if "where" in PARTS:
        # share of the other declining wells of the region whose decline ended in t+1..t+3 (as in 15c), and grouping variables
        L["box5"] = box.reindex(crow).values
        for nm, key in (("rr2", "blk2"), ("rr5", "box5")):
            g = L[L.Y3.notna()].groupby([key, "year"]).Y3.agg(["sum", "count"]); k_ = pd.MultiIndex.from_arrays([L[key].values, L.year.values])
            sm = g["sum"].reindex(k_).values; n_ = g["count"].reindex(k_).values; own = np.where(L.Y3.notna(), L.Y3.values, 0.0); n_own = L.Y3.notna().values.astype(float)
            L[nm] = np.where(n_ - n_own >= 5, (sm - own) / np.maximum(n_ - n_own, 1), np.nan)
        i0 = (1941 - se.y0) * 12; mc = se.P[:, i0:i0 + 80 * 12].reshape(len(se.P), 80, 12).mean(1); sh = mc[:, [9, 10, 11, 0, 1, 2]].sum(1) / mc.sum(1)
        L["cold_share"] = np.where(se.south, 1 - sh, sh)[crow]                           # share of annual precipitation that falls in the cold half-year
    if "quarters" in PARTS:                                                             # quarterly anomalies of the window years, cell and 5-degree box
        for q in ("q1", "q2", "q3", "q4"):
            MW = se.index(q); MP = se.index(q, "P"); MR = np.full(MW.shape, np.nan, np.float32)
            for ix in groups: MR[ix] = np.nanmean(MW[ix], axis=0)
            for j in (1, 2, 3):
                L[f"{q}wb_{j}"] = cl.at(MW, w, t, j); L[f"{q}p_{j}"] = cl.at(MP, w, t, j); L[f"{q}r_{j}"] = cl.at(MR, w, t, j)
                QN += [f"{q}wb_{j}", f"{q}p_{j}"]; QR += [f"{q}r_{j}"]
    ALL = L[L.z1.notna() & L.zWB_0.notna() & (L.Cpot >= 3)]
    ALL = (ALL.sample(NALL, random_state=SEED) if len(ALL) > NALL else ALL).reset_index(drop=True)          # same rows as script 15
    S = ALL[ALL.Y3.notna()].reset_index(drop=True); Pf = S[S[f"z{JMAX}"].notna()].reset_index(drop=True)
    XC = OWN + ANT_NAMES + ["lat", "lon", "decade"]; XW = OWN + WANT + ["lat", "lon", "decade"]
    reg = lambda: lgb.LGBMRegressor(**PC); clf = lambda: lgb.LGBMClassifier(**PC)
    print(f"main sample {len(S)} rows | lead-profile sample {len(Pf)} rows, landmark years {Pf.year.min()}-{Pf.year.max()} | rows south of the equator {float((S.lat < 0).mean()):.4f}", flush=True)

    def resid(F, col, xcols, fo, proba=False):
        X = F[xcols].astype(np.float32).values; v = F[col].values.astype(float); assert np.isfinite(v).all(), col
        m, a = shrink(v, oof(clf if proba else reg, X, v, fo, proba=proba), fo); return v - m, a

    def est(F, dcol, xcols):
        fo = list(GroupKFold(5).split(F, groups=F.year.values)); Dt, aD = resid(F, dcol, xcols, fo); Yt, _ = resid(F, "Y3", xcols, fo, proba=True)
        th, se_b, se_y, n = plr(Dt, Yt, F.blk2.values, F.year.values); s = max(se_b, se_y)
        return dict(effect=th, se=s, ci_lo=th - 1.96 * s, ci_hi=th + 1.96 * s, n=n, shrink_weight_treatment=aD, base_rate=float(F.Y3.mean())), Yt

    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    rows = [r for r in rows if r["part"] not in PARTS]

    def add(part, treatment, lead, controls, position, r):
        rows.append(dict(part=part, treatment=treatment, lead=lead, controls=controls, position=position, **r)); pd.DataFrame(rows).to_csv(OUT, index=False)
        print("  %-8s %-34s lead %-4s %+.4f (%+.4f to %+.4f)  n %d  [%.0fs]" % (part, treatment, lead, r["effect"], r["ci_lo"], r["ci_hi"], r["n"], time.time() - t00), flush=True)

    # ---------- how the indices relate ----------
    if "diag" in PARTS:
        d = dict(corr_calendar_vs_water_year_t1=float(np.corrcoef(S.z1, S.wy1)[0, 1]), corr_cold_vs_warm_t1=float(np.corrcoef(S.cold1, S.warm1)[0, 1]),
                 corr_calendar_t1_vs_cold_t1=float(np.corrcoef(S.z1, S.cold1)[0, 1]), corr_calendar_t1_vs_warm_t1=float(np.corrcoef(S.z1, S.warm1)[0, 1]))
        for k in range(1, 8):
            d[f"serial_corr_calendar_lag{k}"] = float(np.mean([np.corrcoef(Pf[f"z{j}"], Pf[f"z{j + k}"])[0, 1] for j in range(1, JMAX + 1 - k)]))
            d[f"serial_corr_water_year_lag{k}"] = float(np.mean([np.corrcoef(Pf[f"wy{j}"], Pf[f"wy{j + k}"])[0, 1] for j in range(1, JMAX + 1 - k)]))
        pd.Series(d).to_csv(R / "water_year_index_diagnostics.csv"); print("index diagnostics:", {k: round(v, 3) for k, v in d.items()}, flush=True)

    # ---------- main effect with other definitions of the treatment year ----------
    if "main" in PARTS:
        r, _ = est(S, "wy1", XW); add("main", "water year t+1 (Oct t - Sep t+1)", "1", "own history + water-year antecedents + decade", "inside", r)
        r, _ = est(S, "z1", XW); add("main", "calendar year t+1", "1", "own history + water-year antecedents + decade", "inside", r)
        fo = list(GroupKFold(5).split(S, groups=S.year.values)); Yt, _ = resid(S, "Y3", XW, fo, proba=True)
        Dc, _ = resid(S, "cold1", XW, fo); Dw, _ = resid(S, "warm1", XW, fo); th, s2 = multi_plr(np.column_stack([Dc, Dw]), Yt, [S.blk2.values, S.year.values])
        for i, nm in enumerate(("cold half-year of t+1 (joint)", "warm half-year of t+1 (joint)")):
            add("main", nm, "1", "own history + water-year antecedents + decade", "inside", dict(effect=th[i], se=s2[i], ci_lo=th[i] - 1.96 * s2[i], ci_hi=th[i] + 1.96 * s2[i], n=len(S), shrink_weight_treatment=np.nan, base_rate=float(S.Y3.mean())))

    # ---------- half-years by depth to water ----------
    if "season" in PARTS:
        fo = list(GroupKFold(5).split(S, groups=S.year.values)); Yt, _ = resid(S, "Y3", XW, fo, proba=True); Dc, _ = resid(S, "cold1", XW, fo); Dw, _ = resid(S, "warm1", XW, fo); out = []
        dcl = pd.cut(S.depth, [-1e9, 5, 15, 30, 60, 1e9], labels=["<5 m", "5-15 m", "15-30 m", "30-60 m", ">60 m"])
        for lab, m in [("all", np.ones(len(S), bool))] + [(str(k), (dcl == k).values) for k in dcl.cat.categories] + [("<15 m", (S.depth < 15).values), (">30 m", (S.depth > 30).values)]:
            th, s2 = multi_plr(np.column_stack([Dc[m], Dw[m]]), Yt[m], [S.blk2.values[m], S.year.values[m]]); out += [dict(depth=lab, half_year=h, effect=th[i], ci_lo=th[i] - 1.96 * s2[i], ci_hi=th[i] + 1.96 * s2[i], n=int(m.sum()), base_rate=float(S.Y3[m].mean())) for i, h in enumerate(("October-March", "April-September"))]
        out = pd.DataFrame(out); out.to_csv(R / "wet_half_year_by_depth.csv", index=False); print(out.round(3).to_string())

    # ---------- lead profile in water years ----------
    YT = {}
    if "wy" in PARTS or "shift" in PARTS:
        for j in range(1, JMAX + 1):
            if "wy" not in PARTS and j not in (5, 6): continue
            r, YT[j] = est(Pf, f"wy{j}", XW + [f"wy{i}" for i in range(1, j)])
            add("wy", f"water year t+{j}", str(j), "water-year antecedents + earlier water years", "inside" if j <= 3 else "3 of 12 months inside" if j == 4 else "after", r)

    # ---------- calendar-year tests of the later years with the timing inside the window added to the controls ----------
    if "quarters" in PARTS:
        for j in range(4, JMAX + 1):
            prev = [f"z{i}" for i in range(1, j)]
            r, _ = est(Pf, f"z{j}", XC + prev + QN); add("quarters", f"calendar year t+{j}", str(j), "earlier years + quarterly P-PET and P of t+1..t+3", "after", r)
            r, _ = est(Pf, f"z{j}", XC + prev + QN + QR); add("quarters", f"calendar year t+{j}", str(j), "earlier years + quarterly P-PET and P of t+1..t+3 + regional quarterly P-PET", "after", r)

    # ---------- lead profile in half-years ----------
    if "half" in PARTS:
        lab = lambda k: ("Oct %s - Mar %s" if k % 2 else "Apr %s - Sep %s") % (("t+%d" % ((k + 1) // 2 - 1)).replace("t+0", "t") if k % 2 else "t+%d" % (k // 2), "t+%d" % ((k + 1) // 2))
        for k in range(1, 13):
            r, _ = est(Pf, f"hy{k}", XW + [f"hy{i}" for i in range(1, k)])
            add("half", lab(k), str(k), "water-year antecedents + earlier half-years", "inside" if k <= 6 else "3 of 6 months inside" if k == 7 else "after", r)

    # ---------- where the later half-years carry an association: season, region, precipitation regime, period ----------
    if "where" in PARTS:
        def res2(dcol, xcols):
            fo = list(GroupKFold(5).split(Pf, groups=Pf.year.values)); Dt, _ = resid(Pf, dcol, xcols, fo); Yt, _ = resid(Pf, "Y3", xcols, fo, proba=True); return Dt, Yt

        def avg(pairs, mask=None):
            """mean of several PLR estimates on the same rows, with a clustered SE from the summed influence functions."""
            m = np.ones(len(Pf), bool) if mask is None else mask; th = []; inf = np.zeros(int(m.sum()))
            for Dt, Yt in pairs:
                d, y = Dt[m], Yt[m]; den = (d ** 2).sum(); b = (d * y).sum() / den; th.append(b); inf += d * (y - b * d) / den / len(pairs)
            ses = []
            for g in (Pf.blk2.values, Pf.year.values):
                c = pd.Series(inf).groupby(g[m]).sum().values; ses.append(float(np.sqrt(len(c) / max(len(c) - 1, 1) * (c ** 2).sum())))
            e = float(np.mean(th)); s = max(ses); return dict(effect=e, se=s, ci_lo=e - 1.96 * s, ci_hi=e + 1.96 * s, n=int(m.sum()))

        RS = {}; RN = {}
        for k in range(1, 13):
            RS[k] = res2(f"hy{k}", XW + [f"hy{i}" for i in range(1, k)])
            if k >= 7: RN[k] = res2(f"hy{k}", XW + [f"hy{i}" for i in range(1, k)] + ["rr2", "rr5"])
            print("  residuals for half-year %d [%.0fs]" % (k, time.time() - t00), flush=True)
        SETS = {"cold half-years inside the window (Oct t - Mar t+3)": (1, 3, 5), "warm half-years inside the window (Apr t+1 - Sep t+3)": (2, 4, 6),
                "cold half-years after the window (Oct t+4 - Mar t+6)": (9, 11), "cold half-years after the window, incl. Oct t+3 - Mar t+4": (7, 9, 11),
                "warm half-years after the window (Apr t+4 - Sep t+6)": (8, 10, 12)}
        Pf["period"] = pd.cut(Pf.year, [1900, 1979, 1999, 2030], labels=["1950-1979", "1980-1999", "2000-2014"]).astype(str)
        Pf["regime"] = pd.cut(Pf.cold_share, [-1, 0.4, 0.6, 2], labels=["cold half-year < 40% of precipitation", "40-60%", "> 60%"]).astype(str)
        Pf["arid"] = pd.cut(Pf.aridity_index, [0, .2, .5, .65, 99], labels=["arid", "semi-arid", "dry sub-humid", "humid"]).astype(str)
        wr = []
        for nm, ks in SETS.items():
            wr.append(dict(set=nm, controls="earlier half-years", group="all", level="all", **avg([RS[k] for k in ks])))
            if min(ks) >= 7: wr.append(dict(set=nm, controls="earlier half-years + neighbours' recovery share", group="all", level="all", **avg([RN[k] for k in ks])))
            for gcol in ("region", "regime", "arid", "period"):
                for lev in sorted(pd.unique(Pf[gcol].dropna())):
                    mk = (Pf[gcol] == lev).values
                    if mk.sum() >= 5000 and lev != "nan": wr.append(dict(set=nm, controls="earlier half-years", group=gcol, level=lev, **avg([RS[k] for k in ks], mk)))
        WR = pd.DataFrame(wr); WR.to_csv(R / "water_year_where.csv", index=False); print(WR.round(4).to_string(index=False), flush=True)

    # ---------- the main effect and the calendar-year tests of t+4 and t+5, by period and region ----------
    if "period" in PARTS:
        def pair(F, dcol, xcols):
            fo = list(GroupKFold(5).split(F, groups=F.year.values)); Dt, _ = resid(F, dcol, xcols, fo); Yt, _ = resid(F, "Y3", xcols, fo, proba=True); return Dt, Yt

        def one(F, pr, mask):
            d, y = pr[0][mask], pr[1][mask]; den = (d ** 2).sum(); b = float((d * y).sum() / den); inf = d * (y - b * d) / den; ses = []
            for g in (F.blk2.values[mask], F.year.values[mask]):
                c = pd.Series(inf).groupby(g).sum().values; ses.append(float(np.sqrt(len(c) / max(len(c) - 1, 1) * (c ** 2).sum())))
            s = max(ses); return dict(effect=b, se=s, ci_lo=b - 1.96 * s, ci_hi=b + 1.96 * s, n=int(mask.sum()), years=int(len(np.unique(F.year.values[mask]))), base_rate=float(F.Y3.values[mask].mean()))

        per = lambda F: pd.cut(F.year, [1900, 1979, 1999, 2030], labels=["1950-1979", "1980-1999", "2000 and later"]).astype(str).values
        jobs = [("main effect: calendar year t+1", S, pair(S, "z1", XC)), ("calendar year t+4, given t+1..t+3", Pf, pair(Pf, "z4", XC + ["z1", "z2", "z3"])),
                ("calendar year t+5, given t+1..t+4", Pf, pair(Pf, "z5", XC + ["z1", "z2", "z3", "z4"]))]
        pr_ = []; cy = []
        for nm, F, prs in jobs:
            p_ = per(F); rg = F.region.astype(str).values; ca = rg == "California"; tx = rg == "Texas"; late = p_ == "2000 and later"
            # contribution of each landmark year to the pooled estimate: sum over its rows of D~ Y~, divided by the pooled sum of D~^2
            num = pd.DataFrame({"year": F.year.values, "region": rg, "c": prs[0] * prs[1] / (prs[0] ** 2).sum()})
            g = num.pivot_table(index="year", columns="region", values="c", aggfunc="sum").fillna(0.0); g["all"] = g.sum(1); g["n"] = num.groupby("year").size(); g.insert(0, "estimate", nm); cy.append(g.reset_index())
            masks = [("all", np.ones(len(F), bool))] + [(f"landmark years {l}", p_ == l) for l in ("1950-1979", "1980-1999", "2000 and later")] + [(f"region: {l}", rg == l) for l in pd.unique(rg)] \
                + [("landmark years before 2000", ~late), ("without California", ~ca), ("without California and Texas", ~ca & ~tx),
                   ("California and Texas, 2000 and later", (ca | tx) & late), ("everything else", ~((ca | tx) & late))]
            for lab_, mk in masks: pr_.append(dict(estimate=nm, subset=lab_, **one(F, prs, mk)))
            print("  %s done [%.0fs]" % (nm, time.time() - t00), flush=True)
        PR = pd.DataFrame(pr_); PR.to_csv(R / "later_year_by_period_region.csv", index=False); print(PR.round(4).to_string(index=False), flush=True)
        CY = pd.concat(cy, ignore_index=True); CY.to_csv(R / "later_year_contribution_by_landmark_year.csv", index=False)
        for nm, g in CY.groupby("estimate", sort=False):
            print(nm, "| landmark years with the largest negative and positive contributions (percentage points):")
            print((100 * g.set_index("year").drop(columns=["estimate", "n"])).round(2).sort_values("all").iloc[np.r_[0:8, -4:0]].to_string(), flush=True)

    # ---------- spread of the estimate for an unrelated water year ----------
    if "shift" in PARTS:
        crow = cl.wcell[Pf.w.values]; base = Pf.t.values + (PANEL_Y0 - CY0); null = []
        for j in (5, 6):
            for k in list(range(10, 60)) + [0]:
                D = WY[crow, (base + j + k) % cl.nY].astype(float); ok = np.isfinite(D); Dt = np.where(ok, D - np.nanmean(D), 0.0)
                th, se_b, se_y, n = plr(Dt, YT[j], Pf.blk2.values, Pf.year.values, ok); null.append(dict(lead=j, shift=k, effect=th, se=max(se_b, se_y)))
        N = pd.DataFrame(null); N.to_csv(R / "water_year_shift_null.csv", index=False); q = N[N["shift"] > 0].effect
        print("unrelated water years (n = %d): mean %+.4f, SD %.4f, 2.5-97.5%% %+.4f to %+.4f | observed (treatment not residualised): lead 5 %+.4f, lead 6 %+.4f"
              % (len(q), q.mean(), q.std(), q.quantile(.025), q.quantile(.975), N[(N.lead == 5) & (N["shift"] == 0)].effect.iloc[0], N[(N.lead == 6) & (N["shift"] == 0)].effect.iloc[0]))
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(f"total {time.time() - t00:.0f}s")
