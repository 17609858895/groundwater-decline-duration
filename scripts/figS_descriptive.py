# -*- coding: utf-8 -*-
"""Figs S1-S3: sensitivity of durations to the definition; durations by region, decade and depth; do declining wells leave the record?"""
from figkit2 import *
from lifelines import KaplanMeierFitter
sp = pd.read_parquet(C / "spells_d010.parquet"); s0 = sp[sp.left_trunc == 0].copy(); M = np.load(C / "panel_depth.npy"); ab = np.load(C / "panel_absdepth.npy"); s0["dep"] = np.where(ab[s0.w.values], M[s0.w.values, s0.t_on.values], np.nan); s0["reg"] = pd.read_parquet(C / "well_region.parquet").set_index("StnID").region.loc[s0.StnID.values].values
def km(a, T, E, c, l, ls="-"): k = KaplanMeierFitter().fit(T, E); v = k.survival_function_; a.step(v.index, v.iloc[:, 0] * 100, where="post", color=c, lw=1.2, ls=ls, label=l); return k
def fin(a, xm=30): a.set_xlim(0, xm); a.set_ylim(0, 100); sty(a, "Years since onset", "Not reversed (%)", 5, 5)
# S1
s = Sheet(181); a = s.ax(12, 7, 54, 42, "a", 0.8, 3.2)
for t, d, c in (("d005", "0.05", BLUE), ("d010", "0.1", PURPLE), ("d025", "0.25", YELLOW), ("d050", "0.5", RED)): q = pd.read_parquet(C / f"spells_{t}.parquet"); q = q[q.left_trunc == 0]; km(a, q.dur, q.event, c, d + " m yr$^{-1}$")
a.legend(title="Trend threshold", alignment="left"); fin(a)
b5 = np.load(C / "panel_b5.npy"); w, on, en = s0.w.values, s0.t_on.values, s0.t_end.values; col = np.arange(b5.shape[1])[None, :]; B = b5[w]; ins = (col > on[:, None]) & (col <= en[:, None]); fst = lambda Z: np.where((Z & ins).any(1), np.argmax(Z & ins, 1) - on, -1); lo = B < 0.1; tw = lo.copy(); tw[:, :-1] &= lo[:, 1:]; tw[:, -1] = False
a = s.ax(88, 7, 54, 42, "b", 77, 3.2)
for l, f, c in (("Trend $\\leq$ $-$0.1 m yr$^{-1}$ (this study)", np.where(s0.event == 1, s0.dur, -1), PURPLE), ("Trend $\\leq$ 0", fst(B <= 0), BLUE), ("Two years below +0.1 m yr$^{-1}$", fst(tw), YELLOW)): e = f > 0; km(a, np.where(e, f, s0.dur), e, c, l)
a.legend(title="End of a decline", alignment="left"); fin(a)
H = pd.read_csv(R / "sensitivity_threshold_descriptives.csv"); D = pd.read_csv(R / "end_definitions.csv"); a = s.ax(12, 66, 54, 42, "c", 0.8, 62)
for r, c, l in zip(H.itertuples(), (BLUE, PURPLE, YELLOW, RED), ("0.05", "0.1", "0.25", "0.5")): a.plot(range(3), [100 * r.hazard_5_10, 100 * r.hazard_11_20, 100 * r.hazard_21_30], color=c, marker="o", ms=3.6, mec=INK, mew=0.4, lw=1.1, label=l + " m yr$^{-1}$")
a.set_xticks(range(3)); a.set_xticklabels(["5–10", "11–20", "21–30"]); a.set_ylim(0, 24); a.legend(); sty(a, "Years since onset", "Chance of reversal (% yr$^{-1}$)", None, 5)
a = s.ax(88, 66, 54, 42, "d", 77, 62)
for r, c, l in zip(D.itertuples(), (PURPLE, BLUE, YELLOW), ("Trend $\\leq$ $-$0.1 m yr$^{-1}$", "Trend $\\leq$ 0", "Two years below +0.1 m yr$^{-1}$")): a.plot(range(3), [100 * r.hazard_5_10, 100 * r.hazard_11_20, 100 * r.hazard_21_30], color=c, marker="s", ms=3.6, mec=INK, mew=0.4, lw=1.1, label=l)
a.set_xticks(range(3)); a.set_xticklabels(["5–10", "11–20", "21–30"]); a.set_ylim(0, 30); a.legend(); sty(a, "Years since onset", "Chance of ending (% yr$^{-1}$)", None, 5); 
F = pd.read_csv(R / "trend_free_curves.csv"); q = F[(F.what == "open") & (F.group == "all") & (F.set == "training")].groupby(["series", "t"]).value.mean(); a = s.ax(12, 125, 54, 42, "e", 0.8, 121)
for k, c, ls, l in (("observed", PURPLE, "-", "Observed"), ("ar1", BLUE, (0, (3, 1.5)), "Trend-free"), ("rw", YELLOW, (0, (3, 1.5)), "Random walk")): a.plot(q[k].index, q[k] * 100, color=c, lw=1.3, ls=ls, label=l)
a.legend(); fin(a); a = s.ax(88, 125, 54, 42, "f", 77, 121)
for d, c, l in ((s0, PURPLE, "Onset observed (this study)"), (sp, YELLOW, "All, minimum duration")): km(a, d.dur, d.event, c, l)
a.legend(); fin(a); s.save("Fig_S1")
# S2
s = Sheet(181); a = s.ax(12, 7, 54, 42, "a", 0.8, 3.2)
for (l, p, q), c in zip((("<5 m", -1e9, 5), ("5–15 m", 5, 15), ("15–30 m", 15, 30), ("30–60 m", 30, 60), (">60 m", 60, 1e9)), (BLUE, TEAL, YELLOW, PINK, RED)): g = s0[s0.dep.between(p, q, inclusive="left")]; km(a, g.dur, g.event, c, l)
a.legend(title="Depth to water at onset", alignment="left"); fin(a, 40); a = s.ax(88, 7, 54, 42, "b", 77, 3.2)
for r, c in (("California", YELLOW), ("Texas", RED), ("Other USA", TEAL), ("Other countries", PURPLE)): g = s0[s0.reg == r]; km(a, g.dur, g.event, c, r if r != "Other countries" else "Canada, Europe, NZ")
a.legend(); fin(a, 40); a = s.ax(12, 66, 54, 42, "c", 0.8, 62)
for d, c in zip((1960, 1970, 1980, 1990, 2000, 2010), (BLUE, TEAL, GREEN, YELLOW, PINK, RED)): g = s0[s0.year_on // 10 * 10 == d]; km(a, g.dur, g.event, c, f"{d}s")
a.legend(title="Decade of onset", alignment="left", ncol=2); fin(a, 40)
A = pd.read_csv(R / "typology_aquifers.csv"); A = A.merge(pd.read_csv(R / "aquifer_at_risk.csv"), on="aq", how="left"); q = A[(A.n_spells >= 100) & (A.at_risk10 >= 20)].sort_values("S10", ascending=False).head(12); y = np.arange(len(q))[::-1]; a = s.ax(113, 66, 30, 42, "d", 70, 62); a.hlines(y, 0, q.S10 * 100, color=GREY, lw=1.2); a.scatter(q.S10 * 100, y, s=20, c=RED, edgecolors=INK, linewidths=0.4, zorder=3); a.set_yticks(y); a.set_yticklabels(list(q.aquifer)); a.set_xlim(0, 85); a.set_ylim(-0.6, len(q) - 0.4); sty(a, "Not reversed after 10 yr (%)", None, 4); 
bd = [(1, 4), (5, 10), (11, 20), (21, 30)]; g = s0.groupby("w").dur.agg(["sum", "count"]); m = s0.assign(n=s0.w.map(g["count"])); m = m[m.n >= 3].copy(); m["loo"] = (m.w.map(g["sum"]) - m.dur) / (m.n - 1); m["fr"] = pd.qcut(m.loo, 3, labels=False); a = s.ax(12, 125, 54, 42, "e", 0.8, 121); rows = []
for k, c, mk, l, o in zip(range(3), (BLUE, TEAL, RED), "osD", ("Short", "Middle", "Long"), (-0.08, 0, 0.08)):
    d = m[m.fr == k]; ev = np.array([(d.dur.between(p, q) & (d.event == 1)).sum() for p, q in bd]); rk = np.array([sum((d.dur >= x).sum() for x in range(p, q + 1)) for p, q in bd]); h = ev / rk; se = np.sqrt(h * (1 - h) / rk); a.errorbar(np.arange(4) + o, h * 100, yerr=196 * se, color=c, marker=mk, ms=3.6, mec=INK, mew=0.4, lw=1.1, elinewidth=0.7, label=l); rows += [dict(other_declines=l, band=f"{p}-{q}", hazard=x, at_risk=int(r), declines=int((d.dur >= p).sum())) for (p, q), x, r in zip(bd, h, rk)]
pd.DataFrame(rows).to_csv(R / "same_well_hazard.csv", index=False); print(pd.DataFrame(rows).round(3).to_string()); a.set_xticks(range(4)); a.set_xticklabels(["1–4", "5–10", "11–20", "21–30"]); a.set_ylim(0, 48); a.legend(title="Other declines of the same well", alignment="left", ncol=3); sty(a, "Years since onset", "Chance of reversal (% yr$^{-1}$)", None, 5)
F = pd.read_csv(R / "trend_free_curves.csv"); q = F[(F.what == "new decline") & (F.group == "all")].groupby(["set", "series", "t"]).value.mean(); a = s.ax(88, 125, 54, 42, "f", 77, 121)
for st, c, l in (("training", RED, "Training panel"), ("external", BLUE, "External countries")): a.plot(q[st]["observed"].index, q[st]["observed"] * 100, color=c, lw=1.4, label=l); a.plot(q[st]["ar1"].index, q[st]["ar1"] * 100, color=c, lw=1.0, ls=(0, (3, 1.5)))
a.plot([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="Same, trend-free"); a.legend(loc="lower right"); a.set_xlim(0, 15); a.set_ylim(0, 100); sty(a, "Years after the reversal", "New decline (%)", 4, 5)
s.save("Fig_S2")

z = s0.copy(); h = lambda d: [((d.dur == t) & (d.event == 1)).sum() / (d.dur >= t).sum() for t in (10, 11, 12, 13)]; print("yearly chance in years 10-13:", np.round(h(z), 3), "without onsets of 2009:", np.round(h(z[z.year_on != 2009]), 3), "share of 2009 onsets with 11 yr in California", (z[(z.year_on == 2009) & (z.dur == 11) & (z.event == 1)].reg == "California").mean())
