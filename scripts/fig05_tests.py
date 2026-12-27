# -*- coding: utf-8 -*-
"""Fig. 5: forecasts in later years and in countries without training wells."""
from figkit2 import *
F = pd.read_csv(R / "formal_forward_metrics.csv"); T = pd.read_csv(R / "formal_transfer_metrics.csv"); X = pd.read_csv(R / "external_forecast.csv"); V = pd.read_csv(R / "external_coverage.csv"); CS = pd.read_csv(R / "conformal_spatial.csv"); CF = pd.read_csv(R / "conformal_forward.csv")
LIFE, ANCH, OWNM, TIDE, REAL, FULL, ARV = "Life table (spell age)", "Mechanical anchor", "Own-well history", "Own + antecedent climate", "Own + climate + realised future climate", "Full (regional state + network size)", "Anchor offset + shrunken residual, own + climate"
s = Sheet(176); SE = [(LIFE, "Elapsed time only", MAUVE, "v", "-"), (ANCH, "Window arithmetic", YELLOW, "s", "-"), (TIDE, "TIDE", PURPLE, "D", "-"), (REAL, "TIDE with later weather", BLUE, "^", (0, (3, 1.5)))]; h_ = []
for j, h in enumerate((3, 5, 10)):
    a = s.ax(12 + 47.5 * j, 11, 38, 34, "abc"[j], 0.8 + 47.5 * j, 8.2)
    for m, l, c, k, ls in SE:
        d = F[F.model == m].sort_values("origin").dropna(subset=[f"AUC{h}"]); q, = a.plot(d.origin, d[f"AUC{h}"], color=c, ls=ls, lw=1.2, marker=k, ms=3.8, mec=INK if ls == "-" else c, mew=0.4 if ls == "-" else 0.8, mfc=c if ls == "-" else "white", label=l); h_ += [q] if j == 0 else []
    a.set_ylim(0.43, 0.88); a.set_xlim(1983, 2014); a.set_xticks([1985, 1995, 2005]); sty(a, "Forecast year", f"AUC, {h} yr ahead", None, 5)
s.fig.legend(handles=h_, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0))
# d: external countries
D = X[(X.h == 5)].copy(); D["nm"] = D.region.map(lambda r: "All external wells" if r == "all" else CN.get(r, r)); D = pd.concat([D[D.region == "all"], D[D.region != "all"].sort_values("n", ascending=False)]); y = np.arange(len(D))[::-1]
ad = s.ax(29, 62, 41, 46, "d", 0.8, 57.5); 
for r, yy in zip(D.itertuples(), y): ad.plot([r.anchor_lo, r.anchor_hi], [yy - 0.17] * 2, color=INK, lw=0.6); ad.plot([r.tide_lo, r.tide_hi], [yy + 0.17] * 2, color=INK, lw=0.6); ad.text(1.03, yy, f"{r.n:,}", transform=ad.get_yaxis_transform(), va="center")
ad.scatter(D.auc_anchor, y - 0.17, s=17, c=YELLOW, marker="s", edgecolors=INK, linewidths=0.4, zorder=3); ad.scatter(D.auc_tide, y + 0.17, s=17, c=PURPLE, marker="D", edgecolors=INK, linewidths=0.4, zorder=3); ad.set_yticks(y); ad.set_yticklabels(D.nm); ad.set_ylim(-0.6, len(D) - 0.4); ad.axhline(len(D) - 1.5, color=MUTED, lw=0.5, ls=":"); ad.text(1.03, len(D) - 0.3, "n", transform=ad.get_yaxis_transform(), va="bottom"); sty(ad, "AUC, 5 yr ahead", None, 5)
# e: predicted against observed share
ae = s.ax(98, 62, 44, 46, "e", 84, 57.5); q = D[D.region != "all"]; o = F[F.model == TIDE]; ae.plot([0, 100], [0, 100], color=MUTED, lw=0.5, ls=":"); ae.scatter(o.obs5 * 100, o.pred5 * 100, s=20, c=PURPLE, marker="D", edgecolors=INK, linewidths=0.4, label="Forecast years", zorder=3); ae.scatter(q.observed * 100, q.pred_tide * 100, s=6 + np.sqrt(q.n) * 0.35, c=BLUE, edgecolors=INK, linewidths=0.4, label="External countries", zorder=3)
for r in q.itertuples():
    if r.region in ("IND", "TWN", "PRT"): ae.annotate(r.nm, (r.observed * 100, r.pred_tide * 100), xytext={"IND": (6, -10), "TWN": (-6, 6), "PRT": (-35, -2.5)}[r.region], textcoords="offset points")
ae.set_xlim(8, 100); ae.set_ylim(8, 100); ae.legend(loc="upper left", handletextpad=0.1); sty(ae, "Observed share (%)", "Predicted share (%)", 5, 5)
# f: regions held out
af = s.ax(27, 128, 63, 38, "f", 0.8, 118.5); L = T[T.tag == "leave_region_out"]; RG = ["California", "Texas", "Other USA"]; MO = [(ANCH, "Window\narithmetic"), (OWNM, "Without\nclimate"), (FULL, "+ other\nwells"), (ARV, "Anchored\nvariant"), (TIDE, "TIDE")]
M = np.array([[L[(L.origin == r) & (L.model == m)][f"AUC{h}"].iloc[0] for m, _ in MO] for h in (5, 10) for r in RG]); heat(af, M, SEQ_PUR, 0.5, 0.9, "{:.2f}", [m[1] for m in MO], [f"{r}, {h} yr" for h in (5, 10) for r in RG], size=8); af.xaxis.tick_top(); af.axhline(2.5, color="white", lw=3)
for i in range(6): af.add_patch(Rectangle((np.argmax(M[i]) - 0.47, i - 0.45), 0.94, 0.90, fill=False, ec=INK, lw=0.8, zorder=6))
# g: coverage of the 90% bound
ag = s.ax(112, 128, 32, 38, "g", 95, 118.5); BY = "conformal by depth class"; c0 = CS[(CS.method == BY) & np.isclose(CS.alpha, 0.1)]; c1 = CF[(CF.method == BY) & np.isclose(CF.alpha, 0.1)]; c2 = V[(V.model == "tide") & np.isclose(V.nominal, 0.9) & (V.region != "all")]; c3 = V[(V.model == "tide") & np.isclose(V.nominal, 0.9) & (V.region == "all")]; rs = np.random.RandomState(1)
for i, (v, c, m, big) in enumerate(((c0.coverage, TEAL, "o", c0.coverage.mean()), (c1.coverage, PURPLE, "D", c1.coverage.mean()), (c2.coverage, BLUE, "o", c3.coverage.iloc[0]))): ag.scatter(np.full(len(v), i) + rs.uniform(-0.16, 0.16, len(v)), v * 100, s=16, c=c, marker=m, edgecolors=INK, linewidths=0.4, zorder=3, alpha=0.9)
CB = pd.read_csv(R / "coverage_by_bound.csv"); CB = CB[(CB.model == "TIDE") & (CB.part == "all")].set_index(["design", "bound"]).covered * 100
for i, d_ in enumerate(("new places", "later years", "external countries")): ag.plot([i - 0.30, i + 0.30], [CB[d_, "all"]] * 2, color=INK, lw=1.2, zorder=4, label="All bounds" if i == 0 else None); ag.scatter([i], [CB[d_, ">=5"]], s=30, c="white", marker="s", edgecolors=INK, linewidths=0.9, zorder=5, label="Bounds of $\\geq$5 yr" if i == 0 else None); print(d_, CB[d_].round(1).to_dict())
ag.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), handlelength=1.2)
ag.axhline(90, color=RED, lw=0.9, ls=(0, (3, 2))); ag.set_xticks(range(3)); ag.set_xticklabels(["New\nplaces", "Later\nyears", "External\ncountries"]); ag.set_xlim(-0.5, 2.5); sty(ag, None, "Declines that outlast\nthe 90% bound (%)", None, 5)
s.save("Fig_05")
