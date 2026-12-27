# -*- coding: utf-8 -*-
"""Fig. 6: which of the current declines are least likely to end soon."""
from figkit2 import *
W = pd.read_csv(R / "snapshot_forecast_wells.csv"); Z = pd.read_csv(R / "outlook_sensitivity_wells.csv"); A = pd.read_csv(R / "snapshot_forecast_aquifers.csv"); Z = pd.read_csv(R / "outlook_wells_sites.csv"); G = pd.read_csv(R / "outlook_aquifers_falling_sites.csv")
s = Sheet(178); NO = plt.Normalize(0, 80); W = W.sort_values("P_decline_10y"); ce = (W.LPB90 >= 5) & (W.b5 > 0)
def pts(a, k, ring=False): sc = a.scatter(W.lon, W.lat, s=k, c=W.P_decline_10y * 100, cmap=HEAT, norm=NO, linewidths=0, zorder=4, rasterized=True); [a.scatter(W.lon[ce], W.lat[ce], s=k * 1.7, facecolors="none", edgecolors="#8A5A58", linewidths=0.16, alpha=0.8, zorder=5, rasterized=True) if ring else None]; return sc
am = s.ax(6, 3, 102, 55, "a", 0.8, 3.2); ext = (-126, -66, 23.4, 50.2); basemap(am, ext, lw=0.35); sc = pts(am, 1.3); am.set_aspect("auto"); am.set_xlim(ext[0], ext[1]); am.set_ylim(ext[2], ext[3])
for j, (n, z) in enumerate((("Southern California", (-119.6, -116.3, 32.4, 34.7)), ("High Plains", (-105.0, -96.6, 31.6, 37.6)))):
    a = s.ax(110.5, 6.4 + 27.6 * j, 34.5, 23.0); basemap(a, z, lw=0.4); pts(a, 2.2, True); frame(a); a.set_title(n, pad=2); a.set_aspect("auto"); a.set_xlim(z[0], z[1]); a.set_ylim(z[2], z[3]); am.add_patch(Rectangle((z[0], z[2]), z[1] - z[0], z[3] - z[2], fill=False, ec=MUTED, lw=0.6, zorder=6))
cbar(s, sc, 12, 48.2, 30, 2.1, "P(not reversed in 10 yr) (%)", [0, 40, 80])
# b: wells with a long bound by region and model form, still falling or levelled off
ab = s.ax(26, 70, 36, 39, "b", 0.8, 64.5); RG = [("All wells", None), ("California", "California"), ("Texas", "Texas"), ("Other USA", "Other USA"), ("Canada, Europe,\nNew Zealand", "Other countries")]; y = np.arange(5)[::-1]
for yy, (l, r) in zip(y, RG):
    d = Z if r is None else Z[Z.region == r]
    for o, col, c in ((0.19, "LPB90", PURPLE), (-0.19, "LPB90_ar", BLUE)): L = d[col] >= 5; p, q = 100 * (L & d.falling).mean(), 100 * L.mean(); ab.barh(yy + o, p, 0.36, color=c, ec=INK, lw=0.5); ab.barh(yy + o, q - p, 0.36, left=p, color=tuple(0.35 * np.array(to_rgb(c)) + 0.65), ec=INK, lw=0.5); ab.text(q + 0.6, yy + o, f"{q:.0f}", va="center"); print(l.replace("\n", " "), col, len(d), "falling", round(p, 1), "all", round(q, 1))
ab.set_yticks(y); ab.set_yticklabels([r[0] for r in RG]); ab.set_xlim(0, 30); ab.set_ylim(-0.6, 4.6); sty(ab, "Wells with a bound of $\\geq$5 yr (%)", None, 4); ab.legend(handles=[Rectangle((0, 0), 1, 1, fc=PURPLE, ec=INK, lw=0.5, label="TIDE"), Rectangle((0, 0), 1, 1, fc=BLUE, ec=INK, lw=0.5, label="Anchored variant")], loc="lower center", bbox_to_anchor=(0.30, 1.0), ncol=2)
# c: concentration of the sites that are still falling
ac = s.ax(81, 70, 63, 39, "c", 67, 64.5); rs = np.random.RandomState(3); kk = np.arange(1, len(G) + 1); sim = np.array([G.t.values[rs.permutation(len(G))].cumsum() / G.t.sum() for _ in range(1000)]) * 100
ac.fill_between(kk, np.percentile(sim, 2.5, 0), np.percentile(sim, 97.5, 0), color=GREY, alpha=0.6, lw=0, label="Random order"); ac.plot(kk, G.sort_values("sites", ascending=False).t.cumsum() / G.t.sum() * 100, color=TEAL, lw=1.2, label="By number of declining sites")
for c_, c, l, ls in (("t", PURPLE, "By number with a bound of $\\geq$5 yr", "-"), ("a", BLUE, "Same, anchored variant", (0, (3, 1.5)))): v = G[c_].sort_values(ascending=False).cumsum().values / G[c_].sum() * 100; ac.plot(kk, v, color=c, lw=1.4, ls=ls, label=l); print(c_, "top10", round(v[9], 1), "random", round(np.percentile(sim[:, 9], 97.5), 1)); ac.scatter([10], [v[9]], s=20, c=c, edgecolors=INK, linewidths=0.4, zorder=5)
ac.set_xlim(0, 80); ac.set_ylim(0, 102); ac.legend(loc="lower right", bbox_to_anchor=(1.02, 0.03)); sty(ac, "Number of aquifer systems", "Share of such sites (%)", 5, 5)
# d: leading systems
SHORT = {"Santa Maria Basin and Nipomo Valley": "Santa Maria Basin"}; ad = s.ax(43, 125, 40, 42, "d", 0.8, 119); q = G.sort_values("t", ascending=False).head(12); y = np.arange(len(q))[::-1]; ad.hlines(y, np.minimum(q.t, q.a), np.maximum(q.t, q.a), color=GREY, lw=1.2); ad.scatter(q.a, y, s=18, c=BLUE, edgecolors=INK, linewidths=0.4, zorder=3); ad.scatter(q.t, y, s=18, c=PURPLE, marker="D", edgecolors=INK, linewidths=0.4, zorder=4); ad.set_yticks(y); ad.set_yticklabels([SHORT.get(n, n) for n in q.aquifer]); ad.set_xscale("log"); ad.set_xlim(1.6, 420); ad.set_xticks([3, 10, 30, 100, 300]); ad.set_xticklabels(["3", "10", "30", "100", "300"]); ad.minorticks_off(); ad.set_ylim(-0.6, len(q) - 0.4); ad.set_xlabel("Falling sites with a bound of $\\geq$5 yr")
for yy, n in zip(y, q.sites): ad.text(1.04, yy, f"{n:,.0f}", transform=ad.get_yaxis_transform(), va="center")
ad.text(1.0, len(q) - 0.25, "in decline", transform=ad.get_yaxis_transform(), va="bottom", ha="center"); print(q.to_string())
# e: rate against outlook
from scipy.stats import spearmanr
ae = s.ax(110, 132, 34, 35, "e", 97, 119); A = A.merge(W.groupby("aquifer").age.median().rename("old"), left_on="aquifer", right_index=True); print("rho with elapsed time", round(spearmanr(A.old, A.P10)[0], 2)); d = A[A.rate <= 0.85].sort_values("old"); print("systems beyond the axis", int((A.rate > 0.85).sum()), "at or below zero", int((A.rate <= 0).sum())); ae.axvline(0, color=MUTED, lw=0.5, ls=":"); se = ae.scatter(d.rate, d.P10 * 100, s=5 + 0.9 * np.sqrt(d.n), c=d.old, cmap=SEQ_RED, vmin=1, vmax=15, edgecolors=INK, linewidths=0.4); cbar(s, se, 112, 120.5, 30, 2.1, "Median elapsed time (yr)", [1, 5, 10, 15]); ae.set_xlim(-0.06, 0.86); ae.set_ylim(0, 85)
ae.text(0.98, 0.98, f"$\\rho$ = {spearmanr(A.rate, A.P10)[0]:.2f}\n{len(A)} systems".replace("-", "\u2212"), transform=ae.transAxes, va="top", ha="right"); sty(ae, "Latest 5-yr trend (m yr$^{-1}$)", "Mean P(not reversed\nin 10 yr) (%)", 5, 5)
s.save("Fig_06")
