# -*- coding: utf-8 -*-
"""Fig. 2: where declines outlast ordinary fluctuation, and how often the lost level returns."""
from figkit2 import *
T = pd.read_csv(R / "typology_cells.csv"); A = pd.read_csv(R / "typology_aquifers.csv"); H = pd.read_csv(R / "lockin_hazard_by_age_band.csv"); G = pd.read_csv(R / "after_reversal.csv"); K = pd.read_csv(R / "after_reversal_curves.csv")
from scipy.stats import spearmanr
s = Sheet(180); T["u"] = T.rate.rank(pct=True); T["v"] = T.S10.rank(pct=True); T = T.sort_values("n_wells", ascending=False); col = bivar(T.u.values, T.v.values); size = 3.0 + 0.42 * np.sqrt(T.n_wells.values)
am = s.ax(6, 3, 102, 55, "a", 0.8, 3.2); ext = (-126, -66, 23.4, 50.2); basemap(am, ext, lw=0.35); am.scatter(T.lon, T.lat, s=size, c=col, edgecolors=INK, linewidths=0.3, zorder=4)
am.set_aspect("auto"); am.set_xlim(ext[0], ext[1]); am.set_ylim(ext[2], ext[3])
for j, (n, z) in enumerate((("Southern California", (-121.5, -114.2, 32.2, 37.1)), ("Western Europe", (-5.6, 11.5, 42.0, 52.8)))):
    a = s.ax(110.5, 6.4 + 27.6 * j, 34.5, 23.0); basemap(a, z, lw=0.4); q = T.lon.between(z[0], z[1]).values & T.lat.between(z[2], z[3]).values; a.scatter(T.lon[q], T.lat[q], s=size[q] * 1.6, c=col[q], edgecolors=INK, linewidths=0.35, zorder=4); frame(a); a.set_title(n, pad=2); a.set_aspect("auto"); a.set_xlim(z[0], z[1]); a.set_ylim(z[2], z[3])
am.add_patch(Rectangle((-121.5, 32.2), 7.3, 4.9, fill=False, ec=MUTED, lw=0.6, zorder=5))
lg = s.ax(16.5, 42.5, 11, 11); g = np.linspace(0, 1, 40); U, V = np.meshgrid(g, g); lg.imshow(bivar(U, V), origin="lower", extent=(0, 1, 0, 1), aspect="auto"); lg.set_xticks([]); lg.set_yticks([]); frame(lg, INK); s.text(22, 55.6, "Rate"); s.text(29, 48, "Persis-\ntence", ha="left")
# b: rate against persistence, aquifer systems
ab = s.ax(12, 73, 50, 38, "b", 0.8, 68); d = A[A.rate.between(-0.5, 1.0)]; ab.scatter(d.rate, d.S10 * 100, s=4 + 0.35 * np.sqrt(d.n_wells) * 2.2, c=bivar(A.rate.rank(pct=True)[d.index].values, A.S10.rank(pct=True)[d.index].values), edgecolors=INK, linewidths=0.3)
ab.axvline(0.1, color=MUTED, lw=0.5, ls="--"); ab.axhline(A.S10.median() * 100, color=MUTED, lw=0.5, ls=":"); ab.set_xlim(-0.52, 1.02); ab.set_ylim(-2, 82); sty(ab, "Rate of deepening, 2000–2022 (m yr$^{-1}$)", "Declines not reversed\nafter 10 yr (%)", 5, 5)
ab.text(0.5, 1.03, f"$\\rho$ = {spearmanr(A.rate, A.S10)[0]:.2f}, {len(A)} aquifer systems", transform=ab.transAxes, ha="center", va="bottom")
# c: open declines relative to series without a trend, by depth
F = pd.read_csv(R / "trend_free_curves.csv"); q = F[(F.set == "training") & (F.what == "open") & F.series.isin(["observed", "ar1"])].groupby(["group", "series", "t"]).value.mean().unstack("series"); q["ratio"] = q.observed / q.ar1
ac = s.ax(82, 73, 44, 38, "c", 69, 68); L5 = ["<5 m", "5-15 m", "15-30 m", "30-60 m", ">60 m"]; ac.axhline(1, color=INK, lw=0.6, ls=":")
for l, c in zip(L5, (BLUE, TEAL, YELLOW, PINK, RED)): v = q.loc[l].ratio; v = v[(v.index >= 1) & (v.index <= 20)]; ac.plot(v.index, v, color=c, lw=1.5); print(l, v.loc[[5, 10, 15, 20]].round(2).to_dict())
ends = {"<5 m": 1.07, "5-15 m": 2.0, "15-30 m": 3.45, "30-60 m": 5.9, ">60 m": 7.6}
for l, c in zip(L5, (BLUE, TEAL, YELLOW, PINK, RED)): ac.plot([20.6, 22.0], [ends[l]] * 2, color=c, lw=2.2, clip_on=False); ac.text(22.6, ends[l], l.replace("-", "–"), va="center", ha="left")
ac.text(20.6, 10.4, "Depth to water", ha="left", va="center"); ac.set_yscale("log", base=2); ac.set_yticks([1, 2, 4, 8]); ac.set_yticklabels(["1", "2", "4", "8"]); ac.minorticks_off(); ac.set_xlim(0, 20.5); ac.set_ylim(0.7, 9.5); sty(ac, "Years since onset", "Declines not reversed,\nobserved / trend-free", None); ac.set_xticks([0, 5, 10, 15, 20])
# d: return of the lost level
ad = s.ax(12, 129, 50, 40, "d", 0.8, 124); z = F[(F.set == "training") & (F.what == "restored") & F.series.isin(["observed", "ar1"])].groupby(["group", "series", "t"]).value.mean()
for l, c, n in (("<5 yr", BLUE, "Lasted <5 yr"), ("5-9 yr", YELLOW, "5–9 yr"), (">=10 yr", RED, "$\\geq$10 yr")): v = z.loc[l, "observed"]; u = z.loc[l, "ar1"]; ad.plot(v.index, v * 100, color=c, lw=1.5, label=n); ad.plot(u.index, u * 100, color=c, lw=1.0, ls=(0, (3, 1.5))); print(l, "restored", v.loc[[0, 5, 10]].round(3).tolist(), "trend-free", u.loc[[0, 5, 10]].round(3).tolist())
ad.plot([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="Trend-free"); ad.set_xlim(0, 15); ad.set_ylim(0, 122); ad.set_yticks([0, 25, 50, 75, 100]); ad.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.04)); sty(ad, "Years after the reversal", "Initial level regained (%)", 4)
# e: the most monitored aquifer systems against series without a trend
E = pd.read_csv(R / "persistence_excess_aquifers.csv").sort_values("n_obs", ascending=False).head(12).sort_values("ratio"); y = np.arange(len(E)); ae = s.ax(104, 129, 38, 40, "e", 69, 124); ae.hlines(y, E.S10_free * 100, E.S10_obs * 100, color=GREY, lw=1.3); ae.scatter(E.S10_free * 100, y, s=18, c="white", edgecolors=INK, linewidths=0.7, zorder=3, label="Trend-free"); ae.scatter(E.S10_obs * 100, y, s=20, c=RED, edgecolors=INK, linewidths=0.5, zorder=4, label="Observed"); print(E[["aquifer", "n_obs", "S10_obs", "S10_free", "ratio"]].round(2).to_string())
SHORT = {"Santa Maria Basin and Nipomo Valley": "Santa Maria Basin"}; ae.set_yticks(y); ae.set_yticklabels([SHORT.get(n, n) for n in E.aquifer]); ae.set_xlim(-2, 66); ae.set_ylim(-0.6, len(E) - 0.4); ae.legend(loc="lower right", handletextpad=0.1); sty(ae, "Not reversed after 10 yr (%)", None, 4)
s.save("Fig_02")
