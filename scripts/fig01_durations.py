# -*- coding: utf-8 -*-
"""Fig. 1: where the declines are, how a decline is defined, how long declines last."""
from figkit2 import *
D = pd.read_csv(R / "cells_S5.csv"); X = pd.read_csv(R / "external_durations.csv"); XD = pd.read_csv(R / "external_durations_by_depth.csv"); H = pd.read_csv(R / "hazard_by_spell_age.csv"); kt = pd.read_csv(R / "km_curve_training.csv"); ke = pd.read_csv(R / "km_curve_external.csv")
s = Sheet(168); NORM = plt.Normalize(15, 75)
# a: world map with three enlarged regions
pts = lambda ax, k, e: [ax.scatter(d.lon, d.lat, s=k * np.sqrt(d.spells) * 0.1 + k * 0.6, c=d.S5 * 100, cmap=HEAT, norm=NORM, marker=m, linewidths=0.18, edgecolors=INK, zorder=4) for m, d in (("o", D[(D.set == "training")]), ("s", D[D.set == "external"]))]
am = s.ax(1, 3, 107, 52, "a", 0.8, 3.2); basemap(am, (-168, 180, -56, 76), states=False); sc = pts(am, 0.9, 0)[0]
Z = [("Western and central USA", (-125, -80.5, 25.2, 49.6)), ("India", (62.0, 101.0, 6.6, 33.4))]
for j, (n, z) in enumerate(Z):
    a = s.ax(110.5, 6.4 + 27.6 * j, 34.5, 23.0); basemap(a, z, lw=0.3); pts(a, 2.0, 0); frame(a); a.set_title(n, pad=2); am.add_patch(Rectangle((z[0], z[2]), z[1] - z[0], z[3] - z[2], fill=False, ec=MUTED, lw=0.5, zorder=5))
    a.set_aspect("auto"); a.set_xlim(z[0], z[1]); a.set_ylim(z[2], z[3])
cbar(s, sc, 8, 48.0, 31, 2.1, "Not reversed after 5 yr (%)", [20, 40, 60])
am.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=INK, mew=0.6, label="Training panel"), Line2D([], [], marker="s", ls="", ms=3.4, mfc="white", mec=INK, mew=0.6, label="External countries")], loc="lower left", bbox_to_anchor=(0.385, -0.065))
# b: definition on a real hydrograph
e = pd.read_csv(R / "example_wells.csv").iloc[EX := 0]; M = np.load(C / "panel_depth.npy")[int(e.w)]; b5 = np.load(C / "panel_b5.npy")[int(e.w)]; yr = np.arange(1940, 2023)
ab = s.ax(11, 69, 78, 34, "b", 0.8, 65); ok = ~np.isnan(M); a0, a1 = e.year_on - 12, min(e.year_end + 14, 2022)
ab.axvspan(e.year_on, e.year_end, color=RED, alpha=0.25, lw=0); ab.plot(yr[ok], M[ok], color=MUTED, lw=0.8, marker="o", ms=2.6, mfc="white", mec=MUTED, mew=0.6, zorder=3)
for t, c in ((int(e.year_on), RED), (int(e.year_end), BLUE)):
    w = np.arange(t - 4, t + 1); q = np.polyfit(w[~np.isnan(M[w - 1940])], M[w - 1940][~np.isnan(M[w - 1940])], 1); ab.plot(w, np.polyval(q, w), color=c, lw=2.2, zorder=5, solid_capstyle="round")
ab.set_xlim(a0, a1); lo, hi = np.nanmin(M[(yr >= a0) & (yr <= a1)]), np.nanmax(M[(yr >= a0) & (yr <= a1)]); ab.set_ylim(hi + 0.10 * (hi - lo), lo - 0.34 * (hi - lo)); sty(ab, "Year", "Depth to water (m)", 6, 5)
ab.text((e.year_on + e.year_end) / 2, lo - 0.26 * (hi - lo), f"decline, {int(e.dur)} yr", ha="center", va="center"); ab.annotate("5-yr trend reaches\n+0.1 m yr$^{-1}$", xy=(e.year_on, np.interp(e.year_on, yr[ok], M[ok])), xytext=(a0 + 0.5, lo + 0.86 * (hi - lo)), ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkB=2))
ab.annotate("5-yr trend reaches\n$-$0.1 m yr$^{-1}$", xy=(e.year_end, np.interp(e.year_end, yr[ok], M[ok])), xytext=(a1 - 0.3, lo - 0.12 * (hi - lo)), ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkB=2))
# c: survival curves, with series that have no trend
TF = pd.read_csv(R / "trend_free_curves.csv"); TF = TF[(TF.what == "open")].groupby(["set", "series", "group", "t"])[["value", "hazard"]].mean().reset_index(); tf = lambda st, g="all": TF[(TF.set == st) & (TF.series == "ar1") & (TF.group == g)]
ac = s.ax(103, 69, 41, 34, "c", 93, 65)
for k, c, l, st in ((kt, RED, "Training panel", "training"), (ke, BLUE, "External countries", "external")): ac.step(k.iloc[:, 0], k.iloc[:, 1], where="post", color=c, lw=1.4, label=l); q = tf(st); ac.plot(q.t, q.value, color=c, lw=1.1, ls=(0, (3, 1.5)))
ac.plot([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="Same, trend-free"); ac.axhline(0.5, color=MUTED, lw=0.5, ls=":"); ac.set_xlim(0, 30); ac.set_ylim(0, 1.0); ac.legend(loc="upper right"); sty(ac, "Years since onset", "Not reversed (%)", 4, 5); ac.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
# d: yearly chance of reversal
ad = s.ax(11, 119, 38, 38, "d", 0.8, 115); h = H[H.age <= 30]; se = np.sqrt(h.hazard * (1 - h.hazard) / h.at_risk) * 100; v = h.hazard * 100
ad.axvspan(0.4, 4.5, color=YELLOW, alpha=0.35, lw=0); ad.fill_between(h.age, v - 1.96 * se, v + 1.96 * se, color=RED, alpha=0.35, lw=0); ad.plot(h.age, v, color=RED, lw=1.0, marker="o", ms=2.7, mec=INK, mew=0.4); q = tf("training"); q = q[q.t.between(4, 30)]; ad.plot(q.t, q.hazard * 100, color=RED, lw=1.1, ls=(0, (3, 1.5))); ad.text(19.5, 17.2, "trend-free", ha="left", va="center"); ad.text(5.4, 5.6, "observed", ha="left", va="center")
ad.text(2.4, 1.0, "window", rotation=90, ha="center", va="bottom"); ad.set_xlim(0, 31); ad.set_ylim(0, 29); sty(ad, "Years since onset", "Chance of reversal (% yr$^{-1}$)", 4, 6)
# e: depth gradient
ae = s.ax(66, 119, 25, 38, "e", 51.5, 115); lv = ["<5", "5-15", "15-30", "30-60", ">60"]; y = np.arange(5)[::-1]; s10 = lambda t, k: np.array([float(TF[(TF.set == t) & (TF.series == k) & (TF.group == l + " m") & (TF.t == 10)].value.iloc[0]) for l in lv]) * 100; P, N0 = ({t: s10(t, k) for t in ("training", "external")} for k in ("observed", "ar1"))
for t, c, m, o in (("training", RED, "o", 0.16), ("external", BLUE, "s", -0.16)): ae.hlines(y + o, N0[t], P[t], color=GREY, lw=1.2); ae.scatter(N0[t], y + o, s=17, c="white", marker=m, edgecolors=c, linewidths=1.0, zorder=3); ae.scatter(P[t], y + o, s=20, c=c, marker=m, edgecolors=INK, linewidths=0.5, zorder=4); print(t, "observed", P[t].round(1), "trend-free", N0[t].round(1))
ae.set_yticks(y); ae.set_yticklabels([l.replace("-", "–") for l in lv]); ae.set_xlim(0, 37); ae.set_ylim(-0.6, 4.6); sty(ae, "Not reversed\nafter 10 yr (%)", "Depth to water (m)", 4)
# f: share not reversed after 5 yr, by region and country
af = s.ax(118, 119, 26, 38, "f", 96.5, 115); T = X[(X.region != "all") & (X.spells >= 500)].copy(); T["nm"] = T.region.map(lambda r: {**CN, "Other countries": "Canada, Europe, NZ"}.get(r, r)); T = T.sort_values("S5"); y = np.arange(len(T))
af.hlines(y, 0, T.S5 * 100, color=GREY, lw=1.0); af.scatter(T.S5 * 100, y, s=20, c=[RED if t == "training" else BLUE for t in T.set], marker="o", edgecolors=INK, linewidths=0.5, zorder=3); af.set_yticks(y); af.set_yticklabels(T.nm); af.set_xlim(0, 60); af.set_ylim(-0.6, len(T) - 0.4); sty(af, "Not reversed\nafter 5 yr (%)", None, 4)
s.save("Fig_01")
