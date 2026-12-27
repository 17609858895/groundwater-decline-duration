# -*- coding: utf-8 -*-
"""Fig. 3: how much a wetter year raises the chance that a decline ends."""
from figart import *
E = pd.read_csv(R / "causal_yfdecade_effects.csv"); LP = pd.read_csv(R / "causal_yfdecade_lead_profile.csv"); DR = pd.read_csv(R / "causal_yfdecade_dose_response.csv"); SG = pd.read_csv(R / "causal_yfdecade_subgroups.csv"); DA = pd.read_csv(R / "causal_yfdecade_depth_x_age.csv"); RP = pd.read_csv(R / "wet_year_replication.csv")
s = Sheet(184)
a = s.ax(0, -2.5, 146, 45); band(a, 146, 45); s.letter("a", 0.8, 3.4); y0, hh = 12.5, 15
a.add_patch(Rectangle((8, y0 + hh), 32, 10, fc=SKY, ec="none", zorder=0)); aquifer(a, 8, y0, 32, hh, 0.36, 0.72, True, (0.66, 0.40)); a.text(24, 7.6, "Decline under way in year $t$", ha="center"); a.text(24, 3.6, "own history, past climate", ha="center", color=MUTED)
for k, (x, r, sun) in enumerate(((56, 6, False), (76, 0, True))): cloud(a, x, 33.5, 1.15, r, sun)
a.text(58.5, 20.8, "wet", ha="center"); a.text(79, 20.8, "dry", ha="center"); g = np.linspace(-3, 3, 80); q = np.exp(-g ** 2 / 2); X = 52 + (g + 3) / 6 * 34; a.fill_between(X, 12.5, 12.5 + 6.5 * q, color=TEAL, alpha=0.55, lw=0); a.plot(X, 12.5 + 6.5 * q, color=INK, lw=0.6); a.plot([52, 86], [12.5, 12.5], color=INK, lw=0.6)
a.text(69, 7.6, "Water balance of year $t$+1", ha="center"); a.text(69, 3.6, "standardised anomaly", ha="center", color=MUTED); arrow(a, 42, 21, 49.5, 21, lw=1.0, ms=8); arrow(a, 88.5, 21, 96, 21, lw=1.0, ms=8)
f = mini_axes(a, 103, 13.5, 36, 25); u = np.linspace(0, 0.45, 12); rs = np.random.RandomState(3); d = 0.82 - 1.05 * u + 0.02 * rs.normal(size=12); a.plot(*f(u, d), color=MUTED, lw=0.9, marker="o", ms=2.0, mfc="white", mew=0.5, zorder=5); v = np.linspace(0.45, 0.80, 9)
a.plot(*f(v, 0.35 + 0.95 * (v - 0.45) ** 1.15 * 1.3), color=BLUE, lw=1.6, zorder=5); a.plot(*f(v, 0.35 - 0.62 * (v - 0.45)), color=RED, lw=1.6, zorder=5); a.add_patch(Rectangle(f(0.45, 0), 36 * 0.35, 25, fc=YELLOW, alpha=0.30, ec="none", zorder=1)); a.text(*f(0.84, 0.74), "ended", ha="left", va="center"); a.text(*f(0.84, 0.16), "not", ha="left", va="center"); a.text(*f(0.625, 0.93), "3 yr", ha="center", va="center"); a.text(100.6, 26, "Water level", rotation=90, ha="center", va="center"); a.text(121, 7.6, "Reversal within three years", ha="center"); a.text(121, 3.6, "outcome", ha="center", color=MUTED)
# b: dose-response
ab = s.ax(12, 52, 42, 52, "b", 0.8, 47); ab.fill_between(DR.anomaly_SD, DR.lo * 100, DR.hi * 100, color=BLUE, alpha=0.35, lw=0); ab.plot(DR.anomaly_SD, DR.p_recover_3yr * 100, color=BLUE, lw=1.3, label="Adjusted"); ab.scatter(DR.anomaly_SD, DR.observed_raw * 100, s=14, c=PURPLE, edgecolors=INK, linewidths=0.4, zorder=4, label="Observed share"); ab.set_xlim(-2.2, 2.2); ab.set_ylim(15, 70); ab.legend(loc="upper left"); sty(ab, "Water-balance anomaly of year $t$+1 (SD)", "Reversed within 3 yr (%)", 5, 5)
# c: estimates
row = lambda d, l, c, m="o": (l, d.effect * 100, d.ci_lo * 100, d.ci_hi * 100, c, m); e = lambda o, k: E[(E.outcome == o) & E.estimator.str.startswith(k)].iloc[0]; r = lambda an, g="all": RP[(RP.analysis == an) & (RP.group == g)].iloc[0]
WY = pd.read_csv(R / "water_year_checks.csv"); hy = lambda k: WY[(WY.part == "main") & WY.treatment.str.startswith(k)].iloc[0]; ctry = RP[(RP.analysis == "external countries, CRU exposure") & (RP.group.str.len() == 3) & (RP.group != "all")].sort_values("n", ascending=False)
Rw = [row(e("recovery within 3 yr", "PLR-DML, +1 SD"), "Training panel", PURPLE), row(r("training panel, GPCC exposure"), "GPCC and ERA5", TEAL), row(hy("cold"), "October–March", YELLOW), row(hy("warm"), "April–September", YELLOW), row(r("external countries, CRU exposure"), "External countries", BLUE, "s")] + [row(d, CN[d.group], BLUE, "o") for _, d in ctry.iterrows()]
ac = s.ax(98, 52, 46, 52, "c", 62, 47); y = np.arange(len(Rw))[::-1]
for (l, v, lo, hi, c, m), yy in zip(Rw, y): ac.plot([lo, hi], [yy, yy], color=INK, lw=0.7, zorder=2); ac.scatter([v], [yy], s=20, c=c, marker=m, edgecolors=INK, linewidths=0.5, zorder=3); ac.text(1.02, yy, f"{v:.1f}", transform=ac.get_yaxis_transform(), ha="left", va="center"); print(l, round(v, 1), round(lo, 1), round(hi, 1))
ac.axvline(0, color=MUTED, lw=0.5, ls=":"); ac.set_yticks(y); ac.set_yticklabels([q[0] for q in Rw]); ac.set_ylim(-0.6, len(Rw) - 0.4); sty(ac, "Effect (points per SD)", None, 5); ac.set_position([98 / W_MM, 1 - 104 / s.h, 40 / W_MM, 52 / s.h])
# d: anomaly of each later year
ad = s.ax(12, 124, 36, 48, "d", 0.8, 119); ad.axvspan(0.4, 3.5, color=YELLOW, alpha=0.30, lw=0); q = LP; ad.errorbar(q.lead, q.effect * 100, yerr=[(q.effect - q.ci_lo) * 100, (q.ci_hi - q.effect) * 100], fmt="none", ecolor=INK, elinewidth=0.7); ad.scatter(q.lead, q.effect * 100, s=20, c=[PURPLE if i else "white" for i in q.in_outcome_window], edgecolors=INK, linewidths=0.5, zorder=3); ad.axhline(0, color=MUTED, lw=0.5, ls=":")
ad.set_ylim(-3, 10.6); ad.text(1.95, -1.55, "outcome\nwindow", ha="center", va="center", linespacing=1.0); ad.set_xlim(0.4, 8.6); ad.set_xticks(range(1, 9)); sty(ad, "Weather of year $t$+", "Effect (points per SD)", None); ad.set_yticks([0, 5, 10])
# e: subgroups
ae = s.ax(69, 124, 27, 48, "e", 53, 119); G = [("depth class", ["<5 m", "5-15 m", "15-30 m", "30-60 m", ">60 m"], RED), ("spell age", ["0-2 yr", "3-5 yr", "6-10 yr", ">10 yr"], YELLOW)]; yy = 0; tk, tl = [], []
for g, lv, c in G:
    for l in lv:
        z = SG[(SG.group == g) & (SG.level == l)].iloc[0]; ae.plot([z.ci_lo * 100, z.ci_hi * 100], [-yy, -yy], color=INK, lw=0.7); ae.scatter([z.effect * 100], [-yy], s=20, c=c, edgecolors=INK, linewidths=0.5, zorder=3); tk.append(-yy); tl.append(l.replace("-", "–")); yy += 1
    yy += 0.8
ae.axvline(E.effect.iloc[0] * 100, color=PURPLE, lw=0.7, ls="--"); ae.set_yticks(tk); ae.set_yticklabels(tl); ae.set_xlim(0, 13); ae.set_ylim(-yy + 1.2, 0.6); sty(ae, "Effect (points per SD)", None, 3)
# f: rise of the water level
af = s.ax(113, 124, 32, 48, "f", 100, 119); Q = pd.read_csv(R / "level_response_checks.csv"); q = Q[Q.check == "level rise, later water balance held fixed"]; p0 = Q[Q.check == "placebo exposure: water balance of year 9"]; af.axhline(0, color=MUTED, lw=0.5, ls=":")
af.fill_between([0, *q.h], [0, *q.lo], [0, *q.hi], color=BLUE, alpha=0.35, lw=0); af.plot([0, *q.h], [0, *q.effect], color=BLUE, lw=1.3, marker="o", ms=3.6, mec=INK, mew=0.4); af.errorbar(p0.h, p0.effect, yerr=[p0.effect - p0.lo, p0.hi - p0.effect], fmt="none", ecolor=INK, elinewidth=0.6); af.scatter(p0.h, p0.effect, s=14, c="white", edgecolors=INK, linewidths=0.5, zorder=4)
af.text(4.4, 0.33, "wet year $t$+1", ha="left", va="center"); af.text(8.4, -0.205, "weather of year $t$+9", ha="right", va="center"); af.set_xlim(0, 8.5); af.set_ylim(-0.24, 0.42); af.set_xticks([0, 2, 4, 6, 8]); sty(af, "Years after year $t$", "Rise of the water level\n(m per SD)", None, 5)
s.save("Fig_03")
