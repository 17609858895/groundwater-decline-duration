# -*- coding: utf-8 -*-
"""Fig. 4: structure of the forecast and the information it needs."""
from figart import *
F = pd.read_csv(R / "formal_forward_metrics.csv"); N = pd.read_csv(R / "formal_forward_native_metrics.csv"); S0 = pd.read_csv(R / "survival_summary.csv").set_index("model"); B = pd.read_csv(R / "bench_forward_summary_H5.csv").set_index("model"); T = pd.read_csv(R / "formal_transfer_metrics.csv")
FM = pd.concat([F, N]).groupby("model")[["AUC3", "AUC5", "AUC10", "BScc5", "BScc10"]].mean()
LIFE, ANCH, OWNM, TIDE, REAL, FULL, ARV = "Life table (spell age)", "Mechanical anchor", "Own-well history", "Own + antecedent climate", "Own + climate + realised future climate", "Full (regional state + network size)", "Anchor offset + shrunken residual, own + climate"
SA, SO, ST, SF = "Mechanical window extrapolation (hold last level)", "Own-well history (free booster)", "Own-well history + antecedent climate (free booster)", "Landmark hazard LightGBM"
s = Sheet(172)
# a: structure
a = s.ax(0, 0, 146, 47); band(a, 146, 47); s.letter("a", 0.8, 3.4); X = [7, 43, 79, 115]; w, y0, h = 26, 14, 24; rs = np.random.RandomState(4)
f = mini_axes(a, X[0], y0, w, h); u = np.linspace(0.03, 0.95, 20); d = np.r_[0.80 + 0.05 * rs.normal(size=8), 0.80 - 0.052 * np.arange(1, 13) + 0.03 * rs.normal(size=12)]; a.add_patch(Rectangle((X[0] + w * 0.40, y0), w * 0.57, h, fc=RED, alpha=0.25, ec="none")); a.plot(*f(u, d), color=MUTED, lw=0.8, marker="o", ms=1.9, mfc="white", mew=0.5, zorder=5); a.text(X[0] + w * 0.68, y0 + h - 1.8, "decline", ha="center", va="center"); a.plot(*f([0.95, 0.95], [0, 1]), color=INK, lw=0.7, ls=(0, (2, 1.5))); a.text(X[0] + w * 0.95, y0 - 2.0, "$t$", ha="center", va="center")
f = mini_axes(a, X[1], y0, w, h); z = np.array([0.4, -0.2, 0.7, -0.5, 0.3, -0.8, -0.3, -0.9, 0.2, -0.6, -0.7]); x_ = np.linspace(0.06, 0.94, 11); a.plot(*f([0, 1], [0.5, 0.5]), color=MUTED, lw=0.5)
for xx, v in zip(x_, z): a.add_patch(Rectangle(f(xx - 0.032, 0.5 if v > 0 else 0.5 + 0.42 * v), w * 0.064, h * 0.42 * abs(v), fc=BLUE if v > 0 else YELLOW, ec=INK, lw=0.35, zorder=4))
a.text(X[1] + 1.2, y0 + h - 1.8, "wet", va="center"); a.text(X[1] + 1.2, y0 + 1.8, "dry", va="center")
def tree(cx, cy, k, c):
    P = [(0, 0), (-1.9, -3.3), (1.9, -3.3), (-2.9, -6.4), (-0.9, -6.4), (1.0, -6.4), (2.8, -6.4)]
    for i, j in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)): a.plot([cx + k * P[i][0], cx + k * P[j][0]], [cy + k * P[i][1], cy + k * P[j][1]], color=INK, lw=0.6, zorder=4)
    for px, py in P: a.add_patch(Circle((cx + k * px, cy + k * py), 0.82 * k, fc=c, ec=INK, lw=0.5, zorder=5))
rbox(a, X[2], y0, w, h, "#F4F3FA")
for cx, c in ((X[2] + 5.2, GREEN), (X[2] + 13, TEAL), (X[2] + 20.8, PURPLE)): tree(cx, y0 + 20.5, 1.02, c)
for k in range(10): a.add_patch(Rectangle((X[2] + 2.0 + 2.2 * k, y0 + 4.6), 1.9, 2.6, fc=cm("#FFFFFF", PURPLE)(0.15 + 0.08 * k), ec=INK, lw=0.4, zorder=4))
a.text(X[2] + 13, y0 + 2.4, "$k$ = 1, …, 10 yr", ha="center", va="center")
f = mini_axes(a, X[3], y0, w, h); k = np.arange(11); sv = 0.93 ** np.r_[0, 0.4, 1.0, 2.0, 3.4, 5.0, 6.5, 8.0, 9.2, 10.3, 10.3]; a.step(*f(k / 10, sv * 0.95), where="post", color=PURPLE, lw=1.5, zorder=5); a.plot(*f([0, 1], [0.76, 0.76]), color=RED, lw=0.8, ls=(0, (3, 2))); a.plot(*f([0.4, 0.4], [0, 0.76]), color=RED, lw=0.8, ls=(0, (1, 1.5))); a.text(X[3] + w - 0.4, y0 + h * 0.80, "$\\tau$", color=INK, ha="right", va="bottom"); arrow(a, X[3] + 0.3, y0 + 3.0, X[3] + w * 0.4 - 0.3, y0 + 3.0); a.text(X[3] + w * 0.2, y0 + 5.2, "$L$", ha="center", va="center")
for x_, l1, l2 in zip(X, ("Own history of the well", "Past climate", "Chance of reversal, $h_k$", "Not reversed, $S$($k$)"), ("23 variables", "10 variables", "one model for all lead times", "lower bound $L$ at 90%")): a.text(x_ + w / 2, 8.3, l1, ha="center", va="center"); a.text(x_ + w / 2, 4.3, l2, ha="center", va="center", color=MUTED)
for x_ in X[1:3]: arrow(a, x_ + w + 2.4, y0 + 12, x_ + w + 8.2, y0 + 12, lw=1.0, ms=8)
a.text(X[1] - 5, y0 + 12, "+", ha="center", va="center", fontsize=FS_LET)
# b: ledger
ab = s.ax(12, 56, 43, 40, "b", 0.8, 52); L = [("Elapsed\ntime", LIFE, MAUVE), ("Window\narithmetic", ANCH, YELLOW), ("Own\nhistory", OWNM, PURPLE), ("Past\nclimate", TIDE, TEAL), ("Later\nweather", REAL, "white")]; prev = 0.5
for j, (l, m, c) in enumerate(L): v = FM.loc[m, "AUC5"]; ab.bar(j, v - prev, bottom=prev, width=0.72, color=c, edgecolor=INK if c != "white" else TEAL, lw=0.5, hatch=None if c != "white" else "////"); ab.text(j, v + 0.008, f"{v:.2f}", ha="center", va="bottom"); prev = v
ab.set_xticks(range(5)); ab.set_xticklabels([l[0] for l in L], rotation=90, va="top", linespacing=0.95); ab.set_ylim(0.5, 0.87); sty(ab, None, "AUC, 5 yr, later years", None, 5)
# c: 20 classifiers
ac = s.ax(70, 56, 33, 33, "c", 58, 52); one = B[B.kind == "single"]; stk = B[B.index.str.startswith("Stack")]; ti, an = B.loc["TIDE (hazard learner)"], B.loc["Mechanical anchor"]; ac.plot([0.6, 0.9], [0.6, 0.9], color=MUTED, lw=0.5, ls=":")
ac.scatter(one.AUC_spatial, one.AUC, s=15, c=GREY, edgecolors=INK, linewidths=0.4, label="20 classifiers"); ac.scatter(stk.AUC_spatial, stk.AUC, s=18, c=BLUE, marker="D", edgecolors=INK, linewidths=0.4, label="Stacked"); ac.scatter([an.AUC_spatial], [an.AUC], s=22, c=YELLOW, marker="s", edgecolors=INK, linewidths=0.4, label="Arithmetic"); ac.scatter([ti.AUC_spatial], [ti.AUC], s=60, c=PURPLE, marker="*", edgecolors=INK, linewidths=0.4, label="TIDE", zorder=5); ac.set_xlim(0.65, 0.84); ac.set_ylim(0.65, 0.84); ac.legend(loc="upper left", handletextpad=0.1, labelspacing=0.2, bbox_to_anchor=(-0.02, 1.04)); sty(ac, "AUC, 5 yr, new places", "AUC, 5 yr, later years", 4, 4)
# d: neighbours
ad = s.ax(118, 56, 26, 33, "d", 106, 52); g = lambda t, m: T[(T.origin == t) & (T.model == m)].AUC10.iloc[0]
Q = [("New places", S0.loc[SO, "AUC10"], S0.loc[SF, "AUC10"], BLUE, "o"), ("Later years", FM.loc[OWNM, "AUC10"], FM.loc[FULL, "AUC10"], PURPLE, "s"), ("California", g("California", OWNM), g("California", FULL), YELLOW, "^"), ("Texas", g("Texas", OWNM), g("Texas", FULL), RED, "D")]
for l, p, q, c, m in Q: ad.plot([0, 1], [p, q], color=c, lw=1.2); ad.scatter([0, 1], [p, q], s=20, c=c, marker=m, edgecolors=INK, linewidths=0.4, zorder=3, label=l)
ad.set_xlim(-0.25, 1.25); ad.set_xticks([0, 1]); ad.set_xticklabels(["Own\nhistory", "+ other\nwells"]); sty(ad, None, "AUC, 10 yr", None, 4); ad.legend(loc="upper center", bbox_to_anchor=(0.36, -0.235), ncol=2, columnspacing=0.6, handletextpad=0.1)
# e: table
RW = [("Elapsed time only", LIFE, LIFE), ("Window arithmetic", SA, ANCH), ("Cox, elastic net", "Cox elastic net", "Cox elastic net"), ("XGBoost, accelerated failure time", "XGBoost AFT (log-logistic)", "XGBoost AFT (log-logistic)"), ("XGBoost, Cox loss", "XGBoost Cox", "XGBoost Cox"), ("LightGBM, finished cases only", "Complete-case LightGBM (per horizon)", "Complete-case LightGBM (per horizon)"), ("TIDE without climate, + other wells", SF, FULL), ("TIDE without climate", SO, OWNM), ("Anchored variant", ARV, ARV), ("TIDE", ST, TIDE)]
M = np.array([[S0.loc[p, f"AUC{h}"] for h in (3, 5, 10)] + [FM.loc[q, f"AUC{h}"] for h in (3, 5, 10)] for _, p, q in RW]); ae = s.ax(46, 117, 98, 48, "e", 0.8, 111.5); heat(ae, M, SEQ_PUR, 0.55, 0.88, "{:.2f}", ["3 yr", "5 yr", "10 yr"] * 2, [r[0] for r in RW], size=8); ae.axvline(2.5, color="white", lw=4)
for j in range(6): ae.add_patch(Rectangle((j - 0.47, np.argmax(M[:, j]) - 0.46), 0.94, 0.92, fill=False, ec=INK, lw=0.8, zorder=6))
ae.text(1, -0.75, "AUC in new places (2° blocks)", ha="center", va="bottom"); ae.text(4, -0.75, "AUC in later years (7 forecast years)", ha="center", va="bottom")
s.save("Fig_04")
