# -*- coding: utf-8 -*-
"""Coverage of the 90% lower bounds by length of the bound, in withheld blocks, later years and external countries, and the outlook by elapsed time and depth to water.
Thresholds are recomputed exactly as in 07_conformal_bounds.py (by depth class).
Output: results/coverage_by_bound.csv, outlook_age_depth.csv, history_age_depth.csv"""
import numpy as np, pandas as pd, sys
from pathlib import Path
from importlib import import_module
ROOT = Path(__file__).resolve().parents[1]; C, R = ROOT / "data_cache", ROOT / "results"; sys.path.insert(0, str(ROOT / "scripts")); m7 = import_module("07_conformal_bounds"); K, C0, AL = 10, 10, 0.10
BINS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10", 10, 10), (">=5", 5, 10), ("all", 1, 10)); rows = []; AGE = (("0-3 yr", 0, 3), ("4-10 yr", 4, 10), (">10 yr", 11, 999)); DEP = (("<15 m", -1e9, 15), ("15-30 m", 15, 30), (">30 m", 30, 1e9))
def add(design, model, part, lb, T0e, S):
    for l, a, b in BINS:
        m = (lb >= a) & (lb <= b)
        if m.sum(): rows.append(dict(design=design, model=model, part=part, bound=l, n=int(m.sum()), share=m.mean(), covered=(T0e[m] >= lb[m]).mean(), not_reversed_5yr=(T0e[m] > 5).mean(), forecast_5yr=S[m, 4].mean(), not_reversed_10yr=(T0e[m] > 10).mean(), forecast_10yr=S[m, 9].mean()))
from sklearn.model_selection import GroupKFold
O = pd.read_parquet(R / "survival_oof.parquet"); L = pd.read_parquet(C / "landmarks_d010.parquet", columns=["depth", "Cpot", "b5"]); fold = np.empty(len(O), int)
for f, (_, te) in enumerate(GroupKFold(5).split(O[["S1"]].values, groups=O.blk2)): fold[te] = f
el = L.Cpot.values >= C0; T, ev = O["T"].values, O.event.values == 1; ev0 = ev & (T <= C0); T0e = np.where(ev0, T, C0 + 1); dc = m7.depth_class(L.depth.values)
for px, nm in (("S", "TIDE"), ("A", "anchored variant")):
    S = O[[f"{px}{j}" for j in range(1, 11)]].values; s = np.where(ev0, m7.score(S, np.minimum(T, C0)), -1.0); lb = np.zeros(len(O), int)
    for f in range(5): cal, te = el & (fold == (f + 1) % 5), fold == f; p, by = m7.thresholds(s[cal], dc[cal], AL); lb[te] = m7.lpb(S[te], m7.tau_vector(dc[te], p, by))
    add("new places", nm, "all", lb[el], T0e[el], S[el])
    if px == "S":
        A, B = O.age.values, L.b5.values
        for l, a, b in AGE: q = el & (A >= a) & (A <= b); add("new places", nm, l, lb[q], T0e[q], S[q]); q &= B > 0; add("new places", nm, l + ", still falling", lb[q], T0e[q], S[q])
        H = [dict(age=l, depth=d, n=int(q.sum()), not_reversed_5yr=(T0e[q] > 5).mean(), not_reversed_10yr=(T0e[q] > 10).mean()) for l, a, b in AGE for d, u, v in DEP for q in [el & (A >= a) & (A <= b) & (L.depth.values >= u) & (L.depth.values < v)]]; pd.DataFrame(H).to_csv(R / "history_age_depth.csv", index=False); print(pd.DataFrame(H).round(3).to_string())
for fn, nm in (("forward_conformal_inputs", "TIDE"), ("forward_conformal_inputs_ar", "anchored variant")):
    F = pd.read_parquet(R / f"{fn}.parquet"); keep = []
    for y, g in F.groupby("origin"):
        if y + C0 > 2021: continue
        S = g[[f"S{j}" for j in range(1, 11)]].values; Tg = g["T"].values; e = (g.event.values == 1) & (Tg <= C0); t0 = np.where(e, Tg, C0 + 1); s = np.where(e, m7.score(S, np.minimum(Tg, C0)), -1.0); cal, te = g.role.values == "cal", (g.role.values == "test") & (g.C.values >= C0); d = m7.depth_class(g.depth.values); p, by = m7.thresholds(s[cal], d[cal], AL); lb = m7.lpb(S[te], m7.tau_vector(d[te], p, by)); add("later years", nm, str(y), lb, t0[te], S[te]); keep.append((lb, t0[te], S[te]))
    add("later years", nm, "all", *[np.concatenate([k[i] for k in keep]) for i in range(3)])
E = pd.read_parquet(R / "external_pred.parquet"); e = (E.event.values == 1) & (E["T"].values <= C0); t0 = np.where(e, E["T"].values, C0 + 1); q = E.Cpot.values >= C0; d = m7.depth_class(E.depth.values)
for px, nm, tag in (("tide", "TIDE", ""), ("anchored", "anchored variant", "_ar")):
    tt = pd.read_csv(R / f"conformal_tau{tag}.csv"); tt = tt[np.isclose(tt.alpha, AL)].set_index("group").tau; tv = np.array([tt.get(f"depth {v}", tt["pooled"]) if isinstance(v, str) else tt["pooled"] for v in d], float); S = E[[f"{px}_S{j}" for j in range(1, 11)]].values; lb = m7.lpb(S, tv); add("external countries", nm, "all", lb[q], t0[q], S[q])
D = pd.DataFrame(rows); D.to_csv(R / "coverage_by_bound.csv", index=False); print(D[D.part.isin(["all"])].round(3).to_string()); print(D[(D.bound.isin([">=5", "all"])) & ~D.part.isin(["all"])].round(3).to_string())
W = pd.read_csv(R / "snapshot_forecast_wells.csv"); G = []
for l, a, b in AGE + (("all", 0, 999),):
    for dn, u, v in DEP + (("all", -1e9, 1e9),): z = W[(W.age >= a) & (W.age <= b) & ((W.depth >= u) & (W.depth < v) if dn != "all" else True)]; G.append(dict(age=l, depth=dn, wells=len(z), rate=z.b5.median(), falling=(z.b5 > 0).mean(), P10=z.P_decline_10y.median(), P5=z.P_decline_5y.median(), bound5=(z.LPB90 >= 5).mean(), bound5_falling=((z.LPB90 >= 5) & (z.b5 > 0)).mean()))
G = pd.DataFrame(G); G.to_csv(R / "outlook_age_depth.csv", index=False); print(G.round(3).to_string())
