# -*- coding: utf-8 -*-
"""
29_wet_year_replication.py
The design of 15_causal_wet_year.py applied (a) to the training panel with an independent climate record as the exposure (GPCC precipitation minus ERA5
potential evapotranspiration, carried by GROW 1.0) and (b) to the countries that contributed no well to the training panel.
Exposure: standardised water-balance anomaly of the year after the landmark year.  Outcome: the decline ends within 3 yr.  Rows: records that go on for 3 yr.
"""
import numpy as np, pandas as pd, time, sys, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; X_ = ROOT / "data_cache_ext"; R = ROOT / "results"; sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
from climate_utils import Climate, OWN, ANT_NAMES
m = import_module("15_causal_wet_year"); add_mech = import_module("06_forward_and_transfer").add_mech
def grow_z(which, lo=1941, hi=2020, nmin=30):
    """cell x year z-scores of GPCC (or MSWEP) precipitation minus ERA5 PET"""
    K = pd.read_parquet(C / "grow_climate.parquet"); K["wb"] = K[which] - K.pet; K = K[K.year.between(1931, 2022)].dropna(subset=["wb"]); g = K[K.year.between(lo, hi)].groupby("cell").wb.agg(["mean", "std", "size"])
    K = K.join(g, on="cell"); K = K[K["size"] >= nmin]; return pd.Series(((K.wb - K["mean"]) / K["std"]).values, index=pd.MultiIndex.from_arrays([K.cell, K.year]))
if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    t0 = time.time(); reg_ = lambda: lgb.LGBMRegressor(**m.PC); clf = lambda: lgb.LGBMClassifier(**m.PC); XN = OWN + ANT_NAMES + ["lat", "lon", "decade"]; rows = []
    def prep(cache, clim):
        cl = Climate(clim=clim, cache=cache); L = add_mech(pd.read_parquet(cache / "landmarks_d010.parquet"), cache); A = cl.antecedent(L.w.values, L.t.values)
        for c in ANT_NAMES: L[c] = A[c].values
        L["D"] = cl.at(cl.zWB, L.w.values, L.t.values, 1); L["z5"] = cl.at(cl.zWB, L.w.values, L.t.values, 5); L["decade"] = L.year // 10 * 10; L["cell"] = cl.cells[cl.wcell[L.w.values]]
        return L[(L.Cpot >= 3) & L.zWB_0.notna()].reset_index(drop=True).assign(Y=lambda d: ((d.event == 1) & (d["T"] <= 3)).astype(float))
    def fit(S, dcol, tag, groups, nmax=250000):
        S = S[S[dcol].notna()]; S = (S.sample(nmax, random_state=1) if len(S) > nmax else S).reset_index(drop=True); X = S[XN].astype(np.float32).values; fo = list(GroupKFold(5).split(X, groups=S.year.values)); D, Y = S[dcol].values.astype(float), S.Y.values
        Dt = D - m.shrink(D, m.oof(reg_, X, D, fo), fo)[0]; Yt = Y - m.shrink(Y, m.oof(clf, X, Y, fo, proba=True), fo)[0]
        for nm, mk in groups(S).items():
            if mk.sum() < 1500: continue
            th, sb, sy, n = m.plr(Dt, Yt, S.blk2.values, S.year.values, mk); se = max(sb, sy); rows.append(dict(analysis=tag, group=nm, effect=th, se=se, ci_lo=th - 1.96 * se, ci_hi=th + 1.96 * se, n=n, wells=S.w[mk].nunique(), base_rate=Y[mk].mean()))
        print(tag, f"{time.time() - t0:.0f}s", flush=True)
    dcl = lambda S: {k: (S.depth.between(a, b, inclusive="left")).values for k, a, b in (("<15 m", -1e9, 15), ("15-60 m", 15, 60), (">60 m", 60, 1e9))}
    allg = lambda S: {"all": np.ones(len(S), bool), **dcl(S)}
    L = prep(C, None)
    for which in ("gpcc", "mswep"):
        z = grow_z(which, *((1979, 2020, 25) if which == "mswep" else ())); L["Dg"] = z.reindex(pd.MultiIndex.from_arrays([L.cell, L.year + 1])).values
        s = L[L.Dg.notna()]; print(which, "rows", len(s), "correlation with the CRU exposure", round(np.corrcoef(s.Dg, s.D)[0, 1], 3)); fit(s, "Dg", f"training panel, {which.upper()} exposure", allg)
        if which == "gpcc": fit(s, "D", "training panel, CRU exposure on the same rows", allg)
    E = prep(X_, ROOT / "data_external" / "cru_ts_4.08" / "external"); cg = lambda S: {**allg(S), **{c: (S.region == c).values for c in S.region.value_counts().index[:12]}}
    fit(E, "D", "external countries, CRU exposure", cg); fit(E, "z5", "external countries, placebo year t+5", lambda S: {"all": np.ones(len(S), bool)})
    D = pd.DataFrame(rows); D.to_csv(R / "wet_year_replication.csv", index=False); print(D.round(4).to_string(index=False)); print(f"total {time.time() - t0:.0f}s")
