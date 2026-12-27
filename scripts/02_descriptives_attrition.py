# -*- coding: utf-8 -*-
"""02: spell duration (KM / discrete hazard) and monitoring attrition vs. trend state."""
import numpy as np, pandas as pd, warnings, json
from pathlib import Path
from lifelines import KaplanMeierFitter
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data_cache"; R = ROOT / "results"; R.mkdir(exist_ok=True)
TAG = "d010"; Y0 = 1940
sp = pd.read_parquet(C / f"spells_{TAG}.parquet")
M = np.load(C / "panel_depth.npy"); b5 = np.load(C / "panel_b5.npy"); state = np.load(C / f"panel_state_{TAG}.npy")
ids = np.load(C / "panel_ids.npy"); meta = pd.read_parquet(C / "wells_meta.parquet").set_index("StnID").loc[ids]
absd = np.load(C / "panel_absdepth.npy"); sp["depth_on"] = np.where(absd[sp.w.values], M[sp.w.values, sp.t_on.values], np.nan)
RG = pd.read_parquet(C / "well_region.parquet").set_index("StnID").region; reg = RG.loc[sp.StnID.values].values
sp["region"] = reg
out = {}
# ---- 1. KM and discrete hazard (onset observed only) ----
s0 = sp[sp.left_trunc == 0]
km = KaplanMeierFitter().fit(s0.dur, s0.event)
out["n_spells_onset_observed"] = int(len(s0)); out["km_median"] = float(km.median_survival_time_)
print("onset-observed spells:", len(s0), "events:", int(s0.event.sum()), "KM median duration:", km.median_survival_time_)
print("S(t) at 3,5,10,15,20,30 yrs:", {k: round(float(km.predict(k)), 3) for k in (3, 5, 10, 15, 20, 30)})
haz = []
for k in range(1, 31):
    at = (s0.dur >= k).sum(); ev = ((s0.dur == k) & (s0.event == 1)).sum()
    haz.append((k, at, ev, ev / at))
haz = pd.DataFrame(haz, columns=["age", "at_risk", "events", "hazard"]); haz.to_csv(R / "hazard_by_spell_age.csv", index=False)
print(haz.iloc[[0, 1, 2, 3, 4, 6, 9, 14, 19, 29]].round(4).to_string(index=False))
# by depth class
s0["dclass"] = pd.cut(s0.depth_on, [-1e9, 5, 15, 30, 60, 1e9], labels=["<5", "5-15", "15-30", "30-60", ">60"])
res = []
for name, col in [("depth_at_onset_m", "dclass"), ("region", "region")]:
    for lev, g in s0.groupby(col):
        k = KaplanMeierFitter().fit(g.dur, g.event)
        res.append((name, lev, len(g), g.event.mean(), k.median_survival_time_, float(k.predict(10)), float(k.predict(20))))
s0["dec"] = (s0.year_on // 10) * 10
for lev, g in s0[s0.year_on >= 1950].groupby("dec"):
    k = KaplanMeierFitter().fit(g.dur, g.event)
    res.append(("onset_decade", lev, len(g), g.event.mean(), k.median_survival_time_, float(k.predict(10)), float(k.predict(20))))
res = pd.DataFrame(res, columns=["factor", "level", "n", "event_frac", "KM_median", "S10", "S20"])
res.to_csv(R / "km_by_group.csv", index=False); print(res.round(3).to_string(index=False))

# ---- 2. Attrition: does a well in decline drop out of the record more often? ----
obs = ~np.isnan(M); nT = M.shape[1]; years = np.arange(Y0, Y0 + nT)
pref = meta.pref.values
# network = source prefix x 2-degree cell (captures state / agency programmes); network end = last year any well in network reports
cell = (np.floor(meta.lat.values / 2).astype(int) * 1000 + np.floor(meta.lon.values / 2).astype(int))
net = pd.factorize(pref * 10_000_000 + cell)[0]
last_obs = np.where(obs.any(1), nT - 1 - np.argmax(obs[:, ::-1], axis=1), -1)
net_last = pd.Series(last_obs).groupby(net).transform("max").values
H = 5
rows = []
W, T = np.nonzero(state > 0)
is_last = (T == last_obs[W])
elig = (T + H <= net_last[W]) & (years[T] >= 1960)
df = pd.DataFrame({"w": W[elig], "t": T[elig], "drop": is_last[elig].astype(int), "state": state[W[elig], T[elig]],
                   "b5": b5[W[elig], T[elig]], "depth": np.where(absd[W[elig]], M[W[elig], T[elig]], np.nan), "pref": pref[W[elig]], "net": net[W[elig]]})
df["year"] = years[df.t.values]
lab = {1: "D (declining)", 2: "S (stable)", 3: "R (rising)"}
print("\nATTRITION (well-years with network still active >=5 yr later):", len(df), "dropout rate overall %.4f" % df["drop"].mean())
a = df.groupby("state")["drop"].agg(["mean", "size"]); a.index = [lab[i] for i in a.index]; print(a.round(4).to_string())
df["b5q"] = pd.qcut(df.b5, [0, .01, .05, .25, .5, .75, .95, .99, 1])
a2 = df.groupby("b5q")["drop"].agg(["mean", "size"]); print(a2.round(4).to_string())
df["region"] = RG.loc[ids[df.w.values]].values
a3 = df.pivot_table(index="region", columns="state", values="drop", aggfunc="mean").rename(columns=lab); print(a3.round(4).to_string())
# within network-year (fixed effect) comparison: demean by net x year
df["fe"] = df.net.astype(np.int64) * 10000 + df.year
gm = df.groupby("fe")["drop"].transform("mean"); gn = df.groupby("fe")["drop"].transform("size")
d2 = df[gn >= 20].copy(); d2["drop_dm"] = d2["drop"] - gm[gn >= 20]
a4 = d2.groupby("state")["drop_dm"].agg(["mean", "sem", "size"]); a4.index = [lab[i] for i in a4.index]
print("within network-year demeaned dropout:\n", a4.round(5).to_string())
# conditional logit-like: logistic with b5 terms + FE absorbed by demeaning (linear probability model)
import statsmodels.api as sm
d2["decl_rate"] = np.clip(d2.b5, 0, None); d2["rise_rate"] = np.clip(-d2.b5, 0, None); d2["ldepth"] = np.log1p(np.clip(d2.depth, 0, None))
X = d2[["decl_rate", "rise_rate", "ldepth"]].copy()
for c in X.columns: X[c] = X[c] - X[c].groupby(d2.fe).transform("mean")
okr = X.notna().all(1).values & np.isfinite(X.values).all(1)
lpm = sm.OLS(d2.drop_dm[okr], X[okr]).fit(cov_type="cluster", cov_kwds={"groups": d2.net[okr]})
print(lpm.summary().tables[1])
out["attrition"] = {"by_state": a.to_dict(), "lpm_params": lpm.params.to_dict(), "lpm_p": lpm.pvalues.to_dict(), "n": int(len(d2))}
json.dump(out, open(R / "descriptives_attrition.json", "w"), indent=1, default=str)
