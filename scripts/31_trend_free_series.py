# -*- coding: utf-8 -*-
"""
31_trend_free_series.py
What the definition of a decline yields in series without any trend.  Every well record is replaced by a synthetic one with the same years of observation and the same
year-to-year behaviour but no trend, and declines, reversals and what follows them are extracted with the rules used for the real records.
  ar1 : fluctuation around a stable level; lag-1 autocorrelation (corrected for short records) and innovations of the well after removal of its linear trend
  rw  : random walk without drift; year-to-year changes of the well, centred (levels never return to a mean, the most demanding case)
usage: python 31_trend_free_series.py [repeats]
"""
import numpy as np, pandas as pd, sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from lifelines import KaplanMeierFitter
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; NREP = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 5; DELTA = END = 0.10

def slope5(M):
    n = np.zeros(M.shape, np.float32); sx, sy, sxx, sxy = (n.copy() for _ in range(4))
    for k in range(5):
        sh = np.full(M.shape, np.nan, np.float32); sh[:, k:] = M[:, :M.shape[1] - k]; m = ~np.isnan(sh); y = np.where(m, sh, 0); n += m; sx -= m * k; sy += y; sxx += m * k * k; sxy -= y * k
    den = n * sxx - sx * sx; return np.where((n >= 4) & (den > 0), (n * sxy - sx * sy) / np.where(den > 0, den, 1), np.nan).astype(np.float32)

def spells(b5):
    """vectorised over wells: onset, end, event, left truncation as in 01_build_panel.py"""
    st = np.where(np.isnan(b5), 0, np.where(b5 >= DELTA, 1, np.where(b5 <= -END, 3, 2))).astype(np.int8); nW, nT = st.shape; d = st > 0
    nxt = np.full(nW, 10 ** 6); NX = np.empty(st.shape, np.int32)                 # next defined year after t
    for t in range(nT - 1, -1, -1): NX[:, t] = nxt; nxt = np.where(d[:, t], t, nxt)
    last = np.where(d.any(1), nT - 1 - np.argmax(d[:, ::-1], 1), -1); first = np.where(d.any(1), np.argmax(d, 1), nT); prev = np.zeros(nW, np.int8); ins = np.zeros(nW, bool); on = np.zeros(nW, int); lt = np.zeros(nW, bool); out = []
    for t in range(nT):
        act = (t >= first) & (t <= last); s = st[:, t]; new = act & ~ins & (s == 1) & (((prev != 1) & (prev != 0)) | ((prev == 0) & (t == first))); was = act & ins
        rec = was & (s == 3); gap = was & (s == 0) & ((NX[:, t] >= 10 ** 6) | (NX[:, t] - t > 3))
        for q, e, ev in ((rec, t, 1), (gap, t - 1, 0)):
            i = np.flatnonzero(q); out.append(np.column_stack([i, on[i], np.full(len(i), e), np.full(len(i), ev), lt[i]]))
        ins[rec | gap] = False; on[new] = t; lt[new] = (t == first)[new]; ins |= new; prev = np.where(act & (s != 0), s, np.where(act & (s == 0) & ~ins, 0, prev)).astype(np.int8)
    i = np.flatnonzero(ins); out.append(np.column_stack([i, on[i], last[i], np.zeros(len(i), int), lt[i]])); S = np.vstack(out).astype(np.int64); return S[S[:, 2] - S[:, 1] >= 1], st, last

def stats(M, depth, key=None, cur=None, aq=None):
    b5 = slope5(M); S, st, last = spells(b5); S = S[S[:, 4] == 0]; w, a, e, ev = S[:, 0], S[:, 1], S[:, 2], S[:, 3] == 1; dur = e - a; r = dict(declines=len(S)); km = KaplanMeierFitter().fit(dur, ev); r["median"] = km.median_survival_time_
    for y in (5, 10, 20): r[f"S{y}"] = float(km.predict(y))
    n = np.bincount(dur, minlength=90); k = np.bincount(dur[ev], minlength=90); risk = n[::-1].cumsum()[::-1]
    for l, (p, q) in {"h5_10": (5, 10), "h11_20": (11, 20), "h21_30": (21, 30)}.items(): r[l] = k[p:q + 1].sum() / risk[p:q + 1].sum()
    dp = depth[w]
    for l, m in (("S10_lt5m", dp < 5), ("S10_gt60m", dp > 60)): r[l] = float(KaplanMeierFitter().fit(dur[m], ev[m]).predict(10))
    w, a, e, dur = w[ev], a[ev], e[ev], dur[ev]; fu = last[w] - e; q = fu >= 1; w, a, e, dur, fu = w[q], a[q], e[q], dur[q], fu[q]; Mf = pd.DataFrame(M).ffill(axis=1).values; col = np.arange(M.shape[1])[None, :]; aft = (col > e[:, None]) & (col <= last[w][:, None])
    Z = (st[w] == 1) & aft; e1 = Z.any(1); t1 = np.where(e1, np.argmax(Z, 1) - e, fu); base = Mf[w, np.clip(a - 4, 0, None)]; drop = Mf[w, e] - base; Y = (M[w] <= base[:, None]) & aft; e2 = Y.any(1); t2 = np.where(e2, np.argmax(Y, 1) - e, fu)
    pk = np.nanmax(np.where((col >= a[:, None] - 4) & (col <= e[:, None]), Mf[w], np.nan), 1) - base                          # deepest level of the decline relative to its start
    r["regained_at_reversal"] = float(np.mean(drop[np.isfinite(drop)] <= 0)); r["share_loss_gt05"] = float(np.mean(drop > 0.5)); r["max_loss_median"] = float(np.nanmedian(pk))
    for l, m in (("", np.ones(len(w), bool)), ("_long", dur >= 10)):
        k1 = KaplanMeierFitter().fit(t1[m], e1[m]); m2 = m & (drop > 0.5); k2 = KaplanMeierFitter().fit(t2[m2], e2[m2])
        for y in (5, 10): r[f"again{y}{l}"] = 1 - float(k1.predict(y)); r[f"back{y}{l}"] = 1 - float(k2.predict(y))
        big = m & (pk > 0.5); t3 = np.where(drop <= 0, 0, t2); e3 = (drop <= 0) | e2; k3 = KaplanMeierFitter().fit(t3[big] + 0.5, e3[big])                                                             # all declines whose deepest level was > 0.5 m below the start
        for y in (0, 5, 10): r[f"backall{y}{l}"] = 1 - float(k3.predict(y + 0.75))
    if cur is not None:
        S0 = S; w0, d0, v0 = S0[:, 0], S0[:, 2] - S0[:, 1], S0[:, 3] == 1; cl = np.digitize(depth[w0], [5, 15, 30, 60]).astype(int); cl[np.isnan(depth[w0])] = 9
        for g, m in [("all", np.ones(len(S0), bool))] + [(n_, cl == i) for i, n_ in enumerate(("<5 m", "5-15 m", "15-30 m", "30-60 m", ">60 m"))]:
            k_ = KaplanMeierFitter().fit(d0[m], v0[m]); n1 = np.bincount(d0[m], minlength=90)[::-1].cumsum()[::-1]; ev_ = np.bincount(d0[m & v0], minlength=90)
            cur += [dict(key, what="open", group=g, t=t, value=float(k_.predict(t)), n=int(m.sum()), hazard=ev_[t] / n1[t] if n1[t] else np.nan, at_risk=int(n1[t])) for t in range(0, 41)]
        for g, m in (("all", dur >= 1), ("<5 yr", dur < 5), ("5-9 yr", (dur >= 5) & (dur <= 9)), (">=10 yr", dur >= 10)):
            q = m & (pk > 0.5); k_ = KaplanMeierFitter().fit(np.where(drop <= 0, 0, t2)[q] + 0.5, ((drop <= 0) | e2)[q]); k4 = KaplanMeierFitter().fit(t1[m], e1[m])
            cur += [dict(key, what="restored", group=g, t=t, value=1 - float(k_.predict(t + 0.75)), n=int(q.sum())) for t in range(0, 16)] + [dict(key, what="new decline", group=g, t=t, value=1 - float(k4.predict(t)), n=int(m.sum())) for t in range(0, 16)]
        aq.append(pd.DataFrame(dict(key, w=w0, dur=d0, ev=v0)))
    return r

if __name__ == "__main__":
    rows = []; t0 = time.time(); cur, aq = [], []
    for tag, cache in (("training", "data_cache"), ("external", "data_cache_ext")):
        C = ROOT / cache; M = np.load(C / "panel_depth.npy").astype(np.float32); ab = np.load(C / "panel_absdepth.npy"); depth = np.where(ab, np.nanmedian(M, 1), np.nan); obs = ~np.isnan(M); nW, nT = M.shape; x = np.arange(nT, dtype=np.float32)[None, :]
        rows.append(dict(set=tag, series="observed", rep=0, **stats(M, depth, dict(set=tag, series="observed", rep=0), cur, aq))); print(tag, {k: round(v, 3) for k, v in rows[-1].items() if not isinstance(v, str)}, flush=True)
        n = obs.sum(1); mx = np.where(obs, x, 0).sum(1) / n; my = np.nanmean(M, 1); dx = np.where(obs, x - mx[:, None], 0); sl = (dx * np.where(obs, M - my[:, None], 0)).sum(1) / (dx ** 2).sum(1); r_ = (M - my[:, None] - sl[:, None] * (x - mx[:, None])).astype(np.float32)
        pr = obs[:, 1:] & obs[:, :-1]; p, q = np.where(pr, r_[:, :-1], 0), np.where(pr, r_[:, 1:], 0); ph = (p * q).sum(1) / np.maximum(0.5 * ((p ** 2).sum(1) + (q ** 2).sum(1)), 1e-9); m_ = pr.sum(1); phi = np.clip((ph + 2 / np.maximum(m_, 4)) / (1 - 4 / np.maximum(m_, 8)), 0, 0.98).astype(np.float32)
        print("lag-1 autocorrelation, quartiles", np.round(np.percentile(phi[m_ >= 5], [25, 50, 75]), 2), "wells with < 5 consecutive pairs", int((m_ < 5).sum())); sd = np.nanstd(r_, 1).astype(np.float32)
        pack = lambda E: np.take_along_axis(E, np.argsort(~pr, axis=1, kind="stable"), 1)
        Ea = np.where(pr, r_[:, 1:] - phi[:, None] * r_[:, :-1], 0); Ea = np.where(pr, Ea - (Ea.sum(1) / np.maximum(m_, 1))[:, None], 0).astype(np.float32); Er = np.where(pr, M[:, 1:] - M[:, :-1], 0); Er = np.where(pr, Er - (Er.sum(1) / np.maximum(m_, 1))[:, None], 0).astype(np.float32); Ea, Er = pack(Ea), pack(Er); few = m_ < 5
        for rep in range(NREP):
            rs = np.random.default_rng(100 + rep)
            for nm in ("ar1", "rw"):
                E = Ea if nm == "ar1" else Er; ix = (rs.random((nW, nT + 40), dtype=np.float32) * np.maximum(m_, 1)[:, None]).astype(np.int64); I = np.take_along_axis(E, ix, 1); G = rs.standard_normal((nW, nT + 40), dtype=np.float32) * (sd * np.sqrt(1 - phi ** 2) if nm == "ar1" else sd * np.sqrt(np.maximum(1 - phi ** 2, 0.05)))[:, None]; I[few] = G[few]
                f = phi if nm == "ar1" else np.ones(nW, np.float32); y = np.zeros(nW, np.float32); X = np.empty((nW, nT), np.float32)
                for t in range(nT + 40):
                    y = f * y + I[:, t]
                    if t >= 40: X[:, t - 40] = y
                X[~obs] = np.nan; rows.append(dict(set=tag, series=nm, rep=rep + 1, **stats(X, depth, dict(set=tag, series=nm, rep=rep + 1), cur, aq)))
            print(tag, rep + 1, "%.0fs" % (time.time() - t0), flush=True)
    pd.DataFrame(cur).to_csv(R / "trend_free_curves.csv", index=False); A = pd.concat(aq, ignore_index=True); A = A[(A.set == "training") & (A.series != "rw")]; meta = pd.read_parquet(ROOT / "data_cache/wells_meta.parquet").set_index("StnID").loc[np.load(ROOT / "data_cache/panel_ids.npy")]; A["aq_idx"] = meta.aq_idx.values[A.w.values]; A = A[A.aq_idx >= 0]; o = []
    for q, g in A.groupby("aq_idx"):
        z = g[g.series == "observed"]
        if len(z) >= 50: y = g[g.series == "ar1"]; o.append(dict(aq_idx=q, n=len(z), S10=float(KaplanMeierFitter().fit(z.dur, z.ev).predict(10)), S10_free=float(KaplanMeierFitter().fit(y.dur, y.ev).predict(10)), n_free=len(y), **{f"r{i}": float(KaplanMeierFitter().fit(v.dur, v.ev).predict(10)) for i, v in y.groupby("rep")}))
    O = pd.DataFrame(o); O.to_csv(R / "trend_free_aquifers.csv", index=False); print("aquifer systems", len(O), "above the trend-free share", int((O.S10 > O.S10_free).sum()), "above twice", int((O.S10 > 2 * O.S10_free).sum()))
    D = pd.DataFrame(rows); D.to_csv(R / "trend_free_series.csv", index=False); print(D.groupby(["set", "series"]).mean(numeric_only=True).T.round(3).to_string())
