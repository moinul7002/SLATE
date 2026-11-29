"""CK7: does the measurement-error model predict the error-versus-window curve?

Retrieval p_j of a visit's value y from acquisition j at offset D_j:
    p_j - y = (shared retrieval error, variance c) + (independent error, variance s2) + (state change z(t_j) - z(t_visit)).
The state change has semivariogram g(h) = a (1 - exp(-h / l)), fitted on repeat in-situ visits only.
Averaging the n acquisitions inside a window tau then has error variance (kriging identity)
    V(tau) = c + s2 / n + (2 / n) sum_j g(D_j) - (1 / n^2) sum_jk g(|t_j - t_k|).
s2 comes from within-visit differences of retrievals, c from single retrievals at |D| <= 3 d.
Nothing is fitted to the curve itself beyond that 3-day anchor.

Retrievals: gradient boosting on spectrum + quality (no offset feature), out of fold on spatial blocks.
Output: results/window_theory{sfx}.csv and printed tables (standardised log units).
Usage: python ck7_window_theory.py --window 30
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ck5_experiments import K, OUT, TARGETS, load, variogram_fit

TAUS = [3, 5, 7, 10, 14, 21, 30, 45, 60, 90]
ANCHOR = 3
NEAR_DAYS = 2   # "near-simultaneous" for the site-versus-time check
MIN_VISITS = 5  # per station, for a station to enter that check


def gamma(h, a, ell):
    return a * (1 - np.exp(-np.abs(h) / ell))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--window", type=int, default=30); W = ap.parse_args().window
    sfx = "" if W == 7 else f"_w{W}"
    v, Ylog, X, Q, DT, M = load(sfx)
    Yz = (Ylog - np.nanmean(Ylog, 0)) / np.nanstd(Ylog, 0)
    fold, block = v["fold_spatial"].values, v["block"].values
    vi, ji = np.where(M)
    F = np.concatenate([X[vi, ji], Q[vi, ji]], 1)
    a, ell = variogram_fit(v, Yz, np.ones(len(v), bool))  # in-situ only; no satellite input
    taus = [t for t in TAUS if t <= W]
    rng = np.random.default_rng(0)
    out, svt = [], []
    st = v["station_id"].values; adt = np.where(M, np.abs(DT), np.inf); jn = adt.argmin(1); close = adt.min(1) <= NEAR_DAYS
    for k, t in enumerate(TARGETS):
        P = np.full(M.shape, np.nan)
        for f in range(5):
            tr = (fold[vi] != f) & ~np.isnan(Yz[vi, k]); te = fold[vi] == f
            P[vi[te], ji[te]] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0).fit(F[tr], Yz[vi[tr], k]).predict(F[te])
        lab = np.where(~np.isnan(Yz[:, k]))[0]
        # site versus time: does the nearest retrieval follow a station's own ups and downs, or only its average level?
        d = pd.DataFrame({"st": st, "y": Yz[:, k], "p": P[np.arange(len(v)), jn]})[close & ~np.isnan(Yz[:, k])]
        d = d[d.groupby("st")["y"].transform("size") >= MIN_VISITS]
        if d["st"].nunique() >= 8:
            d["ya"] = d["y"] - d.groupby("st")["y"].transform("mean"); d["pa"] = d["p"] - d.groupby("st")["p"].transform("mean")
            grp = {s_: g for s_, g in d.groupby("st")}; ids = list(grp)
            def both(g):
                m_ = g.groupby("st")[["y", "p"]].mean()
                return np.corrcoef(g["ya"], g["pa"])[0, 1], np.corrcoef(m_["y"], m_["p"])[0, 1]
            bs = np.array([both(pd.concat([grp[i].assign(st=n_) for n_, i in enumerate(rng.choice(ids, len(ids)))])) for _ in range(500)])
            w, b = both(d)
            svt.append({"target": t, "visits": len(d), "stations": len(ids), "corr_within": w, "within_lo": np.percentile(bs[:, 0], 2.5), "within_hi": np.percentile(bs[:, 0], 97.5),
                        "corr_between": b, "between_lo": np.percentile(bs[:, 1], 2.5), "between_hi": np.percentile(bs[:, 1], 97.5)})
        E = P - Yz[:, k][:, None]
        # s2: half squared difference of two retrievals of the same visit, minus the state change between them
        d2 = []
        for i in lab:
            j = np.where(M[i])[0]
            if len(j) >= 2:
                p, q = np.triu_indices(len(j), 1)
                d2.append(0.5 * (E[i, j[p]] - E[i, j[q]]) ** 2 - gamma(DT[i, j[p]] - DT[i, j[q]], a[k], ell[k]))
        s2 = max(float(np.concatenate(d2).mean()), 0.0)
        near = M[lab] & (np.abs(DT[lab]) <= ANCHOR)
        c = float((E[lab][near] ** 2 - 2 * gamma(DT[lab][near], a[k], ell[k])).mean() - s2)
        keep = lab[near.any(1)]  # one fixed set of visits for every window
        for tau in taus:
            meas, pred, nodrift, ns = [], [], [], []
            for i in keep:
                j = np.where(M[i] & (np.abs(DT[i]) <= tau))[0]; n = len(j)
                drift = 2 / n * gamma(DT[i, j], a[k], ell[k]).sum() - gamma(DT[i, j][:, None] - DT[i, j][None], a[k], ell[k]).sum() / n ** 2
                meas.append((E[i, j].mean()) ** 2); nodrift.append(c + s2 / n); pred.append(c + s2 / n + drift); ns.append(n)
            meas, b = np.array(meas), block[keep]
            ub = np.unique(b); sums = np.array([meas[b == u].sum() for u in ub]); cnt = np.array([(b == u).sum() for u in ub])
            draws = rng.integers(0, len(ub), (1000, len(ub)))  # block bootstrap of the measured mean
            boot = sums[draws].sum(1) / cnt[draws].sum(1)
            if tau == taus[0]:
                meas0 = meas
            # the level is uncertain between blocks; the change against the narrowest window is paired on the same visits
            dsum = np.array([(meas - meas0)[b == u].sum() for u in ub]); dboot = dsum[draws].sum(1) / cnt[draws].sum(1)
            out.append({"target": t, "tau": tau, "visits": len(keep), "n_acq_mean": np.mean(ns), "measured": meas.mean(),
                        "meas_lo": np.percentile(boot, 2.5), "meas_hi": np.percentile(boot, 97.5),
                        "d_measured": (meas - meas0).mean(), "d_lo": np.percentile(dboot, 2.5), "d_hi": np.percentile(dboot, 97.5),
                        "predicted": np.mean(pred), "predicted_no_drift": np.mean(nodrift),
                        "c": c, "s2": s2, "a": a[k], "ell_days": ell[k]})
    res = pd.DataFrame(out); res.to_csv(OUT / f"results/window_theory{sfx}.csv", index=False)
    svt = pd.DataFrame(svt); svt.to_csv(OUT / f"results/site_vs_time{sfx}.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.float_format", "{:.3f}".format)
    print(res.drop_duplicates("target")[["target", "visits", "c", "s2", "a", "ell_days"]].to_string(index=False))
    for col in ["measured", "predicted", "predicted_no_drift", "n_acq_mean"]:
        print("\n" + col); print(res.pivot(index="target", columns="tau", values=col).to_string())
    print("site versus time (station bootstrap 95%)"); print(svt.to_string(index=False))
    big = res[res.visits >= 200]
    print("\nmacro over targets with >= 200 visits"); print(big.groupby("tau")[["measured", "predicted", "predicted_no_drift"]].mean().T.to_string())


if __name__ == "__main__":
    main()
