"""AB1: ablation of the proposed two-level model (T6 in ck5c_twolevel.py), one seed, same folds and test records.

Every variant changes one design choice of the full model and keeps the rest:
  retrieval      A_no_land (bank reflectance removed), A_abs_loss (absolute instead of squared error),
                 A_no_crossfit (training retrievals in-sample)
  site level     A_est_mean / A_est_weighted / A_est_median (estimator fixed instead of chosen on validation),
                 A_acq30 (only acquisitions within 30 days of a visit), A_n05 / A_n10 / A_n20 (random subset of n acquisitions)
  cross-target   A_no_xt (never), A_xt_always (always, not gated on validation)
  change term    A_lam0 (off), A_lam1 (always on), A_anom_season (season inputs only), A_anom_noseason (season inputs removed)
  spread         A_val_spread (validation RMSE instead of the cross-fitted spread)
Output: results/{protocol}_w30/predictions_ablation.csv. With --dump (spatial protocol) the internals of the full model
are written for the real-data figures: dump_acq.csv (retrieval and precision per acquisition of the test stations),
dump_vis.csv (level, cross-target level, change term, mean and spread per test visit), retrieval_fold{f}.joblib.
Usage: MTSPECT_OUT=.../ext python ab1_ablation.py --protocol spatial [--dump]
"""
from __future__ import annotations
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from ck5_experiments import OUT, TARGETS, get_folds, make_base, pick_base
from ck5c_twolevel import EST, SMALL
import ex1_candidates as e

FEATS = ["ds", "dc", "d30", "d7", "S", "n30"]
# name: (retrieval, acquisitions for the level, estimator, lambda, cross-target, spread, change-term inputs)
VARIANTS = {"A_full": ("base", "all", "val", "val", "val", "xcal", FEATS),
            "A_no_land": ("noland", "all", "val", "val", "val", "xcal", FEATS), "A_abs_loss": ("abs", "all", "val", "val", "val", "xcal", FEATS),
            "A_no_crossfit": ("nocf", "all", "val", "val", "val", "xcal", FEATS),
            "A_est_mean": ("base", "all", "mean", "val", "val", "xcal", FEATS), "A_est_weighted": ("base", "all", "weighted", "val", "val", "xcal", FEATS),
            "A_est_median": ("base", "all", "median", "val", "val", "xcal", FEATS),
            "A_acq30": ("base", "near", "val", "val", "val", "xcal", FEATS), "A_n05": ("base", 5, "val", "val", "val", "xcal", FEATS),
            "A_n10": ("base", 10, "val", "val", "val", "xcal", FEATS), "A_n20": ("base", 20, "val", "val", "val", "xcal", FEATS),
            "A_no_xt": ("base", "all", "val", "val", "never", "xcal", FEATS), "A_xt_always": ("base", "all", "val", "val", "always", "xcal", FEATS),
            "A_lam0": ("base", "all", "val", 0.0, "val", "xcal", FEATS), "A_lam1": ("base", "all", "val", 1.0, "val", "xcal", FEATS),
            "A_anom_season": ("base", "all", "val", "val", "val", "xcal", ["ds", "dc"]), "A_anom_noseason": ("base", "all", "val", "val", "val", "xcal", ["d30", "d7", "S", "n30"]),
            "A_val_spread": ("base", "all", "val", "val", "val", "val", FEATS)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--protocol", default="spatial", choices=["spatial", "station", "time", "basin"]); ap.add_argument("--dump", action="store_true")
    args = ap.parse_args(); rd = OUT / "results" / f"{args.protocol}_w30"; s = 0
    e.WINDOW = 90; p, G = e.build()
    p = p.merge(pd.read_csv(OUT / "data/folds.csv")[["station_id", "block"]], on="station_id").reset_index(drop=True)
    adoy = pd.to_datetime(p["acq_time"]).dt.dayofyear * 2 * np.pi / 365.25; p["a_sin"], p["a_cos"] = np.sin(adoy), np.cos(adoy)
    cols = [c for c in G["base"] if c != "adt"] + G["land"]; cols_nl = [c for c in G["base"] if c != "adt"]
    qcols = ["q_logn", "n_used", "dist_m", "frac_cloud", "frac_shadow", "frac_snow", "frac_cirrus_used", "q_spread", "cos_sza", "a_sin", "a_cos"]
    fold, runs = get_folds(p, args.protocol); near = (p["adt"] <= 30).values
    acq = ~p.duplicated(["station_id", "item_id"]).values
    acq_near = acq & p.groupby(["station_id", "item_id"])["adt"].transform("min").le(30).values  # acquisitions within 30 days of some visit
    rng = np.random.default_rng(0); rank = pd.Series(rng.random(len(p))).where(acq).groupby(p["station_id"]).rank().values  # random order of a station's acquisitions
    rows, dacq, dvis = [], [], []
    for f in runs:
        te, va = fold == f, fold == (f + 1) % 5; tr = ~te & ~va
        inner = np.full(len(p), -1)
        for i, (_, ix) in enumerate(GroupKFold(3).split(p[tr], groups=p.loc[tr, "block"])):
            inner[np.where(tr)[0][ix]] = i
        part = np.where(te, "te", np.where(va, "va", "tr")); store, models = {}, {}
        for t in TARGETS:
            ylog = np.log(p[t].where(p[t] > 0)); lab = ylog.notna().values & near
            vis_y = p[tr & lab].drop_duplicates("visit_id")[t].pipe(np.log); mu, sd = vis_y.mean(), vis_y.std(); z = ((ylog - mu) / sd).values
            if (tr & lab).sum() < 50 or (va & lab).sum() < 10:
                continue
            R = {}
            for rname, cc, loss in [("base", cols, None), ("noland", cols_nl, None), ("abs", cols, "absolute_error")]:
                hp = pick_base("B_gbm", p.loc[tr & lab, cc], z[tr & lab], p.loc[va & lab, cc], z[va & lab])
                mk = lambda: make_base("B_gbm", hp, s).set_params(**({"loss": loss} if loss else {}))
                full = mk().fit(p.loc[tr & lab, cc], z[tr & lab]); r = full.predict(p[cc])
                if rname == "base":
                    R["nocf"] = r.copy(); models[t] = {"model": full, "cols": cc, "mu": mu, "sd": sd}
                for i in range(3):
                    fit = tr & lab & (inner != i); r[inner == i] = mk().fit(p.loc[fit, cc], z[fit]).predict(p.loc[inner == i, cc])
                R[rname] = r
            W = {}
            for rname, r in R.items():
                vm = HistGradientBoostingRegressor(random_state=s, **SMALL).fit(p.loc[tr & lab, qcols], np.log((r - z)[tr & lab] ** 2 + 1e-3)); W[rname] = 1 / np.exp(vm.predict(p[qcols]))
            for name, (rname, aset, est, lam_o, xt, spread, feats) in VARIANTS.items():
                r, w = R[rname], W[rname]
                d = p[["visit_id", "station_id", "adt", "doy_sin", "doy_cos"]].assign(r=r, z=z, w=w, rw=r * w, part=part)
                am_ = acq if aset == "all" else acq_near if aset == "near" else acq & (rank <= aset)
                a = d[am_].groupby("station_id"); S = pd.DataFrame({"mean": a["r"].mean(), "weighted": a["rw"].sum() / a["w"].sum(), "median": a["r"].median()})
                vis = d[lab].groupby("visit_id").agg(st=("station_id", "first"), part=("part", "first"), z=("z", "first"), ds=("doy_sin", "first"), dc=("doy_cos", "first"))
                vis["L30"] = d[near].groupby("visit_id")["r"].mean(); vis["L7"] = d[d.adt <= 7].groupby("visit_id")["r"].mean(); vis["n30"] = d[near].groupby("visit_id").size()
                vis = vis.join(S, on="st"); vis = vis[vis["mean"].notna()]
                B = vis[vis.part == "va"]; best = est if est != "val" else min(EST, key=lambda c: ((B.z - B[c]) ** 2).mean())
                vis["S"] = vis[best]; vis["d30"], vis["d7"] = vis["L30"] - vis["S"], (vis["L7"] - vis["S"]).fillna(0)
                A = vis[vis.part == "tr"]; A = A[A.groupby("st")["z"].transform("size") >= 3]
                am = HistGradientBoostingRegressor(random_state=s, **{**SMALL, "learning_rate": 0.03}).fit(A[feats], A["z"] - A.groupby("st")["z"].transform("mean"))
                vis["anom"] = am.predict(vis[feats])
                store[name, t] = (vis, S["mean"], mu, sd, best)
                if name == "A_full" and args.dump:
                    x = d[acq & te][["station_id"]].assign(item_id=p.loc[acq & te, "item_id"], acq_time=p.loc[acq & te, "acq_time"], target=t, r=r[acq & te] * sd + mu, w=w[acq & te], fold=f)
                    dacq.append(x)
        for (name, t), (vis, _, mu, sd, best) in store.items():
            _, _, est, lam_o, xt, spread, feats = VARIANTS[name]
            X = pd.DataFrame({u: sm for (n2, u), (_, sm, _, _, _) in store.items() if n2 == name}).reindex(vis["st"]).set_index(vis.index)
            X = X.fillna(X.mean())  # a station without retrievals for another target (subset variants)
            A, B, T = vis.part == "tr", vis.part == "va", vis.part == "te"
            lams = [0.0, 0.5, 1.0] if lam_o == "val" else [lam_o]
            lam2 = min(lams, key=lambda l: ((vis.z - vis.S - l * vis.anom)[B] ** 2).mean()); m2 = vis.S + lam2 * vis.anom
            Sk = pd.Series(RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[A], vis.z[A]).predict(X), index=vis.index)
            lam5 = min(lams, key=lambda l: ((vis.z - Sk - l * vis.anom)[B] ** 2).mean()); m5 = Sk + lam5 * vis.anom
            use = xt == "always" or (xt == "val" and ((vis.z - m5)[B] ** 2).mean() < ((vis.z - m2)[B] ** 2).mean())
            m, lev, lam = (m5, Sk, lam5) if use else (m2, vis.S, lam2); AB = A | B
            sdv = np.sqrt(((vis.z - m)[B] ** 2).mean())
            sdx = np.sqrt(((vis.z - lev)[AB] ** 2).mean() * ((vis.z - m)[B] ** 2).mean() / ((vis.z - lev)[B] ** 2).mean())
            rows.append(pd.DataFrame({"model": name, "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu, "mean": m[T].values * sd + mu,
                                      "sd": (sdx if spread == "xcal" else sdv) * sd}))
            if name == "A_full" and args.dump:
                dvis.append(pd.DataFrame({"visit_id": vis.index[T], "station_id": vis.st[T].values, "target": t, "fold": f, "y": vis.z[T].values * sd + mu, "level": vis.S[T].values * sd + mu,
                                          "level_mean": vis["mean"][T].values * sd + mu, "level_xt": Sk[T].values * sd + mu, "anom": vis.anom[T].values * sd, "lam": lam, "xt_used": bool(use),
                                          "estimator": best, "mean": m[T].values * sd + mu, "sd": sdx * sd}))
        if args.dump:
            joblib.dump(models, rd / f"retrieval_fold{f}.joblib")
        print(f"fold {f} done", flush=True)
    out = pd.concat(rows, ignore_index=True); tmp = rd / "predictions_ablation.tmp"; out.to_csv(tmp, index=False); tmp.replace(rd / "predictions_ablation.csv")
    if args.dump:
        pd.concat(dacq, ignore_index=True).to_csv(rd / "dump_acq.csv", index=False); pd.concat(dvis, ignore_index=True).to_csv(rd / "dump_vis.csv", index=False)
    sc = out.assign(se=(out.y - out["mean"]) ** 2).groupby(["model", "target"]).se.mean().pow(0.5).groupby("model").mean().sort_values()
    print(sc.round(4).to_string()); print("ablation finished", flush=True)


if __name__ == "__main__":
    main()
