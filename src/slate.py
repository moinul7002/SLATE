"""SLATE (Site-Level And Temporal Estimation) and its nested models, on the folds of one protocol.

  r_j   retrieval from one acquisition: tuned boosting on water spectrum, quality, bank reflectance and image components,
        cross-fitted inside the training folds so that the stacked parts see out-of-sample retrievals
  T0_site_mean      mean of r_j over all acquisitions of the station
  T1_site_weighted  site level chosen on the validation fold among mean / precision-weighted / median;
                    the precision of r_j is learned from quality and season on cross-fitted residuals
  T2_twolevel       T1 + lambda * change-over-time term; the term is learned from how training stations
                    move around their own mean (season, local-minus-site retrieval); lambda in {0, .5, 1}
                    chosen on the validation fold
  T5_twolevel_xt    T2 whose site level may be a ridge combination of the satellite site levels of all seven targets,
                    taken per fold and target only when it wins on the validation fold
  T6_twolevel_xt_xcal  the T5 mean with a spread taken from cross-fitted residuals of the training blocks as well as
                    the validation fold
  T7_twolevel_auto  SLATE. T6, or the same model built on retrievals that are not cross-fitted (spread = validation RMSE),
                    whichever has the lower validation error per fold, target and seed. The change-over-time term is the
                    cross-fitted one in both. In-sample retrievals carry the level of a station, which helps only when
                    the test stations are in training (time hold-out).
T3_twolevel_het and T4_twolevel_xcal are two further spreads for T2, written for completeness and not used in the paper.
Every choice uses the validation fold. No in-situ value is a model input.
Environment: SLATE_OUT  dataset folder (work/2023_2024, or work/combined for new25)
             EMBED      vit_w (default) or none (no image features)
             VARIANT    one of visit30, noprec, noland, nowater, season, absloss: SLATE with one component changed
             SCREEN=1   clear acquisitions only
Writes results/{protocol}_w30/predictions_slate.csv and slate_choices.csv (a variant writes its own files).
Usage: python src/slate.py --protocol spatial|basin|station|time|new25 [--seeds 5]
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from common import OUT, TARGETS, get_folds, make_base, pick_base
import common as e

MODELS = ["T0_site_mean", "T1_site_weighted", "T2_twolevel", "T3_twolevel_het", "T4_twolevel_xcal", "T5_twolevel_xt", "T6_twolevel_xt_xcal", "T7_twolevel_auto"]
EST = ["mean", "weighted", "median"]
SMALL = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, early_stopping=True)


def crps(y, m, s):
    z = (y - m) / s
    return float((s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="spatial", choices=["spatial", "station", "time", "basin", "y25", "new25"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    path = OUT / "results" / f"{args.protocol}_w30" / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    e.WINDOW = 90  # every stored acquisition; the 30-day rule is applied to labels below
    p, G = e.build()
    p = p.merge(pd.read_csv(OUT / "data/folds.csv")[["station_id", "block"]], on="station_id").reset_index(drop=True)
    adoy = pd.to_datetime(p["acq_time"]).dt.dayofyear * 2 * np.pi / 365.25
    p["a_sin"], p["a_cos"] = np.sin(adoy), np.cos(adoy)
    cols = [c for c in G["base"] if c != "adt"] + G["land"]
    qcols = ["q_logn", "n_used", "dist_m", "frac_cloud", "frac_shadow", "frac_snow", "frac_cirrus_used", "q_spread", "cos_sza", "a_sin", "a_cos"]
    fold, runs = get_folds(p, args.protocol)
    p, fold = p[fold >= 0].reset_index(drop=True), fold[fold >= 0]  # the 2025 protocols leave rows out
    near = (p["adt"] <= 30).values
    acq = ~p.duplicated(["station_id", "item_id"]).values  # one row per acquisition, for site levels
    rows, picks, valrows = [], [], []
    # EMBED=vit_w (default) adds 32 principal components of the frozen ViT-S/16 embedding to the retrieval inputs,
    # EMBED=none leaves them out. VALONLY=1 writes only validation scores and never a test prediction.
    embed, valonly = os.environ.get("EMBED", "vit_w").replace("none", ""), os.environ.get("VALONLY", "") == "1"
    # ablation: one change to the model at a time; outputs go to their own file
    variant = os.environ.get("VARIANT", "")
    assert variant in ("", "visit30", "noprec", "noland", "nowater", "season", "absloss"), variant
    if variant == "noland":
        cols = [c for c in cols if c not in G["land"]]
    if variant == "nowater":  # no water spectrum, and no image features either
        cols = [c for c in cols if not c.startswith("r_B")]; embed = ""
    tag = (f"_{variant}" if variant else "" if embed else "_noimg") + ("_scr" if os.environ.get("SCREEN", "") == "1" else "")  # the run without images never overwrites SLATE
    ecols = [f"emb{i}" for i in range(32)] if embed else []
    if embed:
        d = {int(q.stem): np.load(q) for q in (OUT / "data/emb").glob("[0-9]*.npz")}
        look = {(s, str(i)): v for s, z in d.items() for i, v in zip(z["item"], z[embed].astype(np.float32))}
        Em = np.stack([look[(s, str(i))] for s, i in zip(p["station_id"], p["item_id"])])
    def retrieval(hp, s):
        est = make_base("B_gbm", hp, s)
        return est.set_params(loss="absolute_error") if variant == "absloss" else est

    for f in runs:
        te, va = fold == f, fold == (f + 1) % 5
        store = {}
        tr = ~te & ~va
        if embed:  # components fitted on the training acquisitions of this fold only
            from sklearn.decomposition import PCA
            p[ecols] = PCA(32, random_state=0).fit(Em[tr & acq]).transform(Em)
        rc = cols + ecols  # retrieval inputs
        inner = np.full(len(p), -1)
        for i, (_, ix) in enumerate(GroupKFold(3).split(p[tr], groups=p.loc[tr, "block"])):
            inner[np.where(tr)[0][ix]] = i
        for t in TARGETS:
            ylog = np.log(p[t].where(p[t] > 0)); lab = ylog.notna().values & near
            vis_y = p[tr & lab].drop_duplicates("visit_id")[t].pipe(np.log)
            mu, sd = vis_y.mean(), vis_y.std()
            z = ((ylog - mu) / sd).values
            if (tr & lab).sum() < 50 or (va & lab).sum() < 10:
                continue
            hp = pick_base("B_gbm", p.loc[tr & lab, rc], z[tr & lab], p.loc[va & lab, rc], z[va & lab])
            for s in range(args.seeds):
                r = np.full(len(p), np.nan)
                for i in range(3):
                    fit = tr & lab & (inner != i)
                    r[inner == i] = retrieval(hp, s).fit(p.loc[fit, rc], z[fit]).predict(p.loc[inner == i, rc])
                full = retrieval(hp, s).fit(p.loc[tr & lab, rc], z[tr & lab]); r[~tr] = full.predict(p.loc[~tr, rc])
                for mode, r in (("cf", r), ("in", full.predict(p[rc]))):  # cross-fitted retrievals, and in-sample ones for T7
                    vm = HistGradientBoostingRegressor(random_state=s, **SMALL).fit(p.loc[tr & lab, qcols], np.log((r - z)[tr & lab] ** 2 + 1e-3))
                    w = 1 / np.exp(vm.predict(p[qcols])) if variant != "noprec" else np.ones(len(p))
                    d = p[["visit_id", "station_id", "adt", "doy_sin", "doy_cos"]].assign(r=r, z=z, w=w, rw=r * w, part=np.where(te, "te", np.where(va, "va", "tr")))
                    a = d[acq].groupby("station_id")
                    S = pd.DataFrame({"mean": a["r"].mean(), "weighted": a["rw"].sum() / a["w"].sum(), "median": a["r"].median()})
                    S["s_sd"], S["s_n"] = a["r"].std().fillna(0), np.log(a.size())  # how much the station's retrievals disagree, and how many there are
                    vis = d[lab].groupby("visit_id").agg(st=("station_id", "first"), part=("part", "first"), z=("z", "first"), ds=("doy_sin", "first"), dc=("doy_cos", "first"))
                    vis["L30"] = d[near].groupby("visit_id")["r"].mean(); vis["L7"] = d[d.adt <= 7].groupby("visit_id")["r"].mean()
                    vis["n30"] = d[near].groupby("visit_id").size()
                    if variant == "visit30":  # the level of a visit comes only from acquisitions within 30 days of it
                        g = d[near].groupby("visit_id")
                        V = pd.DataFrame({"mean": g["r"].mean(), "weighted": g["rw"].sum() / g["w"].sum(), "median": g["r"].median(),
                                          "s_sd": g["r"].std().fillna(0), "s_n": np.log(g.size())})
                        vis = vis.join(V)
                        S = V  # the cross-target level then borrows visit levels
                    else:
                        vis = vis.join(S, on="st")
                    A, B = vis[vis.part == "tr"], vis[vis.part == "va"]
                    best = min(EST, key=lambda c: ((B.z - B[c]) ** 2).mean())  # site-level estimator, on validation
                    vis["S"] = vis[best]; vis["d30"], vis["d7"] = vis["L30"] - vis["S"], (vis["L7"] - vis["S"]).fillna(0)
                    A = vis[vis.part == "tr"]; A = A[A.groupby("st")["z"].transform("size") >= 3]
                    feats = ["ds", "dc"] if variant == "season" else ["ds", "dc", "d30", "d7", "S", "n30"]
                    am = HistGradientBoostingRegressor(random_state=s, **{**SMALL, "learning_rate": 0.03}).fit(A[feats], A["z"] - A.groupby("st")["z"].transform("mean"))
                    vis["anom"] = am.predict(vis[feats]); B = vis[vis.part == "va"]
                    lam = min([0.0, 0.5, 1.0], key=lambda l: ((B.z - B.S - l * B.anom) ** 2).mean())
                    preds = {"T0_site_mean": vis["mean"], "T1_site_weighted": vis["S"], "T2_twolevel": vis["S"] + lam * vis["anom"]}
                    pk = {"fold": f, "target": t, "seed": s, "site_estimator": best, "lambda": lam, **hp}
                    store[mode, t, s] = (vis, preds["T2_twolevel"], S["mean"], mu, sd, pk)
                    if mode == "in":
                        continue  # models T0 to T4 are reported with cross-fitted retrievals only
                    picks.append(pk)
                    # T3: same mean as T2, spread learned from where training-station errors are large, scaled on validation
                    m2 = preds["T2_twolevel"]; Atr = vis[vis.part == "tr"]; vis["ad30"] = vis["d30"].abs(); Atr = vis[vis.part == "tr"]; uf = ["s_sd", "s_n", "ad30"]
                    # three inputs and a linear model: a boosted 7-input version lost on validation for unseen stations
                    um = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Atr[uf], np.log((Atr.z - m2[Atr.index]) ** 2 + 1e-3))
                    sraw = pd.Series(np.sqrt(np.exp(um.predict(vis[uf]))), index=vis.index)
                    sd3 = sraw * np.sqrt((((B.z - m2[B.index]) / sraw[B.index]) ** 2).mean())
                    picks[-1].update(val_crps_T2=crps(B.z, m2[B.index], np.sqrt(((B.z - m2[B.index]) ** 2).mean())), val_crps_T3=crps(B.z, m2[B.index], sd3[B.index]))
                    T = vis.part == "te"
                    rows.append(pd.DataFrame({"model": "T3_twolevel_het", "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu,
                                              "mean": m2[T].values * sd + mu, "sd_raw": np.nan, "sd": sd3[T].values * sd}))
                    # T4: level error from every training block (retrievals there are cross-fitted) and the validation fold;
                    # the change-over-time term was fitted on the training visits, so its gain is taken from validation only
                    AB = vis[vis.part != "te"]; gain = ((B.z - m2[B.index]) ** 2).mean() / ((B.z - B.S) ** 2).mean()
                    sd4 = np.sqrt(((AB.z - AB.S) ** 2).mean() * gain)
                    rows.append(pd.DataFrame({"model": "T4_twolevel_xcal", "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu,
                                              "mean": m2[T].values * sd + mu, "sd_raw": np.nan, "sd": sd4 * sd}))
                    for name, m in preds.items():
                        sdv = np.sqrt(((B.z - m[B.index]) ** 2).mean())  # constant sd = validation RMSE
                        rows.append(pd.DataFrame({"model": name, "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu,
                                                  "mean": m[T].values * sd + mu, "sd_raw": np.nan, "sd": sdv * sd}))
        # T5: the site level of one target may borrow the satellite site levels of the others (ridge, fitted on training
        # stations, whose retrievals are cross-fitted). Used for a fold and target only if it wins on the validation fold.
        alt = {}
        for (mode, t, s), (vis, m2, _, mu, sd, pick) in sorted(store.items(), key=lambda kv: kv[0][0] != "in"):  # in-sample first, so T7 can compare
            X = pd.DataFrame({u: sm for (md, u, s2), (_, _, sm, _, _, _) in store.items() if s2 == s and md == mode})
            X = X.reindex(vis.index) if variant == "visit30" else X.reindex(vis["st"]).set_index(vis.index)
            A, B, T = vis.part == "tr", vis.part == "va", vis.part == "te"
            Sk = pd.Series(RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[A], vis.z[A]).predict(X), index=vis.index)
            an = store["cf", t, s][0]["anom"].reindex(vis.index)  # the change term always comes from cross-fitted retrievals: in-sample ones give a term that is useless on new visits
            if mode == "in":
                m2 = vis.S + min([0.0, 0.5, 1.0], key=lambda l: ((vis.z - vis.S - l * an)[B] ** 2).mean()) * an
            lam = min([0.0, 0.5, 1.0], key=lambda l: ((vis.z - Sk - l * an)[B] ** 2).mean())
            m5 = Sk + lam * an
            use = ((vis.z - m5)[B] ** 2).mean() < ((vis.z - m2)[B] ** 2).mean()
            m5 = m5 if use else m2; pick["cross_target"] = bool(use); v5 = ((vis.z - m5)[B] ** 2).mean()
            if mode == "in":
                alt[t, s] = (v5, m5[T].values * sd + mu, np.sqrt(v5) * sd, vis.index[T], m5[B].values * sd + mu); continue
            # T6: T5 mean, spread as in T4 (level error over training blocks and validation, times the validation gain of the change term)
            lev = Sk if use else vis.S; AB = A | B
            sd6 = np.sqrt(((vis.z - lev)[AB] ** 2).mean() * ((vis.z - m5)[B] ** 2).mean() / ((vis.z - lev)[B] ** 2).mean())
            rows.append(pd.DataFrame({"model": "T6_twolevel_xt_xcal", "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu,
                                      "mean": m5[T].values * sd + mu, "sd_raw": np.nan, "sd": sd6 * sd}))
            ins = (t, s) in alt and alt[t, s][0] < v5; pick["in_sample"] = bool(ins)
            pick["val_mse_T7"] = float(alt[t, s][0] if ins else v5)
            if valonly:  # the selected model's predictions on the validation visits, for intervals
                valrows.append(pd.DataFrame({"fold": f, "target": t, "seed": s, "visit_id": vis.index[B], "y": vis.z[B].values * sd + mu,
                                             "mean": alt[t, s][4] if ins else m5[B].values * sd + mu, "sd": alt[t, s][2] if ins else sd6 * sd}))
            assert not ins or (alt[t, s][3] == vis.index[T]).all()
            rows.append(pd.DataFrame({"model": "T7_twolevel_auto", "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu,
                                      "mean": alt[t, s][1] if ins else m5[T].values * sd + mu, "sd_raw": np.nan, "sd": alt[t, s][2] if ins else sd6 * sd}))
            rows.append(pd.DataFrame({"model": "T5_twolevel_xt", "seed": s, "visit_id": vis.index[T], "target": t, "y": vis.z[T].values * sd + mu,
                                      "mean": m5[T].values * sd + mu, "sd_raw": np.nan, "sd": np.sqrt(((vis.z - m5)[B] ** 2).mean()) * sd}))
        print(f"fold {f} done", flush=True)
    if tag and not valonly:
        new = pd.concat(rows, ignore_index=True)
        new.to_csv(path.with_name(f"predictions_slate{tag}.csv"), index=False); pd.DataFrame(picks).to_csv(path.with_name(f"slate_choices{tag}.csv"), index=False)
        print("wrote", len(new), "rows", flush=True); return
    if valonly:
        pd.DataFrame(picks).to_csv(path.with_name(f"valonly_{embed or 'none'}.csv"), index=False)
        pd.concat(valrows, ignore_index=True).to_csv(path.with_name(f"valpred_{embed or 'none'}.csv"), index=False)
        print("validation scores written", flush=True); return
    new = pd.concat(rows, ignore_index=True)
    tmp = path.with_name("predictions_slate.tmp"); new.to_csv(tmp, index=False); tmp.replace(path.with_name("predictions_slate.csv"))
    pd.DataFrame(picks).to_csv(path.with_name("slate_choices.csv"), index=False)
    print("appended", len(new), "rows"); print(pd.DataFrame(picks).groupby("target")[["lambda"]].mean().T.round(2).to_string())
    print(pd.DataFrame(picks).site_estimator.value_counts().to_dict(), "in-sample share", pd.DataFrame(picks).in_sample.mean())


if __name__ == "__main__":
    main()
