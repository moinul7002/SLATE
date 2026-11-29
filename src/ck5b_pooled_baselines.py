"""CK5b: tree baselines that see every acquisition in the window, like the fused models.

One training row per (visit, acquisition) pair with the visit's label; the visit prediction is the
mean of its per-acquisition predictions. Same folds, standardisation and variance scaling as CK5.
Appends B_rf_all and B_gbm_all to results/{protocol}_w{W}/predictions.csv (re-run replaces them).
With --land the bank land-cover inputs of the two-level model are added (models B_rf_all_land, B_gbm_all_land),
so the pooled baselines and the proposed model see the same inputs. B_gbm_all[_land]_xcal is the boosting baseline with
the spread taken from cross-fitted residuals of the training blocks plus the validation fold, as T4 in ck5c.
Usage: python ck5b_pooled_baselines.py --protocol spatial --window 30 [--land], then ck6_report.py.
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from ck5_experiments import K, OUT, TARGETS, get_folds, load, make_base, pick_base, recal_scale, screen

MAKE = {"B_rf_all": "B_rf", "B_gbm_all": "B_gbm"}  # same estimators and grids as the nearest-acquisition baselines
LAND = ["land_B03", "land_B04", "land_B08", "land_B11", "land_frac"]


def land_features(sfx, v, DT):
    """Land inputs per pair, in the order load() stores pairs; taken from the 90-day pair table."""
    p = screen(pd.read_csv(OUT / f"data/pairs{sfx}.csv"))[["visit_id", "item_id", "dt_days"]]
    p = p.merge(pd.read_csv(OUT / "data/pairs_w90.csv", usecols=["visit_id", "item_id"] + LAND), on=["visit_id", "item_id"], how="left", validate="1:1")
    p["adt"] = p["dt_days"].abs(); p = p.sort_values(["visit_id", "adt"])
    idx = {vid: i for i, vid in enumerate(v["visit_id"])}; L = np.full(DT.shape + (len(LAND),), np.nan)
    for vid, g in p.groupby("visit_id"):
        assert np.allclose(DT[idx[vid], :len(g)], g["dt_days"].values), "pair order differs from load()"
        L[idx[vid], :len(g)] = g[LAND].values
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="spatial", choices=["spatial", "station", "time", "basin", "y25", "new25"])
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--land", action="store_true")
    args = ap.parse_args()
    sfx = "" if args.window == 7 else f"_w{args.window}"
    path = OUT / "results" / (args.protocol + sfx) / "predictions.csv"
    v, Ylog, X, Q, DT, M = load(sfx)
    fold, runs = get_folds(v, args.protocol)
    make = {n + "_land": b for n, b in MAKE.items()} if args.land else MAKE
    L = land_features(sfx, v, DT) if args.land else None
    vi, ji = np.where(M)  # one row per pair
    embed = os.environ.get("EMBED", "")  # image features, as in the proposed model (FIXES.md, attempt 23)
    if embed:
        from sklearn.decomposition import PCA
        from fm3_baselines import NPC, pair_embeddings
        E = pair_embeddings(v, DT, embed)[vi, ji]; assert np.isfinite(E[:, 0]).all(), "a pair has no embedding"
    station = os.environ.get("STATION", "") == "1"  # station-wide features: what the proposed model's site level sees
    if station:
        assert embed and args.land
        from fm3_baselines import ENC  # noqa: F401  (same embedding files)
        wide = screen(pd.read_csv(OUT / "data/pairs_w90.csv")).drop_duplicates(["station_id", "item_id"])
        bands = [c for c in wide.columns if c.startswith("r_B")]
        wide[bands] = np.log(wide[bands].clip(lower=1e-3))
        emb = {int(q.stem): np.load(q) for q in (OUT / "data/emb").glob("[0-9]*.npz")}
        look = {(s, str(i)): x for s, z in emb.items() for i, x in zip(z["item"], z[embed].astype(np.float32))}
        wE = np.stack([look[(s, str(i))] for s, i in zip(wide["station_id"], wide["item_id"])])
        sids = v["station_id"].values[vi]
        sw_spec = wide.groupby("station_id")[bands].mean().reindex(sids).values
        sw_emb = pd.DataFrame(wE).groupby(wide["station_id"].values).mean().reindex(sids).values
    rows = []
    for f in runs:
        te = np.where(fold == f)[0]; va = np.where(fold == (f + 1) % 5)[0]
        tr = np.where((fold != f) & (fold != (f + 1) % 5) & (fold >= 0))[0]  # -1: row left out (2025 protocols)
        mu_y, sd_y = np.nanmean(Ylog[tr], 0), np.nanstd(Ylog[tr], 0)
        sd_y = np.where(np.isnan(sd_y) | (sd_y == 0), 1.0, sd_y); mu_y = np.nan_to_num(mu_y)
        Yz = (Ylog - mu_y) / sd_y
        flat = M[tr]
        mx, sx = X[tr][flat].mean(0), X[tr][flat].std(0) + 1e-9
        mq, sq = Q[tr][flat].mean(0), Q[tr][flat].std(0) + 1e-9
        F = np.concatenate([np.clip((X[vi, ji] - mx) / sx, -6, 6), np.clip((Q[vi, ji] - mq) / sq, -6, 6), (np.abs(DT[vi, ji]) / 7.0)[:, None]], 1)
        if args.land:  # shortcut: missing land (no bank pixel) coded -1 for both tree models, fine for trees only
            F = np.concatenate([F, np.nan_to_num(L[vi, ji], nan=-1.0)], 1)
        in_tr, in_va = np.isin(vi, tr), np.isin(vi, va)
        if embed:  # components fitted on the training pairs of this fold only
            pca = PCA(NPC, random_state=0).fit(E[in_tr]); F = np.concatenate([F, pca.transform(E)], 1)
            if station:
                F = np.concatenate([F, sw_spec, pca.transform(sw_emb)], 1)
        inner = np.full(len(v), -1)
        for i, (_, ix) in enumerate(GroupKFold(3).split(tr, groups=v["block"].values[tr])):
            inner[tr[ix]] = i
        for name, base in make.items():
            hps = {}
            for k in range(K):
                ok, okv = in_tr & ~np.isnan(Yz[vi, k]), in_va & ~np.isnan(Yz[vi, k])
                if ok.sum() >= 20:
                    hps[k] = pick_base(base, F[ok], Yz[vi[ok], k], F[okv], Yz[vi[okv], k])
            for s in range(args.seeds):
                mean = np.zeros((len(v), K))
                for k, hp in hps.items():
                    ok = in_tr & ~np.isnan(Yz[vi, k])
                    p = make_base(base, hp, s).fit(F[ok], Yz[vi[ok], k]).predict(F)
                    mean[:, k] = np.bincount(vi, p, len(v)) / np.bincount(vi, minlength=len(v))
                sc = recal_scale(Yz[va], mean[va], np.ones((len(va), K)))  # constant sd = validation RMSE
                scx = None
                if base == "B_gbm":  # cross-fitted training predictions, for the spread only
                    oof = mean.copy()
                    for k, hp in hps.items():
                        for i in range(3):
                            fit = in_tr & ~np.isnan(Yz[vi, k]) & (inner[vi] != i); hold = inner[vi] == i
                            pp = make_base(base, hp, s).fit(F[fit], Yz[vi[fit], k]).predict(F[hold])
                            vh = np.unique(vi[hold]); oof[vh, k] = (np.bincount(vi[hold], pp, len(v)) / np.maximum(np.bincount(vi[hold], minlength=len(v)), 1))[vh]
                    trva = np.concatenate([tr, va]); scx = recal_scale(Yz[trva], oof[trva], np.ones((len(trva), K)))
                for k, t in enumerate(TARGETS):
                    ok = ~np.isnan(Ylog[te, k])
                    rows.append(pd.DataFrame({"model": name, "seed": s, "visit_id": v["visit_id"].values[te][ok], "target": t,
                                              "y": Ylog[te, k][ok], "mean": mean[te, k][ok] * sd_y[k] + mu_y[k],
                                              "sd_raw": np.nan, "sd": sc[k] * sd_y[k]}))
                    if scx is not None:
                        rows.append(rows[-1].assign(model=name + "_xcal", sd=scx[k] * sd_y[k]))
        print(f"fold {f} done", flush=True)
    new = pd.concat(rows, ignore_index=True)
    if embed:  # kept beside the runs without images; ck6 merges the file
        new["model"] = new["model"] + ("_stn" if station else "") + "_img"
        out = "predictions_pooled_img" + ("_stn" if station else "") + ("_scr" if os.environ.get("SCREEN", "") == "1" else "") + ".csv"
        path.parent.mkdir(parents=True, exist_ok=True); new.to_csv(path.with_name(out), index=False); print("wrote", len(new), "rows"); return
    if not path.exists():  # 2025 confirmation: CK5 is not run there, cf2 checks the records against the two-level file
        path.parent.mkdir(parents=True, exist_ok=True); new.to_csv(path, index=False); print("wrote", len(new), "rows"); return
    old = pd.read_csv(path)
    ref = old[(old.model == "B_rf") & (old.seed == 0)]
    assert len(new[(new.model == next(iter(make))) & (new.seed == 0)]) == len(ref), "test records differ from CK5"
    pd.concat([old[~old.model.isin(set(new.model))], new], ignore_index=True).to_csv(path, index=False)
    print("appended", len(new), "rows")


if __name__ == "__main__":
    main()
