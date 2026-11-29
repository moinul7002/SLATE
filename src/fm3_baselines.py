"""FM3: pooled boosting on frozen-encoder embeddings (fm2_embed.py), same folds, test records and spread rule as CK5b.

For each encoder and pooling E in rn_g, rn_w, vit_g, vit_w (ResNet-50 MoCo / ViT-S DINO; global / water-weighted):
  B_fm_{E}        embedding (32 principal components, fitted on training pairs) + quality + time offset:
                  the encoder replaces the hand-made water spectrum
  B_fm_land_{E}   the inputs of the proposed model (water spectrum, quality, bank reflectance) + the embedding
One row per (visit, acquisition) pair within 30 days, prediction averaged per visit, 4-setting grid on the validation fold.
Output: results/{protocol}_w30/predictions_fm.csv (ck6_report.py merges it) and fm_val.csv (validation RMSE per model,
fold and target, used to choose the pooling). Usage: MTSPECT_OUT=.../ext python fm3_baselines.py --protocol spatial
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from ck5_experiments import K, OUT, TARGETS, get_folds, load, make_base, pick_base, recal_scale, screen
from ck5b_pooled_baselines import land_features

ENC = ["rn_g", "rn_w", "vit_g", "vit_w"]
NPC = 32


def pair_embeddings(v, DT, enc):
    """Embedding per pair in the order of load(); NaN where a chip is missing."""
    p = screen(pd.read_csv(OUT / "data/pairs_w30.csv"))[["visit_id", "station_id", "item_id", "dt_days"]]
    p["adt"] = p["dt_days"].abs(); p = p.sort_values(["visit_id", "adt"])
    idx = {vid: i for i, vid in enumerate(v["visit_id"])}; E = None; cache = {}
    for vid, g in p.groupby("visit_id"):
        sid = g["station_id"].iloc[0]
        if sid not in cache:
            f = OUT / f"data/emb/{sid}.npz"; d = np.load(f) if f.exists() else None
            cache[sid] = {} if d is None else dict(zip(d["item"], d[enc].astype(np.float32)))
        if E is None:
            dim = len(next(iter(cache[sid].values()))) if cache[sid] else None
            if dim is None:
                continue
            E = np.full(DT.shape + (dim,), np.nan, np.float32)
        assert np.allclose(DT[idx[vid], :len(g)], g["dt_days"].values), "pair order differs from load()"
        for j, it in enumerate(g["item_id"]):
            if it in cache[sid]:
                E[idx[vid], j] = cache[sid][it]
    return E


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--protocol", default="spatial", choices=["spatial", "station", "time", "basin"]); ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args(); rd = OUT / "results" / f"{args.protocol}_w30"
    v, Ylog, X, Q, DT, M = load("_w30"); fold, runs = get_folds(v, args.protocol)
    L = land_features("_w30", v, DT); vi, ji = np.where(M)
    Eall = {e: pair_embeddings(v, DT, e)[vi, ji] for e in ENC}
    print("pairs", len(vi), "with a chip", int(np.isfinite(Eall[ENC[0]][:, 0]).sum()), flush=True)
    rows, val = [], []
    for f in runs:
        te = np.where(fold == f)[0]; va = np.where(fold == (f + 1) % 5)[0]; tr = np.where((fold != f) & (fold != (f + 1) % 5))[0]
        mu_y, sd_y = np.nanmean(Ylog[tr], 0), np.nanstd(Ylog[tr], 0)
        sd_y = np.where(np.isnan(sd_y) | (sd_y == 0), 1.0, sd_y); mu_y = np.nan_to_num(mu_y); Yz = (Ylog - mu_y) / sd_y
        flat = M[tr]; mx, sx = X[tr][flat].mean(0), X[tr][flat].std(0) + 1e-9; mq, sq = Q[tr][flat].mean(0), Q[tr][flat].std(0) + 1e-9
        Fx, Fq = np.clip((X[vi, ji] - mx) / sx, -6, 6), np.concatenate([np.clip((Q[vi, ji] - mq) / sq, -6, 6), (np.abs(DT[vi, ji]) / 7.0)[:, None]], 1)
        Fl = np.nan_to_num(L[vi, ji], nan=-1.0); in_tr, in_va = np.isin(vi, tr), np.isin(vi, va)
        for e in ENC:
            E = Eall[e]; has = np.isfinite(E[:, 0]); pca = PCA(NPC, random_state=0).fit(E[in_tr & has])
            Z = np.full((len(E), NPC), np.nan, np.float32); Z[has] = pca.transform(E[has])  # boosting handles the missing rows
            for name, F in [(f"B_fm_{e}", np.concatenate([Z, Fq], 1)), (f"B_fm_land_{e}", np.concatenate([Fx, Fq, Fl, Z], 1))]:
                hps = {}
                for k in range(K):
                    ok, okv = in_tr & ~np.isnan(Yz[vi, k]), in_va & ~np.isnan(Yz[vi, k])
                    if ok.sum() >= 20:
                        hps[k] = pick_base("B_gbm", F[ok], Yz[vi[ok], k], F[okv], Yz[vi[okv], k])
                for s in range(args.seeds):
                    mean = np.zeros((len(v), K))
                    for k, hp in hps.items():
                        ok = in_tr & ~np.isnan(Yz[vi, k])
                        mean[:, k] = np.bincount(vi, make_base("B_gbm", hp, s).fit(F[ok], Yz[vi[ok], k]).predict(F), len(v)) / np.bincount(vi, minlength=len(v))
                    sc = recal_scale(Yz[va], mean[va], np.ones((len(va), K)))
                    for k, t in enumerate(TARGETS):
                        val.append({"model": name, "fold": f, "seed": s, "target": t, "val_rmse": float(np.sqrt(np.nanmean((Yz[va, k] - mean[va, k]) ** 2)))})
                        ok = ~np.isnan(Ylog[te, k])
                        rows.append(pd.DataFrame({"model": name, "seed": s, "visit_id": v["visit_id"].values[te][ok], "target": t, "y": Ylog[te, k][ok],
                                                  "mean": mean[te, k][ok] * sd_y[k] + mu_y[k], "sd_raw": np.nan, "sd": sc[k] * sd_y[k]}))
        print(f"fold {f} done", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(rd / "predictions_fm.csv", index=False); val = pd.DataFrame(val); val.to_csv(rd / "fm_val.csv", index=False)
    print(val.groupby("model").val_rmse.mean().round(4).to_string())


if __name__ == "__main__":
    main()
