"""Do frozen-encoder features help pooled boosting? Paired spatial-block bootstrap of each encoder variant (pooling chosen
on validation, as in ck9) minus pooled boosting with the proposed model's inputs. Writes ext/results/fm_gain.csv.
Negative = the encoder variant is better. Usage: python fm_gain.py   (MTSPECT_OUT=.../ext)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from ck5_experiments import OUT

BASE = "B_gbm_all_land"


def main():
    res = OUT / "results"
    val = pd.concat([pd.read_csv(res / f"{p}_w30/fm_val.csv") for p in ("spatial", "basin", "station", "time")]).groupby("model").val_rmse.mean()
    chosen = [min((f"{pre}{enc}_{pool}" for pool in "gw"), key=val.get) for pre in ("B_fm_", "B_fm_land_") for enc in ("rn", "vit")]
    visits = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "station_id"]).merge(pd.read_csv(OUT / "data/folds.csv")[["station_id", "block"]], on="station_id")
    use = ["model", "seed", "visit_id", "target", "y", "mean", "sd"]
    out = []
    for p in ("spatial", "basin", "station", "time"):
        rd = res / f"{p}_w30"
        d = pd.concat([pd.read_csv(rd / "predictions_fm.csv", usecols=use), pd.read_csv(rd / "predictions.csv", usecols=use).query("model == @BASE")], ignore_index=True)
        d = d[d.model.isin(chosen + [BASE])].merge(visits[["visit_id", "block"]], on="visit_id")
        z = (d.y - d["mean"]) / d.sd
        d["crps"] = d.sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        d["se"] = (d.y - d["mean"]) ** 2
        rec = d.groupby(["model", "target", "visit_id", "block"])[["crps", "se"]].mean().reset_index()
        keys = {m: set(zip(g.target, g.visit_id)) for m, g in rec.groupby("model")}
        assert all(k == keys[BASE] for k in keys.values()), f"{p}: models scored on different records"
        targets, blocks = sorted(rec.target.unique()), rec.block.unique()
        B, T = len(blocks), len(targets)
        rng = np.random.default_rng(0)
        W = np.vstack([np.ones(B)] + [np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(1000)])  # row 0: the data
        idx = pd.MultiIndex.from_product([blocks, targets])
        score = {}
        for m, g in rec.groupby("model"):
            t = g.groupby(["block", "target"])[["crps", "se"]].agg(["sum", "count"]).reindex(idx).fillna(0)
            n = W @ t[("se", "count")].values.reshape(B, T)
            score[m] = (((W @ t[("crps", "sum")].values.reshape(B, T)) / n).mean(1), np.sqrt((W @ t[("se", "sum")].values.reshape(B, T)) / n).mean(1))
        for m in chosen:
            for k, what in enumerate(("crps", "rmse")):
                diff = score[m][k] - score[BASE][k]
                out.append({"protocol": p, "model": m, "score": what, "model_value": score[m][k][0], "base_value": score[BASE][k][0],
                            "d": diff[0], "lo": np.percentile(diff[1:], 2.5), "hi": np.percentile(diff[1:], 97.5)})
    out = pd.DataFrame(out).round(4)
    out.to_csv(res / "fm_gain.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
