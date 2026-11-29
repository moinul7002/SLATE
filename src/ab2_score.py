"""AB2: scores the ablation variants of ab1_ablation.py. Macro CRPS and RMSE per variant and the paired block-bootstrap
difference against the full model (variant minus full: positive = the variant is worse), same bootstrap as ck6_report.py.
Output: results/{protocol}_w30/ablation.csv. Usage: MTSPECT_OUT=.../ext python ab2_score.py --protocol spatial
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from ck5_experiments import OUT


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--protocol", default="spatial"); a = ap.parse_args(); rd = OUT / "results" / f"{a.protocol}_w30"
    d = pd.read_csv(rd / "predictions_ablation.csv")
    v = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "station_id"]).merge(pd.read_csv(OUT / "data/folds.csv")[["station_id", "block"]], on="station_id")
    d = d.merge(v[["visit_id", "block"]], on="visit_id"); z = (d.y - d["mean"]) / d.sd
    d["crps"] = d.sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)); d["se"] = (d.y - d["mean"]) ** 2
    n = d.groupby(["model", "target"]).size().unstack(); assert (n.nunique() == 1).all(), "variants scored on different records"
    targets = sorted(d.target.unique()); blocks = d.block.unique(); rng = np.random.default_rng(0)
    tabs = {m: g.groupby(["block", "target"])[["crps", "se"]].agg(["sum", "count"]).reindex(pd.MultiIndex.from_product([blocks, targets])).fillna(0) for m, g in d.groupby("model")}

    def macro(t, cnt):
        s = t.mul(np.repeat(cnt, len(targets)), axis=0).groupby(level=1).sum()
        return np.array([(s[("crps", "sum")] / s[("crps", "count")]).mean(), np.sqrt(s[("se", "sum")] / s[("se", "count")]).mean()])
    one = np.ones(len(blocks)); point = {m: macro(t, one) for m, t in tabs.items()}
    draws = [pd.Series(rng.choice(len(blocks), len(blocks))).value_counts().reindex(range(len(blocks))).fillna(0).values for _ in range(1000)]
    boot = {m: np.array([macro(t, c) for c in draws]) for m, t in tabs.items()}
    rows = []
    for m in tabs:
        dd = boot[m] - boot["A_full"]
        rows.append({"model": m, "crps": point[m][0], "rmse": point[m][1], "d_crps": point[m][0] - point["A_full"][0], "d_crps_lo": np.percentile(dd[:, 0], 2.5), "d_crps_hi": np.percentile(dd[:, 0], 97.5),
                     "d_rmse": point[m][1] - point["A_full"][1], "d_rmse_lo": np.percentile(dd[:, 1], 2.5), "d_rmse_hi": np.percentile(dd[:, 1], 97.5)})
    out = pd.DataFrame(rows).sort_values("crps").round(4); out.to_csv(rd / "ablation.csv", index=False); print(out.to_string(index=False))


if __name__ == "__main__":
    main()
