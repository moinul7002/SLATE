"""CF2: scores of the 2025 confirmation (FIXES.md, attempt 21). Same scoring as ck6: seed-averaged per-record CRPS and
squared error, macro over targets, paired block bootstrap with 1,000 draws. Writes conf/results/confirm.csv.
Usage: python cf2_confirm_score.py   (MTSPECT_OUT=.../conf)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm
from ck5_experiments import OUT, TARGETS

P, REF = "T7_twolevel_auto", "T6_twolevel_xt_xcal"
MODELS = [P, REF, "T2_twolevel", "B_gbm_all_land", "B_gbm_all_land_xcal", "B_rf_all_land"]


def type_intervals(d):
    """CRPS of each model minus the proposed one within a water type, with its paired block-bootstrap 95% interval."""
    out = []
    for ty, r in d.groupby(["type", "model", "target", "visit_id", "block"])["crps"].mean().reset_index().groupby("type"):
        targets, blocks = sorted(r.target.unique()), r.block.unique()
        idx = pd.MultiIndex.from_product([blocks, targets]); rng = np.random.default_rng(0)
        draws = [pd.Series(rng.choice(len(blocks), len(blocks))).value_counts().reindex(range(len(blocks))).fillna(0).values for _ in range(1000)]
        tab = {m: g.groupby(["block", "target"])["crps"].agg(["sum", "count"]).reindex(idx).fillna(0) for m, g in r.groupby("model")}

        def macro(t, w):
            s = t.mul(np.repeat(w, len(targets)), axis=0).groupby(level=1).sum()
            return (s["sum"] / s["count"]).mean()
        boot = {m: np.array([macro(t, w) for w in draws]) for m, t in tab.items()}
        for m, t in tab.items():
            lo, hi = np.nanpercentile(boot[m] - boot[P], [2.5, 97.5])
            out.append({"type": ty, "model": m, "d_type": round(float(macro(t, np.ones(len(blocks))) - macro(tab[P], np.ones(len(blocks)))), 4), "d_type_lo": round(float(lo), 4), "d_type_hi": round(float(hi), 4)})
    return pd.DataFrame(out)


def main():
    v = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "station_id", "EnvironmentType"], low_memory=False).merge(pd.read_csv(OUT / "data/folds.csv")[["station_id", "block"]], on="station_id")
    out, types = [], []
    for prot in ("y25", "new25"):
        rd = OUT / "results" / f"{prot}_w30"
        d = pd.concat([pd.read_csv(rd / f) for f in ("predictions_twolevel.csv", "predictions.csv") if (rd / f).exists()], ignore_index=True)
        d = d[d.model.isin(MODELS)].merge(v, on="visit_id")
        z = (d.y - d["mean"]) / d.sd
        d["crps"] = d.sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)); d["se"] = (d.y - d["mean"]) ** 2
        d["in90"] = z.abs() <= norm.ppf(0.95)
        rec = d.groupby(["model", "target", "visit_id", "block"])[["crps", "se", "in90"]].mean().reset_index()
        d["type"] = d["EnvironmentType"].replace({"Stream": "River", "Pond": "Lake"})  # by water type: seed-averaged records, macro over targets
        g = d.groupby(["type", "model", "target", "visit_id"])[["crps", "se"]].mean().groupby(["type", "model", "target"]).mean()
        tt = g.groupby(["type", "model"]).agg(crps=("crps", "mean"), rmse=("se", lambda s: float(np.sqrt(s).mean()))).round(4).reset_index()
        types.append(tt.merge(d.groupby("type").station_id.nunique().rename("stations"), on="type").merge(type_intervals(d), on=["type", "model"], how="left").assign(protocol=prot))
        keys = {m: set(map(tuple, g[["target", "visit_id"]].values)) for m, g in rec.groupby("model")}
        assert all(k == keys[P] for k in keys.values()), "models scored on different records"
        targets = [t for t in TARGETS if (rec[rec.model == P].target == t).sum() >= 30]
        blocks = rec.block.unique(); rng = np.random.default_rng(0)
        draws = [pd.Series(rng.choice(blocks, len(blocks))).value_counts().reindex(blocks).fillna(0).values for _ in range(1000)]
        idx = pd.MultiIndex.from_product([blocks, targets])

        def macro(g):
            t = g.groupby(["block", "target"])[["crps", "se"]].agg(["sum", "count"]).reindex(idx).fillna(0)
            def one(w):
                s = t.mul(np.repeat(w, len(targets)), axis=0).groupby(level=1).sum()
                return (s[("crps", "sum")] / s[("crps", "count")]).mean(), np.sqrt(s[("se", "sum")] / s[("se", "count")]).mean()
            return np.array(one(np.ones(len(blocks)))), np.array([one(w) for w in draws])
        res = {m: macro(g) for m, g in rec.groupby("model")}
        ch = pd.read_csv(rd / "twolevel_choices.csv")
        for m, (pt, bs) in res.items():
            dd = bs - res[P][1]; q = lambda a: (round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4))
            out.append({"protocol": prot, "model": m, "records": int((rec.model == m).sum()), "stations": int(d[d.model == m].station_id.nunique()), "blocks": len(blocks),
                        "crps": round(pt[0], 4), "rmse": round(pt[1], 4), "cov90": round(float(rec[rec.model == m].in90.mean()), 3),
                        "d_crps_vs_T7": round(float(pt[0] - res[P][0][0]), 4), "d_crps_lo": q(dd[:, 0])[0], "d_crps_hi": q(dd[:, 0])[1],
                        "d_rmse_vs_T7": round(float(pt[1] - res[P][0][1]), 4), "d_rmse_lo": q(dd[:, 1])[0], "d_rmse_hi": q(dd[:, 1])[1],
                        "in_sample_share": round(float(ch.in_sample.mean()), 3)})
    out = pd.DataFrame(out); out.to_csv(OUT / "results/confirm.csv", index=False); pd.concat(types).to_csv(OUT / "results/confirm_type.csv", index=False); print(out.to_string(index=False))


if __name__ == "__main__":
    main()
