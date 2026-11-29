"""Image features in SLATE, validation visits only (FIXES.md, attempt 23): macro RMSE and CRPS with minus without,
per seed, and with a paired spatial-block bootstrap 95% interval on seed-averaged record scores (the test scoring).
Negative = the image features help. Writes ext/results/val_embed.csv. Usage: python val_ci.py [--selftest]
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from ck5_experiments import OUT


def scores(d):
    z = (d["y"] - d["mean"]) / d["sd"]
    return d.assign(crps=d["sd"] * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)), se=(d["y"] - d["mean"]) ** 2)


def compare(a, b, block_of, draws=1000):
    """a = without, b = with. Returns per-seed differences and the intervals of the seed-averaged difference."""
    key = ["fold", "target", "seed", "visit_id"]
    m = scores(a).set_index(key)[["crps", "se"]].join(scores(b).set_index(key)[["crps", "se"]], lsuffix="_a", rsuffix="_b", how="outer")
    assert not m.isna().any().any() and len(m) == len(a) == len(b), "the two runs scored different validation records"
    m = m.reset_index()
    per_seed = []
    for s, g in m.groupby("seed"):
        t = g.groupby("target")[["crps_a", "crps_b", "se_a", "se_b"]].mean()
        per_seed.append({"seed": s, "d_rmse": (np.sqrt(t.se_b) - np.sqrt(t.se_a)).mean(), "d_crps": (t.crps_b - t.crps_a).mean()})
    r = m.groupby(["target", "visit_id", "fold"])[["crps_a", "crps_b", "se_a", "se_b"]].mean().reset_index()
    r["block"] = r["visit_id"].map(block_of)
    blocks, targets = r["block"].unique(), sorted(r["target"].unique())
    B, T = len(blocks), len(targets)
    rng = np.random.default_rng(0)
    W = np.vstack([np.ones(B)] + [np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(draws)])  # row 0: the data
    t = r.groupby(["block", "target"])[["crps_a", "crps_b", "se_a", "se_b"]].sum().reindex(pd.MultiIndex.from_product([blocks, targets])).fillna(0)
    n = W @ r.groupby(["block", "target"]).size().reindex(pd.MultiIndex.from_product([blocks, targets])).fillna(0).values.reshape(B, T)
    mean = {k: (W @ t[k].values.reshape(B, T)) / np.where(n > 0, n, np.nan) for k in t.columns}
    out = {}
    for name, fa, fb, root in (("rmse", "se_a", "se_b", np.sqrt), ("crps", "crps_a", "crps_b", lambda x: x)):
        va, vb = np.nanmean(root(mean[fa]), 1), np.nanmean(root(mean[fb]), 1)
        diff = vb - va
        out[name] = {"without": va[0], "with": vb[0], "d": diff[0], "lo": np.percentile(diff[1:], 2.5), "hi": np.percentile(diff[1:], 97.5)}
    return pd.DataFrame(per_seed), out


def selftest():
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"fold": 0, "target": np.repeat(["a", "b"], 200), "visit_id": np.tile(np.arange(200), 2)})
    base = pd.concat([base.assign(seed=s) for s in range(3)], ignore_index=True)
    base["y"] = rng.normal(size=len(base)); base["mean"], base["sd"] = 0.0, 1.0
    block = {i: i % 20 for i in range(200)}
    seeds, out = compare(base, base.copy(), block)
    assert out["rmse"]["d"] == 0 and out["rmse"]["lo"] == 0 == out["rmse"]["hi"] and (seeds.d_crps == 0).all()
    better = base.assign(mean=base["y"] * 0.5)  # errors halved
    seeds, out = compare(base, better, block)
    assert out["rmse"]["hi"] < 0 and out["crps"]["hi"] < 0 and (seeds.d_rmse < 0).all()
    assert abs(out["rmse"]["with"] / out["rmse"]["without"] - 0.5) < 1e-12
    print("val_ci selftest ok")


def main():
    visits = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "station_id"]).merge(pd.read_csv(OUT / "data/folds.csv")[["station_id", "block"]], on="station_id")
    block_of = dict(zip(visits.visit_id, visits.block))
    rows = []
    for p in ("spatial", "basin", "station", "time"):
        rd = OUT / "results" / f"{p}_w30"
        seeds, out = compare(pd.read_csv(rd / "valpred_none.csv"), pd.read_csv(rd / "valpred_vit_w.csv"), block_of)
        for score, v in out.items():
            rows.append({"protocol": p, "score": score, **v, "seeds": len(seeds), "seeds_better": int((seeds[f"d_{score}"] < 0).sum()),
                         "d_seed_min": seeds[f"d_{score}"].min(), "d_seed_max": seeds[f"d_{score}"].max()})
        seeds.assign(protocol=p).round(5).to_csv(rd / "val_embed_seeds.csv", index=False)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "results/val_embed.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
