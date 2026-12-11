"""Scores of SLATE and of its ablation variants from per-record predictions.

  python src/evaluate.py                       recompute the tables of results/ from predictions/ and check that they agree
  python src/evaluate.py PRED.csv VISITS.csv   macro scores of a new run of slate.py (VISITS.csv: the insitu_visits.csv it used)

Per target: the mean over seeds of the scores of each seed. Macro: the unweighted mean over the targets with at least MIN_N
test records. Station level: station means of seed-averaged records, stations with at least three visits.
y, mean and sd are in natural-log units of the concentration.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
P = "T7_twolevel_auto"  # SLATE
PROTOCOLS = ["spatial", "basin", "station", "time", "new25"]
LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 1)
MIN_N = 200
MACRO = ["crps", "rmse_log", "mae_log", "r2", "r2_within", "spearman", "cov50", "cov90", "nll", "ece", "sd_mean", "err_unc_spearman"]
TOL = 5e-3  # predictions are stored with five significant digits and the tables were computed before rounding (largest effect: median bias in percent)


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Adds per-record crps, nll, pit, se, ae (log space) of a normal forecast."""
    y, m, s = df["y"].values, df["mean"].values, df["sd"].values
    z = (y - m) / s
    df["crps"] = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    df["nll"] = 0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2
    df["pit"] = norm.cdf(z)
    df["se"] = (y - m) ** 2; df["ae"] = np.abs(y - m)
    return df


def metrics(g: pd.DataFrame) -> dict:
    y, m = g["y"].values, g["mean"].values
    yc = y - g.groupby("station_id")["y"].transform("mean").values
    mc = m - g.groupby("station_id")["mean"].transform("mean").values
    multi = g.groupby("station_id")["y"].transform("size").values >= 3
    cov = {f"cov{int(p * 100)}": float(((g["pit"] >= (1 - p) / 2) & (g["pit"] <= (1 + p) / 2)).mean()) for p in LEVELS}
    return {
        "n": len(g), "stations": g["station_id"].nunique(),
        "rmse_log": float(np.sqrt(g["se"].mean())), "mae_log": float(g["ae"].mean()),
        "r2": float(1 - g["se"].sum() / ((y - y.mean()) ** 2).sum()), "var_y": float(np.var(y)),
        "r2_within": float(1 - ((yc - mc)[multi] ** 2).sum() / (yc[multi] ** 2).sum()) if multi.sum() > 10 else np.nan,
        "spearman": float(spearmanr(y, m).statistic) if np.std(m) > 0 else 0.0,
        "mdsa_pct": float(100 * (np.exp(np.median(g["ae"])) - 1)),
        "bias_pct": float(100 * (np.exp(np.median(m - y)) - 1)),
        "rmse_phys": float(np.sqrt(np.mean((np.exp(y) - np.exp(m)) ** 2))),
        "median_obs_phys": float(np.exp(np.median(y))),
        "crps": float(g["crps"].mean()), "nll": float(g["nll"].mean()),
        "ece": float(np.mean([abs(cov[f"cov{int(p * 100)}"] - p) for p in LEVELS])),
        "err_unc_spearman": float(spearmanr(g["ae"], g["sd"]).statistic) if g["sd"].std() > 1e-9 else np.nan,
        "sd_mean": float(g["sd"].mean()), **cov,
    }


def tables(pred, visits):
    """Scores per model and target, macro scores per model, and station-level scores per model and target."""
    pred = score(pred.merge(visits[["visit_id", "station_id"]], on="visit_id", validate="m:1"))
    counts = pred[(pred.model == P) & (pred.seed == pred[pred.model == P].seed.min())].target.value_counts()
    targets = sorted(counts[counts >= MIN_N].index)  # the same rule for every row of the protocol
    per_seed = pd.DataFrame([{"model": m, "seed": s, "target": t, **metrics(g)} for (m, s, t), g in pred.groupby(["model", "seed", "target"])])
    met = per_seed.drop(columns="seed").groupby(["model", "target"]).mean().reset_index()
    macro = met[met.target.isin(targets)].groupby("model")[MACRO].mean().reset_index()
    rec = pred.groupby(["model", "target", "visit_id"]).agg(y=("y", "first"), mean=("mean", "mean"), station_id=("station_id", "first")).reset_index()
    site = []
    for (m, t), g in rec.groupby(["model", "target"]):
        st = g.groupby("station_id").agg(n=("y", "size"), obs=("y", "mean"), pred=("mean", "mean"))
        st = st[st.n >= 3]  # visits, not rows: seeds are already averaged
        if len(st) >= 10:
            top_o, top_p = st.obs >= st.obs.quantile(0.8), st.pred >= st.pred.quantile(0.8)
            site.append({"model": m, "target": t, "stations": len(st), "r2": 1 - ((st.obs - st.pred) ** 2).sum() / ((st.obs - st.obs.mean()) ** 2).sum(),
                         "spearman": spearmanr(st.obs, st.pred).statistic, "top20_precision": (top_o & top_p).sum() / top_p.sum(),
                         "factor2": (np.abs(st.obs - st.pred) <= np.log(2)).mean()})
    return met, macro, pd.DataFrame(site, columns=["model", "target", "stations", "r2", "spearman", "top20_precision", "factor2"])


def check():
    visits = pd.read_csv(ROOT / "data/insitu_visits_2023_2025.csv", usecols=["visit_id", "station_id"])
    worst = 0.0
    for prot in PROTOCOLS:
        pred = pd.concat([pd.read_csv(ROOT / f"predictions/{prot}/{n}.csv.gz") for n in ("slate_and_nested", "ablations")], ignore_index=True)
        met, macro, site = tables(pred, visits)
        for new, name, keys in ((met, "scores_by_target", ["model", "target"]), (macro, "scores_macro", ["model"]), (site, "scores_station_level", ["model", "target"])):
            old = pd.read_csv(ROOT / f"results/{name}.csv").query("protocol == @prot").set_index(keys)
            new = new.set_index(keys)
            assert set(new.index) == set(old.index), (prot, name, "rows differ")
            cols = [c for c in new.columns if c in old.columns]
            a, b = new[cols].astype(float), old.loc[new.index, cols].astype(float)
            assert (a.isna() == b.isna()).all().all(), (prot, name, "missing values differ")
            worst = max(worst, float(((a - b).abs() / (1 + b.abs())).max().max()))  # relative for large values, absolute for small ones
        print(prot, macro.set_index("model").loc[P, ["crps", "rmse_log", "r2", "cov90"]].round(3).to_dict(), flush=True)
    assert worst < TOL, worst
    print(f"the tables of results/ are reproduced for all five protocols (largest difference {worst:.1e})")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        _, macro, _ = tables(pd.read_csv(sys.argv[1], low_memory=False), pd.read_csv(sys.argv[2], usecols=["visit_id", "station_id"]))
        print(macro.set_index("model").round(3).T.to_string())
    else:
        check()
