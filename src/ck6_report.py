"""CK6: per-record scoring of CK5 predictions.

Output: results/{protocol}/metrics.csv (model x target, mean and sd over seeds),
        results/{protocol}/paired.csv (block-bootstrap paired differences vs the reference model),
        results/{protocol}/strata.csv, results/{protocol}/coverage.csv, results/{protocol}/summary.md
Macro = unweighted mean over the targets with at least MIN_N labelled test records.
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

OUT = Path(os.environ.get("MTSPECT_OUT", Path(__file__).resolve().parents[1]))  # MTSPECT_OUT=.../ext selects the extended dataset
LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 1)
MIN_N = 200
REF = "M4_full"
PRIMARY = ["chl_a", "tn", "tp", "turbidity", "conductivity"]


def A(m, s):
    z = m / s
    return 2 * s * norm.pdf(z) + m * (2 * norm.cdf(z) - 1)


def crps_below(c, m, s):
    """CRPS of a normal forecast when all that is known is truth <= c: integral over x > c of (1 - F(x))^2."""
    a = (c - m) / s
    return s * (-a * norm.sf(a) ** 2 + 2 * norm.pdf(a) * norm.sf(a) - norm.sf(a * np.sqrt(2)) / np.sqrt(np.pi))


_x = np.linspace(0.3, 12, 200001)  # self-check against quadrature
assert abs(crps_below(0.3, 0.0, 1.0) - ((norm.sf(_x) ** 2).sum() * (_x[1] - _x[0]))) < 1e-4


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Adds per-record crps, nll, pit, se, ae (log space)."""
    y, m, s = df["y"].values, df["mean"].values, df["sd"].values
    z = (y - m) / s
    df["crps"] = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    df["nll"] = 0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2
    df["pit"] = norm.cdf(z)
    if "mix" in df and df["mix"].notna().any():
        ix = np.where(df["mix"].notna())[0]
        for i in ix:
            c = json.loads(df["mix"].iat[i]); w, mu, sd = map(np.array, (c["w"], c["mu"], c["sd"]))
            yi = y[i]
            df.iat[i, df.columns.get_loc("crps")] = (w * A(yi - mu, sd)).sum() - 0.5 * (w[:, None] * w[None] * A(mu[:, None] - mu[None], np.sqrt(sd[:, None] ** 2 + sd[None] ** 2))).sum()
            df.iat[i, df.columns.get_loc("nll")] = -np.log((w * norm.pdf(yi, mu, sd)).sum() + 1e-300)
            df.iat[i, df.columns.get_loc("pit")] = (w * norm.cdf(yi, mu, sd)).sum()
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


def strata_intervals(pred, cols, models, ref, targets, draws=1000):
    """RMSE of each model minus the reference within every stratum (macro over targets, as in strata.csv), with a paired
    spatial-block bootstrap 95% interval. Positive = the reference is better."""
    r = pred[pred.model.isin(models + [ref]) & pred.target.isin(targets)].groupby(["model", "target", "visit_id", "block"] + cols, observed=True)["se"].mean().reset_index()
    blocks = r["block"].unique(); rng = np.random.default_rng(0); B = len(blocks)
    W = np.array([np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(draws)])
    idx = pd.MultiIndex.from_product([blocks, targets])
    out = []
    for col in cols:
        for value, g in r.groupby(col, observed=True):
            res = {}
            for m, h in g.groupby("model"):
                t = h.groupby(["block", "target"])["se"].agg(["sum", "count"]).reindex(idx).fillna(0)
                S, N = (t[k].values.reshape(B, len(targets)) for k in ("sum", "count"))

                def macro(w):  # draws x targets; a target with no record in a draw is left out of that draw's mean
                    n = w @ N
                    return np.nanmean(np.sqrt(np.where(n > 0, (w @ S) / np.maximum(n, 1), np.nan)), axis=1)
                res[m] = (macro(np.ones((1, B)))[0], macro(W))
            for m in models:
                if m in res and ref in res:
                    # with under 10 blocks (coast: 4) many draws hold no record and an interval means nothing: leave it empty
                    lo, hi = np.percentile(res[m][1] - res[ref][1], [2.5, 97.5]) if g["block"].nunique() >= 10 else (np.nan, np.nan)
                    out.append({"by": col, "stratum": value, "model": m, "d_rmse": res[m][0] - res[ref][0], "lo": lo, "hi": hi, "blocks": int(g["block"].nunique())})
    return pd.DataFrame(out)


def load_predictions(rd):
    """The models of revision plan R1 only; nothing from the earlier runs without image features. GP fusion is the one
    variant chosen on validation. Every file is required: a missing one is an error, not a silently shorter table."""
    from score_plan import fusion_choice
    ck5 = pd.read_csv(rd / "predictions_img.csv", low_memory=False)
    gp = fusion_choice(rd)
    ck5 = ck5[~ck5["model"].str.match(r"M[234]_") | (ck5["model"] == gp)].copy()
    ck5.loc[ck5["model"] == gp, "model"] = "GP_fusion"
    slate = pd.read_csv(rd / "predictions_twolevel.csv", low_memory=False)
    slate = slate[~slate["model"].isin(["T3_twolevel_het", "T4_twolevel_xcal"])]
    rest = [pd.read_csv(rd / n, low_memory=False) for n in ("predictions_pooled_img.csv", "predictions_pooled_img_stn.csv", "predictions_ref.csv")]
    return pd.concat([ck5, slate] + rest, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--protocol", default="spatial"); ap.add_argument("--window", type=int, default=7); args = ap.parse_args()
    sfx = "" if args.window == 7 else f"_w{args.window}"
    rd = OUT / "results" / (args.protocol + sfx)
    pred = load_predictions(rd)
    vall = pd.read_csv(OUT / "data/insitu_visits.csv", parse_dates=["sample_time"])
    visits = vall[["visit_id", "station_id", "sample_time", "EnvironmentType"]]
    folds = pd.read_csv(OUT / "data/folds.csv")
    if args.protocol == "basin":  # revision plan H: the bootstrap resamples what the protocol holds out
        folds["block"] = folds["basin"]
    folds = folds[["station_id", "block"]]
    pairs = pd.read_csv(OUT / f"data/pairs{sfx}.csv", usecols=["visit_id", "station_id", "dt_days", "n_water", "n_core"])
    pairs["adt"] = pairs["dt_days"].abs()
    near = pairs.sort_values("adt").drop_duplicates("visit_id")[["visit_id", "adt", "n_water", "n_core"]]
    size = pairs.groupby("station_id")["n_water"].median().rename("st_water").reset_index()  # of 256 pixels in the window
    visits = visits.merge(size, on="station_id", how="left")
    npair = pairs.groupby("visit_id").size().rename("n_acq").reset_index()
    pred = pred.merge(visits, on="visit_id").merge(folds, on="station_id").merge(near, on="visit_id").merge(npair, on="visit_id")
    pred = score(pred)
    # below the quantification limit: the flag where the source has one (extended dataset), else the pile-up on log(1.0) = 0
    ltc = [c for c in vall.columns if c.endswith("_lt")]
    if ltc:
        lt = vall.melt("visit_id", ltc, "target", "lt"); lt["target"] = lt["target"].str[:-3]
        pred = pred.merge(lt, on=["visit_id", "target"], how="left"); pred["lt"] = pred["lt"].eq(True)
    else:
        pred["lt"] = pred["target"].isin(["tss", "chl_a"]) & (pred["y"].abs() < 1e-9)
    pred["crps_cens"] = np.where(pred["lt"], crps_below(pred["y"], pred["mean"], pred["sd"]), pred["crps"])  # shortcut: mixture forecasts use their moment-matched normal here
    global REF  # the proposed model is the reference once its predictions exist
    REF = "T7_twolevel_auto"  # SLATE

    rows = []
    for (model, seed, target), g in pred.groupby(["model", "seed", "target"]):
        rows.append({"model": model, "seed": seed, "target": target, **metrics(g)})
    per_seed = pd.DataFrame(rows)
    assert np.allclose(per_seed["r2"], 1 - per_seed["rmse_log"] ** 2 / per_seed["var_y"]), "R2 and RMSE disagree"
    assert per_seed.groupby(["target", "seed"])["n"].nunique().max() == 1, "models scored on different records"
    num = [c for c in per_seed.columns if c not in ("model", "seed", "target")]
    met = per_seed.groupby(["model", "target"])[num].mean().reset_index()
    sd = per_seed.groupby(["model", "target"])[["rmse_log", "crps", "r2"]].std().add_suffix("_seed_sd").reset_index()
    met = met.merge(sd, on=["model", "target"])
    clim = met[met.model == "M0_climatology"].set_index("target")["crps"]
    met["crpss_vs_clim"] = 1 - met["crps"] / met["target"].map(clim)
    met.to_csv(rd / "metrics.csv", index=False)

    n_t = met[met.model == "M0_climatology"].set_index("target")["n"]
    macro_targets = [t for t in n_t.index if n_t[t] >= MIN_N]
    macro = met[met.target.isin(macro_targets)].groupby("model")[["rmse_log", "mae_log", "r2", "r2_within", "spearman", "crps", "nll", "ece", "cov90", "crpss_vs_clim"]].mean()

    # block bootstrap on seed-averaged per-record scores; paired differences vs REF
    rec = pred.groupby(["model", "target", "visit_id", "block"])[["crps", "se"]].mean().reset_index()
    rec = rec[rec.target.isin(macro_targets)]
    blocks = rec["block"].unique(); rng = np.random.default_rng(0)
    by_block = {m: g.groupby(["block", "target"])[["crps", "se"]].agg(["sum", "count"]) for m, g in rec.groupby("model")}
    def macro_of(tab, draw):
        t = tab.reindex(pd.MultiIndex.from_product([blocks, macro_targets])).fillna(0)
        cnt = pd.Series(draw).value_counts().reindex(blocks).fillna(0).values
        wgt = np.repeat(cnt, len(macro_targets))
        s = (t.mul(wgt, axis=0)).groupby(level=1).sum()
        return (s[("crps", "sum")] / s[("crps", "count")]).mean(), np.sqrt(s[("se", "sum")] / s[("se", "count")]).mean()
    draws = [rng.choice(blocks, len(blocks)) for _ in range(1000)]
    boots = {m: np.array([macro_of(tab, d) for d in draws]) for m, tab in by_block.items()}
    paired = []
    for m, b in boots.items():
        d = b - boots[REF]
        paired.append({"model": m, "macro_crps": macro.loc[m, "crps"], "crps_ci_lo": np.percentile(b[:, 0], 2.5), "crps_ci_hi": np.percentile(b[:, 0], 97.5),
                       "d_crps_vs_ref": d[:, 0].mean(), "d_crps_lo": np.percentile(d[:, 0], 2.5), "d_crps_hi": np.percentile(d[:, 0], 97.5),
                       "d_rmse_vs_ref": d[:, 1].mean(), "d_rmse_lo": np.percentile(d[:, 1], 2.5), "d_rmse_hi": np.percentile(d[:, 1], 97.5),
                       "p_ref_better_crps": float((d[:, 0] > 0).mean())})
    paired = pd.DataFrame(paired).sort_values("macro_crps"); paired.to_csv(rd / "paired.csv", index=False)
    for r2 in [m for m in ["T6_twolevel_xt_xcal", "T7_twolevel_auto"] if m in boots]:  # same draws, a second reference: positive = worse than r2
        if r2 in boots:
            pd.DataFrame([{"model": m, "macro_crps": macro.loc[m, "crps"], "macro_rmse": macro.loc[m, "rmse_log"]}
                          | {f"d_{k}{q}": f((b - boots[r2])[:, i]) for i, k in enumerate(["crps", "rmse"])
                             for q, f in [("", np.mean), ("_lo", lambda x: np.percentile(x, 2.5)), ("_hi", lambda x: np.percentile(x, 97.5))]}
                          for m, b in boots.items()]).sort_values("macro_crps").round(4).to_csv(rd / f"paired_vs_{r2}.csv", index=False)

    # each component against the model without it (later minus earlier: negative = the component helps), same draws
    steps = [("T1_site_weighted", "T0_site_mean"), ("T2_twolevel", "T1_site_weighted"), ("T5_twolevel_xt", "T2_twolevel"), ("T6_twolevel_xt_xcal", "T5_twolevel_xt"), ("T7_twolevel_auto", "T6_twolevel_xt_xcal")]
    pd.DataFrame([{"with": a, "without": b} | {f"d_{k}{q}": f((boots[a] - boots[b])[:, i]) for i, k in enumerate(["crps", "rmse"])
                                                for q, f in [("", np.mean), ("_lo", lambda x: np.percentile(x, 2.5)), ("_hi", lambda x: np.percentile(x, 97.5))]}
                  for a, b in steps if a in boots and b in boots]).round(4).to_csv(rd / "nested.csv", index=False)
    # within-station R2 with a station bootstrap, for the two candidate models
    wi = []
    for (m, t), g in pred[pred.model.isin(["T2_twolevel", "T6_twolevel_xt_xcal", "T7_twolevel_auto"])].groupby(["model", "target"]):
        g = g.groupby(["visit_id", "station_id"])[["y", "mean"]].mean().reset_index()
        g = g[g.groupby("station_id")["y"].transform("size") >= 3]
        e = (g["y"] - g.groupby("station_id")["y"].transform("mean")); p = (g["mean"] - g.groupby("station_id")["mean"].transform("mean"))
        s = pd.DataFrame({"st": g["station_id"], "res": (e - p) ** 2, "tot": e ** 2}).groupby("st").sum().values
        b = [1 - s[i, 0].sum() / s[i, 1].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(1000))]
        wi.append({"model": m, "target": t, "stations": len(s), "r2_within": 1 - s[:, 0].sum() / s[:, 1].sum(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    pd.DataFrame(wi).round(4).to_csv(rd / "within.csv", index=False)

    # strata by real acquisition quality
    pred["dt_bin"] = pd.cut(pred["adt"], [-1, 1, 3, 7.01, 14, 30.01], labels=["<=1d", "1-3d", "3-7d", "7-14d", "14-30d"])
    pred["nw_bin"] = pd.cut(pred["n_water"], [0, 4, 30, 1e9], labels=["1-4px", "5-30px", ">30px"])
    pred["core_bin"] = np.where(pred["n_core"] > 0, "interior water px", "edge px only")
    pred["size_bin"] = pd.cut(pred["st_water"], [0, 29.99, 199.99, 1e9], labels=["small <30px", "medium 30-199px", "open >=200px"])
    et = pred["EnvironmentType"].fillna("unknown")
    pred["type_bin"] = np.select([et.eq("Lake"), et.isin(["River", "Stream", "Ditch"]), et.str.startswith("Coast")], ["lake", "river/stream/ditch", "coast"], "unknown")
    mth = pred["sample_time"].dt.month
    pred["season_bin"] = np.select([mth.isin([12, 1, 2, 3, 4]), mth.isin([5, 6, 7, 8, 9])], ["Dec-Apr", "May-Sep"], "Oct-Nov")
    strata = []
    for col in ["dt_bin", "nw_bin", "core_bin", "size_bin", "type_bin", "season_bin"]:
        s = pred[pred.target.isin(macro_targets)].groupby(["model", "target", col], observed=True).agg(n=("se", "size"), rmse_log=("se", lambda x: np.sqrt(x.mean())), crps=("crps", "mean"), sd_mean=("sd", "mean")).reset_index()
        s = s.groupby(["model", col], observed=True).agg(n=("n", "sum"), rmse_log=("rmse_log", "mean"), crps=("crps", "mean"), sd_mean=("sd_mean", "mean")).reset_index().rename(columns={col: "stratum"})
        s["by"] = col; strata.append(s)
    strata = pd.concat(strata); strata["n"] = (strata["n"] / pred["seed"].nunique()).round(); strata.to_csv(rd / "strata.csv", index=False)
    if (pred["model"] == "T7_twolevel_auto").any():
        strata_intervals(pred, ["dt_bin", "nw_bin", "core_bin", "size_bin", "type_bin", "season_bin"], ["B_gbm_all_land_img", "GP_fusion"], "T7_twolevel_auto", list(macro_targets)).round(4).to_csv(rd / "strata_ci.csv", index=False)
    met[["model", "target"] + [f"cov{int(p * 100)}" for p in LEVELS]].to_csv(rd / "coverage.csv", index=False)
    lim = []
    for (model, target), g in pred[pred.target.isin(pred.loc[pred["lt"], "target"].unique())].groupby(["model", "target"]):
        above = g[~g["lt"]]
        lim.append({"model": model, "target": target, "share_at_limit": 1 - len(above) / len(g), "crps_all": g["crps"].mean(), "crps_censored": g["crps_cens"].mean(),
                    "crps_above_limit": above["crps"].mean(), "rmse_all": np.sqrt(g["se"].mean()), "rmse_above_limit": np.sqrt(above["se"].mean())})
    lim = pd.DataFrame(lim).sort_values(["target", "crps_all"]); lim.to_csv(rd / "reporting_limit.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", "{:.3f}".format)
    lines = [f"# Results, protocol = {args.protocol}", "", f"Macro targets (n >= {MIN_N}): {macro_targets}", "",
             "## Labelled test records per target", n_t.astype(int).to_string(), "",
             "## Macro (mean over seeds)", macro.sort_values("crps").to_string(), "",
             "## Paired block bootstrap vs " + REF + " (positive d = worse than reference)", paired.to_string(index=False), ""]
    cols = ["model", "n", "stations", "rmse_log", "r2", "r2_within", "spearman", "mdsa_pct", "rmse_phys", "median_obs_phys", "crps", "crpss_vs_clim", "nll", "cov50", "cov90", "ece", "err_unc_spearman"]
    for t in sorted(met.target.unique(), key=lambda x: (x not in PRIMARY, x)):
        lines += [f"## {t}", met[met.target == t].sort_values("crps")[cols].to_string(index=False), ""]
    lines += ["## Strata (macro targets)", strata[strata.model.isin(["M0_climatology", "GP_fusion", "B_gbm_all_land_img", "T0_site_mean", REF])].to_string(index=False), ""]
    lines += ["## Records below the quantification limit: scored as exact (all), as censored, or dropped (above)", lim.to_string(index=False), ""]
    p = rd / "params_img.csv"
    if p.exists() and p.stat().st_size > 10:
        pr = pd.read_csv(p).groupby(["model", "target"])[["a", "ell_days", "a_variogram", "ell_variogram"]].mean()
        lines += ["## Drift parameters (standardised units; mean over folds and seeds)", pr.to_string(), ""]
    (rd / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
