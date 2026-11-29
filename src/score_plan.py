"""Revision plan E, F, H on all six protocols: every model, reference, ablation and screened run with every metric of the
paper, the primary comparisons with Holm correction. Writes ext/results/plan_{metrics_target,metrics_macro,site,type,
ablation,screening,primary}.csv (bias per model and target is bias_pct in metrics_target). Differences are other minus SLATE (positive = SLATE
better). Paired block bootstrap; basins are resampled for the basin protocol. Usage: python score_plan.py [--selftest]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

V2 = Path(__file__).resolve().parents[1]
P = "T7_twolevel_auto"
PROTOCOLS = [("ext", p) for p in ("spatial", "basin", "station", "time")] + [("conf", p) for p in ("y25", "new25")]
VARIANTS = ["visit30", "noprec", "noland", "nowater", "season", "absloss"]
MACRO = ["crps", "rmse_log", "mae_log", "r2", "r2_within", "spearman", "cov50", "cov90", "nll", "ece", "sd_mean", "err_unc_spearman", "crpss_vs_clim"]


def score(d):
    """Seed-averaged record scores with the scoring of ck6 (exact CRPS for the mixture forecasts of the MDN)."""
    from ck6_report import score as record_scores
    return record_scores(d.copy()).groupby(["target", "visit_id"])[["crps", "se"]].mean()


def paired(ref, other, block_of, draws=1000, seed=0):
    """Macro CRPS and RMSE of other minus ref on identical records: estimate, 95% interval, two-sided bootstrap p."""
    assert ref.index.sort_values().equals(other.index.sort_values()), "models scored on different records"
    other = other.reindex(ref.index)
    d = pd.DataFrame({"ca": ref.crps, "sa": ref.se, "cb": other.crps, "sb": other.se}).reset_index()
    d["block"] = d["visit_id"].map(block_of)
    assert d["block"].notna().all()
    blocks, targets = d["block"].unique(), sorted(d["target"].unique())
    B, T = len(blocks), len(targets)
    rng = np.random.default_rng(seed)
    W = np.vstack([np.ones(B)] + [np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(draws)])
    g = d.groupby(["block", "target"])
    idx = pd.MultiIndex.from_product([blocks, targets])
    n = W @ g.size().reindex(idx).fillna(0).values.reshape(B, T)
    S = g[["ca", "sa", "cb", "sb"]].sum().reindex(idx).fillna(0)
    mean = {k: (W @ S[k].values.reshape(B, T)) / np.where(n > 0, n, np.nan) for k in S.columns}
    out = {}
    for name, va, vb in (("crps", mean["ca"], mean["cb"]), ("rmse", np.sqrt(mean["sa"]), np.sqrt(mean["sb"]))):
        diff = np.nanmean(vb, 1) - np.nanmean(va, 1)
        boot = diff[1:]
        out[f"d_{name}"], out[f"{name}_lo"], out[f"{name}_hi"] = diff[0], np.percentile(boot, 2.5), np.percentile(boot, 97.5)
        out[f"{name}_p"] = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (draws + 1))
    return out


def within_interval(g, rng, draws=1000):
    """Station-bootstrap 95% interval of the within-station R2 as the tables report it: the mean over seeds of the
    per-seed value (not the R2 of seed-averaged predictions, which is higher). None with too few repeated visits."""
    boot = pick = None
    for _, v in g.groupby("seed"):
        v = v[v.groupby("station_id")["y"].transform("size") >= 3]
        if len(v) <= 10:
            return None
        e = v["y"] - v.groupby("station_id")["y"].transform("mean"); p = v["mean"] - v.groupby("station_id")["mean"].transform("mean")
        s = pd.DataFrame({"st": v["station_id"], "res": (e - p) ** 2, "tot": e ** 2}).groupby("st").sum().values
        pick = rng.integers(0, len(s), (draws, len(s))) if pick is None else pick  # the same stations for every seed
        b = 1 - s[:, 0][pick].sum(1) / s[:, 1][pick].sum(1)
        boot = b if boot is None else boot + b
    boot = boot / g["seed"].nunique()
    return np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1)
    out = np.empty(m); out[order] = adj
    return out


def selftest():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    idx = pd.MultiIndex.from_product([["a", "b"], range(300)], names=["target", "visit_id"])
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"crps": rng.random(600), "se": rng.random(600)}, index=idx)
    block = {i: i % 30 for i in range(300)}
    same = paired(ref, ref.copy(), block)
    assert same["d_crps"] == 0 and same["crps_p"] == 1.0 and same["rmse_lo"] == 0
    worse = paired(ref, ref + 0.3, block)
    assert worse["crps_lo"] > 0 and worse["rmse_lo"] > 0 and worse["crps_p"] < 0.01 and abs(worse["d_crps"] - 0.3) < 1e-9
    from ck6_report import metrics, score as record_scores
    n = 400; st = np.repeat(np.arange(40), 10); y = rng.normal(size=n) + st * 0.1
    g = pd.concat([pd.DataFrame({"seed": k, "visit_id": np.arange(n), "station_id": st, "target": "a", "y": y, "mean": 0.5 * y + rng.normal(size=n), "sd": 1.0}) for k in range(3)])
    lo, hi = within_interval(g, np.random.default_rng(0))
    point = np.mean([metrics(record_scores(v.reset_index(drop=True)))["r2_within"] for _, v in g.groupby("seed")])
    assert lo < point < hi and abs((lo + hi) / 2 - point) < 0.5 * (hi - lo), (lo, point, hi)
    print("score_plan selftest ok")


def blocks_of(root, prot):
    v = pd.read_csv(V2 / root / "data/insitu_visits.csv", usecols=["visit_id", "station_id"])
    f = pd.read_csv(V2 / root / "data/folds.csv")
    return dict(zip(v.visit_id, v.station_id.map(f.set_index("station_id")["basin" if prot == "basin" else "block"])))


def fusion_choice(rd, tag="_img"):
    """The fusion variant with the lowest validation likelihood over folds and seeds (plan C)."""
    files = sorted(rd.glob(f"fold*_val{tag}.csv"))
    return pd.concat([pd.read_csv(f) for f in files]).groupby("model").val_nll.mean().idxmin()


def read(rd, name, models=None):
    d = pd.read_csv(rd / name, low_memory=False)
    return d if models is None else d[d.model.isin(models)]


def table(pred, targets):
    """Every metric of the paper per model and target (mean over seeds), with a station-bootstrap interval for the
    within-station R2; site-level (station means) and water-type scores from seed-averaged records."""
    from ck6_report import metrics
    per_seed = pd.DataFrame([{"model": m, "seed": s, "target": t, **metrics(g)} for (m, s, t), g in pred.groupby(["model", "seed", "target"])])
    met = per_seed.groupby(["model", "target"])[[c for c in per_seed.columns if c not in ("model", "seed", "target")]].mean().reset_index()
    clim = met[met.model == "M0_climatology"].set_index("target")["crps"]
    met["crpss_vs_clim"] = 1 - met["crps"] / met["target"].map(clim)
    rec = pred.groupby(["model", "target", "visit_id"]).agg(y=("y", "first"), mean=("mean", "mean"), crps=("crps", "mean"), se=("se", "mean"),
                                                           station_id=("station_id", "first"), kind=("kind", "first")).reset_index()
    wi, site, kind = [], [], []
    rng = np.random.default_rng(0)
    for (m, t), g in pred.groupby(["model", "target"]):
        ci = within_interval(g, rng)
        if ci is not None:
            wi.append({"model": m, "target": t, "r2_within_lo": ci[0], "r2_within_hi": ci[1]})
    for (m, t), g in rec.groupby(["model", "target"]):
        st = g.groupby("station_id").agg(n=("y", "size"), obs=("y", "mean"), pred=("mean", "mean"))
        st = st[st.n >= 3]  # visits, not rows: seeds are already averaged
        if len(st) >= 10:
            top_o, top_p = st.obs >= st.obs.quantile(0.8), st.pred >= st.pred.quantile(0.8)
            site.append({"model": m, "target": t, "stations": len(st), "r2": 1 - ((st.obs - st.pred) ** 2).sum() / ((st.obs - st.obs.mean()) ** 2).sum(),
                         "spearman": spearmanr(st.obs, st.pred).statistic, "top20_precision": (top_o & top_p).sum() / top_p.sum(),
                         "factor2": (np.abs(st.obs - st.pred) <= np.log(2)).mean()})
        for k, h in g[g.kind != "other"].groupby("kind"):
            kind.append({"model": m, "target": t, "type": k, "n": len(h), "stations": h.station_id.nunique(), "rmse": np.sqrt(h.se.mean()), "crps": h.crps.mean(),
                         "r2": 1 - h.se.sum() / ((h.y - h.y.mean()) ** 2).sum() if h.y.std() > 0 else np.nan})
    met = met.merge(pd.DataFrame(wi), on=["model", "target"], how="left")
    macro = met[met.target.isin(targets)].groupby("model")[MACRO].mean().reset_index()
    return met, macro, pd.DataFrame(site, columns=["model", "target", "stations", "r2", "spearman", "top20_precision", "factor2"]), pd.DataFrame(kind)


def main():
    from ck6_report import MIN_N, load_predictions, score as record_scores
    out = {k: [] for k in ("metrics_target", "metrics_macro", "site", "type", "ablation", "screening", "primary", "target_paired")}

    def add(key, frame, prot, **more):
        out[key].append(frame.assign(protocol=prot, **more))

    for root, prot in PROTOCOLS:
        rd = V2 / root / "results" / f"{prot}_w30"
        block_of = blocks_of(root, prot)
        v = pd.read_csv(V2 / root / "data/insitu_visits.csv", low_memory=False, usecols=["visit_id", "station_id", "EnvironmentType"])
        et = v["EnvironmentType"].fillna("unknown")
        v["kind"] = np.select([et.eq("Lake"), et.isin(["River", "Stream", "Ditch"])], ["lake", "river"], "other")

        def prepare(d):
            return record_scores(d.reset_index(drop=True)).merge(v[["visit_id", "station_id", "kind"]], on="visit_id", validate="m:1")

        pred = load_predictions(rd)
        # E. ablation rows: nested chain (already in pred), the version without images, one change at a time
        extra = [read(rd, "predictions_twolevel_noimg.csv", [P]).assign(model="A_no_images")]
        extra += [read(rd, f"predictions_twolevel_{x}.csv", [P]).assign(model=f"A_{x}") for x in VARIANTS]
        pred = prepare(pd.concat([pred] + extra, ignore_index=True))
        counts = pred[(pred.model == P) & (pred.seed == pred[pred.model == P].seed.min())].target.value_counts()
        targets = sorted(counts[counts >= MIN_N].index)  # the same rule for every row of the protocol
        n = pred[pred.seed == pred.groupby("model").seed.transform("min")].groupby("model").size()
        assert n.nunique() == 1, (prot, "models scored on different records", n.to_dict())
        met, macro, site, kind = table(pred, targets)
        add("metrics_target", met, prot); add("metrics_macro", macro, prot, targets=len(targets)); add("site", site, prot); add("type", kind, prot)

        rec = {m: g.groupby(["target", "visit_id"])[["crps", "se"]].mean() for m, g in pred[pred.target.isin(targets)].groupby("model")}
        ref = rec[P]
        add("ablation", pd.DataFrame([{"model": m, **paired(ref, s, block_of)} for m, s in rec.items() if m != P]), prot)
        # per target: GP fusion against SLATE (the chlorophyll-a comparison of the text)
        add("target_paired", pd.DataFrame([{"model": "GP_fusion", "target": t, **paired(ref.loc[[t]], rec["GP_fusion"].loc[[t]], block_of)} for t in targets]), prot)
        # H. primary family
        rows = []
        for label, m in (("pooled boosting", "B_gbm_all_land_img"), ("GP fusion", "GP_fusion"), ("MDN", "B_MDN")):
            r = paired(ref, rec[m], block_of, draws=20000)
            rows.append({"against": label, **{k: r[k] for k in ("d_crps", "crps_lo", "crps_hi", "crps_p")}})
        add("primary", pd.DataFrame(rows), prot)

        # F. screened data: all six rows on the records that keep a screened acquisition, with every metric
        gp, gp_scr = fusion_choice(rd), fusion_choice(rd, "_img_scr")
        plain = lambda m, name: pred.loc[pred.model == m, ["model", "seed", "visit_id", "target", "y", "mean", "sd", "mix"]].assign(model=name)
        parts = [read(rd, "predictions_twolevel_scr.csv", [P]).assign(model=P),
                 read(rd, "predictions_pooled_img_scr.csv", ["B_gbm_all_land_img"]).assign(model="pooled boosting, screened"),
                 read(rd, "predictions_img_scr.csv", [gp_scr]).assign(model="GP fusion, screened"),
                 plain(P, "SLATE, unscreened"), plain("B_gbm_all_land_img", "pooled boosting, unscreened"), plain("GP_fusion", "GP fusion, unscreened"),
                 plain("M0_climatology", "M0_climatology")]
        keys = parts[0][["visit_id", "target"]].drop_duplicates()
        both = prepare(pd.concat([d.merge(keys, on=["visit_id", "target"]) for d in parts], ignore_index=True))
        m2, mac2, _, _ = table(both, [t for t in targets if t in set(keys.target)])
        srec = {m: g[g.target.isin(targets)].groupby(["target", "visit_id"])[["crps", "se"]].mean() for m, g in both.groupby("model")}
        inter = pd.DataFrame([{"model": m, **paired(srec[P], s, block_of)} for m, s in srec.items() if m != P])
        mac2 = mac2.merge(inter, on="model", how="left")
        add("screening", mac2, prot, records=len(keys), share_of_records=len(keys) / len(pred.loc[pred.model == P, ["visit_id", "target"]].drop_duplicates()),
            gp_variant=gp, gp_variant_screened=gp_scr)
        print(prot, "scored;", len(targets), "targets in the macro; GP fusion chosen on validation:", gp, "| screened:", gp_scr, flush=True)

    res = V2 / "ext/results"
    frames = {k: pd.concat(x, ignore_index=True) for k, x in out.items()}
    frames["primary"]["holm_p"] = holm(frames["primary"].crps_p)
    for name, d in frames.items():
        d.round(5).to_csv(res / f"plan_{name}.csv", index=False)
    print(frames["primary"][["protocol", "against", "d_crps", "crps_lo", "crps_hi", "holm_p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
