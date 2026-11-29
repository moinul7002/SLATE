"""Revision plan G (Section 4): what does the proposed model's own retrieval measure, and how does the error depend on the
averaging window, for retrievals trained on pairs within 1, 3, 7 and 30 days. Any of the six protocols, test records
predicted by retrievals that did not train on them, five seeds.
Retrieval inputs as in the model (water spectrum, quality, bank reflectance, image components). Writes results/
s4_window_{protocol}.csv, s4_site_time_{protocol}.csv and s4_points_{protocol}.csv (the one computation behind both correlation figures).
Usage: python s4_retrieval.py --protocol spatial [--selftest]   (MTSPECT_OUT=.../ext, or .../conf for y25 and new25)
"""
import sys
import numpy as np
import pandas as pd
from ck5_experiments import OUT, TARGETS, get_folds, make_base, pick_base
import ex1_candidates as e

TRAIN_DAYS, WINDOWS, NEAR, MIN_VISITS = [1, 3, 7, 30], [3, 5, 7, 10, 14, 21, 30, 45, 60, 90], 2, 5


def site_time(d):
    """Correlation between station means, and between deviations from them, with a station bootstrap."""
    d = d[d.groupby("station_id")["y"].transform("size") >= MIN_VISITS]
    dev = d[["y", "r"]] - d.groupby("station_id")[["y", "r"]].transform("mean")
    ids = d["station_id"].unique(); rng = np.random.default_rng(0)
    if len(ids) < 10:
        return {"visits": len(d), "stations": len(ids), "corr_within": np.nan, "within_lo": np.nan, "within_hi": np.nan, "corr_between": np.nan, "between_lo": np.nan, "between_hi": np.nan}
    parts = {s: (dev.loc[ix, ["y", "r"]].values, d.loc[ix, ["y", "r"]].values.mean(0)) for s, ix in d.groupby("station_id").groups.items()}

    def both(sample):
        w = np.concatenate([parts[s][0] for s in sample]); m = np.array([parts[s][1] for s in sample])
        return np.corrcoef(w[:, 0], w[:, 1])[0, 1], np.corrcoef(m[:, 0], m[:, 1])[0, 1]
    est = both(ids); boot = np.array([both(rng.choice(ids, len(ids))) for _ in range(1000)])
    return {"visits": len(d), "stations": len(ids), "corr_within": est[0], "within_lo": np.percentile(boot[:, 0], 2.5), "within_hi": np.percentile(boot[:, 0], 97.5),
            "corr_between": est[1], "between_lo": np.percentile(boot[:, 1], 2.5), "between_hi": np.percentile(boot[:, 1], 97.5)}


def selftest():
    rng = np.random.default_rng(3)
    st = np.repeat(np.arange(40), 8); level = rng.normal(size=40)[st]; change = rng.normal(size=320)
    d = pd.DataFrame({"station_id": st, "y": level + change, "r": level + 0.01 * rng.normal(size=320)})  # sees the site, not the change
    r = site_time(d)
    assert r["corr_between"] > 0.8 and abs(r["corr_within"]) < 0.15 and r["stations"] == 40 and r["visits"] == 320
    assert np.isnan(site_time(d[d.station_id < 3])["corr_within"])
    print("s4 selftest ok")


def main(protocol, res=None):
    from sklearn.decomposition import PCA
    e.WINDOW = 90
    p, G = e.build()
    unit = "basin" if protocol == "basin" else "block"  # the bootstrap resamples what the protocol holds out
    keep = pd.read_csv(OUT / "data/folds.csv")[["station_id", unit]].rename(columns={unit: "unit"})
    p = p.merge(keep, on="station_id").reset_index(drop=True)
    d = {int(q.stem): np.load(q) for q in (OUT / "data/emb").glob("[0-9]*.npz")}
    look = {(s, str(i)): v for s, z in d.items() for i, v in zip(z["item"], z["vit_w"].astype(np.float32))}
    Em = np.stack([look[(s, str(i))] for s, i in zip(p["station_id"], p["item_id"])])
    ecols = [f"emb{i}" for i in range(32)]
    cols = [c for c in G["base"] if c != "adt"] + G["land"] + ecols
    acq = ~p.duplicated(["station_id", "item_id"]).values
    fold, runs = get_folds(p, protocol)
    window, points, sitetime = [], [], []
    for t in TARGETS:
        ylog = np.log(p[t].where(p[t] > 0))
        first = p[ylog.notna()].drop_duplicates("visit_id")
        gmu, gsd = np.log(first[t]).mean(), np.log(first[t]).std()
        out = {T: np.full(len(p), np.nan) for T in TRAIN_DAYS}
        for f in runs:
            te, va = fold == f, fold == (f + 1) % 5
            tr = ~te & ~va & (fold >= 0)
            p[ecols] = PCA(32, random_state=0).fit(Em[tr & acq]).transform(Em)
            for T in TRAIN_DAYS:
                lab = ylog.notna().values & (p["adt"] <= T).values
                mu, sd = ylog[tr & lab].mean(), ylog[tr & lab].std()
                z = ((ylog - mu) / sd).values
                hp = pick_base("B_gbm", p.loc[tr & lab, cols], z[tr & lab], p.loc[va & lab, cols], z[va & lab])
                pred = np.mean([make_base("B_gbm", hp, s).fit(p.loc[tr & lab, cols], z[tr & lab]).predict(p.loc[te, cols]) for s in range(5)], 0)
                out[T][te] = pred * sd + mu
        for T in TRAIN_DAYS:
            q = p[["visit_id", "station_id", "unit", "adt"]].assign(y=(ylog - gmu) / gsd, r=(out[T] - gmu) / gsd)
            q = q[q.y.notna() & q.r.notna()]  # test records only
            # error against the averaging window, on the visits that have an acquisition within 3 days (the same set for every window)
            common = set(q.visit_id[q.adt <= WINDOWS[0]])
            q3 = q[q.visit_id.isin(common)]
            se = pd.DataFrame({w: (lambda g: (g.r.mean() - g.y.first()) ** 2)(q3[q3.adt <= w].groupby("visit_id")) for w in WINDOWS})
            block = q3.drop_duplicates("visit_id").set_index("visit_id")["unit"].reindex(se.index)
            window.append(se.assign(train_days=T, target=t, block=block.values).reset_index())
            near = q[q.adt <= NEAR].groupby("visit_id").agg(station_id=("station_id", "first"), y=("y", "first"), r=("r", "mean")).reset_index()
            sitetime.append({"train_days": T, "target": t, **site_time(near)})
            if T == 30:
                points.append(near.assign(target=t))
            print(t, T, "done", flush=True)
    res = res or OUT / "results"
    w = pd.concat(window, ignore_index=True)
    rows = []
    for (T, t), g in w.groupby(["train_days", "target"]):
        blocks = g.block.unique(); rng = np.random.default_rng(0)
        S = g.groupby("block")[WINDOWS].sum().reindex(blocks).values; n = g.groupby("block").size().reindex(blocks).values
        B = np.array([np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks)) for _ in range(1000)])
        boot = (B @ S) / (B @ n)[:, None]
        for i, wd in enumerate(WINDOWS):
            diff = boot[:, i] - boot[:, 0]
            rows.append({"train_days": T, "target": t, "window": wd, "visits": len(g), "mse": g[wd].mean(), "d_vs_3d": g[wd].mean() - g[WINDOWS[0]].mean(),
                         "lo": np.percentile(diff, 2.5), "hi": np.percentile(diff, 97.5)})
    pd.DataFrame(rows).round(5).to_csv(res / f"s4_window_{protocol}.csv", index=False)
    pd.DataFrame(sitetime).round(4).to_csv(res / f"s4_site_time_{protocol}.csv", index=False)
    pd.concat(points, ignore_index=True).to_csv(res / f"s4_points_{protocol}.csv", index=False)
    print("section 4 analysis written", flush=True)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main(sys.argv[sys.argv.index("--protocol") + 1])
