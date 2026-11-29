"""EX1: which satellite-only inputs help? Scored on VALIDATION folds only (test folds are never read here).

Engine: pooled gradient boosting (one row per visit-acquisition pair, mean per visit), spatial protocol.
Input groups, all computable for any water without in-situ data:
  base    water spectrum (log reflectance), quality, |dt|                (what every model has had so far)
  season  sin / cos of the visit's day of year
  land    bank vegetation / soil reflectance in the 320 m window
  site    station composite: median over all the station's acquisitions (spectrum, land, water extent, spread)
  anom    acquisition spectrum minus the station composite (the part that changes over time)
Output: results/ex1_candidates.csv (macro validation RMSE, CRPS-free; within-station R2)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ck5_experiments import BANDS, OUT, TARGETS, get_folds, screen

WINDOW = 30
LAND = ["land_B03", "land_B04", "land_B08", "land_B11", "land_frac"]


def build():
    v = pd.read_csv(OUT / "data/insitu_visits.csv", parse_dates=["sample_time"]).merge(pd.read_csv(OUT / "data/folds.csv"), on="station_id")
    p = screen(pd.read_csv(OUT / "data/pairs_w90.csv"))
    for b in BANDS:
        p[f"r_{b}"] = np.log(p[f"r_{b}"].clip(lower=1e-3))
    p["q_logn"] = np.log1p(p["n_water"]); p["q_spread"] = np.log(p["spread_b04"].clip(lower=1e-4)); p["adt"] = p["dt_days"].abs()
    spec = [f"r_{b}" for b in BANDS]
    acq = p.drop_duplicates(["station_id", "item_id"])  # composite over acquisitions, not over pairs
    comp = acq.groupby("station_id")[spec + LAND + ["q_logn"]].median().add_prefix("site_")
    comp["site_sd_B04"] = acq.groupby("station_id")["r_B04"].std(); comp["site_sd_B05"] = acq.groupby("station_id")["r_B05"].std()
    comp["site_n_acq"] = acq.groupby("station_id").size()
    p = p[p["adt"] <= WINDOW].merge(comp, left_on="station_id", right_index=True)
    for c in spec:
        p[f"anom_{c}"] = p[c] - p[f"site_{c}"]
    p = p.merge(v[["visit_id"] + [c for c in v.columns if c.startswith("fold_")] + TARGETS], on="visit_id"); p["sample_time"] = pd.to_datetime(p["sample_time"])
    doy = p["sample_time"].dt.dayofyear * 2 * np.pi / 365.25
    p["doy_sin"], p["doy_cos"] = np.sin(doy), np.cos(doy)
    groups = {"base": spec + ["cos_sza", "q_logn", "n_used", "dist_m", "frac_cloud", "frac_shadow", "frac_snow", "frac_cirrus_used", "q_spread", "adt"],
              "season": ["doy_sin", "doy_cos"], "land": LAND, "site": list(comp.columns), "anom": [f"anom_{c}" for c in spec]}
    return p, groups


def evaluate(p, cols, protocol="spatial", targets=TARGETS):
    """Macro validation RMSE (train-standardised log units) and within-station R2, averaged over the outer folds."""
    fold, runs = get_folds(p, protocol)
    out = []
    for f in runs:
        va, tr = fold == (f + 1) % 5, (fold != f) & (fold != (f + 1) % 5)
        for t in targets:
            y = np.log(p[t].where(p[t] > 0)); ok = y.notna()
            mu, sd = y[tr & ok].mean(), y[tr & ok].std()
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0).fit(p.loc[tr & ok, cols], (y[tr & ok] - mu) / sd)
            d = p.loc[va & ok, ["visit_id", "station_id"]].assign(y=(y[va & ok] - mu) / sd, p=m.predict(p.loc[va & ok, cols])).groupby("visit_id").agg(st=("station_id", "first"), y=("y", "first"), p=("p", "mean"))
            ya, pa = d.y - d.groupby("st").y.transform("mean"), d.p - d.groupby("st").p.transform("mean")
            multi = d.groupby("st").y.transform("size") >= 3
            out.append({"fold": f, "target": t, "rmse": np.sqrt(((d.y - d.p) ** 2).mean()), "r2": 1 - ((d.y - d.p) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum(),
                        "r2_within": 1 - ((ya - pa)[multi] ** 2).sum() / (ya[multi] ** 2).sum()})
    return pd.DataFrame(out)


if __name__ == "__main__":
    p, G = build()
    macro_t = [t for t in TARGETS if t != "chl_a"]  # chlorophyll-a is under the 200-record rule on most folds
    sets = {"base": ["base"], "+season": ["base", "season"], "+land": ["base", "land"], "+site": ["base", "site"], "+anom": ["base", "site", "anom"],
            "all": ["base", "season", "land", "site", "anom"], "site only (no acquisition spectrum)": ["site", "season"]}
    rows = []
    for name, gs in sets.items():
        r = evaluate(p, sum((G[g] for g in gs), []), targets=macro_t)
        rows.append({"inputs": name, **r[["rmse", "r2", "r2_within"]].mean().to_dict(), **{f"rmse_{t}": r[r.target == t].rmse.mean() for t in macro_t}})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "results/ex1_candidates.csv", index=False)
