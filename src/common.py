"""Shared by slate.py and retrieval_skill.py: dataset folder, targets, bands, the table of visit-acquisition pairs with the
model inputs, the folds of each protocol, and the retrieval estimator with its four settings.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

OUT = Path(os.environ.get("SLATE_OUT", Path(__file__).resolve().parents[1] / "work/2023_2024"))  # dataset folder: data/, results/, checkpoints/
TARGETS = ["turbidity", "tss", "colour", "chl_a", "tn", "tp", "conductivity"]
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
WINDOW = 30
LAND = ["land_B03", "land_B04", "land_B08", "land_B11", "land_frac"]


def screen(pairs):
    """Water screening, on only with SCREEN=1: little cloud, shadow and snow, at least 4 water pixels."""
    if os.environ.get("SCREEN", "") != "1":
        return pairs
    return pairs[(pairs["frac_cloud"] <= 0.2) & (pairs["frac_shadow"] <= 0.2) & (pairs["frac_snow"] <= 0.05) & (pairs["n_water"] >= 4)].reset_index(drop=True)


# Pair table with the model inputs, by group: base = water spectrum (log reflectance), quality, |dt|; season = sin / cos of the
# day of year of the visit; land = bank vegetation / soil reflectance in the 320 m window; site = station composite (median over
# all acquisitions of the station); anom = acquisition spectrum minus the composite. The retrieval of SLATE uses base and land.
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


def get_folds(v, protocol):
    """Fold id per visit and the list of test folds. 'time': test 2024, validate Oct-Dec 2023, train before."""
    if protocol == "time":
        t = pd.to_datetime(v["sample_time"])
        return np.where(t.dt.year == 2024, 0, np.where(t.dt.month >= 10, 1, 2)), [0]
    if protocol in ("y25", "new25"):  # records of 2025; -1 = row not used
        t = pd.to_datetime(v["sample_time"]); y25, new = (t.dt.year == 2025).values, v["fold_isnew"].values == 1
        if protocol == "y25":  # stations seen: the time hold-out moved one year on
            return np.where(new, -1, np.where(y25, 0, np.where((t.dt.year == 2024) & (t.dt.month >= 10), 1, 2))), [0]
        return np.where(new, np.where(y25, 0, -1), np.where(y25, -1, np.where(v["fold_spatial"] == 1, 1, 2))), [0]  # stations unseen
    return v[f"fold_{protocol}"].values, list(range(5))


BGRID = {"B_rf": [{"min_samples_leaf": l, "max_features": m} for l in (3, 10) for m in (1.0, 0.33)],
         "B_gbm": [{"learning_rate": lr, "max_leaf_nodes": n} for lr in (0.05, 0.1) for n in (7, 31)]}


def make_base(name, hp, s):
    if name == "B_rf":
        return RandomForestRegressor(300, n_jobs=-1, random_state=s, **hp)
    return HistGradientBoostingRegressor(max_iter=300, early_stopping=True, random_state=s, **hp)


def pick_base(name, Ftr, ytr, Fva, yva):
    """Four settings, chosen on the validation fold."""
    if len(yva) < 5:
        return BGRID[name][0]
    return min(BGRID[name], key=lambda hp: np.mean((make_base(name, hp, 0).fit(Ftr, ytr).predict(Fva) - yva) ** 2))
