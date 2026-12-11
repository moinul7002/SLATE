"""(visit, acquisition) pair table with water-pixel spectra and quality descriptors.

Input : data/insitu_visits.csv, data/s2/{station}.npz
Output: data/pairs_w{window}.csv, checkpoints/make_pairs_w{window}.json (includes the observability report)
Usage: python src/make_pairs.py --window 90

Water mask (fixed here, before any model): a 20 m pixel is water if SCL == 6, or SCL == 10
(thin cirrus) with MNDWI > 0. The spectrum is the median over the (up to) 9 water pixels nearest
the station. Acquisitions without a water pixel produce no pair; they are counted in the report.
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion

OUT = Path(os.environ.get("SLATE_OUT", Path(__file__).resolve().parents[1] / "work/2023_2024"))  # dataset folder: data/, results/, checkpoints/
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
TARGETS = ["turbidity", "tss", "colour", "chl_a", "tn", "tp", "conductivity"]
WINDOW_DAYS = 7
N_NEAREST = 9
LAND_BANDS = ["B03", "B04", "B08", "B11"]
FEATURES = [f"r_{b}" for b in BANDS] + ["cos_sza"]
QUALITY = ["n_water", "n_used", "dist_m", "frac_cloud", "frac_shadow", "frac_snow", "frac_cirrus_used", "spread_b04", "cos_sza"]


def station_obs(path: Path) -> pd.DataFrame:
    z = np.load(path, allow_pickle=False)
    meta = pd.DataFrame(json.loads(str(z["meta"])))
    if meta.empty:
        return meta
    scl, b10, b20, b60 = z["scl"], z["b10"].astype(np.float32), z["b20"].astype(np.float32), z["b60"].astype(np.float32)
    n = len(meta)
    # everything on the 20 m grid (16x16): 10 m -> 2x2 mean, 60 m -> nearest
    b10_20 = b10.reshape(n, 4, 16, 2, 16, 2).mean(axis=(3, 5))
    idx60 = np.clip(((np.arange(16) + 0.5) * 20 - 160 + 180) // 60, 0, 5).astype(int)
    b60_20 = b60[:, :, idx60][:, :, :, idx60]
    cube = {"B02": b10_20[:, 0], "B03": b10_20[:, 1], "B04": b10_20[:, 2], "B08": b10_20[:, 3],
            "B05": b20[:, 0], "B06": b20[:, 1], "B07": b20[:, 2], "B8A": b20[:, 3], "B11": b20[:, 4], "B12": b20[:, 5],
            "B01": b60_20[:, 0], "B09": b60_20[:, 1]}
    # L2A baseline >= 04.00 stores reflectance as (DN - 1000) / 10000
    offset = np.where(meta["baseline"].astype(float).values >= 4.0, 1000.0, 0.0)[:, None, None]
    refl = np.stack([(cube[b] - offset) / 1e4 for b in BANDS], axis=1)  # (n, 12, 16, 16)
    has_bands = (b20.reshape(n, -1) > 0).any(axis=1)
    g, s = refl[:, BANDS.index("B03")], refl[:, BANDS.index("B11")]
    mndwi = (g - s) / np.where(np.abs(g + s) < 1e-6, 1e-6, g + s)
    water = (scl == 6) | ((scl == 10) & (mndwi > 0))
    water &= has_bands[:, None, None]
    yy, xx = np.mgrid[0:16, 0:16]
    dist = np.hypot(yy - 7.5, xx - 7.5) * 20.0
    rows = []
    for i in range(n):
        row = {"item_id": meta.loc[i, "id"], "acq_time": meta.loc[i, "datetime"], "scene_cloud": meta.loc[i, "cloud"],
               "n_water": int(water[i].sum()),
               # interior water: all four neighbours are water too (window edge not counted against a pixel)
               "n_core": int(binary_erosion(water[i], border_value=1).sum()),
               "frac_cloud": float(np.isin(scl[i], [8, 9, 10]).mean()), "frac_shadow": float((scl[i] == 3).mean()),
               "frac_snow": float((scl[i] == 11).mean()),
               "cos_sza": float(np.cos(np.deg2rad(meta.loc[i, "sun_elev"])))}  # 'sun_elev' holds the solar zenith angle
        # bank context: clear vegetation / bare-soil pixels in the same window (what drains into the water here)
        land = np.isin(scl[i], [4, 5]) & has_bands[i]
        row["land_frac"] = float(land.mean())
        if land.sum() >= 3:
            for b in LAND_BANDS:
                row[f"land_{b}"] = float(np.median(refl[i, BANDS.index(b)][land]))
        if row["n_water"] > 0:
            d = np.where(water[i], dist, np.inf).ravel()
            pick = np.argsort(d)[: min(N_NEAREST, row["n_water"])]
            spec = refl[i].reshape(12, -1)[:, pick]
            for b, v in zip(BANDS, np.median(spec, axis=1)):
                row[f"r_{b}"] = float(v)
            row["n_used"] = len(pick)
            row["dist_m"] = float(d[pick].min())
            row["frac_cirrus_used"] = float((scl[i].ravel()[pick] == 10).mean())
            row["frac_mndwi_used"] = float((mndwi[i].ravel()[pick] > 0).mean())
            row["spread_b04"] = float(np.median(np.abs(spec[3] - np.median(spec[3]))))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--window", type=int, default=7); W = ap.parse_args().window
    sfx = "" if W == 7 else f"_w{W}"  # files of the 7-day window carry no suffix
    visits = pd.read_csv(OUT / "data/insitu_visits.csv", parse_dates=["sample_time"])
    visits["sample_time"] = visits["sample_time"].dt.tz_localize(None)
    pairs, obs_count = [], []
    # a wider fetch holds every acquisition of a narrower window; pairs are cut to +-W days below
    s2 = OUT / f"data/s2{sfx}" if (OUT / f"data/s2{sfx}").exists() else OUT / "data/s2_w90"
    for sid, v in visits.groupby("station_id"):
        p = s2 / f"{sid}.npz"
        if not p.exists():
            continue
        obs = station_obs(p)
        if obs.empty:
            obs_count.append({"station_id": sid, "acq": 0, "acq_water": 0}); continue
        obs["acq_time"] = pd.to_datetime(obs["acq_time"]).dt.tz_localize(None)
        obs_count.append({"station_id": sid, "acq": len(obs), "acq_water": int((obs["n_water"] > 0).sum())})
        ow = obs[obs["n_water"] > 0]
        if ow.empty:
            continue
        m = v[["visit_id", "station_id", "sample_time"]].merge(ow, how="cross")
        m["dt_days"] = (m["acq_time"] - m["sample_time"]).dt.total_seconds() / 86400.0
        pairs.append(m[m["dt_days"].abs() <= W])
    pairs = pd.concat(pairs, ignore_index=True)

    # Leakage guard: model inputs may only be satellite-derived columns.
    allowed = set(FEATURES) | set(QUALITY) | {"dt_days"}
    in_situ_cols = set(visits.columns) - {"visit_id", "station_id", "sample_time"}
    assert not (allowed & in_situ_cols), f"in-situ columns in the feature set: {allowed & in_situ_cols}"
    # stronger: the pair table carries no in-situ column at all, so no later stage can pick one up as a feature
    assert not (set(pairs.columns) & in_situ_cols), f"in-situ columns in the pair table: {set(pairs.columns) & in_situ_cols}"
    pairs.to_csv(OUT / f"data/pairs{sfx}.csv", index=False)

    oc = pd.DataFrame(obs_count)
    vis_with = pairs["visit_id"].nunique()
    lab = visits.set_index("visit_id")
    report = {
        "stations_with_s2_file": int(len(oc)), "stations_total": int(visits["station_id"].nunique()),
        "acquisitions_stored": int(oc["acq"].sum()), "acquisitions_with_water_pixel": int(oc["acq_water"].sum()),
        "stations_with_any_water_pixel": int((oc["acq_water"] > 0).sum()),
        "pairs": int(len(pairs)), "visits_total": int(len(visits)), "visits_with_pair": int(vis_with),
        "stations_with_pair": int(pairs["station_id"].nunique()),
        "pairs_per_visit_median": float(pairs.groupby("visit_id").size().median()),
        "visits_with_pair_by_month": {int(k): int(v) for k, v in pairs.drop_duplicates("visit_id")["sample_time"].dt.month.value_counts().sort_index().items()},
        "labelled_visits_with_pair": {t: int(lab.loc[pairs["visit_id"].unique(), t].notna().sum()) for t in TARGETS},
        "labelled_stations_with_pair": {t: int(lab.loc[pairs["visit_id"].unique()].dropna(subset=[t])["station_id"].nunique()) for t in TARGETS},
        "abs_dt_days_quantiles": {str(q): float(pairs["dt_days"].abs().quantile(q)) for q in [0.1, 0.5, 0.9]},
        "n_water_quantiles": {str(q): float(pairs["n_water"].quantile(q)) for q in [0.1, 0.5, 0.9]},
    }
    (OUT / f"checkpoints/make_pairs{sfx}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
