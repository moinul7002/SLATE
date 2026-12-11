"""In-situ table of the 2023-2024 dataset, from the national download (fetch_insitu.py).

Cleaning: surface layer, shallowest sample, replicates averaged, events less than 6 h apart merged.
  {target}_lt   True when the value is flagged below the quantification limit (flag L: the value IS the limit)
Station set, fixed here from in-situ record counts and metadata only (no satellite data, no model result):
  (a) the stations of a preliminary download of the same database (data/stations_initial.csv), and
  (b) every inland station (lake, pond, river, stream, ditch) with at least MIN_CHL surface chlorophyll-a
      visits in 2023-2024, i.e. the national chlorophyll-a monitoring network.
Output: work/2023_2024/data/insitu_visits.csv, work/2023_2024/checkpoints/prepare_insitu.json
Usage: python src/prepare_insitu.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fetch_insitu import CODES, RAW

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "work/2023_2024"
FIRST = ROOT / "data/stations_initial.csv"  # stations kept in any case
MAX_SURFACE_DEPTH_M, MERGE_HOURS, MIN_CHL = 2.0, 6, 6
INLAND = ["Lake", "Pond", "River", "Stream", "Ditch"]
ANY_TARGET = False  # data_2025.py sets it: count visits of any target for the station rule


def main():
    df = pd.concat([pd.read_csv(RAW / f"results_{c}.csv", low_memory=False) for c in CODES], ignore_index=True).drop_duplicates()
    df["target"] = df["AnalyteCode"].map(CODES); df["station_id"] = df["Site_Id"]
    df["depth_m"] = pd.to_numeric(df["SampleDepthUpper_m"], errors="coerce")
    df = df[(df["depth_m"] <= MAX_SURFACE_DEPTH_M) & df["Value"].notna() & (df["Value"] >= 0)]
    df = df[~df["Flag"].fillna("").str.contains("G")]  # above the measurement range: no usable value
    # a filtered sample gives the dissolved fraction, not total nitrogen / phosphorus
    df = df[~(df["AnalyteCode"].isin(["PTOT", "NTOT"]) & df["DeterminationCode"].str.split(";").str[1].fillna("").str.startswith("F"))]
    df["lt"] = df["Flag"].fillna("").str.contains("L")
    df["sample_time"] = pd.to_datetime(df["Time"], utc=True)
    df = df[df["depth_m"] == df.groupby(["station_id", "sample_time", "target"])["depth_m"].transform("min")]

    sites = pd.read_csv(RAW / "sites.csv").rename(columns={"Site_Id": "station_id", "CoordEUREFFIN_WGS84_Lat": "lat", "CoordEUREFFIN_WGS84_Long": "lon", "Name": "name"})
    sites["lat"], sites["lon"] = pd.to_numeric(sites["lat"], errors="coerce"), pd.to_numeric(sites["lon"], errors="coerce")
    first = set(pd.read_csv(FIRST, usecols=["station_id"])["station_id"])
    n_chl = (df if ANY_TARGET else df[df.target == "chl_a"]).groupby("station_id")["sample_time"].nunique()
    inland = set(sites.loc[sites["EnvironmentType"].isin(INLAND), "station_id"])
    network = set(n_chl[n_chl >= MIN_CHL].index) & inland
    keep = first | network
    df = df[df["station_id"].isin(keep)]

    idx = ["station_id", "sample_time"]
    wide = df.pivot_table(index=idx, columns="target", values="Value", aggfunc="mean")
    lt = df.pivot_table(index=idx, columns="target", values="lt", aggfunc="max").reindex(wide.index).add_suffix("_lt")
    wide = wide.join(lt).join(df.groupby(idx)["depth_m"].min()).reset_index().sort_values(idx)
    new = (wide["station_id"] != wide["station_id"].shift()) | (wide["sample_time"].diff() > pd.Timedelta(hours=MERGE_HOURS))
    n_before = len(wide)
    agg = {c: "mean" for c in CODES.values()} | {f"{c}_lt": "max" for c in CODES.values()} | {"station_id": "first", "sample_time": "first", "depth_m": "min"}
    wide = wide.groupby(new.cumsum().values).agg(agg).reset_index(drop=True)
    assert (wide.groupby("station_id")["sample_time"].diff().dropna() > pd.Timedelta(hours=MERGE_HOURS)).all()
    for c in CODES.values():
        wide[f"{c}_lt"] = wide[f"{c}_lt"].eq(True) & wide[c].notna()

    meta = ["station_id", "lon", "lat", "name", "EnvironmentType", "Municipal", "LakeCode", "Lake", "WaterbasinCode", "WaterbodyType", "Depth_m"]
    wide = wide.merge(sites[meta], on="station_id", how="left")
    wide = wide[wide["lat"].notna() & wide["lon"].notna()].sort_values(idx).reset_index(drop=True)
    wide["in_first_dataset"] = wide["station_id"].isin(first)
    wide.insert(0, "visit_id", [f"V{i:06d}" for i in range(len(wide))])
    (EXT / "data").mkdir(parents=True, exist_ok=True); (EXT / "checkpoints").mkdir(exist_ok=True); (EXT / "results").mkdir(exist_ok=True)
    wide.to_csv(EXT / "data/insitu_visits.csv", index=False)

    st = wide.drop_duplicates("station_id")
    summary = {"visits": len(wide), "timestamps_before_merging_events": n_before, "stations": int(wide["station_id"].nunique()),
               "stations_first_dataset": int(st["in_first_dataset"].sum()), "stations_chl_network": int(len(network & set(st["station_id"]))),
               "date_min": str(wide["sample_time"].min()), "date_max": str(wide["sample_time"].max()),
               "labels_per_target": {t: int(wide[t].notna().sum()) for t in CODES.values()},
               "below_limit_per_target": {t: int(wide[f"{t}_lt"].sum()) for t in CODES.values()},
               "stations_per_target": {t: int(wide.loc[wide[t].notna(), "station_id"].nunique()) for t in CODES.values()},
               "environment_type": {str(k): int(v) for k, v in st["EnvironmentType"].value_counts(dropna=False).items()}}
    (EXT / "checkpoints/prepare_insitu.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
