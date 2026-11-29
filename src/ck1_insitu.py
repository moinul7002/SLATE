"""CK1: clean in-situ table. One row per (station, sampling time), surface layer only.

Input : wq_pipeline/data/external/finland_syke_long.csv (raw SYKE long format, heavily duplicated)
Output: mtspect_v2/data/insitu_visits.csv, mtspect_v2/checkpoints/ck1_insitu.json
No satellite information and no model is involved here.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "mtspect_v2"
PARAMS = {
    "Turbidity": "turbidity",            # FNU
    "Suspended solids": "tss",           # mg/l
    "Colour number": "colour",           # mg/l Pt (CDOM proxy)
    "Chlorophyll a": "chl_a",            # ug/l
    "Total nitrogen": "tn",              # ug/l
    "Total phosphorous": "tp",           # ug/l
    "Conductivity": "conductivity",      # mS/m
    "Total organic carbon": "toc",       # mg/l
    "Temperature": "temperature",        # degC (used only to flag ice-cold water, never as a feature)
}
MAX_SURFACE_DEPTH_M = 2.0
MERGE_HOURS = 6


def layer_depth(s: str) -> float:
    """'0.1' -> 0.1 ; '0.0-2.0' (composite) -> upper bound of the range start."""
    try:
        return float(str(s).split("-")[0])
    except ValueError:
        return np.nan


def main() -> None:
    raw = pd.read_csv(ROOT / "wq_pipeline/data/external/finland_syke_long.csv", low_memory=False)
    n_raw = len(raw)
    df = raw.drop_duplicates()
    n_unique = len(df)
    df = df[df["parameter"].isin(PARAMS)].copy()
    df["target"] = df["parameter"].map(PARAMS)
    df["depth_m"] = df["layer"].map(layer_depth)
    df = df[df["depth_m"] <= MAX_SURFACE_DEPTH_M]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["value"].notna() & (df["value"] >= 0)]
    df["sample_time"] = pd.to_datetime(df["sample_date"], utc=True)
    # shallowest sample per (station, time, target); replicate values at that depth are averaged
    df = df.sort_values("depth_m")
    shallow = df.groupby(["station_id", "sample_time", "target"])["depth_m"].transform("min")
    df = df[df["depth_m"] == shallow]
    wide = df.pivot_table(index=["station_id", "sample_time"], columns="target", values="value", aggfunc="mean").reset_index()
    depth = df.groupby(["station_id", "sample_time"])["depth_m"].min().rename("depth_m").reset_index()
    wide = wide.merge(depth, on=["station_id", "sample_time"]).sort_values(["station_id", "sample_time"])
    # one sampling event is sometimes logged under two timestamps minutes apart: merge anything < MERGE_HOURS apart
    new = (wide["station_id"] != wide["station_id"].shift()) | (wide["sample_time"].diff() > pd.Timedelta(hours=MERGE_HOURS))
    n_before = len(wide)
    agg = {c: "mean" for c in wide.columns if c not in ("station_id", "sample_time", "depth_m")} | {"station_id": "first", "sample_time": "first", "depth_m": "min"}
    wide = wide.groupby(new.cumsum().values).agg(agg).reset_index(drop=True)
    assert (wide.groupby("station_id")["sample_time"].diff().dropna() > pd.Timedelta(hours=MERGE_HOURS)).all()

    st = pd.read_csv(ROOT / "wq_pipeline/data/external/finland_syke_stations.csv").drop_duplicates("station_id")
    meta_cols = ["station_id", "lake_id", "EnvironmentType", "WaterbasinCode", "Waterbasin", "WaterbodyType", "WaterManagementAreaCode"]
    meta = pd.read_csv(ROOT / "wq_pipeline/artifacts/release/finland_full_dataset.csv", usecols=meta_cols, low_memory=False).drop_duplicates("station_id")
    wide = wide.merge(st[["station_id", "lon", "lat", "name", "lakename", "municipality"]], on="station_id", how="left").merge(meta, on="station_id", how="left")
    wide = wide[wide["lat"].notna() & wide["lon"].notna()].sort_values(["station_id", "sample_time"]).reset_index(drop=True)
    wide.insert(0, "visit_id", [f"V{i:06d}" for i in range(len(wide))])
    for t in PARAMS.values():
        if t not in wide:
            wide[t] = np.nan
    wide.to_csv(OUT / "data/insitu_visits.csv", index=False)

    targets = [t for t in PARAMS.values() if t != "temperature"]
    summary = {
        "raw_rows": int(n_raw), "unique_rows": int(n_unique), "duplication_factor": round(n_raw / n_unique, 2),
        "visits": int(len(wide)), "timestamps_before_merging_events": int(n_before), "stations": int(wide["station_id"].nunique()),
        "date_min": str(wide["sample_time"].min()), "date_max": str(wide["sample_time"].max()),
        "labels_per_target": {t: int(wide[t].notna().sum()) for t in targets},
        "stations_per_target": {t: int(wide.loc[wide[t].notna(), "station_id"].nunique()) for t in targets},
        "environment_type": {str(k): int(v) for k, v in wide.drop_duplicates("station_id")["EnvironmentType"].value_counts(dropna=False).items()},
    }
    (OUT / "checkpoints/ck1_insitu.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
