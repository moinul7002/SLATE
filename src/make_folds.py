"""Fold assignment. Spatial blocks with a guaranteed train-test separation.

Stations are clustered by single linkage on great-circle distance with threshold D km, so any two
stations in different blocks are more than D km apart. Blocks are assigned to 5 folds, balancing
the number of visits that have a satellite pair. D is the largest value in the candidate list for
which no block holds more than 25% of those visits. A station-grouped assignment is written as a
secondary, easier protocol, and whole river basins are assigned to folds for the basin protocol.
Output: data/folds.csv, checkpoints/make_folds.json. Usage: python src/make_folds.py
"""
from __future__ import annotations
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

OUT = Path(os.environ.get("SLATE_OUT", Path(__file__).resolve().parents[1] / "work/2023_2024"))  # dataset folder: data/, results/, checkpoints/
K = 5
CANDIDATES_KM = [50, 40, 30, 25, 20, 15, 10, 5]


def haversine(u, v):
    la1, lo1, la2, lo2 = map(np.deg2rad, [u[0], u[1], v[0], v[1]])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def assign(groups: pd.Series, weight: pd.Series) -> dict:
    """Greedy balanced assignment of groups to K folds, largest first."""
    load, out = np.zeros(K), {}
    for g, w in weight.groupby(groups).sum().sort_values(ascending=False).items():
        f = int(np.argmin(load)); out[g] = f; load[f] += w
    return out


def main() -> None:
    visits = pd.read_csv(OUT / "data/insitu_visits.csv")
    pairs = pd.read_csv(OUT / "data/pairs_w30.csv", usecols=["visit_id", "station_id"])  # the window used for the main results
    has_basin = "WaterbasinCode" in visits and visits["WaterbasinCode"].astype(str).str.match(r"\d").all()
    st = visits.drop_duplicates("station_id")[["station_id", "lat", "lon"] + (["WaterbasinCode"] if has_basin else [])].reset_index(drop=True)
    w = pairs.drop_duplicates("visit_id").groupby("station_id").size().reindex(st["station_id"]).fillna(0).reset_index(drop=True)
    Z = linkage(pdist(st[["lat", "lon"]].values, metric=haversine), method="single")
    chosen = None
    for d in CANDIDATES_KM:
        lab = pd.Series(fcluster(Z, t=d, criterion="distance"))
        share = w.groupby(lab).sum().max() / max(w.sum(), 1)
        if share <= 0.25 and lab.nunique() >= 3 * K:
            chosen = (d, lab); break
    assert chosen is not None, "no separation distance satisfies the block-size rule"
    d, lab = chosen
    st["block"] = lab.values
    st["fold_spatial"] = st["block"].map(assign(st["block"], w))
    st["fold_station"] = st["station_id"].map(assign(st["station_id"], w.set_axis(st.index)))
    if has_basin:  # whole main drainage basins stay together: no test water is up- or downstream of a training water
        st["basin"] = st.pop("WaterbasinCode").astype(str).str.extract(r"^(\d+)")[0]
        st["fold_basin"] = st["basin"].map(assign(st["basin"], w.set_axis(st.index)))
    st.to_csv(OUT / "data/folds.csv", index=False)
    summary = {"separation_km": d, "blocks": int(st["block"].nunique()), "stations": int(len(st)),
               "largest_block_share_of_paired_visits": round(float(w.groupby(lab).sum().max() / w.sum()), 3),
               "paired_visits_per_spatial_fold": [int(w[st["fold_spatial"] == f].sum()) for f in range(K)],
               "stations_per_spatial_fold": [int((st["fold_spatial"] == f).sum()) for f in range(K)]}
    if has_basin:
        summary |= {"main_basins": int(st["basin"].nunique()), "paired_visits_per_basin_fold": [int(w[st["fold_basin"] == f].sum()) for f in range(K)]}
    (OUT / "checkpoints/make_folds.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
