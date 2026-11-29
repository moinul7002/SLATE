"""Revision plan D: references that use in-situ values. NEVER inputs of any model; reported as references.

REF_history   mean of the test station's own training values (only protocols whose test stations are in training)
REF_history_season   the same by season (Dec-Apr, May-Sep, Oct-Nov), station mean where the season is missing
REF_idw       inverse-distance mean of the training means of the 5 nearest other stations (all six protocols)
REF_season    one annual cycle per target fitted over all training records: no satellite, no station (all six)
Spread: RMSE of the same predictor on the validation records of the fold, per target. Test records: those of the
proposed model. Writes results/{protocol}_w30/predictions_ref.csv (ck6 merges it).
Usage: python ref_insitu.py [--selftest]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

V2 = Path(__file__).resolve().parents[1]
PROTOCOLS = [("ext", p) for p in ("spatial", "basin", "station", "time")] + [("conf", p) for p in ("y25", "new25")]
SEASON = {12: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 2, 11: 2}


def km(a, b):
    """Great-circle distances between rows of a and b (lat, lon in degrees)."""
    a, b = np.radians(a)[:, None, :], np.radians(b)[None, :, :]
    h = np.sin((a[..., 0] - b[..., 0]) / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((a[..., 1] - b[..., 1]) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def history(train, query, by):
    """Mean of the training values sharing the columns `by`; NaN where there are none."""
    return train.groupby(by)["y"].mean().reindex(pd.MultiIndex.from_frame(query[by]) if len(by) > 1 else query[by[0]]).values


def idw(train, query, pos, k=5):
    out = np.full(len(query), np.nan)
    for t, q in query.groupby("target"):
        m = train[train.target == t].groupby("station_id")["y"].mean()
        stations = q["station_id"].unique()
        d = km(pos.loc[stations].values, pos.loc[m.index].values)
        d[stations[:, None] == m.index.values[None, :]] = np.inf  # never the station itself
        near = np.argsort(d, 1)[:, :k]
        w = 1 / np.maximum(np.take_along_axis(d, near, 1), 0.1)
        value = pd.Series((w * m.values[near]).sum(1) / w.sum(1), index=stations)
        out[query.index.get_indexer(q.index)] = value.reindex(q["station_id"]).values
    return out


def season(train, query):
    """First annual harmonic per target, fitted on training records."""
    out = np.full(len(query), np.nan)
    basis = lambda d: np.column_stack([np.ones(len(d)), np.sin(2 * np.pi * d["doy"] / 365.25), np.cos(2 * np.pi * d["doy"] / 365.25)])
    for t, q in query.groupby("target"):
        tr = train[train.target == t]
        out[query.index.get_indexer(q.index)] = basis(q) @ np.linalg.lstsq(basis(tr), tr["y"].values, rcond=None)[0]
    return out


def selftest():
    train = pd.DataFrame({"station_id": [1, 1, 2, 3], "target": "a", "season": [0, 1, 0, 0], "y": [1.0, 3.0, 10.0, 20.0]})
    query = pd.DataFrame({"station_id": [1, 4], "target": "a", "season": [1, 0]})
    pos = pd.DataFrame({"lat": [60.0, 61.0, 62.0, 60.001], "lon": [25.0] * 4}, index=[1, 2, 3, 4])
    assert history(train, query, ["station_id", "target"])[0] == 2.0 and np.isnan(history(train, query, ["station_id", "target"])[1])
    assert history(train, query, ["station_id", "target", "season"])[0] == 3.0
    v = idw(train, query, pos, k=1)
    assert v[0] == 10.0 and v[1] == 2.0, v  # station 1 borrows its nearest OTHER station; station 4 sits next to station 1
    d = pd.DataFrame({"target": "a", "doy": np.arange(1, 360, 7)}); d["y"] = 2 + np.sin(2 * np.pi * d.doy / 365.25)
    assert np.allclose(season(d, d), d.y)
    print("ref_insitu selftest ok")


def main():
    from ck5_experiments import TARGETS, get_folds
    for root, prot in PROTOCOLS:
        rd = V2 / root / "results" / f"{prot}_w30"
        v = pd.read_csv(V2 / root / "data/insitu_visits.csv", low_memory=False, parse_dates=["sample_time"])
        folds = pd.read_csv(V2 / root / "data/folds.csv")
        v = v.merge(folds.drop(columns=[c for c in ("lat", "lon") if c in folds and c in v]), on="station_id", how="left")
        rec_file = rd / "predictions_twolevel_noimg.csv"
        rec = pd.read_csv(rec_file if rec_file.exists() else rd / "predictions_twolevel.csv", usecols=["model", "seed", "visit_id", "target", "y"])
        rec = rec[(rec.model == "T7_twolevel_auto") & (rec.seed == 0)]
        v = v[v.visit_id.isin(rec.visit_id) | v[TARGETS].notna().any(axis=1)].reset_index(drop=True)
        fold, runs = get_folds(v, prot)
        pos = folds.set_index("station_id")[["lat", "lon"]] if "lat" in folds else v.drop_duplicates("station_id").set_index("station_id")[["lat", "lon"]]
        long = v.assign(fold=fold, season=v.sample_time.dt.month.map(SEASON), doy=v.sample_time.dt.dayofyear).melt(["visit_id", "station_id", "season", "doy", "fold"], TARGETS, "target", "value")
        long = long[long.value > 0].assign(y=lambda d: np.log(d.value)).reset_index(drop=True)
        names = ["REF_idw", "REF_season"] + (["REF_history", "REF_history_season"] if prot in ("time", "y25") else [])
        out = []
        for f in runs:
            te, va = (long.fold == f), (long.fold == (f + 1) % 5)
            tr = long[~te & ~va & (long.fold >= 0)]
            test = rec.merge(long[te][["visit_id", "target", "station_id", "season", "doy"]], on=["visit_id", "target"]).reset_index(drop=True)
            valid = long[va].reset_index(drop=True)
            glob = tr.groupby("target")["y"].mean()
            for name in names:
                def predict(q):
                    if name == "REF_season":
                        m = season(tr, q)
                    elif name == "REF_idw":
                        m = idw(tr, q, pos)
                    else:
                        m = history(tr, q, ["station_id", "target"])
                        if name == "REF_history_season":
                            s = history(tr, q, ["station_id", "target", "season"]); m = np.where(np.isnan(s), m, s)
                    return np.where(np.isnan(m), glob.reindex(q["target"]).values, m)
                sd = np.sqrt(pd.Series((valid.y.values - predict(valid)) ** 2).groupby(valid.target.values).mean())
                out.append(pd.DataFrame({"model": name, "seed": 0, "visit_id": test.visit_id, "target": test.target, "y": test.y,
                                         "mean": predict(test), "sd_raw": np.nan, "sd": sd.reindex(test.target).values}))
        out = pd.concat(out, ignore_index=True)
        assert (out.groupby("model").size() == len(rec)).all(), (prot, out.groupby("model").size().to_dict(), len(rec))
        assert out[["mean", "sd"]].notna().all().all()
        out.to_csv(rd / "predictions_ref.csv", index=False)
        s = out.assign(se=(out.y - out["mean"]) ** 2).groupby(["model", "target"]).se.mean().pipe(np.sqrt).groupby("model").mean()
        print(prot, len(rec), "records | macro RMSE:", s.round(3).to_dict(), flush=True)


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
