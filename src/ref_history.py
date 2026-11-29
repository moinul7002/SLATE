"""Reference that uses in-situ history (NOT a model input anywhere): each test record is predicted by the mean of the same
station's earlier in-situ values (log units). Spread: RMSE of the same predictor on the validation visits. Only for the
protocols where test stations are seen in training (time, y25). Same test records and scoring as SLATE.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

V2 = Path(__file__).resolve().parents[1]
P = "T7_twolevel_auto"


def crps(y, m, s):
    z = (y - m) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def main():
    for prot, root, rd, val_start, test_start in [("time", "ext", "time_w30", "2023-10-01", "2024-01-01"), ("y25", "conf", "y25_w30", "2024-10-01", "2025-01-01")]:
        v = pd.read_csv(V2 / root / "data/insitu_visits.csv", low_memory=False)
        t = pd.to_datetime(v["sample_time"], utc=True)
        pred = pd.read_csv(V2 / root / "results" / rd / "predictions_twolevel.csv", usecols=["model", "seed", "visit_id", "target", "y", "mean", "sd"])
        pred = pred[pred.model == P].merge(v[["visit_id", "station_id"]], on="visit_id")
        long = v.melt(["visit_id", "station_id"], pred.target.unique(), "target", "value")
        long["t"] = long.visit_id.map(dict(zip(v.visit_id, t)))
        long = long[long.value > 0].assign(y=lambda d: np.log(d.value))
        tr = long[long.t < pd.Timestamp(val_start, tz="UTC")]
        va = long[(long.t >= pd.Timestamp(val_start, tz="UTC")) & (long.t < pd.Timestamp(test_start, tz="UTC"))]
        mean_st, mean_all = tr.groupby(["station_id", "target"]).y.mean(), tr.groupby("target").y.mean()
        look = lambda d: pd.Series(mean_st.reindex(pd.MultiIndex.from_frame(d[["station_id", "target"]])).values, index=d.index)
        va = va.assign(m=look(va)); va["m"] = va.m.fillna(va.target.map(mean_all))
        sd = np.sqrt(((va.y - va.m) ** 2).groupby(va.target).mean())
        te = pred[pred.seed == 0].copy()
        te["h"] = look(te); has = te.h.notna(); te["h"] = te.h.fillna(te.target.map(mean_all)); te["hs"] = te.target.map(sd)
        te["h_crps"], te["h_se"] = crps(te.y, te.h, te.hs), (te.y - te.h) ** 2
        pred["c"], pred["se"] = crps(pred.y, pred["mean"], pred.sd), (pred.y - pred["mean"]) ** 2
        s = pred.groupby(["target", "visit_id"])[["c", "se"]].mean().groupby("target").mean()
        h = te.groupby("target")[["h_crps", "h_se"]].mean()
        print(f"== {prot}: {len(te)} test records, {has.mean():.0%} with station history for the target")
        print(f"   macro RMSE  history {np.sqrt(h.h_se).mean():.3f}   SLATE {np.sqrt(s.se).mean():.3f}   |   macro CRPS  history {h.h_crps.mean():.3f}   SLATE {s.c.mean():.3f}")
        print("   targets where history has the lower RMSE:", int((h.h_se < s.se).sum()), "of", len(h))


if __name__ == "__main__":
    main()
