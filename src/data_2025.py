"""Data of 2025, used for the test at new stations. No model is involved here.

  python src/data_2025.py insitu    SYKE 2025 download and work/2025/data/insitu_visits.csv (cleaning as in prepare_insitu.py;
                                    new stations are inland stations with at least six surface visits of any target)
  (then fetch_sentinel2.py and make_pairs.py with SLATE_OUT=work/2025, see src/README.md)
  python src/data_2025.py combine   work/combined/data: visits and pair tables of 2023-2024 and 2025 together
  python src/data_2025.py mark      after make_folds.py: flags the stations that are not in the 2023-2024 dataset
"""
from __future__ import annotations
import sys
import pandas as pd
import fetch_insitu as b
import prepare_insitu as c

ROOT = c.ROOT
EXT, C25, CONF = ROOT / "work/2023_2024", ROOT / "work/2025", ROOT / "work/combined"


def insitu():
    b.RAW = c.RAW = C25 / "data/raw"; b.T0, b.T1 = "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
    b.main()
    c.ANY_TARGET = True  # visits of any target are counted: the chlorophyll-a rule gave one new station
    c.FIRST, c.EXT = EXT / "data/insitu_visits.csv", C25  # the 589 stations of 2023-2024 are kept in any case; the visit rule counts 2025 visits
    c.main()
    f = C25 / "data/insitu_visits.csv"; v = pd.read_csv(f)
    assert pd.to_datetime(v["sample_time"]).dt.year.eq(2025).all()
    v["visit_id"] = "W" + v["visit_id"].str[1:]  # the ids of 2023-2024 start with V
    v.rename(columns={"in_first_dataset": "in_ext"}).to_csv(f, index=False)
    print("2025 visits", len(v), "| known stations", v[v.in_first_dataset].station_id.nunique(), "| new stations", v[~v.in_first_dataset].station_id.nunique())


def combine():
    (CONF / "data").mkdir(parents=True, exist_ok=True); (CONF / "checkpoints").mkdir(exist_ok=True); (CONF / "results").mkdir(exist_ok=True)
    old, new = pd.read_csv(EXT / "data/insitu_visits.csv"), pd.read_csv(C25 / "data/insitu_visits.csv")
    v = pd.concat([old, new], ignore_index=True); assert v["visit_id"].is_unique
    v["is_new"] = ~v["station_id"].isin(set(old["station_id"]))
    v.to_csv(CONF / "data/insitu_visits.csv", index=False)
    for w in (30, 90):
        p = pd.concat([pd.read_csv(d / f"data/pairs_w{w}.csv") for d in (EXT, C25)], ignore_index=True)
        assert not p.duplicated(["visit_id", "item_id"]).any()
        p.to_csv(CONF / f"data/pairs_w{w}.csv", index=False)
        print(f"pairs_w{w}", len(p), "visits", p.visit_id.nunique())
    print("visits", len(v), "stations", v.station_id.nunique(), "new stations", v[v.is_new].station_id.nunique())


def mark():
    """After make_folds.py: station flag for get_folds (the fold_ prefix carries it into the pair table)."""
    f = CONF / "data/folds.csv"; st = pd.read_csv(f)
    st["fold_isnew"] = (~st["station_id"].isin(set(pd.read_csv(EXT / "data/folds.csv")["station_id"]))).astype(int)
    st.to_csv(f, index=False); print("new stations", int(st.fold_isnew.sum()), "of", len(st))


if __name__ == "__main__":
    {"insitu": insitu, "combine": combine, "mark": mark}[sys.argv[1]]()
