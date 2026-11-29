"""CF1: 2025 confirmation data (FIXES.md, attempt 21). No model is involved here.

  python cf1_confirm_data.py insitu    SYKE 2025 download and conf25/data/insitu_visits.csv (same cleaning and station rule as ck1c)
  (then ck2 and ck3 with MTSPECT_OUT=conf25, see run_confirm.sh)
  python cf1_confirm_data.py combine   conf/data: visits and pair tables of ext and conf25 together, ready for ck4 and ck5c
"""
from __future__ import annotations
import sys
import pandas as pd
import ck1b_fetch_syke as b
import ck1c_insitu_ext as c

V2 = c.V2
EXT, C25, CONF = V2 / "ext", V2 / "conf25", V2 / "conf"


def insitu():
    b.RAW = c.RAW = C25 / "data/raw"; b.T0, b.T1 = "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
    b.main()
    c.ANY_TARGET = True  # amended rule (FIXES.md, attempt 21): the chlorophyll-a rule gave one new station
    c.V2, c.EXT = EXT, C25  # "first" = the 589 stations of the extended dataset; the network rule now counts 2025 visits
    c.main()
    f = C25 / "data/insitu_visits.csv"; v = pd.read_csv(f)
    assert pd.to_datetime(v["sample_time"]).dt.year.eq(2025).all()
    v["visit_id"] = "W" + v["visit_id"].str[1:]  # ext ids start with V
    v.rename(columns={"in_first_dataset": "in_ext"}).to_csv(f, index=False)
    print("2025 visits", len(v), "| ext stations", v[v.in_first_dataset].station_id.nunique(), "| new stations", v[~v.in_first_dataset].station_id.nunique())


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
    """After ck4: station flag for get_folds (the fold_ prefix carries it into the pair table)."""
    f = CONF / "data/folds.csv"; st = pd.read_csv(f)
    st["fold_isnew"] = (~st["station_id"].isin(set(pd.read_csv(EXT / "data/folds.csv")["station_id"]))).astype(int)
    st.to_csv(f, index=False); print("new stations", int(st.fold_isnew.sum()), "of", len(st))


if __name__ == "__main__":
    {"insitu": insitu, "combine": combine, "mark": mark}[sys.argv[1]]()
