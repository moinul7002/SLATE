"""CK1b: national SYKE (VESLA open data) download for the seven targets, 2023-2024, with the reporting-limit flag.

The submitted table (finland_syke_long.csv) was the first 250 stations of the service and carries no flag,
which is why it held 227 chlorophyll-a records and mostly rivers and ditches. This fetches every station.
Output: ext/data/raw/results_{code}.csv (one per analyte, resumable) and ext/data/raw/sites.csv.
No satellite information and no model is involved here. Usage: python ck1b_fetch_syke.py
"""
from __future__ import annotations
import time
from pathlib import Path
import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "ext/data/raw"
ROOT = "https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata"
CODES = {"CP": "chl_a", "TURB": "turbidity", "SS": "tss", "CNR": "colour", "NTOT": "tn", "PTOT": "tp", "COND": "conductivity"}
T0, T1 = "2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z"
RES_COLS = "Site_Id,Time,SampleDepthUpper_m,SampleDepthLower_m,Flag,Value,Unit,AnalyteCode,DeterminationCode"
SITE_COLS = "Site_Id,Name,CoordEUREFFIN_WGS84_Lat,CoordEUREFFIN_WGS84_Long,Depth_m,EnvironmentType,Municipal,LakeCode,Lake,WaterbasinCode,WaterbodyType"


def pages(entity, params):
    url, rows, first = f"{ROOT}/{entity}", [], True
    while url:
        for attempt in range(6):
            try:
                r = requests.get(url, params=params if first else None, timeout=300); r.raise_for_status(); break
            except requests.RequestException as e:
                if attempt == 5:
                    raise
                time.sleep(10 * (attempt + 1)); print("retry", e, flush=True)
        j = r.json(); rows += j["value"]; url, first = j.get("odata.nextLink"), False
    return pd.DataFrame(rows)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for code in CODES:
        f = RAW / f"results_{code}.csv"
        if f.exists():
            continue
        flt = f"AnalyteCode eq '{code}' and Time ge datetimeoffset'{T0}' and Time lt datetimeoffset'{T1}'"
        d = pages("Result_Wide", {"$filter": flt, "$select": RES_COLS})
        assert len(d) and (d["AnalyteCode"] == code).all()
        d.to_csv(f, index=False); print(code, len(d), "rows", d["Site_Id"].nunique(), "stations", flush=True)
    if not (RAW / "sites.csv").exists():
        s = pages("Site_Wide", {"$select": SITE_COLS}); assert s["Site_Id"].is_unique
        s.to_csv(RAW / "sites.csv", index=False); print("sites", len(s), flush=True)


if __name__ == "__main__":
    main()
