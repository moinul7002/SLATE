"""Sentinel-2 L2A pixel windows for every acquisition within +-WINDOW_DAYS of every visit.

For each station: one STAC search (cached), then for each relevant acquisition a ~320 m window of
all 12 bands plus the scene classification layer (SCL). Nothing is filtered on quality here:
cloudy / icy acquisitions are kept with their SCL so the model can learn from quality.
The only skip is a window that is entirely no-data.

Resumable: one output file per station (data/s2/{station_id}.npz). Re-run to continue.
Usage: python src/fetch_sentinel2.py [--limit N] [--workers 16]
"""
from __future__ import annotations
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "1")
os.environ.setdefault("VSI_CACHE", "TRUE")

import planetary_computer as pc
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from pystac_client import Client

OUT = Path(os.environ.get("SLATE_OUT", Path(__file__).resolve().parents[1] / "work/2023_2024"))  # dataset folder: data/, results/, checkpoints/
S2_DIR = OUT / "data/s2"
STAC_DIR = OUT / "data/stac"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
WINDOW_DAYS = 7
B10 = ["B02", "B03", "B04", "B08"]                      # 10 m, 32x32 px
B20 = ["B05", "B06", "B07", "B8A", "B11", "B12"]        # 20 m, 16x16 px
B60 = ["B01", "B09"]                                    # 60 m, 6x6 px
SIZE = {10: 32, 20: 16, 60: 6}
CLEAR_CLASSES = [2, 4, 5, 6, 7, 11]  # dark, vegetation, bare, water, unclassified, snow/ice


def stac_items(station_id: int, lon: float, lat: float) -> list[dict]:
    cache = STAC_DIR / f"{station_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cat = Client.open(STAC_URL)
    search = cat.search(collections=["sentinel-2-l2a"], intersects={"type": "Point", "coordinates": [lon, lat]},
                        datetime=os.environ.get("SLATE_S2_RANGE", "2022-12-20/2025-01-12"), max_items=None)  # the 2025 data set their own range
    items = []
    for it in search.items():
        p = it.properties
        items.append({
            "id": it.id, "datetime": p["datetime"], "cloud": p.get("eo:cloud_cover"),
            "sun_elev": p.get("s2:mean_solar_zenith"), "sun_az": p.get("s2:mean_solar_azimuth"),
            "tile": p.get("s2:mgrs_tile"), "baseline": p.get("s2:processing_baseline"),
            "nodata_pct": p.get("s2:nodata_pixel_percentage"),
            "assets": {k: it.assets[k].href for k in B10 + B20 + B60 + ["SCL"] if k in it.assets},
        })
    cache.write_text(json.dumps(items))
    return items


def read_window(href: str, lon: float, lat: float, size: int) -> np.ndarray:
    with rasterio.open(pc.sign(href)) as ds:
        xs, ys = warp_transform("EPSG:4326", ds.crs, [lon], [lat])
        row, col = ds.index(xs[0], ys[0])
        win = Window(col - size // 2, row - size // 2, size, size)
        return ds.read(1, window=win, boundless=True, fill_value=0)


def fetch_item(item: dict, lon: float, lat: float) -> dict | None:
    for attempt in range(3):
        try:
            scl = read_window(item["assets"]["SCL"], lon, lat, SIZE[20]).astype(np.uint8)
            if (scl == 0).all():
                return None  # station outside the valid swath of this granule
            out = {"scl": scl}
            out["b10"] = np.stack([read_window(item["assets"][b], lon, lat, SIZE[10]) for b in B10]).astype(np.uint16)
            out["b20"] = np.stack([read_window(item["assets"][b], lon, lat, SIZE[20]) for b in B20]).astype(np.uint16)
            out["b60"] = np.stack([read_window(item["assets"][b], lon, lat, SIZE[60]) for b in B60]).astype(np.uint16)
            return out
        except Exception as exc:  # network hiccup: retry, then record the failure
            err = repr(exc)
            time.sleep(2 * (attempt + 1))
    return {"error": err}


def process_station(station_id: int, lon: float, lat: float, visit_times: pd.Series, workers: int) -> dict:
    items = stac_items(station_id, lon, lat)
    vt = visit_times.values.astype("datetime64[s]")
    keep, seen = [], set()
    for it in items:
        t = np.datetime64(it["datetime"][:19], "s")
        if np.abs((vt - t).astype("timedelta64[s]").astype(float)).min() > WINDOW_DAYS * 86400:
            continue
        key = it["datetime"][:16]  # same datatake delivered in two overlapping MGRS tiles: keep one
        if key in seen or "SCL" not in it["assets"]:
            continue
        seen.add(key)
        keep.append(it)
    def safe(href: str, size: int):
        for attempt in range(3):
            try:
                return read_window(href, lon, lat, size)
            except Exception as exc:
                err = exc
                time.sleep(2 * (attempt + 1))
        return err

    bands = [(b, 10) for b in B10] + [(b, 20) for b in B20] + [(b, 60) for b in B60]
    with ThreadPoolExecutor(workers) as ex:
        scls = list(ex.map(lambda it: safe(it["assets"]["SCL"], SIZE[20]), keep))
        # Bands are read only where at least one pixel is not cloud / no-data. A fully clouded
        # window has no surface signal; it is still stored (SCL + zero bands) as a quality record.
        usable = [isinstance(s, np.ndarray) and np.isin(s, CLEAR_CLASSES).any() for s in scls]
        jobs = [(i, b, r) for i, u in enumerate(usable) if u for b, r in bands]
        vals = list(ex.map(lambda j: safe(keep[j[0]]["assets"][j[1]], SIZE[j[2]]), jobs))
    by_item: dict[int, dict] = {}
    for (i, b, r), v in zip(jobs, vals):
        by_item.setdefault(i, {})[b] = v
    res = []
    for i, s in enumerate(scls):
        if not isinstance(s, np.ndarray):
            res.append({"error": repr(s)}); continue
        if (s == 0).all():
            res.append(None); continue  # station outside the valid swath of this granule
        got = by_item.get(i, {})
        if any(not isinstance(v, np.ndarray) for v in got.values()):
            res.append({"error": "band read failed"}); continue
        z = lambda names, n: np.stack([got[b] for b in names]).astype(np.uint16) if got else np.zeros((len(names), n, n), np.uint16)
        res.append({"scl": s.astype(np.uint8), "b10": z(B10, 32), "b20": z(B20, 16), "b60": z(B60, 6)})
    ok = [(it, r) for it, r in zip(keep, res) if r is not None and "error" not in r]
    errors = [it["id"] for it, r in zip(keep, res) if r is not None and "error" in r]
    meta = pd.DataFrame([{k: it[k] for k in ["id", "datetime", "cloud", "sun_elev", "sun_az", "tile", "baseline"]} for it, _ in ok])
    np.savez_compressed(
        S2_DIR / f"{station_id}.npz",
        meta=meta.to_json(orient="records"),
        scl=np.stack([r["scl"] for _, r in ok]) if ok else np.zeros((0, 16, 16), np.uint8),
        b10=np.stack([r["b10"] for _, r in ok]) if ok else np.zeros((0, 4, 32, 32), np.uint16),
        b20=np.stack([r["b20"] for _, r in ok]) if ok else np.zeros((0, 6, 16, 16), np.uint16),
        b60=np.stack([r["b60"] for _, r in ok]) if ok else np.zeros((0, 2, 6, 6), np.uint16),
        errors=json.dumps(errors),
    )
    return {"station_id": int(station_id), "candidates": len(keep), "saved": len(ok), "errors": len(errors)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--window", type=int, default=7)
    args = ap.parse_args()
    global WINDOW_DAYS, S2_DIR
    WINDOW_DAYS = args.window
    if args.window != 7:
        S2_DIR = OUT / f"data/s2_w{args.window}"
    S2_DIR.mkdir(parents=True, exist_ok=True); STAC_DIR.mkdir(parents=True, exist_ok=True)
    visits = pd.read_csv(OUT / "data/insitu_visits.csv", parse_dates=["sample_time"])
    visits["sample_time"] = visits["sample_time"].dt.tz_localize(None)
    stations = visits.drop_duplicates("station_id")[["station_id", "lon", "lat"]]
    todo = [r for r in stations.itertuples() if not (S2_DIR / f"{r.station_id}.npz").exists()]
    print(f"{len(stations) - len(todo)} stations done, {len(todo)} remaining", flush=True)
    if args.limit:
        todo = todo[: args.limit]
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        try:
            info = process_station(r.station_id, r.lon, r.lat, visits.loc[visits.station_id == r.station_id, "sample_time"], args.workers)
        except Exception as exc:
            info = {"station_id": int(r.station_id), "failed": repr(exc)}
        print(f"[{i}/{len(todo)}] {info} elapsed={time.time() - t0:.0f}s", flush=True)
    done = sorted(p.stem for p in S2_DIR.glob("*.npz"))
    (OUT / f"checkpoints/fetch_sentinel2{S2_DIR.name[2:]}.json").write_text(json.dumps({"stations_done": len(done), "stations_total": int(len(stations))}, indent=2))


if __name__ == "__main__":
    main()
