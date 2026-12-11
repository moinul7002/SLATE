"""Image chips for the frozen image encoder. One 2.24 km chip (112 x 112 px at 20 m, 12 bands + SCL)
per acquisition of the 90-day pair table, centred on the station. No in-situ value is read.

Output: data/chips/{station_id}.npz with item (ids), x uint16 [n, 12, 112, 112] in the band order BANDS, scl uint8 [n, 112, 112].
Resumable per station. Usage: SLATE_OUT=work/2023_2024 python src/fetch_chips.py [--workers 32] [--limit N]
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
import planetary_computer as pc
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

OUT = Path(os.environ.get("SLATE_OUT", Path(__file__).resolve().parents[1] / "work/2023_2024"))  # dataset folder: data/, results/, checkpoints/
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
PX, METRES = 112, 2240


def read(href, lon, lat, nearest=False):
    for attempt in range(3):
        try:
            with rasterio.open(pc.sign(href)) as ds:
                xs, ys = warp_transform("EPSG:4326", ds.crs, [lon], [lat])
                row, col = ds.index(xs[0], ys[0]); n = int(round(METRES / ds.res[0]))
                return ds.read(1, window=Window(col - n // 2, row - n // 2, n, n), out_shape=(PX, PX), boundless=True, fill_value=0,
                               resampling=Resampling.nearest if nearest else Resampling.bilinear)
        except Exception as exc:
            err = exc; time.sleep(2 * (attempt + 1))
    return err


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    (OUT / "data/chips").mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(OUT / "data/pairs_w90.csv", usecols=["station_id", "item_id"]).drop_duplicates()
    st = pd.read_csv(OUT / "data/folds.csv").set_index("station_id")
    todo = [s for s in pairs.station_id.unique() if not (OUT / f"data/chips/{s}.npz").exists()]
    todo = todo[:a.limit] if a.limit else todo
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for k, sid in enumerate(todo):
            lon, lat = st.loc[sid, "lon"], st.loc[sid, "lat"]
            assets = {it["id"]: it["assets"] for it in json.loads((OUT / f"data/stac/{sid}.json").read_text())}
            ids = [i for i in pairs.item_id[pairs.station_id == sid] if i in assets and all(b in assets[i] for b in BANDS + ["SCL"])]
            jobs = [(i, b) for i in ids for b in BANDS + ["SCL"]]
            vals = dict(zip(jobs, ex.map(lambda j: read(assets[j[0]][j[1]], lon, lat, j[1] == "SCL"), jobs)))
            ok = [i for i in ids if all(isinstance(vals[i, b], np.ndarray) for b in BANDS + ["SCL"])]
            x = np.stack([np.stack([vals[i, b] for b in BANDS]) for i in ok]).astype(np.uint16) if ok else np.zeros((0, 12, PX, PX), np.uint16)
            scl = np.stack([vals[i, "SCL"] for i in ok]).astype(np.uint8) if ok else np.zeros((0, PX, PX), np.uint8)
            tmp = OUT / f"data/chips/{sid}.tmp.npz"; np.savez_compressed(tmp, item=np.array(ok), x=x, scl=scl); tmp.replace(OUT / f"data/chips/{sid}.npz")
            print(f"[{k + 1}/{len(todo)}] station {sid}: {len(ok)} of {len(ids)} chips, elapsed {time.time() - t0:.0f}s", flush=True)
    print("chips finished", flush=True)


if __name__ == "__main__":
    main()
