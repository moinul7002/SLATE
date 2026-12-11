"""One embedding file per station for the combined dataset (work/combined/data/emb): the acquisitions of 2023-2024 and those
of 2025. Usage: python src/merge_embeddings.py   (checks that every acquisition of work/combined/data/pairs_w90.csv is covered)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["item", "water", "rn_g", "rn_w", "vit_g", "vit_w"]


def main():
    out = ROOT / "work/combined/data/emb"; out.mkdir(parents=True, exist_ok=True)
    srcs = [ROOT / "work/2023_2024/data/emb", ROOT / "work/2025/data/emb"]
    stations = sorted({f.name for d in srcs for f in d.glob("[0-9]*.npz")})
    have = set()
    for name in stations:
        parts = [np.load(d / name) for d in srcs if (d / name).exists()]
        parts = [z for z in parts if len(z["item"])]
        if not parts:
            continue
        cat = {k: np.concatenate([z[k] for z in parts]) for k in KEYS}
        _, first = np.unique(cat["item"], return_index=True)  # an acquisition of both periods is kept once
        np.savez_compressed(out / name, **{k: v[np.sort(first)] for k, v in cat.items()})
        have.update((int(name[:-4]), str(i)) for i in cat["item"])
    p = pd.read_csv(ROOT / "work/combined/data/pairs_w90.csv", usecols=["station_id", "item_id"]).drop_duplicates()
    missing = sum((s, str(i)) not in have for s, i in zip(p.station_id, p.item_id))
    print(len(stations), "station files;", len(p), "acquisitions;", missing, "without an embedding")
    assert missing == 0, "some acquisitions have no embedding"


if __name__ == "__main__":
    main()
