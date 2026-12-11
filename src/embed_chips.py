"""Frozen-encoder embeddings of the chips from fetch_chips.py. No training, no in-situ value.

Encoders (SSL4EO-S12 weights through torchgeo, all Sentinel-2 bands): ResNet-50 MoCo and ViT-S/16 DINO.
Per chip and encoder two poolings of the last feature map: the mean over all cells (g) and the mean over cells
weighted by their share of water pixels (w, scene classification = water; centre cell if the chip has none).
Preprocessing: Level-2A offset removed (DN - 1000), reflectance = DN / 10000, B10 (absent in Level-2A) set to zero,
chip resampled from 112 px at 20 m to 224 px.
Output: data/emb/{station_id}.npz with item, rn_g, rn_w (2048), vit_g, vit_w (384), water (share of water pixels).
SLATE uses vit_w. Usage: SLATE_OUT=work/2023_2024 python src/embed_chips.py
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchgeo.models import ResNet50_Weights, ViTSmall16_Weights, resnet50, vit_small_patch16_224

OUT = Path(os.environ.get("SLATE_OUT", Path(__file__).resolve().parents[1] / "work/2023_2024"))  # dataset folder: data/, results/, checkpoints/
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def pooled(feat, wmap):
    """feat [n, c, h, w], wmap [n, h, w] water share per cell -> global mean and water-weighted mean."""
    g = feat.mean((2, 3))
    wm = wmap.clone(); none = wm.flatten(1).sum(1) == 0
    wm[none, wm.shape[1] // 2, wm.shape[2] // 2] = 1
    w = (feat * wm[:, None]).sum((2, 3)) / wm.flatten(1).sum(1)[:, None]
    return g, w


@torch.no_grad()
def main():
    rn = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO).to(DEV).eval()
    vit = vit_small_patch16_224(weights=ViTSmall16_Weights.SENTINEL2_ALL_DINO).to(DEV).eval()
    (OUT / "data/emb").mkdir(parents=True, exist_ok=True)
    files = sorted((OUT / "data/chips").glob("[0-9]*.npz"))
    for k, f in enumerate(files):
        if ".tmp" in f.name or (OUT / "data/emb" / f.name).exists():
            continue
        d = np.load(f); x, scl = d["x"], d["scl"]
        res = {n: [] for n in ["rn_g", "rn_w", "vit_g", "vit_w"]}
        for i in range(0, len(x), 64):
            xb = torch.from_numpy(x[i:i + 64].astype(np.float32)).to(DEV)
            xb = ((xb - 1000).clamp(min=0) / 10000)
            xb = torch.cat([xb[:, :10], torch.zeros_like(xb[:, :1]), xb[:, 10:]], 1)      # B10 placeholder
            xb = F.interpolate(xb, size=224, mode="bilinear", align_corners=False)
            water = torch.from_numpy((scl[i:i + 64] == 6).astype(np.float32)).to(DEV)[:, None]
            with torch.autocast("cuda", enabled=DEV == "cuda"):
                fr = rn.forward_features(xb).float()                                      # [n, 2048, 7, 7]
                tok = vit.forward_features(xb).float()[:, 1:]                             # [n, 196, 384] without the class token
            fv = tok.transpose(1, 2).reshape(len(xb), -1, 14, 14)
            for name, feat in [("rn", fr), ("vit", fv)]:
                g, w = pooled(feat, F.adaptive_avg_pool2d(water, feat.shape[-1])[:, 0])
                res[f"{name}_g"].append(g.cpu().numpy()); res[f"{name}_w"].append(w.cpu().numpy())
        cat = {n: (np.concatenate(v).astype(np.float16) if v else np.zeros((0, 1), np.float16)) for n, v in res.items()}
        np.savez_compressed(OUT / "data/emb" / f.name, item=d["item"], water=(scl == 6).mean((1, 2)).astype(np.float32), **cat)
        if k % 25 == 0:
            print(f"[{k + 1}/{len(files)}] {f.stem}: {len(x)} chips", flush=True)
    print("embeddings finished", flush=True)


if __name__ == "__main__":
    main()
