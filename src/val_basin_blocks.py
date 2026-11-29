"""Plan H: the basin protocol's interval resamples river basins, also in the validation check (val_ci.py used blocks)."""
import pandas as pd
from ck5_experiments import OUT
from val_ci import compare

v = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "station_id"])
f = pd.read_csv(OUT / "data/folds.csv")
rd = OUT / "results/basin_w30"
_, out = compare(pd.read_csv(rd / "valpred_none.csv"), pd.read_csv(rd / "valpred_vit_w.csv"), dict(zip(v.visit_id, v.station_id.map(f.set_index("station_id")["basin"]))))
res = pd.DataFrame([{"protocol": "basin", "resampled": "river basins", "score": s, **x} for s, x in out.items()]).round(4)
res.to_csv(OUT / "results/val_embed_basin_resampled.csv", index=False)
print(res.to_string(index=False))
