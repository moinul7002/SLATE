"""Put the saved five-seed pooled-baseline rows back into predictions.csv after CK5 rewrites it.

CK5B does not depend on CK5's output, and its rows from the preview run use the same code, data, seeds and grid, so
they are not recomputed. Usage: python merge_pooled.py <protocol> [--check]   (MTSPECT_OUT=.../ext)
"""
import sys
import numpy as np
import pandas as pd
from ck5_experiments import OUT


def main():
    rd = OUT / "results" / f"{sys.argv[1]}_w30"
    old, new = pd.read_csv(rd / "predictions.csv"), pd.read_csv(rd / "pooled_saved.csv")
    key = lambda d, m: d[(d.model == m) & (d.seed == 0)].set_index(["target", "visit_id"])["y"].sort_index()
    ref = key(old, "B_rf")
    for m in new.model.unique():
        got = key(new, m)
        assert got.index.equals(ref.index) and np.allclose(got, ref), f"{m}: test records differ from CK5"
    if "--check" in sys.argv:
        print("records match CK5:", ", ".join(sorted(new.model.unique()))); return
    pd.concat([old[~old.model.isin(set(new.model))], new], ignore_index=True).to_csv(rd / "predictions.csv", index=False)
    print("merged", len(new), "saved pooled rows")


if __name__ == "__main__":
    main()
