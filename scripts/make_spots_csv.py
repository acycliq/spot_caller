"""Headless step 2:  saved calls -> pciSeq-style spots CSV (score = 1 for every spot).
Run after train_and_call.py:  python scripts/make_spots_csv.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config                                                        # noqa: E402
from mlp_caller.export import write_pciseq_csv                        # noqa: E402


def main():
    meta = np.load(os.path.join(config.OUTDIR, "mlp_meta.npz"), allow_pickle=True)
    out = os.path.join(config.OUTDIR, "mlp_input_spots.csv")
    df = write_pciseq_csv(out, meta["gene_names"], meta["mlp_gene"],
                          meta["positions"], meta["intensity"], score=1.0)
    print(f"wrote {out}")
    print(f"  {len(df)} spots · {df.Gene.nunique()} genes · "
          f"cols {list(df.columns)}")


if __name__ == "__main__":
    main()
