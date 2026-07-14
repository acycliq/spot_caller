"""Standalone data-handling check. Run: python validation/reproduce_vmf.py

Verifies that the colours are read and normalized correctly, independent of the neural net.
Re-calls each anchor spot with coppafisher's own scorer and compares to coppafisher's stored
calls. Expected agreement is about 99.95%.

Imports only the adapter and coppafisher's scorer, not the model, training, or export.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config                                                        # noqa: E402
from adapters.coppafisher_notebook import CoppafisherAdapter          # noqa: E402
from coppafisher.call_spots.dot_product import dot_product_score      # noqa: E402


def main(notebook=None):
    ad = CoppafisherAdapter(notebook or config.NOTEBOOK)
    d = ad.load_anchor_spots()
    colours, bled, cop = d["colours"], d["dictionary"], d["ref_gene"]
    N = colours.shape[0]
    print(f"anchor spots: {N}   dictionary: {bled.shape}")

    # re-call with coppafisher's own dot-product scorer, in batches (avoids a huge tensor)
    out = np.empty(N, int)
    bc = bled[None, None]                                            # (1,1,G,R,C)
    for i in range(0, N, 20_000):
        sc = colours[None, i:i + 20_000]                            # (1,b,R,C)
        out[i:i + sc.shape[1]] = np.argmax(dot_product_score(sc, bc)[0], axis=1)

    agree = (out == cop).mean()
    print(f"reproduced coppafisher's call: agreement = {agree * 100:.2f}%")
    print("PASS (data-handling faithful)" if agree > 0.99
          else "CHECK: expected about 99.95%; read/normalize may be wrong")
    return agree


if __name__ == "__main__":
    main()
