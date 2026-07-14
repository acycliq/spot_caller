"""The spot_caller input bundle: the contract between any data source and the core.

A bundle is a directory written by an adapter (e.g. coppafisher_experiments/make_bundle.py).
spot_caller reads it and never learns where the data came from.

Layout:
    <bundle>/
      colours.npy      (N, R, C) float32   normalized spot colours
      dictionary.npy   (G, R, C) float32   fixed gene barcodes
      gene_names.npy   (G,)      str
      positions.npy    (N, 3)    float32   spot locations (y, x, z)
      intensity.npy    (N,)      float32
      ref_gene.npy     (N,)      int32     optional, diagnostics only
      bundle.json      {format, N, R, C, G, ...}
"""
import json
import os

import numpy as np


def load_bundle(path, mmap=False):
    """Load a bundle directory. Set mmap=True to memory-map the large colours array
    instead of reading it fully into RAM. Returns a dict of arrays (+ meta, + ref_gene or None)."""
    mm = "r" if mmap else None
    d = {
        "colours":    np.load(os.path.join(path, "colours.npy"), mmap_mode=mm),
        "dictionary": np.load(os.path.join(path, "dictionary.npy")),
        "gene_names": np.load(os.path.join(path, "gene_names.npy")).astype(str),
        "positions":  np.load(os.path.join(path, "positions.npy")),
        "intensity":  np.load(os.path.join(path, "intensity.npy")),
    }
    ref = os.path.join(path, "ref_gene.npy")
    d["ref_gene"] = np.load(ref) if os.path.exists(ref) else None
    with open(os.path.join(path, "bundle.json")) as f:
        d["meta"] = json.load(f)
    return d