"""Input and output paths for spot_caller: read the input arrays, resolve the output directory.

The input is a directory of .npy files. load_inputs reads it into arrays; spot_caller never
learns where the data came from.

Input directory:
    colours.npy      (N, R, C) float32   normalized spot colours
    dictionary.npy   (G, R, C) float32   fixed gene barcodes
    gene_names.npy   (G,)      str
    positions.npy    (N, 3)    float32   spot locations (y, x, z)
    intensity.npy    (N,)      float32
    ref_gene.npy     (N,)      int32     optional, diagnostics only
    inputs.json      {format, N, R, C, G, ...}
"""
import json
import os
import tempfile

import numpy as np


def get_out_dir(path="default"):
    """Resolve the output directory and create it. "default" -> the system temp dir under
    spot_caller/ (as pciSeq does); any other value is used as given."""
    out = os.path.join(tempfile.gettempdir(), "spot_caller") if path == "default" else path
    os.makedirs(out, exist_ok=True)
    return out


def load_inputs(path, mmap=False):
    """Load an input directory. Set mmap=True to memory-map the large colours array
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
    omp = os.path.join(path, "omp_score.npy")
    d["omp_score"] = np.load(omp) if os.path.exists(omp) else None
    with open(os.path.join(path, "inputs.json")) as f:
        d["meta"] = json.load(f)
    return d