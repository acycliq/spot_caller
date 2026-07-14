"""Build the pciSeq-style spots table: Gene, y, x, z_stack, score, intensity.

The caller produces no meaningful per-spot score, so `score` is a constant (default 1) rather
than a faked number. `intensity` is a property of the spot (passed straight through), and the
gene is the call. Coordinates are the given spot locations (we do not find spots). The result is
a plain DataFrame; write it with `df.to_csv(...)`.
"""
import numpy as np
import pandas as pd


def spots_dataframe(gene_names, gene_idx, positions, intensity, score=1.0):
    """Build the spots table.

    gene_names : (G,) array of gene labels
    gene_idx   : (N,) int call per spot (index into gene_names)
    positions  : (N, 3) y, x, z
    intensity  : (N,) per-spot intensity
    score      : constant written for every spot (default 1.0)
    """
    positions = np.asarray(positions)
    return pd.DataFrame({
        "Gene": np.asarray(gene_names)[np.asarray(gene_idx)],
        "y": positions[:, 0],
        "x": positions[:, 1],
        "z_stack": positions[:, 2],
        "score": score,
        "intensity": np.asarray(intensity),
    })
