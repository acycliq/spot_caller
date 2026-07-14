"""Write called spots as a pciSeq-style CSV: Gene, y, x, z_stack, score, intensity.

The MLP produces no meaningful per-spot score, so `score` is a constant (default 1) rather
than a faked number. `intensity` is a property of the spot (passed straight through), and the
gene is the MLP's call. Coordinates are the given spot locations (we do not find spots).
"""
import numpy as np
import pandas as pd


def write_pciseq_csv(path, gene_names, gene_idx, positions, intensity, score=1.0):
    """
    gene_names : (G,) array of gene labels
    gene_idx   : (N,) int call per spot (index into gene_names)
    positions  : (N, 3) y, x, z
    intensity  : (N,) per-spot intensity
    score      : constant written for every spot (default 1.0)
    """
    positions = np.asarray(positions)
    df = pd.DataFrame({
        "Gene": np.asarray(gene_names)[np.asarray(gene_idx)],
        "y": positions[:, 0],
        "x": positions[:, 1],
        "z_stack": positions[:, 2],
        "score": score,
        "intensity": np.asarray(intensity),
    })
    df.to_csv(path, index=False)
    return df
