"""Write called spots as a pciSeq-style CSV: Gene, y, x, z_stack, score, intensity.

The MLP produces no meaningful per-spot score, so `score` is a constant (default 1) rather
than a faked number. `intensity` is a property of the spot (passed straight through), and the
gene is the MLP's call. Coordinates are the given spot locations (we do not find spots).
"""
import numpy as np
import pandas as pd


def spots_dataframe(gene_names, gene_idx, positions, intensity, score=1.0):
    """Build the pciSeq-style spots table: Gene, y, x, z_stack, score, intensity.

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


def write_pciseq_csv(path, gene_names, gene_idx, positions, intensity, score=1.0):
    """Same as spots_dataframe, but also writes the table to `path`. Returns the DataFrame."""
    df = spots_dataframe(gene_names, gene_idx, positions, intensity, score=score)
    df.to_csv(path, index=False)
    return df
