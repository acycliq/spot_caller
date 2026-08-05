"""Build the pciSeq-style spots table: Gene, y, x, z_stack, score, intensity, gene_array, gene_probs.

`intensity` is a property of the spot (passed straight through), the gene is the call, and
coordinates are the given spot locations (we do not find spots). `score` is whatever the caller
passes per spot (fit/call pass the top-gene probability). `gene_array`/`gene_probs` hold, per spot,
the genes with probability above 0.001 and their probabilities (sorted high->low) -- the same shape
pciSeq uses for its cell->class probs. The result is a plain DataFrame; write it with `df.to_csv(...)`.
"""
import numpy as np
import pandas as pd


def spots_dataframe(gene_names, gene_idx, positions, intensity, score=1.0,
                    gene_array=None, gene_probs=None):
    """Build the spots table.

    gene_names : (G,) array of gene labels
    gene_idx   : (N,) int call per spot (index into gene_names)
    positions  : (N, 3) y, x, z
    intensity  : (N,) per-spot intensity
    score      : scalar or (N,) per-spot score (fit/call pass the top-gene probability)
    gene_array : optional, list of N index-arrays into gene_names (the per-spot distribution)
    gene_probs : optional, list of N probability-arrays matching gene_array
    """
    positions = np.asarray(positions)
    gn = np.asarray(gene_names)
    df = pd.DataFrame({
        "Gene": gn[np.asarray(gene_idx)],
        "y": positions[:, 0],
        "x": positions[:, 1],
        "z_stack": positions[:, 2],
        "score": score,
        "intensity": np.asarray(intensity),
    })
    if gene_array is not None:
        # write gene names (not indices) and 3-decimal probabilities, one list per spot.
        # the *1000//1 trick (as in pciSeq) keeps the CSV clean (0.506, not 0.50599...).
        df["gene_array"] = [gn[a].tolist() for a in gene_array]
        df["gene_probs"] = [((v * 1000).astype(np.int32) / 1000).tolist() for v in gene_probs]
    return df