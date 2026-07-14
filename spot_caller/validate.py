"""Input shape checks: fail early with a clear message instead of a deep torch error.

The inputs are a handful of arrays with strict shape relationships, so a light structural check
is enough (no schema/config machinery). Called by fit / train / call.
"""
import numpy as np


def validate_inputs(colours, dictionary, gene_names=None, positions=None, intensity=None):
    """Check the array shapes are mutually consistent. Raises ValueError on the first mismatch.
    gene_names / positions / intensity are optional so train() can validate just colours +
    dictionary. Returns nothing; it is a guard, not a transform."""
    colours = np.asarray(colours)
    dictionary = np.asarray(dictionary)
    if colours.ndim != 3:
        raise ValueError(f"colours must be (N, R, C); got shape {colours.shape}")
    if dictionary.ndim != 3:
        raise ValueError(f"dictionary must be (G, R, C); got shape {dictionary.shape}")

    N, R, C = colours.shape
    G, Rd, Cd = dictionary.shape
    if (Rd, Cd) != (R, C):
        raise ValueError(f"colours has R={R}, C={C} but dictionary has R={Rd}, C={Cd}; "
                         "rounds and channels must match")

    if gene_names is not None and len(gene_names) != G:
        raise ValueError(f"gene_names has {len(gene_names)} entries but dictionary has {G} genes")
    if positions is not None and np.asarray(positions).shape != (N, 3):
        raise ValueError(f"positions must be (N, 3) with N={N}; got {np.asarray(positions).shape}")
    if intensity is not None and np.asarray(intensity).shape != (N,):
        raise ValueError(f"intensity must be (N,) with N={N}; got {np.asarray(intensity).shape}")
