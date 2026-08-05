"""Apply a trained GeneNet to spots (all rounds visible) and read off each call, its confidence,
and the rest of the gene distribution (every gene above 0.001, the same cutoff pciSeq uses)."""
import numpy as np
import torch


@torch.no_grad()
def call_spots(model, colours, device="cuda", bs=200_000):
    """Call every spot.

    Returns
    -------
    gene_idx   : (N,) int32                the call = argmax gene
    pmax       : (N,) float32              the confidence = max probability
    gene_array : list of N int32 arrays    per spot, the gene indices with prob > 0.001, high->low
    gene_probs : list of N float32 arrays  per spot, the matching probabilities

    The MLP's softmax gives the full (b, G) gene distribution per batch. We keep the winner
    (gene_idx/pmax) and, for the distribution, only the entries above 0.001 -- a few per spot,
    always including the winner -- the same way pciSeq keeps cell->class probs above 0.001. The
    full (N, G) matrix is never held.
    """
    model.eval()
    colours = colours if torch.is_tensor(colours) else torch.as_tensor(colours)
    colours = colours.to(device=device, dtype=torch.float32)
    N, R, C = colours.shape

    gene_idx = np.empty(N, np.int32)
    pmax = np.empty(N, np.float32)
    gene_array, gene_probs = [], []
    for i in range(0, N, bs):
        xb = colours[i:i + bs]
        vis = torch.ones(xb.shape[0], R, device=device)
        p = torch.softmax(model(xb, vis), dim=1)              # (b, G) full gene distribution
        conf, idx = p.max(dim=1)
        gene_idx[i:i + xb.shape[0]] = idx.cpu().numpy()
        pmax[i:i + xb.shape[0]] = conf.cpu().numpy()

        # keep, per spot, every gene above 0.001 (always incl. the winner), sorted high->low
        pb = p.cpu().numpy()
        b = pb.shape[0]
        keep = pb > 0.001
        keep[np.arange(b), pb.argmax(1)] = True               # never drop the winning gene
        rows, cols = np.nonzero(keep)
        vals = pb[rows, cols]
        order = np.lexsort((-vals, rows))                     # by spot, then prob descending
        rows, cols, vals = rows[order], cols[order].astype(np.int32), vals[order].astype(np.float32)
        bounds = np.cumsum(np.bincount(rows, minlength=b))[:-1]
        gene_array.extend(np.split(cols, bounds))
        gene_probs.extend(np.split(vals, bounds))
    return gene_idx, pmax, gene_array, gene_probs