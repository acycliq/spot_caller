"""Apply a trained GeneNet to spots (all rounds visible) and read off each call and confidence."""
import numpy as np
import torch


@torch.no_grad()
def call_spots(model, colours, device="cuda", bs=200_000):
    """Call every spot.

    Returns
    -------
    gene_idx : (N,) int32    the call = argmax gene
    pmax     : (N,) float32  the confidence = max probability

    Works in batches and takes the argmax/max per batch, so it never materialises the full
    (N, G) probability matrix (which would be gigabytes for millions of spots).
    """
    model.eval()
    colours = colours if torch.is_tensor(colours) else torch.as_tensor(colours)
    colours = colours.to(device=device, dtype=torch.float32)
    N, R, C = colours.shape

    gene_idx = np.empty(N, np.int32)
    pmax = np.empty(N, np.float32)
    for i in range(0, N, bs):
        xb = colours[i:i + bs]
        vis = torch.ones(xb.shape[0], R, device=device)
        conf, idx = torch.softmax(model(xb, vis), dim=1).max(dim=1)
        gene_idx[i:i + xb.shape[0]] = idx.cpu().numpy()
        pmax[i:i + xb.shape[0]] = conf.cpu().numpy()
    return gene_idx, pmax
