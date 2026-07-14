"""Apply a trained GeneNet to spots. All rounds visible at prediction time."""
import numpy as np
import torch


@torch.no_grad()
def call_spots(model, colours, device="cuda", bs=200_000):
    """Call every spot.

    Returns
    -------
    probs    : (N, G) float32  full probability over genes (sums to 1 per spot)
    gene_idx : (N,)   int32     the call = argmax gene
    pmax     : (N,)   float32   the confidence = max probability
    """
    model.eval()
    colours = colours if torch.is_tensor(colours) else torch.as_tensor(colours)
    colours = colours.to(device=device, dtype=torch.float32)
    N, R, C = colours.shape
    G = model.G

    probs = np.empty((N, G), np.float32)
    for i in range(0, N, bs):
        xb = colours[i:i + bs]
        vis = torch.ones(xb.shape[0], R, device=device)
        probs[i:i + xb.shape[0]] = torch.softmax(model(xb, vis), dim=1).cpu().numpy()

    gene_idx = probs.argmax(1).astype(np.int32)
    pmax = probs.max(1)
    return probs, gene_idx, pmax
