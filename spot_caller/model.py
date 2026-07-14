"""The label-free single-gene caller: a small MLP + the leave-out-rounds self-supervised
loss. This is the whole method. No labels are used anywhere.

A spot is an (R, C) colour matrix (R rounds x C channels). The dictionary holds the fixed
barcode (R, C) for each of G genes. The net maps a spot's colour -> a probability over genes.
"""
import torch
import torch.nn as nn


class GeneNet(nn.Module):
    """R*C colour values + an R-length visibility mask  ->  G gene logits.

    The visibility mask tells the net which rounds it is allowed to see (used during
    training, when we hide some rounds). At prediction time all rounds are visible.
    """

    def __init__(self, R, C, G, hidden=128):
        super().__init__()
        self.R, self.C, self.G = R, C, G
        self.net = nn.Sequential(
            nn.Linear(R * C + R, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, G),
        )

    def forward(self, x, vis):
        # x: (n, R, C)   vis: (n, R)
        return self.net(torch.cat([x.reshape(x.shape[0], -1), vis], dim=1))


def sample_hold(n, R, k, device):
    """Randomly mark k of the R rounds as 'held out' per spot.
    Returns (visible, held) 0/1 masks of shape (n, R)."""
    order = torch.rand(n, R, device=device).argsort(dim=1)
    held = torch.zeros(n, R, device=device)
    held.scatter_(1, order[:, :k], 1.0)
    return 1.0 - held, held


def _brightness(x, m, mask):
    """Per-spot least-squares brightness b that best scales the model colour m onto the
    observed colour x, over the masked rounds only. Clamped >= 0. Shape (n,1,1)."""
    num = (x * m * mask).sum((1, 2))
    den = (m * m * mask).sum((1, 2)) + 1e-8
    return (num / den).clamp(min=0)[:, None, None]


def selfsup_loss(model, x, dictionary, k=2):
    """Leave-out-rounds masked reconstruction. Training signal, no labels.

    1. hide k random rounds,
    2. predict the gene from the visible rounds,
    3. rebuild the held rounds through the fixed dictionary, scaled by a per-spot brightness b,
    4. penalise the residual on the held rounds only (normalised per spot).

    Filling in the held rounds requires identifying the gene, so minimising this loss trains
    the caller without labels.
    """
    n, R, C = x.shape
    vis, held = sample_hold(n, R, k, x.device)
    p = torch.softmax(model(x * vis[:, :, None], vis), dim=1)      # gene probs from visible
    m = torch.einsum("ng,grc->nrc", p, dictionary)                # predicted colour shape
    h = held[:, :, None]
    b = _brightness(x, m, h)                                       # brightness on held rounds
    resid = ((x - b * m) ** 2 * h).sum((1, 2))
    denom = (x * x * h).sum((1, 2)) + 1e-8
    return (resid / denom).mean()


@torch.no_grad()
def reconstruct(colours, dictionary, probs):
    """Full-visibility reconstruction of a spot's colour from its gene probabilities:
    m = probs . dictionary, scaled by the best-fit brightness b over ALL rounds.
    Returns (recon = b*m, b). Used by the diagnostics to show 'how well the call explains
    the colour', not by training."""
    m = torch.einsum("ng,grc->nrc", probs, dictionary)
    ones = torch.ones_like(colours)
    b = _brightness(colours, m, ones)
    return b * m, b
