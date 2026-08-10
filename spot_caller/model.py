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


class GaussianGeneClassifier(nn.Module):
    """Parameter-free single-gene Gaussian classifier (guide Phase 0), packaged as a model so the
    existing call_spots / Result / save pipeline serialises it with no other changes.

    Not a neural network: no learned weights, no training. Each gene is one Gaussian hypothesis
    x ~ N(b_g*code_g + n_g*u, sigma^2); we fit (b_g, n_g) by least squares and softmax the
    per-gene log-likelihoods into a posterior over which single gene the spot is.

    For each gene g it fits a brightness b_g >= 0 and a channel-0 nuisance n_g by least squares over
    the visible rounds, then the residual r_g = ||x - b_g*code_g - n_g*u||^2 / ||x||^2 in [0,1]
    (0 = perfect single-gene fit). forward returns the log-posterior logits -r_g / (2*sigma^2), so
    softmax over genes is the per-spot posterior. Each gene is scored on its OWN code alone: there is
    no blend sum_g p_g*code_g anywhere. u is the channel-0 direction (1 in channel 0 for every round),
    which soaks up the variable channel-0 nuisance so it does not corrupt the fit.
    """

    def __init__(self, dictionary, sigma=0.1):
        super().__init__()
        D = torch.as_tensor(dictionary).float()
        G, R, C = D.shape
        self.G, self.R, self.C = G, R, C
        self.sigma = float(sigma)
        self.register_buffer("D", D)                         # (G,R,C) codes
        self.register_buffer("dd_r", (D * D).sum(2))         # (G,R) per-round code energy
        self.register_buffer("du_r", D[:, :, 0])             # (G,R) per-round code.u  (u lives in channel 0)
        self._dev = nn.Parameter(torch.zeros(()), requires_grad=False)   # lets callers read .device

    def forward(self, x, vis):
        # x:(n,R,C)  vis:(n,R) 1=visible. Fit (b>=0, n) per gene over visible rounds; logits=-r/(2 sigma^2).
        w = vis[:, :, None]
        xw = x * w
        cx = torch.einsum("grc,nrc->ng", self.D, xw)         # (n,G) code.x over visible
        ux = xw[:, :, 0].sum(1)                              # (n,)  u.x  over visible
        xx = (xw * xw).sum((1, 2)).clamp_min(1e-8)           # (n,)  x.x  over visible
        cc = torch.einsum("nr,gr->ng", vis, self.dd_r)       # (n,G) code.code over visible
        cu = torch.einsum("nr,gr->ng", vis, self.du_r)       # (n,G) code.u    over visible
        uu = vis.sum(1, keepdim=True)                        # (n,1) u.u = number of visible rounds
        det = (cc * uu - cu * cu).clamp_min(1e-8)
        b = ((uu * cx - cu * ux[:, None]) / det).clamp_min(0)
        nu = (cc * ux[:, None] - cu * cx) / det
        resid = (xx[:, None] - 2 * b * cx - 2 * nu * ux[:, None]
                 + b * b * cc + 2 * b * nu * cu + nu * nu * uu)   # (n,G)
        r = (resid / xx[:, None]).clamp_min(0)
        return -r / (2.0 * self.sigma * self.sigma)              # (n,G) logits
