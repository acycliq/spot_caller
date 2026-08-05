"""The Result object returned by sc.fit: the trained model, the inputs, and the calls in one
self-contained handle. Pure (numpy/torch, no plotting) -- plotting lives in viz and takes a Result.

    res = sc.fit(colours, dictionary, gene_names, positions, intensity)

    res.spots               # the DataFrame (Gene, y, x, z_stack, score, intensity, gene_array, gene_probs)
    res.to_csv("out.csv")   # shortcut for res.spots.to_csv(...)

    res.observed(i)         # (R, C) measured colours of spot i   -- it already knows colours
    res.gene(i)             # called gene name (argmax)
    res.confidence(i)       # the called gene's probability (the top one)
    res.probs(i)            # (G,) probability over EVERY gene     -- where the rest of the mass is
    res.top(i, k=5)         # the k most probable genes as (name, prob)
    res.template(name)      # (R, C) clean bled-code template for a gene, by name

The object holds references to the input arrays (no copies), so it is cheap to keep around.
It can also be built directly from the pieces (e.g. after sc.train + sc.call_spots).
"""
import numpy as np
import torch

from .export import spots_dataframe


class Result:
    """Self-contained output of a fit: model + inputs + calls, with per-spot lookups."""

    def __init__(self, model, colours, dictionary, gene_names, positions, intensity,
                 gene_idx, pmax, *, device="cpu", score=1.0, gene_array=None, gene_probs=None):
        self.model = model
        self.colours = np.asarray(colours)
        self.dictionary = np.asarray(dictionary)
        self.gene_names = np.asarray(gene_names)
        self.positions = np.asarray(positions)
        self.intensity = np.asarray(intensity)
        self.gene_idx = np.asarray(gene_idx)
        self.pmax = np.asarray(pmax)
        self.device = device
        self.score = score
        self.spots = spots_dataframe(gene_names, gene_idx, positions, intensity, score=score,
                                     gene_array=gene_array, gene_probs=gene_probs)

    # --- per-spot inspection ------------------------------------------------- #
    def observed(self, spot_id):
        """The measured (R, C) colour grid of a spot."""
        return self.colours[spot_id]

    def gene(self, spot_id):
        """The called gene name (argmax) for a spot."""
        return str(self.gene_names[self.gene_idx[spot_id]])

    def confidence(self, spot_id):
        """The probability of the called gene -- the top one only (see probs/top for the rest)."""
        return float(self.pmax[spot_id])

    @torch.no_grad()
    def probs(self, spot_id):
        """The full (G,) probability vector over every gene for a spot. The called gene holds
        `confidence(spot_id)`; the remaining mass is spread across the other genes, here."""
        self.model.eval()
        dev = next(self.model.parameters()).device   # follow the model, never mismatch it
        x = torch.as_tensor(self.colours[spot_id:spot_id + 1]).to(dev).float()
        vis = torch.ones(x.shape[0], x.shape[1], device=dev)
        p = torch.softmax(self.model(x, vis), dim=1)[0]
        return p.cpu().numpy()

    def top(self, spot_id, k=5):
        """The k most probable genes for a spot, as a list of (gene_name, prob)."""
        p = self.probs(spot_id)
        idx = np.argsort(p)[::-1][:k]
        return [(str(self.gene_names[i]), float(p[i])) for i in idx]

    def template(self, gene_name):
        """The clean (R, C) bled-code template for a gene, by name."""
        hits = np.where(self.gene_names == gene_name)[0]
        if len(hits) == 0:
            raise KeyError(f"{gene_name!r} not in gene_names")
        return self.dictionary[int(hits[0])]

    # --- convenience --------------------------------------------------------- #
    def to_csv(self, path, **kw):
        """Write the spots table to CSV (shortcut for res.spots.to_csv)."""
        return self.spots.to_csv(path, **kw)

    def __len__(self):
        return len(self.gene_idx)

    def __repr__(self):
        return f"Result({len(self):,} spots, {self.spots.Gene.nunique()} genes called)"
