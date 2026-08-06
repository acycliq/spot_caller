"""The Result object returned by sc.fit: the trained model, the inputs, and the calls in one
self-contained handle. Pure (numpy/torch, no plotting) -- plotting lives in viz and takes a Result.

    res = sc.fit(colours, dictionary, gene_names, positions, intensity)

    res.spots               # the DataFrame (Gene, y, x, z_stack, omp_score, omp_intensity, gene_array, gene_probs)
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
from pathlib import Path

import numpy as np
import torch

from .export import spots_dataframe, spots_to_arrow, export_colours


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
        # per-spot gene distribution as raw ids/probs (kept for the arrow export)
        self._gene_array_idx = gene_array
        self._gene_probs = gene_probs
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

    def save(self, out_dir, voxel_size=(0.28, 0.28, 0.70)):
        """Write the pciSeq-style output layout under `out_dir` so the pciSeq viewer can load it:

            <out_dir>/data/tsv/spots.tsv                readable table
            <out_dir>/data/viewer_data/arrow_spots/     feather shards + manifest.json + gene_dict.json

        Coordinates follow pciSeq exactly: x,y scaled by the (isotropic) xy voxel ratio, z scaled by
        voxel_z/voxel_x, and plane_id = int(z_stack). Returns the data dir.
        """
        if self._gene_array_idx is None:
            raise ValueError("Result has no gene distribution to save; build it via sc.fit / call_spots.")
        data_dir = Path(out_dir) / "data"

        # 1. the readable, tab-separated spots table
        tsv_dir = data_dir / "tsv"
        tsv_dir.mkdir(parents=True, exist_ok=True)
        self.spots.to_csv(tsv_dir / "spots.tsv", sep="\t", index=False)

        # 2. the arrow shards the viewer reads. positions are (y, x, z_stack).
        pos = self.positions
        vx, vy, vz = voxel_size
        y = (pos[:, 0] * (vy / vx)).astype(np.float32)
        x = (pos[:, 1] * (vx / vx)).astype(np.float32)
        z_stack = pos[:, 2]
        z = (z_stack * (vz / vx)).astype(np.float32)
        plane_id = z_stack.astype(np.int32)                 # int(z_stack), as pciSeq does
        spot_id = np.arange(len(x), dtype=np.uint32)
        spots_to_arrow(
            x, y, z, plane_id, spot_id,
            self.gene_idx.astype(np.uint32),
            self._gene_array_idx, self._gene_probs,
            np.asarray(self.score, dtype=np.float32), self.intensity.astype(np.float32),
            self.gene_names, data_dir,
        )

        # 3. raw per-spot colours + gene bled codes for the viewer's colour tab
        export_colours(self.colours, self.dictionary, data_dir)
        return data_dir

    def __len__(self):
        return len(self.gene_idx)

    def __repr__(self):
        return f"Result({len(self):,} spots, {self.spots.Gene.nunique()} genes called)"
