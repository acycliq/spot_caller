"""The only coppafisher-aware file in the project.

Reads a coppafisher Notebook and produces the plain arrays the core needs:
    colours (normalized), dictionary, gene_names, positions, intensity, ref_gene.
The coppafisher-specific steps (normalization, coordinate transform, intensity) live here. A
different pipeline needs a different adapter; the core (mlp_caller/) does not change.

Normalization is coppafisher's own, verbatim: colours = raw * colour_norm_factor[tile]
(reproduces coppafisher's own gene calls at 99.95%; see validation/).
"""
import numpy as np
from coppafisher import Notebook
from coppafisher.utils import intensity as _cf_intensity


def _scale(raw, cnf, tile):
    """coppafisher's normalization, verbatim: raw * colour_norm_factor[tile]."""
    return (raw * cnf[tile.astype(int)]).astype(np.float32)


class CoppafisherAdapter:
    """Wraps a coppafisher Notebook and exposes the array contract."""

    def __init__(self, notebook_path, n_tiles=9):
        self.nb = Notebook(notebook_path)
        self.n_tiles = n_tiles
        self.cnf = np.asarray(self.nb.call_spots.colour_norm_factor).astype(np.float32)   # (T,R,C)
        self.dictionary = np.asarray(self.nb.call_spots.bled_codes).astype(np.float32)     # (G,R,C)
        self.gene_names = np.asarray(self.nb.call_spots.gene_names).astype(str)            # (G,)

    # ------------------------------------------------------------------ #
    # OMP spots: the population we call. Locations are given.
    # ------------------------------------------------------------------ #
    def load_omp_spots(self):
        cols, gene, lyxz, score, tile = [], [], [], [], []
        keys = list(self.nb.omp.results.group_keys())
        for t in range(self.n_tiles):
            key = f"tile_{t}"
            if key not in keys:
                continue
            g = self.nb.omp.results[key]
            cols.append(np.asarray(g["colours"]).astype(np.float32))
            gene.append(np.asarray(g["gene_no"]).astype(np.int32))
            lyxz.append(np.asarray(g["local_yxz"]).astype(np.float32))
            score.append(np.asarray(g["scores"]).astype(np.float32))
            tile.append(np.asarray(g["tile"]).astype(np.int32))
        raw = np.concatenate(cols)
        tile = np.concatenate(tile)
        colours = _scale(raw, self.cnf, tile)
        positions = self._to_global(np.concatenate(lyxz), tile)
        intensity = np.asarray(_cf_intensity.compute_intensity(colours)).astype(np.float32)
        return dict(
            colours=colours,                       # (N,R,C) normalized
            dictionary=self.dictionary,            # (G,R,C)
            gene_names=self.gene_names,            # (G,)
            positions=positions,                   # (N,3) segmentation frame
            intensity=intensity,                   # (N,)
            ref_gene=np.concatenate(gene),         # (N,) OMP call, diagnostics only
            omp_score=np.concatenate(score),       # (N,) OMP score, carried for reference
            tile=tile,                             # (N,)
        )

    def _to_global(self, lyxz, tile):
        """coppafisher export_to_pciseq convention:
        global = local_yxz + tile_origin[tile] - floor(min(tile_origin))."""
        origin = np.asarray(self.nb.stitch.tile_origin).astype(np.float32)
        shift = np.floor(np.nanmin(origin, axis=0))
        return lyxz + origin[tile.astype(int)] - shift

    # ------------------------------------------------------------------ #
    # Anchor spots and coppafisher's own call, used only by the data-handling check.
    # ------------------------------------------------------------------ #
    def load_anchor_spots(self):
        raw = np.asarray(self.nb.ref_spots.colours).astype(np.float32)
        tile = np.asarray(self.nb.ref_spots.tile).astype(int)
        colours = _scale(raw, self.cnf, tile)
        cop = np.asarray(self.nb.call_spots.dot_product_gene_no).astype(int)
        return dict(
            colours=colours,
            dictionary=self.dictionary,
            gene_names=self.gene_names,
            ref_gene=cop,                          # coppafisher's own vMF call
            tile=tile,
        )
