"""High-level workflow (the package's gateway, like pciSeq.fit).

    import spot_caller as sc

    # colours:    (N, R, C) float, per-spot normalized intensities
    # dictionary: (G, R, C) float, the fixed gene barcodes
    # gene_names: (G,) str
    # positions:  (N, 3) float, spot locations y, x, z
    # intensity:  (N,) float
    spots = sc.fit(colours, dictionary, gene_names, positions, intensity)
    spots.to_csv("mlp_input_spots.csv", index=False)

Override any default setting with opts (see config.DEFAULT_OPTS):

    spots = sc.fit(colours, dictionary, gene_names, positions, intensity, opts={"epochs": 50})

fit is train + call. The two steps are also available:  sc.train(...) -> model, then
sc.call(model, ...) -> spots table. The model and training are pure arrays; this layer wires
them to the inputs and merges opts over the defaults.
"""
import numpy as np
import torch

from .config import DEFAULT_OPTS
from .train import train as _train_arrays
from .infer import call_spots
from .export import spots_dataframe
from .validate import validate_inputs


def _resolve(opts):
    cfg = dict(DEFAULT_OPTS)
    if opts:
        cfg.update(opts)
    if cfg["device"] is None:
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def train(colours, dictionary, opts=None, *, on_epoch=None, train_idx=None, eval_idx=None):
    """Train the caller label-free. Returns the trained model."""
    validate_inputs(colours, dictionary)
    cfg = _resolve(opts)
    return _train_arrays(np.asarray(colours), dictionary,
                         hidden=cfg["hidden"], k=cfg["k"], epochs=cfg["epochs"], bs=cfg["bs"],
                         lr=cfg["lr"], seed=cfg["seed"], device=cfg["device"],
                         on_epoch=on_epoch, train_idx=train_idx, eval_idx=eval_idx)


def call(model, colours, gene_names, positions, intensity, opts=None):
    """Call every spot with a trained model. Returns the spots DataFrame
    (Gene, y, x, z_stack, score, intensity)."""
    cfg = _resolve(opts)
    if len(gene_names) != model.G:
        raise ValueError(f"gene_names has {len(gene_names)} entries but the model has "
                         f"{model.G} genes")
    _, gene_idx, _ = call_spots(model, np.asarray(colours), device=cfg["device"])
    return spots_dataframe(gene_names, gene_idx, positions, intensity, score=cfg["score"])


def fit(colours, dictionary, gene_names, positions, intensity, opts=None,
        *, on_epoch=None, train_idx=None, eval_idx=None, **_ignore):
    """Train then call in one step. Returns the spots DataFrame. `_ignore` lets you splat a
    whole inputs dict in (fit(**inputs)); extra keys such as ref_gene / meta are skipped."""
    validate_inputs(colours, dictionary, gene_names, positions, intensity)
    cfg = _resolve(opts)
    model = train(colours, dictionary, opts=cfg,
                  on_epoch=on_epoch, train_idx=train_idx, eval_idx=eval_idx)
    return call(model, colours, gene_names, positions, intensity, opts=cfg)
