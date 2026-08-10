"""High-level workflow (the package's gateway, like pciSeq.fit).

    import spot_caller as sc

    # colours:    (N, R, C) float, per-spot normalized intensities
    # dictionary: (G, R, C) float, the fixed gene barcodes
    # gene_names: (G,) str
    # positions:  (N, 3) float, spot locations y, x, z
    # intensity:  (N,) float
    res = sc.fit(colours, dictionary, gene_names, positions, intensity)
    res.to_csv("mlp_input_spots.csv", index=False)   # res.spots is the DataFrame

fit returns a Result (see result.Result): the model, the inputs, the spots table, and per-spot
lookups (res.observed / res.gene / res.confidence / res.probs / res.top / res.template).
Override any default setting with opts (see config.DEFAULT_OPTS):

    res = sc.fit(colours, dictionary, gene_names, positions, intensity, opts={"epochs": 50})

fit is train + call in one step. The two lower-level steps are also available:  sc.train(...) ->
model, then sc.call(model, ...) -> spots DataFrame. This layer wires the pure arrays to the
inputs and merges opts over the defaults.
"""
import numpy as np
import torch

from .config import DEFAULT_OPTS
from .train import train as _train_arrays
from .model import GaussianGeneClassifier
from .infer import call_spots
from .export import spots_dataframe
from .result import Result
from .validate import validate_inputs


def _score_column(omp_score):
    """The exported spot score is the original OMP score -- required, NO fallback. A missing
    omp_score (no omp_score.npy in the inputs) is an error, never silently substituted."""
    if omp_score is None:
        raise ValueError("omp_score is missing -- regenerate the inputs with make_inputs so that "
                         "omp_score.npy exists. No fallback is used.")
    return np.asarray(omp_score)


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


def call(model, colours, gene_names, positions, intensity, opts=None, *, omp_score=None):
    """Call every spot with a trained model. Returns the spots DataFrame
    (Gene, y, x, z_stack, omp_score, omp_intensity, gene_array, gene_probs)."""
    cfg = _resolve(opts)
    if len(gene_names) != model.G:
        raise ValueError(f"gene_names has {len(gene_names)} entries but the model has "
                         f"{model.G} genes")
    gene_idx, pmax, gene_array, gene_probs = call_spots(model, np.asarray(colours), device=cfg["device"])
    return spots_dataframe(gene_names, gene_idx, positions, intensity,
                           score=_score_column(omp_score),
                           gene_array=gene_array, gene_probs=gene_probs)


def fit_gaussian(colours, dictionary, gene_names, positions, intensity, opts=None,
                *, omp_score=None, sigma=0.1):
    """Call every spot with the parameter-free single-gene Gaussian classifier (NO training,
    guide Phase 0). Same output shape as fit(): returns a Result. `sigma` sets the posterior
    temperature (smaller = sharper); it does not change the hard call (argmin residual)."""
    validate_inputs(colours, dictionary, gene_names, positions, intensity)
    score = _score_column(omp_score)   # require omp_score up front
    cfg = _resolve(opts)
    clf = GaussianGeneClassifier(dictionary, sigma=sigma).to(cfg["device"])
    gene_idx, pmax, gene_array, gene_probs = call_spots(clf, np.asarray(colours),
                                                        device=cfg["device"], bs=50_000)
    return Result(clf, colours, dictionary, gene_names, positions, intensity,
                  gene_idx, pmax, device=cfg["device"], score=score,
                  gene_array=gene_array, gene_probs=gene_probs)


def fit(colours, dictionary, gene_names, positions, intensity, opts=None,
        *, omp_score=None, on_epoch=None, train_idx=None, eval_idx=None):
    """Train then call in one step. Returns a Result (see result.Result): a self-contained handle
    holding the model, the inputs, the spots table (res.spots), and per-spot lookups
    (res.observed / res.gene / res.confidence / res.probs / res.top / res.template)."""
    validate_inputs(colours, dictionary, gene_names, positions, intensity)
    score = _score_column(omp_score)   # require omp_score up front, before the (long) training
    cfg = _resolve(opts)
    model = train(colours, dictionary, opts=cfg,
                  on_epoch=on_epoch, train_idx=train_idx, eval_idx=eval_idx)
    gene_idx, pmax, gene_array, gene_probs = call_spots(model, np.asarray(colours), device=cfg["device"])
    return Result(model, colours, dictionary, gene_names, positions, intensity,
                  gene_idx, pmax, device=cfg["device"], score=score,
                  gene_array=gene_array, gene_probs=gene_probs)
