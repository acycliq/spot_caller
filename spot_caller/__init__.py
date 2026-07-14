"""spot_caller: a label-free gene caller for barcoded spots.

    import spot_caller as sc

    # colours:    (N, R, C) float, per-spot normalized intensities
    # dictionary: (G, R, C) float, the fixed gene barcodes
    # gene_names: (G,) str
    # positions:  (N, 3) float, spot locations y, x, z
    # intensity:  (N,) float
    spots = sc.fit(colours, dictionary, gene_names, positions, intensity)
    spots.to_csv("mlp_input_spots.csv", index=False)

Override any default setting with opts, e.g. opts={"epochs": 50} (see config.DEFAULT_OPTS).
The model and training are pure numpy/torch and take plain arrays; io helpers read/write the
optional .npy input directory.
"""
from .config import DEFAULT_OPTS
from .logger import setup_logging, get_logger
from .io_utils import load_inputs, get_out_dir
from .validate import validate_inputs
from .model import GeneNet, selfsup_loss, reconstruct
from .infer import call_spots
from .export import spots_dataframe, write_pciseq_csv
from .api import train, call, fit

__all__ = ["fit", "train", "call",
           "load_inputs", "get_out_dir", "DEFAULT_OPTS", "validate_inputs",
           "setup_logging", "get_logger",
           "call_spots", "spots_dataframe", "write_pciseq_csv",
           "GeneNet", "selfsup_loss", "reconstruct"]
