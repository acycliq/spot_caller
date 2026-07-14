"""Core plugin. Pure numpy/torch, no coppafisher, no file I/O.
Takes plain arrays (colours and a fixed dictionary), trains a gene-caller with no labels,
calls spots, and writes them out. The arrays are produced by an adapter."""
from .model import GeneNet, selfsup_loss, reconstruct
from .train import train
from .infer import call_spots
from .export import write_pciseq_csv

__all__ = ["GeneNet", "selfsup_loss", "reconstruct",
           "train", "call_spots", "write_pciseq_csv"]
