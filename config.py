"""Central configuration: paths + hyperparameters. Edit the paths for your machine
(or override with the MLP_NOTEBOOK / MLP_OUTDIR environment variables)."""
import os

# --- INPUT: a coppafisher Notebook that has been run at least up to OMP ---
NOTEBOOK = os.environ.get("MLP_NOTEBOOK", "/home/dimitris/data/pciSeq_HC_silver/notebook")

# --- OUTPUT: where artifacts (probs, meta, CSVs) are written ---
OUTDIR = os.environ.get("MLP_OUTDIR", "/home/dimitris/data/spot_caller_out")

N_TILES = 9          # how many tile_{t} groups to look for in nb.omp.results

# --- training hyperparameters (the validated leave-out-rounds recipe) ---
HIDDEN      = 128
K_HELD      = 2          # rounds held out per spot for the self-supervised loss
EPOCHS      = 30
BATCH_SIZE  = 1024
LR          = 2e-3
SEED        = 0
N_HELD_EVAL = 200_000    # spots kept out ONLY for the agreement read-out (never a label)
