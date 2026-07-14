"""Configuration: input bundle path, output dir, hyperparameters. spot_caller is agnostic to
where the data came from; it only reads a bundle (see bundle.py). Override paths with the
SPOT_CALLER_INPUT / SPOT_CALLER_OUTDIR environment variables."""
import os

# INPUT: a spot_caller input bundle, produced by an adapter (see bundle.py / README).
INPUT = os.environ.get("SPOT_CALLER_INPUT", "/home/dimitris/data/spot_caller_bundle")

# OUTPUT: where probs, calls, and CSVs are written.
OUTDIR = os.environ.get("SPOT_CALLER_OUTDIR", "/home/dimitris/data/spot_caller_out")

# --- training hyperparameters (the validated leave-out-rounds recipe) ---
HIDDEN      = 128
K_HELD      = 2          # rounds held out per spot for the self-supervised loss
EPOCHS      = 30
BATCH_SIZE  = 1024
LR          = 2e-3
SEED        = 0
N_HELD_EVAL = 200_000    # spots kept out ONLY for the agreement read-out (never a label)