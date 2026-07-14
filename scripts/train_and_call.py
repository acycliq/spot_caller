"""Headless step 1:  notebook -> adapter -> train (label-free) -> call every spot -> save.

Writes mlp_probs.npy (N x G soft probabilities) + mlp_meta.npz (calls, positions, intensity,
reference call, etc.) into config.OUTDIR. Run:  python scripts/train_and_call.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config                                                        # noqa: E402
from adapters.coppafisher_notebook import CoppafisherAdapter          # noqa: E402
from mlp_caller.train import train                                    # noqa: E402
from mlp_caller.infer import call_spots                               # noqa: E402


def main():
    os.makedirs(config.OUTDIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    ad = CoppafisherAdapter(config.NOTEBOOK, n_tiles=config.N_TILES)
    d = ad.load_omp_spots()
    colours, dictionary = d["colours"], d["dictionary"]
    N = colours.shape[0]
    print(f"OMP spots: {N}   colours {colours.shape}   dictionary {dictionary.shape}")

    rng = np.random.default_rng(config.SEED)
    perm = rng.permutation(N)
    eval_idx = perm[:config.N_HELD_EVAL]
    train_idx = perm[config.N_HELD_EVAL:]

    model = train(colours, dictionary,
                  hidden=config.HIDDEN, k=config.K_HELD, epochs=config.EPOCHS,
                  bs=config.BATCH_SIZE, lr=config.LR, seed=config.SEED, device=device,
                  train_idx=train_idx, eval_idx=eval_idx)

    probs, gene_idx, pmax = call_spots(model, colours, device=device)

    np.save(os.path.join(config.OUTDIR, "mlp_probs.npy"), probs)
    np.savez(os.path.join(config.OUTDIR, "mlp_meta.npz"),
             gene_names=d["gene_names"], positions=d["positions"], intensity=d["intensity"],
             mlp_gene=gene_idx, pmax=pmax, ref_gene=d["ref_gene"],
             omp_score=d["omp_score"], tile=d["tile"])

    agree = (gene_idx[eval_idx] == d["ref_gene"][eval_idx]).mean()
    used = len(np.unique(gene_idx))
    print(f"\nsaved probs+meta to {config.OUTDIR}")
    print(f"MLP vs OMP agreement (held slice): {agree * 100:.1f}%   genes called: {used}/{probs.shape[1]}")


if __name__ == "__main__":
    main()
