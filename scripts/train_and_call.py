"""Headless step 1:  input bundle -> train (label-free) -> call every spot -> save.

Reads the bundle at config.INPUT, writes mlp_probs.npy + mlp_meta.npz to config.OUTDIR.
No coppafisher, no notebook: the data comes from a bundle an adapter produced.
Run:  python scripts/train_and_call.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config                                                        # noqa: E402
from bundle import load_bundle                                       # noqa: E402
from spot_caller.train import train                                 # noqa: E402
from spot_caller.infer import call_spots                            # noqa: E402


def main():
    os.makedirs(config.OUTDIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    d = load_bundle(config.INPUT)
    colours = np.asarray(d["colours"])
    dictionary = d["dictionary"]
    N = colours.shape[0]
    print(f"bundle: {N} spots   colours {colours.shape}   dictionary {dictionary.shape}")

    rng = np.random.default_rng(config.SEED)
    perm = rng.permutation(N)
    eval_idx = perm[:config.N_HELD_EVAL]
    train_idx = perm[config.N_HELD_EVAL:]

    model = train(colours, dictionary,
                  hidden=config.HIDDEN, k=config.K_HELD, epochs=config.EPOCHS,
                  bs=config.BATCH_SIZE, lr=config.LR, seed=config.SEED, device=device,
                  train_idx=train_idx, eval_idx=eval_idx)

    probs, gene_idx, pmax = call_spots(model, colours, device=device)

    extra = {"ref_gene": d["ref_gene"]} if d["ref_gene"] is not None else {}
    np.save(os.path.join(config.OUTDIR, "mlp_probs.npy"), probs)
    np.savez(os.path.join(config.OUTDIR, "mlp_meta.npz"),
             gene_names=d["gene_names"], positions=d["positions"], intensity=d["intensity"],
             mlp_gene=gene_idx, pmax=pmax, **extra)

    used = len(np.unique(gene_idx))
    msg = f"\nsaved probs+meta to {config.OUTDIR}   genes called: {used}/{probs.shape[1]}"
    if d["ref_gene"] is not None:
        agree = (gene_idx[eval_idx] == d["ref_gene"][eval_idx]).mean()
        msg += f"   agreement vs ref (held): {agree * 100:.1f}%"
    print(msg)


if __name__ == "__main__":
    main()