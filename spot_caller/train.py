"""Training loop. Pure: no coppafisher, no plotting.

Optimises the leave-out-rounds loss and, each epoch, calls an optional on_epoch callback with
(epoch, model, metrics). The callback holds any dashboard or logger, so the core does not
import plotly. Training works with the callback set to None.
"""
import time
import numpy as np
import torch

from .model import GeneNet, selfsup_loss
from .logger import get_logger

logger = get_logger("train")

_HELD_EVAL_CAP = 20_000     # cap the eval slice so the per-epoch held-loss readout stays cheap
_HELD_EVAL_DRAWS = 3        # average this many random mask draws to smooth the held-loss curve


def _as_device_tensor(a, device, dtype=torch.float32):
    t = a if torch.is_tensor(a) else torch.as_tensor(a)
    return t.to(device=device, dtype=dtype)


def train(colours, dictionary, *, hidden=128, k=2, epochs=30, bs=1024, lr=2e-3,
          seed=0, device="cuda", train_idx=None, eval_idx=None,
          on_epoch=None):
    """Train a GeneNet label-free on `colours` against the fixed `dictionary`.

    colours    : (N, R, C) array/tensor of normalized spot colours
    dictionary : (G, R, C) fixed gene barcodes
    train_idx  : indices to train on (default: all)
    eval_idx   : indices used only to report a held-round loss curve (never labels)
    on_epoch   : optional callback(epoch:int, model, metrics:dict)
    returns    : the trained model
    """
    torch.manual_seed(seed)
    colours = _as_device_tensor(colours, device)
    dictionary = _as_device_tensor(dictionary, device)
    N, R, C = colours.shape
    G = dictionary.shape[0]

    model = GeneNet(R, C, G, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    idx = (torch.arange(N, device=device) if train_idx is None
           else _as_device_tensor(train_idx, device, torch.long))
    eidx = (None if eval_idx is None
            else _as_device_tensor(eval_idx, device, torch.long)[:_HELD_EVAL_CAP])

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = idx[torch.randperm(idx.shape[0], device=device)]
        tot = cnt = 0
        for i in range(0, perm.shape[0], bs):
            xb = colours[perm[i:i + bs]]
            opt.zero_grad()
            loss = selfsup_loss(model, xb, dictionary, k)
            loss.backward()
            opt.step()
            tot += loss.item(); cnt += 1
        train_loss = tot / cnt

        held_loss = None
        if eidx is not None:
            model.eval()
            with torch.no_grad():
                hb = colours[eidx]
                held_loss = float(np.mean([selfsup_loss(model, hb, dictionary, k).item()
                                           for _ in range(_HELD_EVAL_DRAWS)]))

        msg = f"epoch {ep:2d}  train {train_loss:.4f}"
        if held_loss is not None:
            msg += f"  held {held_loss:.4f}"
        logger.info(msg + f"  ({time.time() - t0:.0f}s)")

        if on_epoch is not None:
            on_epoch(ep, model, {"train_loss": train_loss, "held_loss": held_loss})

    logger.info(f"train done in {time.time() - t0:.0f}s")
    return model
