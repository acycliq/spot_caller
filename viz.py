"""Plotly diagnostics (README Section 6). Separate from the core: the core calls a logger,
this module renders the charts. It is optional; the method is unchanged without it.

Two modes:
  live: pass TrainingDashboard(..., live=True) as train()'s on_epoch. It refreshes every
        diag_every epochs.
  headless: pass live=False and call save_html(dir) afterwards.

Charts: (1) reconstruction loss vs epoch, (2) reconstruction snapshot (observed vs rebuilt),
(3) pmax histogram, (4) gene-usage bar (mode-collapse), (5) single-spot explainer (top-k gene
probabilities).
"""
import os

import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from spot_caller.model import reconstruct

try:
    from IPython.display import display, clear_output
    _HAS_IPY = True
except Exception:                                                   # pragma: no cover
    _HAS_IPY = False


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _predict(model, colours, device):
    colours = colours.to(device=device, dtype=torch.float32)
    vis = torch.ones(colours.shape[0], colours.shape[1], device=device)
    return torch.softmax(model(colours, vis), dim=1)


@torch.no_grad()
def _reconstruct_spots(model, colours, dictionary, ids, device):
    x = colours[ids].to(device=device, dtype=torch.float32)
    p = _predict(model, x, device)
    recon, _ = reconstruct(x, dictionary, p)
    return x.cpu().numpy(), recon.cpu().numpy(), p.cpu().numpy()


# --------------------------------------------------------------------------- #
# the live dashboard
# --------------------------------------------------------------------------- #
class TrainingDashboard:
    """An on_epoch callback that renders a compact live dashboard.

    Parameters
    ----------
    eval_colours : (M, R, C) a small held slice used for the diagnostics (e.g. 20k spots)
    dictionary   : (G, R, C)
    gene_names   : (G,)
    device       : torch device
    diag_every   : recompute the heavy charts every N epochs (loss is recorded every epoch)
    live         : if True and in a notebook, redraw the dashboard each diag step
    """

    def __init__(self, eval_colours, dictionary, gene_names, *, device="cuda",
                 diag_every=5, live=False, epochs=None):
        self.colours = (eval_colours if torch.is_tensor(eval_colours)
                        else torch.as_tensor(eval_colours)).float()
        self.dictionary = (dictionary if torch.is_tensor(dictionary)
                           else torch.as_tensor(dictionary)).to(device).float()
        self.gene_names = np.asarray(gene_names).astype(str)
        self.G = self.dictionary.shape[0]
        self.device = device
        self.diag_every = diag_every
        self.epochs = epochs        # total epochs, so we always refresh on the last one
        self.live = live and _HAS_IPY
        self.hist = {"epoch": [], "train": [], "held": []}
        self._rng = np.random.default_rng(0)   # picks a fresh example spot each refresh
        self.fig = None

    # called by train() each epoch
    def __call__(self, epoch, model, metrics):
        self.hist["epoch"].append(epoch)
        self.hist["train"].append(metrics.get("train_loss"))
        self.hist["held"].append(metrics.get("held_loss"))
        last = self.epochs is not None and epoch == self.epochs - 1
        if epoch % self.diag_every == 0 or last:
            self.fig = self._build(model)
            if self.live:
                clear_output(wait=True)
                display(self.fig)

    # build the 2x3 dashboard as a plain go.Figure
    def _build(self, model):
        probs = _predict(model, self.colours, self.device).cpu().numpy()
        gene_idx = probs.argmax(1)
        pmax = probs.max(1)

        # Pick a fresh example each refresh: a random called gene, shown via its most
        # confident spot. The reconstruction panel then cycles through different genes as
        # training progresses instead of staring at one fixed spot.
        called = np.unique(gene_idx)
        g = int(self._rng.choice(called))
        cand = np.where(gene_idx == g)[0]
        rep_id = int(cand[pmax[cand].argmax()])
        gene = self.gene_names[g]

        obs, rec, _ = _reconstruct_spots(model, self.colours, self.dictionary,
                                         [rep_id], self.device)
        obs, rec = obs[0], rec[0]

        counts = np.bincount(gene_idx, minlength=self.G)
        used = int((counts > 0).sum())
        order = np.argsort(counts)[::-1]

        top = probs[rep_id].argsort()[::-1][:10]
        vmax = float(max(obs.max(), rec.max(), 1e-6))

        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=(
                "reconstruction loss (held rounds)",
                "pmax confidence",
                f"gene usage: {used}/{self.G} genes called",
                f"observed colour  (gene {gene}, spot #{rep_id})",
                "rebuilt colour  (b × called barcode)",
                f"top-10 gene probs  (gene {gene})",
            ),
        )
        # 1) loss curve
        ep = self.hist["epoch"]
        fig.add_trace(go.Scatter(x=ep, y=self.hist["train"], name="train", mode="lines"),
                      row=1, col=1)
        if any(v is not None for v in self.hist["held"]):
            fig.add_trace(go.Scatter(x=ep, y=self.hist["held"], name="held", mode="lines"),
                          row=1, col=1)
        # 2) pmax histogram
        fig.add_trace(go.Histogram(x=pmax, nbinsx=40, showlegend=False), row=1, col=2)
        # 3) gene usage
        fig.add_trace(go.Bar(y=counts[order], showlegend=False), row=1, col=3)
        # 4) observed heatmap
        fig.add_trace(go.Heatmap(z=obs, coloraxis="coloraxis", showscale=False), row=2, col=1)
        # 5) rebuilt heatmap
        fig.add_trace(go.Heatmap(z=rec, coloraxis="coloraxis", showscale=False), row=2, col=2)
        # 6) top-k gene bar
        fig.add_trace(go.Bar(x=self.gene_names[top], y=probs[rep_id][top],
                             showlegend=False), row=2, col=3)

        fig.update_layout(height=620, width=1150, coloraxis=dict(colorscale="Viridis",
                          cmin=0, cmax=vmax), margin=dict(t=50, b=30),
                          title=f"epoch {ep[-1]}   (held loss {self.hist['held'][-1]})")
        fig.update_yaxes(title_text="round", row=2, col=1)
        fig.update_yaxes(title_text="round", row=2, col=2)
        fig.update_xaxes(title_text="channel", row=2, col=1)
        fig.update_xaxes(title_text="channel", row=2, col=2)
        return fig

    def save_html(self, outdir):
        os.makedirs(outdir, exist_ok=True)
        if self.fig is None:
            raise RuntimeError("nothing to save yet; run training first")
        path = os.path.join(outdir, "dashboard.html")
        self.fig.write_html(path)
        return path


# --------------------------------------------------------------------------- #
# standalone single-spot explainer (README §6, the 'why did it call that' plot)
# --------------------------------------------------------------------------- #
def show_colours(grid, title="colours"):
    """Render a single (R, C) rounds x channels intensity grid as a heatmap."""
    grid = np.asarray(grid)
    fig = go.Figure(go.Heatmap(z=grid, colorscale="Viridis"))
    fig.update_layout(title=title, height=320, width=460,
                      xaxis_title="channel", yaxis_title="round", margin=dict(t=50, b=30))
    return fig


def show_spot(res, spot_id):
    """A spot's observed colours next to the clean template of its called gene (independent
    colour scales, so you compare the pattern not the brightness). Takes a Result."""
    obs = np.asarray(res.observed(spot_id))
    gene = res.gene(spot_id)
    tmpl = np.asarray(res.template(gene))
    conf = res.confidence(spot_id)
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=(f"observed  #{spot_id}",
                                        f"template  ({gene}, p={conf:.2f})"))
    fig.add_trace(go.Heatmap(z=obs, colorscale="Viridis", showscale=False), row=1, col=1)
    fig.add_trace(go.Heatmap(z=tmpl, colorscale="Viridis", showscale=False), row=1, col=2)
    fig.update_layout(height=320, width=780, margin=dict(t=50, b=30))
    fig.update_yaxes(title_text="round", col=1)
    fig.update_xaxes(title_text="channel")
    return fig


def explain_spots_figure(model, colours, dictionary, gene_names, spot_ids, device="cuda"):
    """One row per spot: observed colour, rebuilt colour, and the top-10 gene probabilities.
    Use a fixed curated handful (e.g. one confident, one ambiguous, one rare gene)."""
    colours = colours if torch.is_tensor(colours) else torch.as_tensor(colours)
    dictionary = (dictionary if torch.is_tensor(dictionary)
                  else torch.as_tensor(dictionary)).to(device).float()
    gene_names = np.asarray(gene_names).astype(str)
    obs, rec, probs = _reconstruct_spots(model, colours, dictionary, list(spot_ids), device)

    n = len(spot_ids)
    fig = make_subplots(rows=n, cols=3,
                        subplot_titles=sum([[f"observed #{s}", "rebuilt", "top-10 genes"]
                                            for s in spot_ids], []))
    for r, s in enumerate(spot_ids):
        vmax = float(max(obs[r].max(), rec[r].max(), 1e-6))
        fig.add_trace(go.Heatmap(z=obs[r], zmin=0, zmax=vmax, colorscale="Viridis",
                                 showscale=False), row=r + 1, col=1)
        fig.add_trace(go.Heatmap(z=rec[r], zmin=0, zmax=vmax, colorscale="Viridis",
                                 showscale=False), row=r + 1, col=2)
        top = probs[r].argsort()[::-1][:10]
        fig.add_trace(go.Bar(x=gene_names[top], y=probs[r][top], showlegend=False),
                      row=r + 1, col=3)
    fig.update_layout(height=260 * n, width=1150, margin=dict(t=50, b=30),
                      title="single-spot explainer: colour, rebuilt colour, gene probabilities")
    return fig
