# spot_caller

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://acycliq.github.io/spot_caller/)

An unsupervised classifier that matches each site against a list of known barcodes and decodes
it to a single gene.

spot_caller takes per-spot colours and a fixed dictionary of gene barcodes, learns the decoder
without gene labels, and calls every spot. It was built for in situ sequencing (ISS) spots, but
nothing in it is ISS-specific: it applies wherever each measurement is one item drawn from a
known dictionary and its signature repeats across a maskable axis.

## Documentation

Full docs, including a walkthrough of how the caller works, are at
**[acycliq.github.io/spot_caller](https://acycliq.github.io/spot_caller/)**.

## Install

With conda (creates the `spot_caller` env, Python 3.11, and installs everything):

```bash
conda env create -f environment.yml
conda activate spot_caller
```

Or with plain pip into an existing environment:

```bash
pip install -r requirements.txt      # installs the package (-e .) plus jupyterlab
```

`torch` auto-detects the GPU at run time; on Linux the default wheel is CUDA-enabled, and
spot_caller falls back to CPU when no GPU is present.

## Quick start

```python
import spot_caller as sc

# colours:    (N, R, C) float, per-spot normalized intensities
# dictionary: (G, R, C) float, the fixed gene barcodes
# gene_names: (G,) str
# positions:  (N, 3) float, spot locations y, x, z
# intensity:  (N,) float
res = sc.fit(colours, dictionary, gene_names, positions, intensity)
res.to_csv("mlp_input_spots.csv", index=False)
```

`sc.fit` returns a `Result`: a self-contained handle with the spots table and per-spot lookups.

```python
res.spots              # DataFrame: Gene, y, x, z_stack, score, intensity
res.gene(423416)       # 'Kcnj10'   -- the called gene for a spot
res.confidence(423416) # 0.98       -- its probability (the top one)
res.probs(423416)      # (G,) probability over every gene
res.top(423416, k=5)   # [('Kcnj10', 0.98), ('Gja1', 0.01), ...]
res.observed(423416)   # (R, C) measured colours   -- it already knows colours
res.template('Kcnj10') # (R, C) clean bled-code template
```

Override any default setting with `opts`:

```python
res = sc.fit(colours, dictionary, gene_names, positions, intensity, opts={"epochs": 50})
```

`sc.fit` is train and call in one step. The two steps are also available on their own:

```python
model = sc.train(colours, dictionary)                              # label-free
spots = sc.call(model, colours, gene_names, positions, intensity)  # the spots table
```

If your inputs are saved as a directory of `.npy` files, `sc.load_inputs(path)` returns them.
`scripts/run.py` is a ready-to-edit runner; `notebooks/walkthrough.ipynb` runs the same steps
interactively.
