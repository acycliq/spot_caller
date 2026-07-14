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

## Quick start

```python
import spot_caller as sc

# colours:    (N, R, C) float, per-spot normalized intensities
# dictionary: (G, R, C) float, the fixed gene barcodes
# gene_names: (G,) str
# positions:  (N, 3) float, spot locations y, x, z
# intensity:  (N,) float
spots = sc.fit(colours, dictionary, gene_names, positions, intensity)
spots.to_csv("mlp_input_spots.csv", index=False)
```

`spots` is a DataFrame: `Gene, y, x, z_stack, score, intensity`. Override any default setting
with `opts`:

```python
spots = sc.fit(colours, dictionary, gene_names, positions, intensity, opts={"epochs": 50})
```

`sc.fit` is train and call in one step. The two steps are also available on their own:

```python
model = sc.train(colours, dictionary)                              # label-free
spots = sc.call(model, colours, gene_names, positions, intensity)  # the spots table
```

If your inputs are saved as a directory of `.npy` files, `sc.load_inputs(path)` returns them.
`scripts/run.py` is a ready-to-edit runner; `notebooks/walkthrough.ipynb` runs the same steps
interactively.
