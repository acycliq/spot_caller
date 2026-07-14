# What is spot_caller?

**spot_caller** is an unsupervised classifier that matches each site against a list of known
barcodes and decodes it to a single gene. It was built for in situ sequencing (ISS) spots, but
the method is not specific to ISS: it applies wherever each measurement is a single item drawn
from a known dictionary, the signature repeats across a maskable axis, and labels are scarce.

## What it does

Each ISS spot is imaged over several rounds and channels, giving a small matrix of intensities.
Every gene has a fixed barcode: the pattern it produces across rounds and channels. Calling a
spot means finding the barcode its matrix best matches. coppafisher does this with a fixed
decoder; spot_caller learns the decoder (a small neural net) without gene labels.

## Inputs

spot_caller takes plain arrays and knows nothing about where the data came from:

- **colours** `(N, rounds, channels)` float, per-spot normalized intensities.
- **dictionary** `(genes, rounds, channels)` float, the fixed gene barcodes.
- **gene_names** `(genes,)` str.
- **positions** `(N, 3)` float, spot locations `y, x, z` (the caller does not detect spots;
  locations are given).
- **intensity** `(N,)` float.

```python
import spot_caller as sc
spots = sc.fit(colours, dictionary, gene_names, positions, intensity)
```

Override any default setting with `opts`, e.g. `sc.fit(..., opts={"epochs": 50})`.

## Output

A **spots table** (pandas DataFrame): `Gene, y, x, z_stack, score, intensity`, one row per
spot. `Gene` is the call (the argmax over the softmax). Write it with `spots.to_csv(...)`.

## Where to go next

- [How it works](how-it-works.md) - spot representation, the label-free training, prediction,
  and the training diagnostics.
- [Reference](reference.md) - architecture, the input/output contract, the repo layout, and the
  design decisions.
