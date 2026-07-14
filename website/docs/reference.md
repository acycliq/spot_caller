# Reference

## Architecture

![Architecture](architecture.png)

- `spot_caller/`: the package. Its gateway is `fit` (train + call); `train` and `call` are the
  two steps on their own. The model and training are pure arrays, so the package knows nothing
  about where the data came from and is reusable.
- `viz.py`: a separate layer the training loop logs to. Optional.

## Inputs

`fit`, `train`, and `call` take plain arrays:

| array | shape | meaning |
|---|---|---|
| `colours` | (N, R, C) | per-spot colour, already normalized |
| `dictionary` | (G, R, C) | fixed gene barcodes |
| `gene_names` | (G,) | gene labels |
| `positions` | (N, 3) | spot locations `y, x, z` (given; the caller does not detect spots) |
| `intensity` | (N,) | per-spot intensity |

If your inputs are saved as a directory of `.npy` files plus an `inputs.json`, `load_inputs(path)`
reads them into a dict with these keys (and an optional `ref_gene` used only for diagnostics).

`fit` and `train` check these shapes up front (`validate_inputs`) and raise a clear `ValueError`
on a mismatch, e.g. a dictionary whose rounds/channels do not match the colours, rather than
failing deep inside the model.

## Output

A spots DataFrame, one row per spot: `Gene, y, x, z_stack, score, intensity`. `Gene` is the
call. `score = 1` for every spot (the caller has no per-spot score). `intensity` is passed
through. Write it with `spots.to_csv(...)`.

## Settings (opts)

`fit`, `train`, and `call` accept `opts`, a dict overriding the defaults:

| key | default | meaning |
|---|---|---|
| `hidden` | 128 | MLP hidden width |
| `k` | 2 | rounds held out per spot for the self-supervised loss |
| `epochs` | 30 | training epochs |
| `bs` | 1024 | batch size |
| `lr` | 2e-3 | learning rate |
| `seed` | 0 | random seed |
| `device` | `None` | `None` selects cuda if available, else cpu |
| `score` | 1.0 | constant score written for every spot |

```python
spots = sc.fit(colours, dictionary, gene_names, positions, intensity, opts={"epochs": 50})
```

## Logging

spot_caller only emits through the `spot_caller` logger and never configures logging at import,
so importing it is silent and leaves the root logger and any host application's logging untouched.

- **Embedded in a bigger app:** do nothing. Configure your own logging; spot_caller's records
  propagate to it like any other library's.
- **As the top-level app (a script/notebook):** call `sc.setup_logging()` once to render progress.
  It attaches a stdout handler to the `spot_caller` logger only, never the root logger, so it
  cannot disturb anyone else's handlers. `scripts/run.py` does this.

## Layout

```
spot_caller/
├── spot_caller/            the package (numpy/torch)
│   ├── __init__.py         public API: fit, train, call, load_inputs, ...
│   ├── api.py              gateway: fit / train / call (like pciSeq.fit)
│   ├── config.py           DEFAULT_OPTS
│   ├── logger.py           library-friendly logging (setup_logging)
│   ├── validate.py         input shape checks
│   ├── io_utils.py         load_inputs, get_out_dir
│   ├── model.py            MLP + leave-out-rounds loss
│   ├── train.py            training loop (takes a logger)
│   ├── infer.py            call spots -> probs, gene, pmax
│   └── export.py           spots table: Gene,y,x,z,score=1,intensity
├── viz.py                  Plotly diagnostics
├── website/                VitePress docs site
│   ├── docs/               index.md, how-it-works.md, reference.md, *.png
│   └── render_diagrams.py  regenerates the diagrams (matplotlib -> PNG)
├── notebooks/
│   └── walkthrough.ipynb   load, train, explain, export
└── scripts/
    └── run.py              example runner: load_inputs -> fit -> to_csv
```

## Design decisions

- The caller expects colours that are already normalized; normalization is the data source's job.
- `score = 1` for every spot: the max softmax probability (`pmax`) is a confidence, not a score
  on any external scale, so no per-spot score is written.
- `intensity` is a spot property; it is passed through, not recomputed.
- Spot locations are an input. The caller does not detect spots.
- Mode-collapse: the label-free net over-uses common genes and under-uses rare ones. The
  gene-usage diagnostic reports how many genes were called.
- Training uses no labels. A reference call, if supplied, is used only for diagnostics.
