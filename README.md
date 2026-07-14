# spot_caller

An unsupervised classifier that matches each site against a list of known barcodes and decodes 
it to a single gene

The code separates a pipeline-agnostic core, which operates on plain arrays, from a swappable
adapter that supplies them (here, a coppafisher notebook). The core does not import coppafisher
and does not read files.

## 1. Spot representation

Each ISS spot is imaged over R = 7 rounds and C = 9 channels, so a spot is a 7x9 matrix of
intensities. Each gene has a fixed barcode: the pattern it produces across rounds and channels.
Calling a spot means finding the barcode its matrix best matches.

```
             ch1  ch2  ch3  ch4  ch5  ch6  ch7  ch8  ch9
   round 1 [  .    .    █    .    .    .    .    .    .  ]
   round 2 [  .    .    .    .    .    .    █    .    .  ]
   round 3 [  █    .    .    .    .    .    .    .    .  ]     measured colour
   round 4 [  .    .    .    .    █    .    .    .    .  ]     (7 x 9 values)
   round 5 [  .    █    .    .    .    .    .    .    .  ]
   round 6 [  .    .    .    .    .    .    .    █    .  ]
   round 7 [  .    .    .    █    .    .    .    .    .  ]
```

coppafisher uses a fixed decoder. This project learns the decoder (a small neural net) without
gene labels.

## 2. Pipeline

![Pipeline](docs/pipeline.png)

The adapter reads the notebook and passes plain arrays to the core. A different data source
requires only a different adapter.

## 3. Training (leave-out-rounds)

Training hides part of each spot and requires the net to predict the hidden part. For one spot:

```
1. Take the spot's colour        2. Hide 2 random rounds        3. Net sees the visible 5
   (7 rounds x 9 channels)          (the held-out rounds)          rounds, predicts the gene

   r1 ████████                       r1 ████████  visible          ┌──────────────┐
   r2 ████████                       r2 ▒▒▒▒▒▒▒▒  hidden           │   small MLP  │  P(gene)
   r3 ████████         ----->         r3 ████████  visible   ----->│ 5 visible,   │  softmax
   r4 ████████                       r4 ████████  visible          │  292 genes   │  over 292
   r5 ████████                       r5 ▒▒▒▒▒▒▒▒  hidden           └──────────────┘
   r6 ████████                       r6 ████████  visible
   r7 ████████                       r7 ████████  visible
```

```
4. Rebuild the hidden rounds from the         5. Loss = residual on the hidden rounds only.
   prediction, using the gene's barcode          Backpropagate.
   and a per-spot brightness b:

   predicted colour (hidden rounds)  =  b . barcode[predicted gene]
   residual  =  (measured hidden colour - b . barcode)^2
```

![Training loop](docs/training.png)

Filling in a hidden round requires identifying the gene, so minimising the residual trains the
caller without labels. The barcodes (the dictionary) are fixed; the net learns only the map from
colour to gene.

Training stops when the held-round reconstruction loss plateaus (Section 6).

## 4. Prediction

At prediction all 7 rounds are visible.

![Prediction](docs/prediction.png)

```
   spot colour -> MLP -> [0.01, 0.00, 0.92, 0.00, 0.04, ...]  (292 values, sum to 1)
                                     |
                                     argmax = call,   max value = pmax (confidence)
```

The call is the argmax gene. `pmax` is the maximum probability, used as a confidence: near 1 is
a sharp match, near 0 is a split between similar genes. Each spot is written as one row,
`Gene, y, x, z, score, intensity` (Section 7).

## 5. Architecture

![Architecture](docs/architecture.png)

- `core` (`mlp_caller/`): no coppafisher, no file I/O. Arrays in, calls out. Reusable.
- `adapter`: the only coppafisher-aware file. Produces the array contract (Section 7). A new
  pipeline needs a new adapter; the core is unchanged.
- `viz`: a separate layer the core logs to. Optional.
- `validation`: a standalone check (Section 8).

## 6. Diagnostics (Plotly)

Charts render inline and export to a self-contained HTML file:

| chart | content |
|---|---|
| Reconstruction loss vs epoch | training progress; the plateau marks the stopping point |
| Reconstruction snapshot | observed vs rebuilt colour for a spot |
| pmax histogram | distribution of call confidence |
| Gene-usage bar | number of genes called; reports mode-collapse |
| Single-spot explainer | colour, rebuilt colour, and top-k gene probabilities for fixed spots |

## 7. Input contract

The adapter produces these arrays; the core needs nothing else:

| array | shape | meaning |
|---|---|---|
| `colours` | (N, R, C) | per-spot colour, normalized by the adapter (`raw * colour_norm_factor[tile]`) |
| `dictionary` | (G, R, C) | fixed gene barcodes |
| `gene_names` | (G,) | gene labels |
| `positions` | (N, 3) | spot locations `y, x, z` (given; the caller does not detect spots) |
| `intensity` | (N,) | per-spot intensity |
| `ref_gene` (optional) | (N,) | an existing call (e.g. OMP), used for diagnostics only |

Output row: `Gene, y, x, z, score, intensity`. `score = 1` for every spot (the MLP has no
per-spot score). `intensity` is passed through.

## 8. Validation

The method assumes the colours are read and normalized correctly. `validation/reproduce_vmf.py`
checks this independently: it re-calls each spot with coppafisher's own scorer and compares to
coppafisher's stored calls. Agreement is 99.95%.

It imports only the adapter and coppafisher's scorer, not the model, training, or export.

## 9. Layout

```
spot_caller/
├── config.py               paths + hyperparameters
├── mlp_caller/             core plugin (numpy/torch)
│   ├── model.py            MLP + leave-out-rounds loss
│   ├── train.py            training loop (takes a logger)
│   ├── infer.py            call spots -> probs, gene, pmax
│   └── export.py           write Gene,y,x,z,score=1,intensity
├── adapters/
│   └── coppafisher_notebook.py   the only coppafisher-aware file
├── viz.py                  Plotly diagnostics (Section 6)
├── validation/
│   └── reproduce_vmf.py    standalone data-handling check (Section 8)
├── docs/
│   ├── render_diagrams.py  regenerates the diagrams (matplotlib -> PNG)
│   └── *.png               diagrams embedded above
├── notebooks/
│   └── walkthrough.ipynb   load, train, explain, export
└── scripts/
    ├── train_and_call.py   notebook -> trained net -> probs + calls
    └── make_spots_csv.py   calls -> mlp_input_spots.csv
```

## 10. Design decisions

- Normalization is coppafisher's, verbatim (`raw * colour_norm_factor[tile]`). Alternative
  normalizations are deferred.
- `score = 1` for MLP spots. `pmax` is not on OMP's scale, so no per-spot score is written.
  Matching OMP's scoring for a head-to-head comparison is deferred.
- `intensity` is a spot property; it is shared, not recomputed per caller.
- Spot locations are an input. The caller does not detect spots.
- Mode-collapse: the label-free net calls about 262 of 292 genes. The gene-usage chart reports
  this.
- Training uses no labels. Reference calls are diagnostics only.

## 11. Usage

```bash
conda activate pytorch
python validation/reproduce_vmf.py   # data-handling check
python scripts/train_and_call.py     # train, call all spots
python scripts/make_spots_csv.py     # write spots CSV
```

`notebooks/walkthrough.ipynb` runs the same steps interactively.
