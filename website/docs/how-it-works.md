# How spot_caller works

## Spot representation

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

## Pipeline

![Pipeline](pipeline.png)

`sc.fit` takes the input arrays, trains a caller with no labels, calls every spot, and returns
the spots table. It knows nothing about where the arrays came from, so any data source that can
produce colours and a dictionary can use it unchanged.

## Training (leave-out-rounds)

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

![Training loop](training.png)

Filling in a hidden round requires identifying the gene, so minimising the residual trains the
caller without labels. The barcodes (the dictionary) are fixed; the net learns only the map from
colour to gene.

Training stops when the held-round reconstruction loss plateaus (see Diagnostics below).

## Prediction

At prediction all 7 rounds are visible.

![Prediction](prediction.png)

```
   spot colour -> MLP -> [0.01, 0.00, 0.92, 0.00, 0.04, ...]  (292 values, sum to 1)
                                     |
                                     argmax = call,   max value = pmax (confidence)
```

The call is the argmax gene. `pmax` is the maximum probability, used as a confidence: near 1 is
a sharp match, near 0 is a split between similar genes. Each spot is written as one row,
`Gene, y, x, z, score, intensity` (see the input/output contract in [reference.md](reference.md)).

## Diagnostics (Plotly)

Charts render inline and export to a self-contained HTML file:

| chart | content |
|---|---|
| Reconstruction loss vs epoch | training progress; the plateau marks the stopping point |
| Reconstruction snapshot | observed vs rebuilt colour for a spot |
| pmax histogram | distribution of call confidence |
| Gene-usage bar | number of genes called; reports mode-collapse |
| Single-spot explainer | colour, rebuilt colour, and top-k gene probabilities for fixed spots |
