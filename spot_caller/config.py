"""Default settings. Override any of these per call with fit(..., opts={...}).

    sc.fit(colours, dictionary, gene_names, positions, intensity, opts={"epochs": 50})
"""

DEFAULT_OPTS = {
    "hidden": 128,     # MLP hidden width
    "k": 2,            # rounds held out per spot for the self-supervised loss
    "epochs": 30,
    "bs": 1024,        # batch size
    "lr": 2e-3,
    "seed": 0,
    "device": None,    # None -> cuda if available, else cpu
    "score": 1.0,      # constant score written for every spot
}
