"""Build the pciSeq-style spots table: Gene, y, x, z_stack, score, intensity, gene_array, gene_probs.

`intensity` is a property of the spot (passed straight through), the gene is the call, and
coordinates are the given spot locations (we do not find spots). `score` is whatever the caller
passes per spot (fit/call pass the top-gene probability). `gene_array`/`gene_probs` hold, per spot,
the genes with probability above 0.001 and their probabilities (sorted high->low) -- the same shape
pciSeq uses for its cell->class probs. The result is a plain DataFrame; write it with `df.to_csv(...)`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa


def spots_dataframe(gene_names, gene_idx, positions, intensity, score=1.0,
                    gene_array=None, gene_probs=None):
    """Build the spots table.

    gene_names : (G,) array of gene labels
    gene_idx   : (N,) int call per spot (index into gene_names)
    positions  : (N, 3) y, x, z
    intensity  : (N,) per-spot intensity
    score      : scalar or (N,) per-spot score (fit/call pass the top-gene probability)
    gene_array : optional, list of N index-arrays into gene_names (the per-spot distribution)
    gene_probs : optional, list of N probability-arrays matching gene_array
    """
    positions = np.asarray(positions)
    gn = np.asarray(gene_names)
    df = pd.DataFrame({
        "Gene": gn[np.asarray(gene_idx)],
        "y": positions[:, 0],
        "x": positions[:, 1],
        "z_stack": positions[:, 2],
        "omp_score": score,                 # the original OMP score (carried through spot_caller)
        "omp_intensity": np.asarray(intensity),
    })
    if gene_array is not None:
        # write gene names (not indices) and 3-decimal probabilities, one list per spot.
        # the *1000//1 trick (as in pciSeq) keeps the CSV clean (0.506, not 0.50599...).
        df["gene_array"] = [gn[a].tolist() for a in gene_array]
        df["gene_probs"] = [((v * 1000).astype(np.int32) / 1000).tolist() for v in gene_probs]
    return df


def spots_to_arrow(x, y, z, plane_id, spot_id, gene_id, gene_array, gene_probs,
                   score, intensity, gene_names, out_dir, chunk_size=200_000):
    """Write the spots as sharded feather + manifest.json + gene_dict.json.

    Mirrors pciSeq's geneData_to_arrow: one 200k-row `spots_shard_NNN.feather` per chunk
    (uncompressed), a manifest listing the shards, and a gene_dict mapping gene_id -> name.
    The per-spot distribution is stored as integer gene ids (gene_array) + probs (gene_probs),
    the same shape pciSeq uses for its spot->cell probs. `out_dir` is the run's data dir; the
    'viewer_data/arrow_spots' subpath is appended here (as pciSeq does).
    """
    out_dir = Path(out_dir) / "viewer_data" / "arrow_spots"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(x)
    shards = []
    for shard_index, start in enumerate(range(0, n, chunk_size)):
        end = min(start + chunk_size, n)
        table = pa.table({
            "x": pa.array(np.asarray(x[start:end], dtype=np.float32)),
            "y": pa.array(np.asarray(y[start:end], dtype=np.float32)),
            "z": pa.array(np.asarray(z[start:end], dtype=np.float32)),
            "plane_id": pa.array(np.asarray(plane_id[start:end], dtype=np.uint16)),
            "spot_id": pa.array(np.asarray(spot_id[start:end], dtype=np.uint32)),
            "gene_id": pa.array(np.asarray(gene_id[start:end], dtype=np.uint32)),
            "gene_array": pa.array(list(gene_array[start:end]), type=pa.list_(pa.int32())),
            "gene_probs": pa.array(list(gene_probs[start:end]), type=pa.list_(pa.float32())),
            "omp_score": pa.array(np.asarray(score[start:end], dtype=np.float32)),
            "omp_intensity": pa.array(np.asarray(intensity[start:end], dtype=np.float32)),
        })
        shard_name = f"spots_shard_{shard_index:03d}.feather"
        # Arrow IPC "file" format == Feather V2 (same bytes as feather.write_feather, no deprecation)
        with pa.ipc.new_file((out_dir / shard_name).as_posix(), table.schema) as writer:
            writer.write_table(table)
        shards.append({"url": shard_name, "rows": int(end - start)})

    manifest = {"format": "arrow-feather", "total_rows": int(n), "shards": shards}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    gene_dict = {int(i): str(name) for i, name in enumerate(gene_names)}
    (out_dir / "gene_dict.json").write_text(json.dumps(gene_dict, indent=2))
    return out_dir


def export_colours(colours, dictionary, data_dir):
    """Write raw per-spot colours + gene bled codes for the viewer's colour tab.

    `data_dir` is the run's `data` dir; the `viewer_data` subpath is appended here (as the
    arrow export does). Three files:
        viewer_data/arrow_spots/bled_codes.bin      (G*R*C float32, row-major, gene-id order)
        viewer_data/arrow_spots/colours_meta.json   {R, C, G, n_spots}
        viewer_data/diagnostics/diagnostics.bin     (N*R*C float32, row-major by spot_id)

    Bled codes are tiny and fetched whole by the viewer; the per-spot colours are large
    (N*R*C float32) and read on demand -- 63 floats at offset spot_id*R*C -- by Electron.
    diagnostics.bin row i is spot_id i (arrow spot_id is arange, same order as `colours`).
    """
    colours = np.ascontiguousarray(colours, dtype=np.float32)
    dictionary = np.ascontiguousarray(dictionary, dtype=np.float32)
    if colours.ndim != 3 or dictionary.ndim != 3:
        raise ValueError(f"expected colours (N,R,C) and dictionary (G,R,C); "
                         f"got {colours.shape} and {dictionary.shape}")
    N, R, C = colours.shape
    G, dR, dC = dictionary.shape
    if (dR, dC) != (R, C):
        raise ValueError(f"bled codes round/channel {(dR, dC)} != colours {(R, C)}")

    vd = Path(data_dir) / "viewer_data"
    aspots = vd / "arrow_spots"
    aspots.mkdir(parents=True, exist_ok=True)
    dictionary.tofile(aspots / "bled_codes.bin")
    (aspots / "colours_meta.json").write_text(
        json.dumps({"R": int(R), "C": int(C), "G": int(G), "n_spots": int(N)}, indent=2))
    diag = vd / "diagnostics"
    diag.mkdir(parents=True, exist_ok=True)
    colours.tofile(diag / "diagnostics.bin")
    return vd