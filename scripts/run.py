"""Example run: load inputs, fit (train label-free + call), write the spots CSV.

This script owns the data location; spot_caller stores no path. Edit INPUTS below, then:

    python scripts/run.py

The whole workflow is three package calls: load_inputs -> fit -> to_csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import spot_caller as sc                                             # noqa: E402


def main(inputs_path):
    sc.setup_logging()          # this script is the top-level app: show progress
    d = sc.load_inputs(inputs_path)
    print("inputs:", d["meta"])

    # Phase 0: the parameter-free single-gene Gaussian classifier (no training). See
    # notes/caller/IMPLEMENTATION_GUIDE.md / notes/caller/EXPERIMENT_LOG.md. sigma = sharpness (not the call).
    res = sc.fit_gaussian(d["colours"], d["dictionary"], d["gene_names"],
                         d["positions"], d["intensity"], omp_score=d.get("omp_score"), sigma=0.1)

    out = res.save(sc.get_out_dir("default"))   # data/tsv/spots.tsv + data/viewer_data/arrow_spots/
    print(f"wrote {out}   {len(res)} spots   {res.spots.Gene.nunique()} genes")


if __name__ == "__main__":
    # spot_caller stores no data path; this entry script owns it. Point it at your inputs.
    INPUTS = "/home/dimitris/data/spot_caller_inputs"
    main(INPUTS)
