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

    res = sc.fit(d["colours"], d["dictionary"], d["gene_names"],
                 d["positions"], d["intensity"])

    out = os.path.join(sc.get_out_dir("default"), "mlp_input_spots.tsv")
    res.to_csv(out, sep="\t", index=False)   # tab-separated, to match pciSeq's tsv files
    print(f"wrote {out}   {len(res)} spots   {res.spots.Gene.nunique()} genes")


if __name__ == "__main__":
    # spot_caller stores no data path; this entry script owns it. Point it at your inputs.
    INPUTS = "/home/dimitris/data/spot_caller_inputs"
    main(INPUTS)
