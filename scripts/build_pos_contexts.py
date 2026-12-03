"""Build pos-arm contexts from tumour scRNA-seq.

The pos arm must be the TUMOUR cell's transcriptome as it sits in an
immune-rich microenvironment -- not the immune cells themselves, and not a
sorted tumour population with the immune compartment thrown away. Both of
those break the dual-context contrast the screen depends on.

So this script, per sample:
  1. scores every cell against lineage markers
  2. measures the immune fraction, and REJECTS the sample if it is too low --
     a sample with no immune cells has no immune signalling to amplify, so it
     is a neu-arm context mislabelled, and would quietly destroy the contrast
  3. averages the tumour/epithelial cells only
  4. emits one context record per sample

Input: 10x .h5 files (CellRanger filtered_feature_bc_matrix.h5) or .h5ad.

Example -- thyroid, for the GPNMB replication:
    python scripts/build_pos_contexts.py \\
        --inputs 'downloads/gse313389/*.h5' \\
        --tumour-markers TG TPO PAX8 NKX2-1 EPCAM KRT18 \\
        --out out/contexts_pos.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

IMMUNE_MARKERS = [
    "PTPRC", "CD3D", "CD3E", "CD2", "NKG7", "GNLY",      # T / NK
    "LYZ", "CD68", "CD14", "AIF1", "ITGAM",              # myeloid
    "MS4A1", "CD79A", "JCHAIN",                          # B / plasma
]
DEFAULT_TUMOUR = ["EPCAM", "KRT18", "KRT8", "KRT19"]


def load(path: str):
    import scanpy as sc

    ad = sc.read_10x_h5(path) if path.endswith(".h5") else sc.read_h5ad(path)
    ad.var_names_make_unique()
    return ad


def score(ad, genes: list[str]) -> np.ndarray:
    present = [g for g in genes if g in ad.var_names]
    if not present:
        return np.zeros(ad.n_obs)
    idx = [ad.var_names.get_loc(g) for g in present]
    return np.asarray(ad.X[:, idx].mean(axis=1)).ravel()


def main() -> None:
    p = argparse.ArgumentParser(description="Build pos-arm contexts from tumour scRNA-seq.")
    p.add_argument("--inputs", required=True, help="glob of .h5 / .h5ad files")
    p.add_argument("--tumour-markers", nargs="+", default=DEFAULT_TUMOUR)
    p.add_argument("--min-immune-frac", type=float, default=0.10,
                   help="reject samples with less immune presence than this")
    p.add_argument("--min-tumour-cells", type=int, default=100)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="log-normalised marker score above which a cell is called")
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--arm", default="pos")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import scanpy as sc
    import pandas as pd

    files = sorted(glob.glob(a.inputs))
    if not files:
        raise SystemExit(f"no files matched {a.inputs}")
    print(f"{len(files)} samples\n")

    records, rejected = [], []
    for f in files:
        name = Path(f).stem.replace("_filtered_feature_bc_matrix", "")
        ad = load(f)
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)

        tum = score(ad, a.tumour_markers) > a.threshold
        imm = score(ad, IMMUNE_MARKERS) > a.threshold
        tumour_only = tum & ~imm          # doublets look like both; drop them
        immune_frac = float(imm.mean())
        n_tum = int(tumour_only.sum())

        if immune_frac < a.min_immune_frac:
            rejected.append((name, f"immune {immune_frac:.1%} < {a.min_immune_frac:.0%}"))
            print(f"  REJECT {name:<12} immune {immune_frac:5.1%}  tumour {n_tum:>5}  "
                  "-- no immune signal to amplify")
            continue
        if n_tum < a.min_tumour_cells:
            rejected.append((name, f"only {n_tum} tumour cells"))
            print(f"  REJECT {name:<12} immune {immune_frac:5.1%}  tumour {n_tum:>5}  "
                  "-- too few tumour cells")
            continue

        mean = pd.Series(
            np.asarray(ad.X[tumour_only].mean(axis=0)).ravel(), index=ad.var_names
        )
        expressed = mean[mean > 0].sort_values(ascending=False)
        sentence = " ".join(str(g) for g in expressed.index[: a.top_k])

        records.append({
            "context": f"{a.arm}__{name}",
            "cell_line": name,
            "arm": a.arm,
            "n_cells": n_tum,
            "immune_fraction": round(immune_frac, 3),
            "source": sentence,
            "mean_global": sentence,  # replaced when --mean-delta-global is used
        })
        print(f"  keep   {name:<12} immune {immune_frac:5.1%}  tumour {n_tum:>5}")

    if not records:
        raise SystemExit("\nno usable pos-arm contexts -- every sample was rejected")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    print(f"\nwrote {len(records)} pos contexts to {out}")
    if rejected:
        print(f"rejected {len(rejected)}: " + "; ".join(f"{n} ({w})" for n, w in rejected))
    print(
        "\nNOTE: mean_global currently duplicates source. Re-run cellsentence.py with\n"
        "      --mean-delta-global decoders/tahoe/mean_delta_global.json before a real screen."
    )


if __name__ == "__main__":
    main()
