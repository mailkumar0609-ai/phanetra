"""Build the two gene sentences CellGemma's prompt needs, per context.

CellGemma predicts the RESIDUAL from a dataset-wide mean response, so each
prompt carries two ranked gene lists:

  Source:                 the control cell's top 1,000 expressed genes
  Mean Global prediction: top 1,000 of max(0, control_expr + mean_delta_global)

`mean_delta_global.json` ships with the decoders (decoders/<dataset>/), matched
to your assay -- `tahoe` for small molecules, `k562` for CRISPR knockdowns.

EXPRESSION SPACE MATTERS. The card specifies: pseudobulk raw counts, subset to
protein-coding genes, library-size normalize, then log1p. `mean_delta_global`
is expressed in that same space, so `max(0, control + mean_delta)` is only
meaningful if your control is too. Ranking alone is invariant to monotonic
transforms, so a wrong scale does NOT break `Source:` -- it silently corrupts
`Mean Global prediction:`, which is the half that carries the baseline. This
module warns if the values do not look like log1p.

Gene symbols are uppercased: the card requires uppercase HGNC symbols.

Contexts are split into two arms:
  pos  immune-context-positive (tumour with TIL infiltration / weak IFN tone)
  neu  immune-context-neutral  (isolated tumour line)

Output JSONL per context: context, cell_line, arm, n_cells, source, mean_global
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOP_K = 1000  # fixed by the CellGemma prompt spec


def _sentence(expr: pd.Series, top_k: int = TOP_K) -> str:
    """Positively expressed genes, highest first, as a space-separated sentence."""
    e = expr[expr > 0].sort_values(ascending=False)
    return " ".join(str(g).upper() for g in e.index[:top_k])


def _check_log1p(expr: pd.Series, label: str) -> None:
    """log1p of library-normalised counts tops out around 8-12.

    Raw TPM or counts run into the thousands. Catching that here is the
    difference between a correct baseline and a meaningless one.
    """
    mx = float(expr.max())
    if mx > 30:
        print(
            f"WARNING: {label} max value is {mx:,.0f}, which does not look like log1p.\n"
            "         Mean Global prediction will be wrong. Apply library-size\n"
            "         normalisation then log1p before building contexts."
        )


def _mean_global(expr: pd.Series, mean_delta: pd.Series | None, top_k: int = TOP_K) -> str:
    if mean_delta is None:
        return _sentence(expr, top_k)  # degraded fallback -- see --mean-delta-global
    shifted = (expr.add(mean_delta.reindex(expr.index).fillna(0.0))).clip(lower=0)
    return _sentence(shifted, top_k)


def load_mean_delta(path: str | None) -> pd.Series | None:
    if not path:
        return None
    obj = json.loads(Path(path).read_text())
    if isinstance(obj, dict) and "genes" in obj and "deltas" in obj:
        s = pd.Series(obj["deltas"], index=obj["genes"], dtype=float)
    else:
        s = pd.Series(obj, dtype=float)
    s.index = [str(g).upper() for g in s.index]   # card: uppercase HGNC symbols
    return s


def groups_from_h5ad(path: str, group_key: str, arm_key: str):
    import anndata  # lazy: the rest of the pipeline needs no scanpy

    ad = anndata.read_h5ad(path)
    for group, idx in ad.obs.groupby(group_key, observed=True).groups.items():
        sub = ad[idx]
        mean = pd.Series(np.asarray(sub.X.mean(axis=0)).ravel(), index=ad.var_names)
        arm = str(sub.obs[arm_key].iloc[0]) if arm_key in sub.obs else "unknown"
        yield str(group), arm, int(sub.n_obs), mean


def groups_from_csv(matrix_path: str, groups_path: str):
    mat = pd.read_csv(matrix_path, index_col=0)
    groups = pd.read_csv(groups_path)
    for (line, arm), g in groups.groupby(["cell_line", "arm"]):
        cells = [c for c in g["cell_id"] if c in mat.columns]
        if cells:
            yield str(line), str(arm), len(cells), mat[cells].mean(axis=1)


def main() -> None:
    p = argparse.ArgumentParser(description="Build CellGemma context sentences.")
    p.add_argument("--h5ad")
    p.add_argument("--matrix", help="CSV: genes x cells")
    p.add_argument("--groups", help="CSV: cell_id,cell_line,arm")
    p.add_argument("--group-key", default="cell_line")
    p.add_argument("--arm-key", default="arm")
    p.add_argument("--mean-delta-global", help="decoders/<dataset>/mean_delta_global.json")
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    if a.h5ad:
        src = groups_from_h5ad(a.h5ad, a.group_key, a.arm_key)
    elif a.matrix and a.groups:
        src = groups_from_csv(a.matrix, a.groups)
    else:
        p.error("give either --h5ad or both --matrix and --groups")

    mean_delta = load_mean_delta(a.mean_delta_global)
    if mean_delta is None:
        print(
            "WARNING: no --mean-delta-global. 'Mean Global prediction:' falls back to the\n"
            "         control sentence. Fine for pipeline tests; load the real file from\n"
            "         decoders/<dataset>/ before trusting any prediction."
        )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as fh:
        for line, arm, n_cells, expr in src:
            expr.index = [str(g).upper() for g in expr.index]
            if n == 0:
                _check_log1p(expr, f"{line} ({arm})")
            fh.write(
                json.dumps(
                    {
                        "context": f"{arm}__{line}",
                        "cell_line": line,
                        "arm": arm,
                        "n_cells": n_cells,
                        "source": _sentence(expr, a.top_k),
                        "mean_global": _mean_global(expr, mean_delta, a.top_k),
                    }
                )
                + "\n"
            )
            n += 1
    print(f"wrote {n} context records to {out}")


if __name__ == "__main__":
    main()
