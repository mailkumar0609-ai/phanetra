#!/usr/bin/env python3
"""Run the Tahoe extraction notebook against REAL data, on a few files.

This is an integration test, not a stub dry run: it needs network and it
queries the actual Hugging Face parquet files. Stubs cannot catch what
matters here -- a renamed column, a changed shard layout, Ensembl IDs where
symbols were expected, or a report that divides by zero on real NaNs.

Scope: N_FILES files (default 3), about 10 seconds. The notebook's own cells
are executed verbatim, so what passes here is what will run on Kaggle.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "tahoe_mechanism_map.ipynb"
N_FILES = int(os.environ.get("N_FILES", "6"))

MAGIC = re.compile(r'^\s*(%(pip|conda|load_ext|matplotlib|env|cd|ls)\b|!)')


def code_cells(nb):
    return [("".join(c["source"])) for c in nb["cells"]
            if c.get("cell_type") == "code"]


def strip(src):
    out = []
    for l in src.split("\n"):
        out.append((l[:len(l) - len(l.lstrip())] + "pass")
                   if MAGIC.match(l) else l)
    return "\n".join(out)


def main():
    nb = json.loads(NB.read_text())
    cells = code_cells(nb)
    assert len(cells) == 4, "expected 4 code cells, got %d" % len(cells)

    g = {"__name__": "__main__"}
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        # cell 1: setup. OUTDIR resolves to "." -> the temp dir, so nothing
        # is written into the repo (an earlier dry run put 180 stub records
        # in the repo root and they looked like real results).
        exec(compile(strip(cells[0]), "setup", "exec"), g)
        assert "con" in g and "GENES" in g, "setup did not define con/GENES"

        exec(compile(strip(cells[1]), "meta", "exec"), g)
        assert len(g["drugs"]) > 100, "drug metadata too small"
        assert g["drugs"]["moa-fine"].nunique() > 20, "too few moa classes"
        assert len(g["lines_u"]) > 40, "too few cell lines"

        g["de"] = g["de"][:N_FILES]
        exec(compile(strip(cells[2]), "extract", "exec"), g)
        df = g["df"]
        assert len(df) > 0, "extraction produced no rows"
        for c in ("moa-fine", "human-approved", "Organ", "survival",
                  "n_cells_trt"):
            assert c in df.columns, "missing joined column %r" % c
        assert df["moa-fine"].notna().mean() > 0.5, (
            "drug metadata join failed for %.0f%% of rows"
            % (100 * df["moa-fine"].isna().mean()))
        assert df["Organ"].notna().mean() > 0.5, "cell line join failed"
        assert df.survival.notna().mean() > 0.5, "survival not computed"

        exec(compile(strip(cells[3]), "map", "exec"), g)
        out = os.path.join(g["OUTDIR"], "mechanism_antigen_map.csv")
        assert os.path.exists(out), "map CSV not written"

        print("\n" + "=" * 70); print("ASSERTIONS"); print("=" * 70)
        for name, cond, detail in [
            ("DE shards discovered", len(g["de"]) == N_FILES, "sliced to %d" % N_FILES),
            ("drug metadata joined", df["moa-fine"].notna().mean() > 0.5,
             "%.0f%% of rows have a moa class" % (100 * df["moa-fine"].notna().mean())),
            ("cell line metadata joined", df["Organ"].notna().mean() > 0.5,
             "%d organs" % df["Organ"].nunique()),
            ("cell counts present", df.n_cells_trt.notna().all(),
             "survival median %.2f" % df.survival.median()),
            ("wide antigen panel", df.gene_name.nunique() > 50,
             "%d genes measured" % df.gene_name.nunique()),
            ("map CSV written", os.path.exists(out), out),
        ]:
            print("  %s  %s  -- %s" % ("PASS" if cond else "FAIL", name, detail))
            if not cond:
                raise AssertionError(name)
        print("\nintegration test passed against live Tahoe-100M data")


if __name__ == "__main__":
    sys.exit(main())
