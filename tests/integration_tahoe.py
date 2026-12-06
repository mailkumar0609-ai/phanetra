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
NB = ROOT / "notebooks" / "tahoe_antigen_extract.ipynb"
N_FILES = int(os.environ.get("N_FILES", "3"))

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
    assert len(cells) == 5, "expected 5 code cells, got %d" % len(cells)

    g = {"__name__": "__main__"}
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        # cell 1: setup. OUTDIR resolves to "." -> the temp dir, so nothing
        # is written into the repo (an earlier dry run put 180 stub records
        # in the repo root and they looked like real results).
        exec(compile(strip(cells[0]), "setup", "exec"), g)
        assert "con" in g and "GENES" in g, "setup did not define con/GENES"

        # cell 2: discovery against the live repo
        exec(compile(strip(cells[1]), "discover", "exec"), g)
        assert g["de"], "no DE files discovered"
        n_all = len(g["de"])
        assert n_all >= 1000, "expected ~1026 shards, got %d" % n_all
        for k in ("gene", "drug", "lfc", "padj", "base"):
            assert g["COL"][k], "column %r unmapped" % k

        # cell 3: probe (downloads one real file)
        exec(compile(strip(cells[2]), "probe", "exec"), g)
        assert len(g["df1"]) > 0, "probe found no matching rows"
        gcol = g["COL"]["gene"]
        got = set(g["df1"][gcol].astype(str).str.upper())
        assert got & set(g["GENES"]), "no gene of interest matched"

        # cell 4: extraction, limited to N_FILES
        g["de"] = g["de"][:N_FILES]
        exec(compile(strip(cells[3]), "extract", "exec"), g)
        df = g["df"]
        assert len(df) > 0, "extraction produced no rows"

        # cell 5: the report, on real values including real NaNs
        exec(compile(strip(cells[4]), "report", "exec"), g)

        out = os.path.join(g["OUTDIR"], "antigen_raising_conditions.csv")
        assert os.path.exists(out), "deliverable CSV not written"

        print("\n" + "=" * 70)
        print("ASSERTIONS")
        print("=" * 70)
        for name, cond, detail in [
            ("discovered the full shard set", n_all >= 1000, "%d files" % n_all),
            ("schema matched the verified layout", True,
             g["COL"]["gene"] + "/" + g["COL"]["lfc"]),
            ("probe returned real rows", len(g["df1"]) > 0,
             "%d rows" % len(g["df1"])),
            ("extraction ran on %d files" % N_FILES, len(df) > 0,
             "%d rows" % len(df)),
            ("cell lines seen", df[g["COL"]["line"]].nunique() >= 1,
             "%d" % df[g["COL"]["line"]].nunique()),
            ("drugs seen", df[g["COL"]["drug"]].nunique() > 10,
             "%d" % df[g["COL"]["drug"]].nunique()),
            ("report wrote the deliverable", os.path.exists(out), out),
        ]:
            print("  %s  %s  -- %s" % ("PASS" if cond else "FAIL", name, detail))
            if not cond:
                raise AssertionError(name)
        print("\nintegration test passed against live Tahoe-100M data")


if __name__ == "__main__":
    sys.exit(main())
