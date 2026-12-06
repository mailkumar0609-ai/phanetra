#!/usr/bin/env python3
"""Build the Tahoe-100M measured-antigen extraction notebook.

Why this exists
---------------
Nine CellGemma runs, two independent instruments, both with clean controls,
both returning 1 pre-registered hit of ~11. The logit screen removed the last
excuse by measuring all 18,668 genes directly rather than only those the model
chose to emit. The conclusion is that the model does not carry usable general
drug->antigen pharmacology in this format.

Tahoe-100M does not predict those responses, it MEASURES them:
  - 100M single-cell transcriptomes, 50 cancer lines, ~1,100 drug-dose
    conditions, full transcriptome (Cell 2026; Arc Virtual Cell Atlas)
  - a published `pseudobulk_differential_expression` subset: one DESeq2
    result per drug x cell-line x gene, 4.09B rows across 1,026 files
  - CC0 1.0, i.e. public domain -- the cleanest basis for a commercial product

4.09B rows is unusable whole, but the product needs ~25 antigen genes out of
~19,000: roughly 0.1% of it. So the job is a filtered scan, not a download.

Design decisions forced by this session's history
-------------------------------------------------
1. DISCOVER, DO NOT ASSUME. The exact folder path, file naming and column
   names are not documented on the dataset card, and guessing a schema is
   how this project lost four runs. Cell 2 lists the files, reads ONE
   schema, maps columns by pattern, and prints what it found. It raises
   SystemExit with the real schema if it cannot identify the essentials,
   instead of silently producing an empty table.

2. PROBE BEFORE COMMITTING. Cell 3 processes a single file, reports its
   timing and row yield, and projects the full run. Two runs this session
   were projected from an unrepresentative first sample and were out by
   10-60x; here the projection comes from a real file of the real data.

3. CHECKPOINT PER FILE. Cell 4 appends each file's matching rows to disk
   immediately and skips files already done. One earlier run lost 18
   completed passes to a single crash because nothing reached disk until
   the loop finished.

4. NO SILENT EMPTIES. A gene that appears in zero rows is reported as
   NOT FOUND, distinct from a gene that was measured and did not move.
   Run 7 could not tell those apart and it cost a whole diagnostic round.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

REPO = "tahoebio/Tahoe-100M"
CONFIG = "pseudobulk_differential_expression"

# CAR-T / ADC surface antigens: what the product has to predict.
ANTIGEN = ["MSLN", "GPNMB", "IL13RA2", "CD276", "ERBB2", "EGFR", "TACSTD2",
           "CEACAM5", "FOLR1", "DLL3", "STEAP1", "CLDN18", "ROR1", "MUC1",
           "CD70", "PTK7", "FOLH1", "EPCAM", "AXL", "MET", "GPC3", "LRRC15",
           "CDH17", "CD19", "TNFRSF17", "CD22", "NCAM1", "ALPP", "CLDN6"]
# Positive controls from published antigen pharmacology. If the extraction is
# sound these should show up as real movers; if they do not, the pipeline is
# wrong before any novel hit is worth believing.
CONTROL_GENES = ["CYP24A1", "CYP26A1", "RARB", "CDKN1A", "HLA-A", "HLA-B",
                 "B2M", "TAP1", "NLRC5", "MAGEA1", "MAGEA3", "CTAG1B"]
NULLS = ["TAS2R43", "OR2T1", "KRTAP4-1", "DEFB118", "OR5K1"]

GENES = sorted(set(ANTIGEN + CONTROL_GENES + NULLS))

CELL_SETUP = '''# Tahoe-100M measured antigen extraction - setup.
#
# No Hugging Face library: plain HTTPS for the file listing, and DuckDB with
# httpfs for filtered parquet reads. DuckDB pushes the gene predicate into
# the parquet row groups, so only matching data is fetched over the network
# rather than the whole 4.09B-row subset.
import os, sys, json, time, urllib.request

print("installing duckdb", flush=True)
%pip install -q -U duckdb

import duckdb
print("duckdb", duckdb.__version__)

con = duckdb.connect()
for ext in ("httpfs", "parquet"):
    try:
        con.execute("INSTALL %s; LOAD %s;" % (ext, ext))
    except Exception as e:
        print("   (%s: %s)" % (ext, e))
print("extensions ready", flush=True)

REPO = "__REPO__"
CONFIG = "__CONFIG__"
GENES = __GENES__
print("genes of interest:", len(GENES))

OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
print("outdir", OUTDIR)'''


CELL_DISCOVER = '''# Discover the layout. NOTHING here is hardcoded from the dataset card,
# because the card documents neither the folder path nor the column names,
# and guessing a schema is how four earlier runs of this project were lost.
import re

def hf_tree(repo, path=""):
    """List a dataset repo folder over plain HTTPS (paginated)."""
    out, page = [], 0
    while True:
        url = ("https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=1"
               % (repo, path)) + ("&cursor=%d" % page if page else "")
        req = urllib.request.Request(url, headers={"User-Agent": "phanetra"})
        with urllib.request.urlopen(req, timeout=60) as r:
            batch = json.loads(r.read().decode())
        if not batch:
            break
        out += batch
        if len(batch) < 100:
            break
        page += 1
        if page > 200:
            break
    return out

print("listing %s ..." % REPO, flush=True)
tree = hf_tree(REPO)
print("entries:", len(tree))

pq = [e["path"] for e in tree
      if e.get("type") == "file" and e["path"].endswith(".parquet")]
print("parquet files total:", len(pq))

# the pseudobulk DE files: match the config name in the path
de = [p for p in pq if "pseudobulk" in p.lower() or "differential" in p.lower()]
if not de:
    print("\\nNo path matched 'pseudobulk'/'differential'. Folders present:")
    for d in sorted({p.split("/")[0] for p in pq}):
        print("   ", d, sum(1 for p in pq if p.startswith(d + "/")), "files")
    raise SystemExit(
        "Could not locate the pseudobulk_differential_expression files.\\n"
        "Send me the folder listing above and I will pin the path.")

print("pseudobulk DE files:", len(de))
print("first 3:", de[:3])

def url_of(repo, path):
    return "https://huggingface.co/datasets/%s/resolve/main/%s" % (repo, path)

# ---- read ONE schema and map the columns we need by pattern
probe_url = url_of(REPO, de[0])
cols = con.execute(
    "SELECT * FROM read_parquet(?) LIMIT 0", [probe_url]).description
names = [c[0] for c in cols]
print("\\ncolumns in %s:" % de[0].split("/")[-1])
for n in names:
    print("   ", n)

def pick(cands, *pats):
    for p in pats:
        for n in cands:
            if re.fullmatch(p, n, re.I):
                return n
    for p in pats:
        for n in cands:
            if re.search(p, n, re.I):
                return n
    return None

COL = {
    "gene":  pick(names, r"gene_?symbol", r"gene_?name", r"gene", r"symbol"),
    "drug":  pick(names, r"drug", r"compound", r"treatment", r"perturbation"),
    "line":  pick(names, r"cell_?line.*", r"cell_?name", r"model", r"cellosaurus"),
    "lfc":   pick(names, r"log2_?fold_?change", r"log2fc", r"lfc", r"logfc"),
    "padj":  pick(names, r"padj", r"p_?adj.*", r"fdr", r"q_?value"),
    "base":  pick(names, r"base_?mean", r"mean_?expr.*"),
    "dose":  pick(names, r"dose", r"conc.*"),
}
print("\\ncolumn mapping:")
for k, v in COL.items():
    print("   %-6s -> %r" % (k, v))

missing = [k for k in ("gene", "drug", "lfc") if not COL[k]]
if missing:
    raise SystemExit(
        "Could not identify essential column(s): %s\\nColumns present: %s\\n"
        "Send me this list and I will map them explicitly rather than guess."
        % (missing, names))
print("\\nschema OK", flush=True)'''


CELL_PROBE = '''# PROBE: one real file, measured. Two runs this session were projected from
# an unrepresentative first sample and were out by 10-60x. This projection
# comes from an actual file of the actual data.
sel = [COL[k] for k in ("gene", "drug", "line", "lfc", "padj", "base", "dose")
       if COL[k]]
sel_sql = ", ".join('"%s"' % c for c in sel)
glist = ", ".join("'%s'" % g for g in GENES)

q = ('SELECT %s FROM read_parquet(?) WHERE upper("%s") IN (%s)'
     % (sel_sql, COL["gene"], glist))

t0 = time.time()
df1 = con.execute(q, [url_of(REPO, de[0])]).df()
dt = time.time() - t0
print("one file: %.1f s, %d matching rows" % (dt, len(df1)))
print("projected for %d files: %.0f min, ~%d rows"
      % (len(de), dt * len(de) / 60, len(df1) * len(de)))
print()
print(df1.head(10).to_string())
print()
if len(df1) == 0:
    print("WARNING: zero matching rows in this file. Either the gene column")
    print("holds Ensembl IDs rather than symbols, or genes are sharded across")
    print("files. Checking what the gene column actually contains:")
    ex = con.execute('SELECT DISTINCT "%s" FROM read_parquet(?) LIMIT 15'
                     % COL["gene"], [url_of(REPO, de[0])]).df()
    print(ex.to_string())
    print("\\nSend me this and I will adjust the join key.")
else:
    print("probe OK -- run the next cell for the full extraction", flush=True)'''


CELL_EXTRACT = '''# FULL EXTRACTION, checkpointed per file. An earlier run lost 18 completed
# passes to one crash because nothing reached disk until the loop ended.
import pandas as pd

CKDIR = os.path.join(OUTDIR, "tahoe_ck")
os.makedirs(CKDIR, exist_ok=True)
FINAL = os.path.join(OUTDIR, "tahoe_antigen_de.parquet")

t0, done, frames = time.time(), 0, []
for i, path in enumerate(de):
    ck = os.path.join(CKDIR, "%04d.parquet" % i)
    if os.path.exists(ck):
        frames.append(pd.read_parquet(ck)); done += 1
        continue
    try:
        d = con.execute(q, [url_of(REPO, path)]).df()
    except Exception as e:
        print("  file %d (%s) FAILED: %s" % (i, path.split("/")[-1], e),
              flush=True)
        continue
    d.to_parquet(ck, index=False)
    frames.append(d); done += 1
    if done % 25 == 0 or i == 0:
        el = time.time() - t0
        print("%d/%d files | %d rows so far | %.0f min elapsed | eta %.0f min"
              % (i + 1, len(de), sum(len(f) for f in frames), el / 60,
                 (len(de) - i - 1) * el / max(done, 1) / 60), flush=True)

df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
df.to_parquet(FINAL, index=False)
print("\\nwrote %s: %d rows" % (FINAL, len(df)), flush=True)'''


CELL_REPORT = '''# What was actually measured. A gene present in ZERO rows is reported as
# NOT MEASURED, which is a different fact from "measured and did not move" --
# run 7 could not distinguish those and it cost a whole diagnostic round.
G, L, P = COL["gene"], COL["lfc"], COL["padj"]
df[G] = df[G].astype(str).str.upper()

found = set(df[G].unique())
print("=" * 74)
print("COVERAGE")
print("=" * 74)
for label, gs in (("antigens", __ANTIGEN__), ("controls", __CONTROLS__),
                  ("nulls", __NULLS__)):
    miss = [g for g in gs if g.upper() not in found]
    print("%-10s %2d/%2d measured%s"
          % (label, len(gs) - len(miss), len(gs),
             ("   NOT MEASURED: " + ", ".join(miss)) if miss else ""))

SIG_P, SIG_L = 0.05, 0.5          # the dataset's own significance convention
sig = df[(df[P] < SIG_P) & (df[L].abs() > SIG_L)] if P else df[df[L].abs() > SIG_L]
print("\\nrows: %d | significant (padj<%.2f, |log2FC|>%.1f): %d (%.1f%%)"
      % (len(df), SIG_P, SIG_L, len(sig), 100 * len(sig) / max(len(df), 1)))
print("   (the atlas-wide significant rate is ~9%, so a wildly different")
print("    number here means the filter or the columns are wrong)")

print("\\n" + "=" * 74)
print("NULL CONTROLS  (should be near-zero; a high rate means a broken filter)")
print("=" * 74)
for g in __NULLS__:
    sub = df[df[G] == g.upper()]
    s = sub[(sub[P] < SIG_P) & (sub[L].abs() > SIG_L)] if len(sub) else sub
    print("  %-12s %6d measured  %5d significant (%.1f%%)"
          % (g, len(sub), len(s), 100 * len(s) / max(len(sub), 1)))

print("\\n" + "=" * 74)
print("ANTIGENS: how many drug x cell-line conditions RAISE each one")
print("=" * 74)
print("%-10s %9s %9s %9s %10s" % ("antigen", "measured", "up", "down", "best_lfc"))
rows = []
for g in __ANTIGEN__:
    sub = df[df[G] == g.upper()]
    if not len(sub):
        continue
    s = sub[(sub[P] < SIG_P) & (sub[L].abs() > SIG_L)]
    up, dn = s[s[L] > 0], s[s[L] < 0]
    rows.append((g, len(sub), len(up), len(dn),
                 float(up[L].max()) if len(up) else 0.0))
for r in sorted(rows, key=lambda r: -r[2]):
    print("%-10s %9d %9d %9d %10.2f" % r)

print("\\n" + "=" * 74)
print("TOP ANTIGEN-RAISING CONDITIONS  (the product's actual output)")
print("=" * 74)
cols = [c for c in (G, COL["drug"], COL["line"], COL["dose"], L, P) if c]
top = sig[sig[G].isin([a.upper() for a in __ANTIGEN__]) & (sig[L] > 0)]
print(top.sort_values(L, ascending=False)[cols].head(40).to_string(index=False))
top.to_csv(os.path.join(OUTDIR, "antigen_raising_conditions.csv"), index=False)
print("\\nsaved antigen_raising_conditions.csv (%d rows)" % len(top))'''


MD = """# Tahoe-100M: measured antigen modulation

Nine CellGemma runs, two independent instruments, clean controls both times,
**1 pre-registered hit out of ~11**. The genome-wide logit screen removed the
last excuse by scoring all 18,668 genes directly instead of only those the
model chose to emit. The model does not carry usable general drug→antigen
pharmacology in this format.

Tahoe-100M doesn't predict these responses — it **measures** them. 50 cancer
lines × ~1,100 drug-dose conditions, full transcriptome, with a published
`pseudobulk_differential_expression` subset giving one DESeq2 result per
drug × cell-line × gene. **CC0 1.0** (public domain), which is the cleanest
possible basis for a commercial product.

4.09B rows is unusable whole, but ~25 antigen genes out of ~19,000 is about
0.1% of it — so this is a filtered scan, not a download. DuckDB pushes the
gene predicate into the parquet row groups and fetches only what matches.

**Run the cells in order and stop after the probe.** Nothing is hardcoded from
the dataset card, which documents neither the folder path nor the column
names; cell 2 discovers both and fails loudly with the real schema rather than
quietly returning an empty table. Cell 3 then measures one real file and
projects the full run from it.
"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {},
         "source": src.splitlines(keepends=True)}
    if kind == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


if __name__ == "__main__":
    setup = (CELL_SETUP.replace("__REPO__", REPO)
             .replace("__CONFIG__", CONFIG)
             .replace("__GENES__", json.dumps(GENES)))
    rep = (CELL_REPORT.replace("__ANTIGEN__", json.dumps(ANTIGEN))
           .replace("__CONTROLS__", json.dumps(CONTROL_GENES))
           .replace("__NULLS__", json.dumps(NULLS)))
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3",
                                      "display_name": "Python 3",
                                      "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [cell(MD, "markdown"), cell(setup), cell(CELL_DISCOVER),
                    cell(CELL_PROBE), cell(CELL_EXTRACT), cell(rep)]}
    p = OUT / "tahoe_antigen_extract.ipynb"
    p.write_text(json.dumps(nb, indent=1))
    print("written %s (%d KB)" % (p, p.stat().st_size // 1024))
    print("genes tracked: %d (%d antigens, %d controls, %d nulls)"
          % (len(GENES), len(ANTIGEN), len(CONTROL_GENES), len(NULLS)))
    print("NOTE: no GPU needed -- this is a data job, not a model job.")
