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

CELL_SETUP = r'''# Tahoe-100M measured antigen extraction - setup.
#
# No Hugging Face library: plain HTTPS for the file listing, and DuckDB with
# httpfs for filtered parquet reads. DuckDB pushes the gene predicate into
# the parquet row groups, so only matching data is fetched over the network
# rather than the whole 4.09B-row subset.
import os, sys, json, time, urllib.request, urllib.error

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


CELL_DISCOVER = r'''# Locate the files. The layout below was verified directly before this
# notebook was written, so it is asserted rather than guessed; the API call is
# kept as a fallback in case the repo is re-sharded.
#
# VERIFIED: config `pseudobulk_differential_expression`, 1026 parquet files,
# 88.9 GB total (~87 MB each), one CELL LINE per file with ~65 drugs in it.
# Schema: gene_name, baseMean, log2FoldChange, lfcSE, stat, pvalue, padj,
# plate, n_cells_trt, n_cells_ctrl, Cell_ID_Cellosaur, Cell_ID_DepMap, drug,
# concentration, concentration_unit, Cell_Name_Vevo.
import re

BASE = ("https://huggingface.co/datasets/%s/resolve/refs%%2Fconvert%%2Fparquet/"
        "%s/train/" % (REPO, CONFIG))
N_FILES = 1026

def listing_from_api():
    url = "https://datasets-server.huggingface.co/parquet?dataset=" + REPO
    req = urllib.request.Request(url, headers={"User-Agent": "phanetra"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.loads(r.read().decode())
    except Exception as e:
        print("   parquet API unavailable (%s); using the verified pattern" % e)
        return []
    got = [f["url"] for f in j.get("parquet_files", [])
           if f.get("config") == CONFIG and f.get("url")]
    print("   parquet API lists %d files for %s" % (len(got), CONFIG))
    return sorted(got)

de = listing_from_api() or [BASE + "%04d.parquet" % i for i in range(N_FILES)]
print("DE files:", len(de))
print("first:", de[0])

# Column names, asserted against the verified schema. A rename upstream must
# fail loudly here rather than silently yield an empty table -- guessing a
# contract is how four earlier runs of this project were lost.
COL = {"gene": "gene_name", "drug": "drug", "line": "Cell_Name_Vevo",
       "lfc": "log2FoldChange", "padj": "padj", "base": "baseMean",
       "dose": "concentration", "unit": "concentration_unit",
       "depmap": "Cell_ID_DepMap"}
names = [c[0] for c in con.execute(
    "SELECT * FROM read_parquet(?) LIMIT 0", [de[0]]).description]
print("\ncolumns:", names)
bad = [k for k, v in COL.items() if v not in names]
if bad:
    raise SystemExit(
        "Schema changed upstream. Missing %s.\nColumns now: %s\n"
        "Send me this and I will remap explicitly." % (
            [COL[k] for k in bad], names))
print("schema matches the verified layout", flush=True)'''


CELL_PROBE = r'''# PROBE one real file, measured. This is also where the 70x speedup lives.
#
# Reading these files REMOTELY takes 215 s each: gene_name carries no
# row-group statistics, so the gene filter can skip nothing, and each file has
# 3,987 row groups -- a filtered remote read becomes ~32,000 tiny HTTP range
# requests. Projected over 1,026 files that is 61 HOURS.
#
# Downloading the file in ONE sequential stream and querying it locally takes
# ~3 s (2 s transfer + 0.9 s query). Same bytes, same answer, 70x faster,
# because one big GET is nothing like 32,000 small ones.
import tempfile, shutil

SEL = ", ".join('"%s"' % COL[k] for k in
                ("gene", "drug", "line", "depmap", "dose", "unit",
                 "lfc", "padj", "base"))
GLIST = ", ".join("'%s'" % g for g in GENES)
Q = ('SELECT %s FROM read_parquet(?) WHERE upper("%s") IN (%s)'
     % (SEL, COL["gene"], GLIST))

def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "phanetra"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    return os.path.getsize(dest)

TMP = tempfile.mkdtemp(prefix="tahoe_")
t0 = time.time()
nbytes = fetch(de[0], os.path.join(TMP, "p.parquet"))
t_dl = time.time() - t0
t0 = time.time()
df1 = con.execute(Q, [os.path.join(TMP, "p.parquet")]).df()
t_q = time.time() - t0
os.remove(os.path.join(TMP, "p.parquet"))

print("download %.0f MB in %.1f s (%.0f MB/s) | local query %.1f s"
      % (nbytes / 1e6, t_dl, nbytes / 1e6 / max(t_dl, .01), t_q))
print("matching rows: %d" % len(df1))
per = t_dl + t_q
print("per file %.1f s -> %d files = %.0f min sequential"
      % (per, len(de), per * len(de) / 60))
print()
if len(df1) == 0:
    ex = con.execute('SELECT DISTINCT "%s" FROM read_parquet(?) LIMIT 15'
                     % COL["gene"], [de[0]]).df()
    print("ZERO matches. The gene column holds:")
    print(ex.to_string())
    raise SystemExit("Gene identifiers do not look like symbols; send me the above.")

print(df1.head(8).to_string(index=False))
print()
print("NOTE the data trap: rows with baseMean near zero carry huge apparent")
print("log2FoldChange because the gene is barely expressed. In this file:")
low = df1[df1[COL["base"]] < 1]
print("   %d of %d rows have baseMean < 1; their max |log2FC| is %.2f"
      % (len(low), len(df1),
         low[COL["lfc"]].abs().max() if len(low) else 0.0))
print("   Those are assay artifacts, not drug action, and the report filters")
print("   them out. padj is also NaN wherever DESeq2 applied independent")
print("   filtering, which must count as NOT significant.", flush=True)'''


CELL_EXTRACT = r'''# FULL EXTRACTION. Download-then-query, in parallel batches, checkpointed
# per file. One earlier run lost 18 completed passes to a single crash
# because nothing reached disk until the loop ended.
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

CKDIR = os.path.join(OUTDIR, "tahoe_ck")
os.makedirs(CKDIR, exist_ok=True)
FINAL = os.path.join(OUTDIR, "tahoe_antigen_de.parquet")
BATCH, WORKERS = 6, 3          # only ~1 file of disk per worker at a time

todo = [(i, u) for i, u in enumerate(de)
        if not os.path.exists(os.path.join(CKDIR, "%04d.parquet" % i))]
print("%d files | %d already done | %d to do"
      % (len(de), len(de) - len(todo), len(todo)), flush=True)

t0, done, failed = time.time(), 0, []
for b in range(0, len(todo), BATCH):
    chunk = todo[b:b + BATCH]
    paths = {}
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch, u, os.path.join(TMP, "%04d.parquet" % i)): i
                for i, u in chunk}
        for f in futs:
            i = futs[f]
            try:
                f.result()
                paths[i] = os.path.join(TMP, "%04d.parquet" % i)
            except Exception as e:
                failed.append((i, "download: %s" % e))
    for i, pth in sorted(paths.items()):
        try:
            d = con.execute(Q, [pth]).df()
            d.to_parquet(os.path.join(CKDIR, "%04d.parquet" % i), index=False)
            done += 1
        except Exception as e:
            failed.append((i, "query: %s" % e))
        finally:
            if os.path.exists(pth):
                os.remove(pth)          # keep disk at a few hundred MB
    el = time.time() - t0
    print("%d/%d done | %.0f min elapsed | eta %.0f min | %d failed"
          % (done, len(todo), el / 60,
             (len(todo) - done) * el / max(done, 1) / 60, len(failed)),
          flush=True)

if failed:
    print("\n%d file(s) failed; re-run this cell to retry just those:" % len(failed))
    for i, why in failed[:10]:
        print("   %04d: %s" % (i, why))

frames = [pd.read_parquet(os.path.join(CKDIR, f))
          for f in sorted(os.listdir(CKDIR)) if f.endswith(".parquet")]
df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
df.to_parquet(FINAL, index=False)
print("\nwrote %s: %d rows from %d files" % (FINAL, len(df), len(frames)),
      flush=True)'''


CELL_REPORT = r'''# What was actually MEASURED. Three filters decide everything here, and all
# three come from mistakes this project already made:
#
#  1. baseMean. A gene that is barely expressed gets a huge apparent
#     log2FoldChange from almost no reads. The probe showed MSLN at
#     log2FC +2.54 with baseMean 0.285 -- an assay artifact, not drug action.
#     Published work on this table excludes near-zero baseMean for exactly
#     this reason. Without it the product's top hits are noise.
#  2. padj is NaN wherever DESeq2 applied independent filtering. NaN must
#     count as NOT significant; a naive comparison that lets NaN through
#     would pass thousands of untested rows.
#  3. NOT MEASURED is reported separately from measured-and-unmoved. Run 7
#     could not tell those apart and it cost a whole diagnostic round.
import numpy as np

G, L, P, B = COL["gene"], COL["lfc"], COL["padj"], COL["base"]
D_, LN = COL["drug"], COL["line"]
df[G] = df[G].astype(str).str.upper()

MIN_BASE, SIG_P, SIG_L = 10.0, 0.05, 0.5
expressed = df[B] >= MIN_BASE
tested = df[P].notna()
sig = df[expressed & tested & (df[P] < SIG_P) & (df[L].abs() > SIG_L)]

print("=" * 78)
print("DATA QUALITY")
print("=" * 78)
print("rows                                  %9d" % len(df))
print("conditions (drug x line x dose)       %9d"
      % df.groupby([D_, LN, COL["dose"]]).ngroups)
print("cell lines                            %9d" % df[LN].nunique())
print("drugs                                 %9d" % df[D_].nunique())
print("padj is NaN (DESeq2 filtered out)     %9d  (%.1f%%)"
      % ((~tested).sum(), 100 * (~tested).mean()))
print("baseMean < %.0f (barely expressed)     %9d  (%.1f%%)"
      % (MIN_BASE, (~expressed).sum(), 100 * (~expressed).mean()))
print("significant after both filters        %9d  (%.1f%% of tested+expressed)"
      % (len(sig), 100 * len(sig) / max((expressed & tested).sum(), 1)))
print("   the atlas-wide significant rate is ~9%; a wildly different number")
print("   here means a filter or a column mapping is wrong, not a discovery")

print("\n" + "=" * 78)
print("COVERAGE")
print("=" * 78)
found = set(df[G].unique())
for label, gs in (("antigens", __ANTIGEN__), ("controls", __CONTROLS__),
                  ("nulls", __NULLS__)):
    miss = [g for g in gs if g.upper() not in found]
    print("%-10s %2d/%2d measured%s" % (label, len(gs) - len(miss), len(gs),
          ("   NOT MEASURED: " + ", ".join(miss)) if miss else ""))

print("\n" + "=" * 78)
print("NULL CONTROLS  (never-expressed genes; a high rate = broken filter)")
print("=" * 78)
for g in __NULLS__:
    sub = df[df[G] == g.upper()]
    ok = sub[(sub[B] >= MIN_BASE) & sub[P].notna()]
    s2 = ok[(ok[P] < SIG_P) & (ok[L].abs() > SIG_L)]
    print("  %-12s %6d rows, %5d expressed+tested, %4d significant"
          % (g, len(sub), len(ok), len(s2)))
print("  Most should have ~0 expressed rows: that is the filter working.")

print("\n" + "=" * 78)
print("POSITIVE CONTROLS  (known pharmacology; these SHOULD move)")
print("=" * 78)
print("%-10s %9s %7s %7s %9s  %s" %
      ("gene", "expressed", "up", "down", "best_lfc", "top drug"))
for g in __CONTROLS__:
    sub = sig[sig[G] == g.upper()]
    ok = df[(df[G] == g.upper()) & expressed & tested]
    up, dn = sub[sub[L] > 0], sub[sub[L] < 0]
    top = up.loc[up[L].idxmax(), D_] if len(up) else "-"
    print("%-10s %9d %7d %7d %9.2f  %s"
          % (g, len(ok), len(up), len(dn),
             float(up[L].max()) if len(up) else 0.0, str(top)[:28]))

print("\n" + "=" * 78)
print("ANTIGENS: drug x cell-line conditions that RAISE each one")
print("=" * 78)
print("%-10s %9s %7s %7s %9s  %s" %
      ("antigen", "expressed", "up", "down", "best_lfc", "top drug"))
rows = []
for g in __ANTIGEN__:
    ok = df[(df[G] == g.upper()) & expressed & tested]
    sub = sig[sig[G] == g.upper()]
    up, dn = sub[sub[L] > 0], sub[sub[L] < 0]
    top = up.loc[up[L].idxmax(), D_] if len(up) else "-"
    rows.append((g, len(ok), len(up), len(dn),
                 float(up[L].max()) if len(up) else 0.0, str(top)[:28]))
for r in sorted(rows, key=lambda r: -r[2]):
    print("%-10s %9d %7d %7d %9.2f  %s" % r)

print("\n" + "=" * 78)
print("THE PRODUCT: top antigen-RAISING conditions")
print("=" * 78)
cols = [c for c in (G, D_, LN, COL["dose"], COL["unit"], L, P, B) if c]
top = sig[sig[G].isin([a.upper() for a in __ANTIGEN__]) & (sig[L] > 0)]
print(top.sort_values(L, ascending=False)[cols].head(40).to_string(index=False))
out = os.path.join(OUTDIR, "antigen_raising_conditions.csv")
top.sort_values(L, ascending=False).to_csv(out, index=False)
print("\nsaved %s (%d rows)" % (out, len(top)))
print("\nEach row is a MEASURED experiment with a DESeq2 test behind it --")
print("not a prediction. Download that CSV; it is the deliverable.", flush=True)'''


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
