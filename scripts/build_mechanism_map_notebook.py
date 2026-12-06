#!/usr/bin/env python3
"""Build the mechanism-class x antigen map from Tahoe-100M.

Why this and not another drug list
----------------------------------
The novelty check settled what this project can and cannot claim. Raising a
CAR-T target antigen with an epigenetic drug is established: valproic acid for
NKG2D ligands, sodium butyrate and 5-azacytidine for CEA, azacitidine with
vorinostat for cancer-testis antigens, and chidamide -- which is tucidinostat,
this project's own lead -- for CD22, where oral priming before CAR-T infusion
cleared xenograft tumours that CAR-T alone could not.

Every one of those papers is one drug, one antigen, one disease. None is a
systematic map. That is the gap this notebook fills, and it is why recovering
known class effects is a feature here rather than a competing claim: a map that
reproduces established pharmacology is a map you can trust for the parts nobody
has looked at.

So the unit of analysis is the MECHANISM CLASS, not the drug. Tahoe ships
`moa-fine` per drug, so "Tucidinostat raises NCAM1" becomes "HDAC inhibition
raises NCAM1", supported by however many independent drugs of that class are in
the panel. A class effect carried by two or more structurally distinct drugs is
the thing that survives scrutiny; a single compound is a lead at best.

What this adds over the first extraction
----------------------------------------
1. n_cells_trt and n_cells_ctrl, which the earlier SELECT omitted. That forced
   cytotoxicity to be checked on a 26-shard sample; here every row carries its
   own survival ratio. A drug that kills most cells makes a stress signature,
   not useful antigen modulation.
2. drug_metadata: moa-broad, moa-fine, targets, canonical_smiles and
   human-approved. Approval status matters more than effect size for anything
   that has to reach a patient.
3. cell_line_metadata: Organ and driver genes, so the map can be read per
   tumour type and a response can be checked against genotype.
4. A wider panel: the clinical CAR-T, ADC and T-cell-engager target landscape
   rather than 29 genes, since the extraction cost is identical either way.

Known limitation, stated here because it governs how the output may be read
-----------------------------------------------------------------------------
This is TRANSCRIPT-level. Yang 2021 measured CD22 mRNA at days 3, 6 and 9 under
chidamide and found no significant change while membrane protein rose sharply,
attributing the surface increase to post-transcriptional protein redistribution.
So a differential-expression screen misses that entire class of effect, and an
mRNA rise is not evidence that surface protein followed. Flow cytometry is what
decides whether any row here describes protein.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
REPO = "tahoebio/Tahoe-100M"
CONFIG = "pseudobulk_differential_expression"

# Clinical CAR-T / ADC / T-cell-engager target landscape.
ANTIGEN = [
    # haematological
    "CD19", "MS4A1", "CD22", "CD33", "CD38", "CD70", "IL3RA", "TNFRSF17",
    "SLAMF7", "CLEC12A", "CD5", "CD7", "TNFRSF8", "CD79B", "CD74",
    # solid-tumour surface
    "MSLN", "GPC3", "CLDN18", "CLDN6", "EGFR", "ERBB2", "ERBB3", "MET", "AXL",
    "ROR1", "ROR2", "PTK7", "TACSTD2", "EPCAM", "CEACAM5", "CEACAM6", "FOLR1",
    "FOLH1", "STEAP1", "STEAP2", "DLL3", "NCAM1", "MUC1", "MUC16", "CD276",
    "VTCN1", "LRRC15", "CDH17", "CDH6", "CDH3", "GPNMB", "IL13RA2", "ALPP",
    "TNC", "FAP", "PSCA", "TM4SF1", "SLC34A2", "SLC39A6", "NECTIN4", "L1CAM",
    "B4GALNT1", "ANO1", "SEZ6", "LY6E", "LYPD3", "UPK1B", "TROP2", "DSG3",
    # cancer-testis
    "MAGEA1", "MAGEA3", "MAGEA4", "CTAG1B", "PRAME", "SSX2",
]
# Antigen-presentation machinery: not CAR targets, but the best-characterised
# drug-inducible immune genes, so they double as positive controls.
CONTROLS = ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "NLRC5",
            "CD274", "CD47", "CYP24A1", "CYP26A1", "RARB", "CDKN1A"]
# Olfactory, taste and keratin-associated genes: expressed in essentially no
# cancer line, so a hit here means the filter is broken, not a discovery.
NULLS = ["TAS2R43", "OR2T1", "KRTAP4-1", "DEFB118", "OR5K1", "OR10J1",
         "TAS2R31", "KRTAP10-9"]
GENES = sorted(set(ANTIGEN + CONTROLS + NULLS))


CELL_SETUP = r'''# Mechanism-class x antigen map. No GPU: this is a data job.
import os, sys, json, time, shutil, tempfile, urllib.request, urllib.error
print("installing duckdb", flush=True)
%pip install -q -U duckdb pyarrow
import duckdb, pandas as pd, numpy as np
con = duckdb.connect()
for ext in ("httpfs", "parquet"):
    try:
        con.execute("INSTALL %s; LOAD %s;" % (ext, ext))
    except Exception as e:
        print("   (%s: %s)" % (ext, e))

REPO, CONFIG = "__REPO__", "__CONFIG__"
GENES = __GENES__
ANTIGEN, CONTROLS, NULLS = __ANTIGEN__, __CONTROLS__, __NULLS__
OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
TMP = tempfile.mkdtemp(prefix="tahoe_")
print("duckdb", duckdb.__version__, "| genes", len(GENES), "| outdir", OUTDIR)

def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "phanetra"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    return os.path.getsize(dest)

def parquet_urls():
    url = "https://datasets-server.huggingface.co/parquet?dataset=" + REPO
    req = urllib.request.Request(url, headers={"User-Agent": "phanetra"})
    with urllib.request.urlopen(req, timeout=180) as r:
        j = json.loads(r.read().decode())
    out = {}
    for f in j.get("parquet_files", []):
        out.setdefault(f["config"], []).append(f["url"])
    return {k: sorted(v) for k, v in out.items()}

URLS = parquet_urls()
print({k: len(v) for k, v in URLS.items()})
de = URLS[CONFIG]
assert len(de) > 1000, "expected ~1026 DE shards, got %d" % len(de)
print("DE shards:", len(de), flush=True)'''


CELL_META = r'''# Drug and cell-line metadata: one small file each.
meta = {}
for name in ("drug_metadata", "cell_line_metadata"):
    p = os.path.join(TMP, name + ".parquet")
    fetch(URLS[name][0], p)
    meta[name] = con.execute("SELECT * FROM read_parquet(?)", [p]).df()
    print(name, meta[name].shape, list(meta[name].columns))

drugs = meta["drug_metadata"]
lines = meta["cell_line_metadata"]
# One row per cell line: the metadata lists one row per driver gene.
lines_u = (lines.groupby("cell_name")
           .agg(Organ=("Organ", "first"),
                drivers=("Driver_Gene_Symbol",
                          lambda s: ";".join(sorted(set(map(str, s))))[:120]))
           .reset_index())
print("\ncell lines:", len(lines_u), "| organs:", lines_u.Organ.nunique())
print(lines_u.Organ.value_counts().head(12).to_string())
print("\nmechanism classes (moa-fine):", drugs["moa-fine"].nunique())
print(drugs["moa-fine"].value_counts().head(15).to_string())
print("\nhuman-approved:", drugs["human-approved"].value_counts().to_dict(),
      flush=True)'''


CELL_EXTRACT = r'''# Extraction. Downloading each shard in ONE stream and querying it locally is
# ~70x faster than a filtered remote read: gene_name carries no row-group
# statistics and each shard holds 3,987 row groups, so a remote filtered scan
# becomes ~32,000 tiny range requests (215 s/shard, 61 h overall) against ~3 s
# for fetch-then-query.
SEL = ("gene_name, drug, Cell_Name_Vevo, Cell_ID_DepMap, concentration, "
       "concentration_unit, log2FoldChange, lfcSE, padj, baseMean, "
       "n_cells_trt, n_cells_ctrl, plate")
GLIST = ", ".join("'%s'" % g for g in GENES)
Q = "SELECT %s FROM read_parquet(?) WHERE upper(gene_name) IN (%s)" % (SEL, GLIST)

CKDIR = os.path.join(OUTDIR, "mech_ck"); os.makedirs(CKDIR, exist_ok=True)
todo = [(i, u) for i, u in enumerate(de)
        if not os.path.exists(os.path.join(CKDIR, "%04d.parquet" % i))]
print("%d shards | %d done | %d to do" % (len(de), len(de) - len(todo), len(todo)),
      flush=True)

from concurrent.futures import ThreadPoolExecutor
BATCH, WORKERS = 6, 3
t0, done, failed = time.time(), 0, []
for b in range(0, len(todo), BATCH):
    chunk, paths = todo[b:b + BATCH], {}
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch, u, os.path.join(TMP, "%04d.parquet" % i)): i
                for i, u in chunk}
        for f in futs:
            i = futs[f]
            try:
                f.result(); paths[i] = os.path.join(TMP, "%04d.parquet" % i)
            except Exception as e:
                failed.append((i, "download: %s" % e))
    for i, pth in sorted(paths.items()):
        try:
            con.execute(Q, [pth]).df().to_parquet(
                os.path.join(CKDIR, "%04d.parquet" % i), index=False)
            done += 1
        except Exception as e:
            failed.append((i, "query: %s" % e))
        finally:
            if os.path.exists(pth):
                os.remove(pth)          # one shard of disk at a time
    if done and (b // BATCH) % 8 == 0:
        el = time.time() - t0
        print("%d/%d | %.0f min elapsed | eta %.0f min | %d failed"
              % (done, len(todo), el / 60,
                 (len(todo) - done) * el / max(done, 1) / 60, len(failed)),
              flush=True)

if failed:
    print("\n%d shard(s) failed; re-run this cell to retry only those:" % len(failed))
    for i, why in failed[:10]:
        print("   %04d: %s" % (i, why))

frames = [pd.read_parquet(os.path.join(CKDIR, f))
          for f in sorted(os.listdir(CKDIR)) if f.endswith(".parquet")]
df = pd.concat(frames, ignore_index=True)
df["gene_name"] = df.gene_name.astype(str).str.upper()
df = df.merge(drugs[["drug", "targets", "moa-broad", "moa-fine",
                     "human-approved", "canonical_smiles"]], on="drug", how="left")
df = df.merge(lines_u, left_on="Cell_Name_Vevo", right_on="cell_name", how="left")
df["survival"] = df.n_cells_trt / df.n_cells_ctrl.replace(0, np.nan)
df.to_parquet(os.path.join(OUTDIR, "tahoe_mechanism_de.parquet"), index=False)
print("\nrows %d | drugs %d | lines %d | organs %d | moa classes %d"
      % (len(df), df.drug.nunique(), df.Cell_Name_Vevo.nunique(),
         df.Organ.nunique(), df["moa-fine"].nunique()), flush=True)'''


CELL_MAP = r'''# The map. Read the control blocks before the result: a hit among genes that
# cannot respond voids everything below it.
# Survival threshold. Measured across 1,676 conditions, corr(survival,
# log2FC) = -0.039: cytotoxicity does NOT drive induction globally. So a
# strict cut would discard ~40% of conditions, and drug-sensitive cell lines
# disproportionately, to remove a confound the data says is not there. Cut
# only the clearly dying, and report the sensitivity below so the threshold
# is visible rather than load-bearing.
MIN_BASE, SIG_P, SIG_L, MIN_SURV = 10.0, 0.05, 0.5, 0.35
ok = (df.baseMean >= MIN_BASE) & df.padj.notna()
alive = df.survival.isna() | (df.survival >= MIN_SURV)
sig_up = df[ok & alive & (df.padj < SIG_P) & (df.log2FoldChange > SIG_L)]

print("=" * 78); print("DATA QUALITY"); print("=" * 78)
print("rows                        %10d" % len(df))
print("conditions                  %10d"
      % df.groupby(["drug", "Cell_Name_Vevo", "concentration"]).ngroups)
print("padj NaN                    %10d  (%.1f%%)"
      % ((~df.padj.notna()).sum(), 100 * (~df.padj.notna()).mean()))
print("baseMean < %-4.0f             %10d  (%.1f%%)"
      % (MIN_BASE, (df.baseMean < MIN_BASE).sum(), 100 * (df.baseMean < MIN_BASE).mean()))
print("cytotoxic (survival < %.1f)  %10d  (%.1f%%)"
      % (MIN_SURV, (~alive).sum(), 100 * (~alive).mean()))
print("significant up, non-toxic   %10d" % len(sig_up))

print("\n" + "=" * 78)
print("NULL CONTROLS  (expressed in essentially no cancer line)")
print("=" * 78)
for g in NULLS:
    s = df[df.gene_name == g]; e = s[(s.baseMean >= MIN_BASE) & s.padj.notna()]
    print("  %-12s %7d rows %6d expressed+tested %5d up"
          % (g, len(s), len(e), (sig_up.gene_name == g).sum()))

print("\n" + "=" * 78)
print("MECHANISM CLASSES THAT RAISE AN ANTIGEN")
print("  >=2 independent drugs of the class, >=5 cell lines, non-cytotoxic")
print("=" * 78)
m = sig_up[sig_up.gene_name.isin(ANTIGEN) & sig_up["moa-fine"].notna()]
agg = (m.groupby(["moa-fine", "gene_name"])
       .agg(drugs=("drug", "nunique"), lines=("Cell_Name_Vevo", "nunique"),
            organs=("Organ", "nunique"), med=("log2FoldChange", "median"),
            approved=("human-approved", lambda s: (s == "yes").sum()))
       .reset_index())
cls = agg[(agg.drugs >= 2) & (agg.lines >= 5)].sort_values("med", ascending=False)
print("  %-34s %-9s %5s %5s %6s %7s" %
      ("mechanism class", "antigen", "drugs", "lines", "organs", "med_lfc"))
for _, r in cls.head(30).iterrows():
    print("  %-34s %-9s %5d %5d %6d %7.2f"
          % (str(r["moa-fine"])[:34], r.gene_name, r.drugs, r.lines,
             r.organs, r.med))
print("\n  class-antigen pairs passing: %d | antigens: %d | classes: %d"
      % (len(cls), cls.gene_name.nunique(), cls["moa-fine"].nunique()))

# How much does the survival cut decide the answer? If the count barely
# moves, the threshold is not doing the work and the result is robust to it.
print("\n  sensitivity to the cytotoxicity threshold:")
for thr in (0.0, 0.25, 0.35, 0.5, 0.65):
    a2 = df[ok & (df.survival.isna() | (df.survival >= thr))
            & (df.padj < SIG_P) & (df.log2FoldChange > SIG_L)]
    a2 = a2[a2.gene_name.isin(ANTIGEN) & a2["moa-fine"].notna()]
    g2 = (a2.groupby(["moa-fine", "gene_name"])
          .agg(drugs=("drug", "nunique"), lines=("Cell_Name_Vevo", "nunique"))
          .reset_index())
    k = g2[(g2.drugs >= 2) & (g2.lines >= 5)]
    print("    survival >= %.2f : %5d conditions -> %4d class-antigen pairs"
          % (thr, len(a2), len(k)))

cls.to_csv(os.path.join(OUTDIR, "mechanism_antigen_map.csv"), index=False)
agg.to_csv(os.path.join(OUTDIR, "mechanism_antigen_full.csv"), index=False)

print("\n" + "=" * 78)
print("APPROVED DRUGS ONLY  (what could reach a patient)")
print("=" * 78)
ap = m[m["human-approved"] == "yes"]
t = (ap.groupby(["gene_name", "drug"])
     .agg(lines=("Cell_Name_Vevo", "nunique"), med=("log2FoldChange", "median"),
          moa=("moa-fine", "first")).reset_index())
t = t[t.lines >= 10].sort_values("med", ascending=False)
print("  %-9s %-28s %5s %7s  %s" % ("antigen", "drug", "lines", "med_lfc", "class"))
for _, r in t.head(20).iterrows():
    print("  %-9s %-28s %5d %7.2f  %s"
          % (r.gene_name, str(r.drug)[:28], r.lines, r.med, str(r.moa)[:26]))
t.to_csv(os.path.join(OUTDIR, "approved_drug_antigen_hits.csv"), index=False)
print("\nsaved mechanism_antigen_map.csv, mechanism_antigen_full.csv,"
      " approved_drug_antigen_hits.csv")
print("\nTRANSCRIPT-LEVEL. An HDAC inhibitor can raise a surface antigen with no")
print("mRNA change at all (chidamide/CD22), so absence here is not evidence of")
print("absence, and a rise here is not evidence that surface protein followed.",
      flush=True)'''


MD = """# Mechanism-class × antigen map

The novelty check settled what this project can claim. Raising a CAR-T target
antigen with an epigenetic drug is **established** — valproic acid for NKG2D
ligands, butyrate and 5-azacytidine for CEA, azacitidine with vorinostat for
cancer-testis antigens, and chidamide (which *is* tucidinostat, this project's
lead) for CD22.

Every one of those is one drug, one antigen, one disease. **None is a
systematic map.** That is the gap here, and it is why recovering known class
effects is a feature rather than a competing claim: a map that reproduces
established pharmacology can be trusted for the parts nobody has looked at.

So the unit is the **mechanism class**, not the drug. "Tucidinostat raises
NCAM1" becomes "HDAC inhibition raises NCAM1", supported by however many
structurally independent drugs of that class are in the panel. A class effect
carried by two or more drugs survives scrutiny; one compound is a lead.

Adds over the first extraction: `n_cells_trt`/`n_cells_ctrl` so every row
carries its own cytotoxicity, drug `moa-fine`/`targets`/`human-approved`, cell
line `Organ` and driver genes, and the full clinical CAR-T/ADC/TCE target
landscape instead of 29 genes.

No GPU. ~40 minutes, checkpointed per shard.

**This is transcript-level.** Chidamide raises surface CD22 with *no* mRNA
change, so absence here is not evidence of absence, and a rise here is not
evidence that surface protein followed.
"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {},
         "source": src.splitlines(keepends=True)}
    if kind == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


if __name__ == "__main__":
    setup = (CELL_SETUP.replace("__REPO__", REPO).replace("__CONFIG__", CONFIG)
             .replace("__GENES__", json.dumps(GENES))
             .replace("__ANTIGEN__", json.dumps(ANTIGEN))
             .replace("__CONTROLS__", json.dumps(CONTROLS))
             .replace("__NULLS__", json.dumps(NULLS)))
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3",
                                      "display_name": "Python 3",
                                      "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [cell(MD, "markdown"), cell(setup), cell(CELL_META),
                    cell(CELL_EXTRACT), cell(CELL_MAP)]}
    p = OUT / "tahoe_mechanism_map.ipynb"
    p.write_text(json.dumps(nb, indent=1))
    print("written %s (%d KB)" % (p, p.stat().st_size // 1024))
    print("genes: %d (%d antigens, %d controls, %d nulls)"
          % (len(GENES), len(ANTIGEN), len(CONTROLS), len(NULLS)))
