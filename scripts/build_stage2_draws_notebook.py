#!/usr/bin/env python3
"""Build the stage-2 MULTI-DRAW screen: N draws per pair, rank statistics.

Why this replaces the single-draw screen
----------------------------------------
Run 6 (single draw, 8192-token cap) produced 3 pre-registered hits of 7, all
from one compound, with a false positive of equal magnitude (TRETINOIN raised
CYP24A1 -- vitamin D's gene -- by +0.899, indistinguishable from its true hit
on CYP26A1). The antigen results were fully explained by a nuisance variable:

    up_frac   antigens "boosted"
    1.00      4
    0.99      2
    0.50      0-1
    0.37      0

The fraction of the emitted list that was upregulated predicted the apparent
antigen boost almost perfectly. VORINOSTAT emitted 60 genes in one cell line
and 4068 in the other -- same drug, same dose, 68x apart. That is output
instability, not pharmacology.

The documented sampling is stochastic (do_sample=True, temperature=0.7), so one
generation is a DRAW, not an estimate. src/backends.py has said so in its
docstring since the beginning; the screens then took exactly one draw per pair.
This notebook takes N.

Three design changes
--------------------
1. N draws per (compound, context), batched via num_return_sequences so the
   ~2000-token prompt is prefilled once instead of N times. That is what makes
   N draws cost barely more than one.

2. No ExpressionDecoder. The decoder's features are
   [is_up, rank, len(up), len(down)]; the last two are corrupted whenever the
   token cap truncates the list, which it did in 4 of 7 run-6 records. We
   measure the RANK of each gene instead, inside a FIXED token window applied
   identically to every arm. Truncation becomes a deliberate, consistent
   top-K window rather than an accident, and the statistic stays valid.

   This is not a revert to the old 512 cap. The old cap fed truncated lengths
   to the decoder and read absence as "not regulated". Here absence is one
   Bernoulli trial, and the window is the same for compound and vehicle.

3. The readout is polarity-invariant. For each gene we record whether it was
   named, and its rank WITHIN its own direction list. A mostly-up list raises
   every gene's chance of being named, so the comparison is always against the
   vehicle in the SAME context, and up_frac is reported alongside so the
   nuisance variable stays visible instead of hiding inside a delta.

Statistic
---------
For gene g, compound c, context x: k = number of draws (of N) in which g is
named upregulated. Compare k_c/N against k_vehicle/N by Fisher's exact test.
That is a real test with a real null, which the single-draw screen could not
have.
"""
from __future__ import annotations

import base64
import glob
import json
import re
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

N_DRAWS = 8
CAP_TOKENS = 512          # ~250 genes; identical for every arm

# Pre-registered, written down before the run.
CANON = {
    "TRETINOIN": ["CYP26A1", "RARB"],
    "VORINOSTAT": ["CDKN1A"],
    "CALCITRIOL": ["CYP24A1"],
}
# Genes that must NOT respond to a given class. Without these a screen cannot
# tell pharmacology from a list that drifted upward.
WRONG = {
    "TRETINOIN": ["CYP24A1"],
    "VORINOSTAT": ["CYP24A1", "CYP26A1", "RARB"],
    "CALCITRIOL": ["CYP26A1", "RARB"],
}
ANTIGEN = ["GPNMB", "MSLN", "IL13RA2", "TACSTD2", "ERBB2", "EGFR", "CD276"]
NULLS = ["TAS2R43", "OR2T1", "KRTAP4-1", "DEFB118", "OR5K1"]

PANEL = ["TRETINOIN", "VORINOSTAT", "CALCITRIOL"]
VEHICLE = {"n": "DMSO", "c": "0 uM", "s": "CS(=O)C"}


def smiles_table() -> dict:
    sm: dict = {}
    for f in sorted(glob.glob(str(ROOT / "data/*.csv"))):
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if "compound" not in df.columns or "smiles" not in df.columns:
            continue
        for name, s in zip(df["compound"], df["smiles"]):
            if isinstance(s, str) and s.strip():
                sm.setdefault(str(name).upper(), s.strip())
    return sm


def concentrations() -> dict:
    conc: dict = {}
    for f in sorted(glob.glob(str(ROOT / "data/*.csv"))):
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if "compound" not in df.columns or "concentration" not in df.columns:
            continue
        for name, c in zip(df["compound"], df["concentration"]):
            if isinstance(c, str) and c.strip():
                conc.setdefault(str(name).upper(), c.strip())
    return conc


def payload() -> dict:
    md = json.loads((ROOT / "assets/tahoe/mean_delta_global.json").read_text())
    t = pd.read_csv(ROOT / "data/thyroid_expression_log2tpm.csv", index_col=0)
    genes = sorted({g for g in t.columns if g in md})

    ctx = [json.loads(l) for l in open(ROOT / "out/contexts_neu.jsonl")]
    ctx = [c for c in ctx if c["cell_line"] in t.index]
    assert len(ctx) >= 2, "need both cell lines for replication"

    sm, conc = smiles_table(), concentrations()
    cmpd = [dict(VEHICLE)]
    for n in PANEL:
        assert n in sm, "no SMILES for %s" % n
        cmpd.append({"n": n, "c": conc.get(n, "0.5 uM"), "s": sm[n]})

    tracked = sorted(set(sum(CANON.values(), []) + sum(WRONG.values(), [])
                          + ANTIGEN + NULLS))
    absent = [g for g in tracked if g not in genes]
    # A tracked gene outside the universe can never be scored; say so now
    # rather than letting it read as a silent negative in the verdict.
    return {
        "genes": genes,
        "ctx": [{"id": c["context"], "line": c["cell_line"],
                 "src": c["source"], "mg": c["mean_global"]} for c in ctx],
        "cmpd": cmpd,
        "canon": CANON, "wrong": WRONG,
        "antigen": ANTIGEN, "nulls": NULLS,
        "tracked": tracked, "absent": absent,
        "n_draws": N_DRAWS, "cap": CAP_TOKENS,
    }


CELL_DEPS = '''# Phanetra stage 2 (multi-draw) - dependencies.
# GPU check FIRST: installing onto a CPU runtime wastes a minute and, if
# interrupted, leaves transformers uninstalled-but-not-reinstalled.
import sys, traceback
try:
    import torch
except Exception as e:
    raise SystemExit("torch is not importable (%s)." % e)

print("python", sys.version.split()[0], "| torch", torch.__version__,
      "| cuda", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit(
        "\\nNO GPU ATTACHED.\\n"
        "Kaggle: Settings -> Accelerator -> GPU T4 x2, and Internet: On.\\n"
        "Colab:  Runtime -> Change runtime type -> T4 GPU.\\n\\n"
        "On a COMMITTED Kaggle run a CPU image also means the accelerator did\\n"
        "not carry into the commit, or the weekly GPU quota is spent.")
print("GPUs:", torch.cuda.device_count(), "|", torch.cuda.get_device_name(0))

import os, shutil, socket
ON_KAGGLE = os.path.isdir("/kaggle/working")
if ON_KAGGLE:
    os.environ["HF_HOME"] = "/kaggle/temp/hf"
    os.makedirs("/kaggle/temp/hf", exist_ok=True)
for p in (["/kaggle/temp"] if ON_KAGGLE else ["/content", "/"]):
    if os.path.isdir(p):
        free = shutil.disk_usage(p).free / 1e9
        print("disk free %-14s %.1f GB" % (p, free))
        if free < 25:
            print("   WARNING: under 25 GB free for a 15.5 GB download.")
try:
    socket.create_connection(("huggingface.co", 443), timeout=10).close()
    print("network OK")
except Exception as e:
    raise SystemExit(
        "\\nNO INTERNET - cannot download the model. (%s: %s)\\n"
        "Kaggle: Settings -> Internet -> On (needs phone verification)." %
        (type(e).__name__, e))

print("\\ninstalling deps - do not interrupt (~40 s)", flush=True)
%pip install -q -U "bitsandbytes>=0.46.1" "transformers>=4.46" accelerate safetensors scipy

import transformers
print("transformers", transformers.__version__)'''


CELL_MODEL = '''# Load CellGemma in 4-bit. bf16 is MANDATORY: fp16 overflows Gemma
# activations -> inf -> NaN -> a CUDA device-side assert that looks unrelated.
import torch, time
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "google/cellgemma-e4b"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
bnb = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb, dtype=torch.bfloat16, device_map="auto")
model.eval()
# LEFT padding is mandatory for batched decoder-only generation: right padding
# puts pad tokens between the prompt and the first generated token.
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print("loaded in %.0f s" % (time.time() - t0), flush=True)'''


CELL_RUN = r'''# Phanetra stage 2, MULTI-DRAW. N draws per pair; rank statistics; no decoder.
import os, json, time, base64, zlib, torch
from collections import defaultdict
from scipy.stats import fisher_exact

D = json.loads(zlib.decompress(base64.b64decode("__BLOB__")).decode())
GENES = set(D["genes"])
N, CAP = D["n_draws"], D["cap"]
print("gene universe %d | contexts %d | compounds %d | draws %d | cap %d tok"
      % (len(GENES), len(D["ctx"]), len(D["cmpd"]), N, CAP))
if D["absent"]:
    print("NOT SCORABLE (outside the gene universe):", D["absent"])

PRE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
       "to the perturbation under the stated experimental conditions. "
       "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
       "and you need to predict the residual from that mean to the true final expression.")
WRAP = "<bos><|turn>user\n%s<turn|>\n<|turn>model\n"

for _m in ("<bos>", "<|turn>", "<turn|>"):
    _ids = tok(_m, add_special_tokens=False)["input_ids"]
    assert len(_ids) == 1, "%r is not a single token (%r) - STOP" % (_m, _ids)

EOS = [tok.eos_token_id]
_t = tok.convert_tokens_to_ids("<turn|>")
if _t is not None and _t >= 0:
    EOS.append(_t)
print("stop ids:", EOS, flush=True)

def build(c, x):
    pert = ("Drug name: " + c["n"] + "\nDrug SMILES: " + c["s"] +
            "\nConcentration: " + c["c"])
    return WRAP % (PRE + "\n\n" + pert + "\n\nSource: " + x["src"] +
                   "\n\nMean Global prediction: " + x["mg"] + "\nTarget: ")

@torch.no_grad()
def draws(prompt, n):
    """n independent draws. Batched so the ~2000-token prompt prefills once.

    Falls back to a loop on OOM: a T4 holding 4-bit weights plus n KV caches
    can run out, and a crash here would cost the whole session.
    """
    enc = tok(prompt, return_tensors="pt",
              add_special_tokens=False).to(model.device)
    kw = dict(max_new_tokens=CAP, do_sample=True, temperature=0.7,
              top_k=64, top_p=0.95, eos_token_id=EOS,
              pad_token_id=tok.pad_token_id or tok.eos_token_id)
    plen = enc["input_ids"].shape[1]
    try:
        out = model.generate(**enc, num_return_sequences=n, **kw)
        return [tok.decode(o[plen:], skip_special_tokens=True) for o in out]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("   (batched draws OOM -> sequential)", flush=True)
        res = []
        for _ in range(n):
            o = model.generate(**enc, **kw)
            res.append(tok.decode(o[0, plen:], skip_special_tokens=True))
        return res

def parse(text):
    """-> (up, down) gene lists, in emitted order, real genes only.

    Tokens must START with + or -, as the card's parser does: a loose regex
    over the whole string turns "1.5-fold" into a gene called FOLD.
    """
    up, down, seen = [], [], set()
    for t in text.split():
        if len(t) < 2 or t[0] not in "+-":
            continue
        g = t[1:].upper()
        if g not in GENES or g in seen:
            continue
        seen.add(g)
        (up if t[0] == "+" else down).append(g)
    return up, down

OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
OUTF = os.path.join(OUTDIR, "phanetra_stage2_draws.jsonl")
done = set()
if os.path.exists(OUTF):
    for ln in open(OUTF):
        try:
            r = json.loads(ln); done.add((r["cmpd"], r["ctx"]))
        except Exception:
            pass
print("checkpoint:", OUTF, "| done:", len(done), flush=True)

pairs = [(c, x) for c in D["cmpd"] for x in D["ctx"]]
todo = [p for p in pairs if (p[0]["n"], p[1]["id"]) not in done]
print("pairs %d | todo %d (each = %d draws)" % (len(pairs), len(todo), N),
      flush=True)

fh = open(OUTF, "a"); t0 = time.time()
for i, (c, x) in enumerate(todo):
    torch.manual_seed(zlib.crc32((c["n"] + "|" + x["id"]).encode()) & 0x7FFFFFFF)
    ds = draws(build(c, x), N)
    up_hits, dn_hits, ranks, upfracs, lens = (
        defaultdict(int), defaultdict(int), defaultdict(list), [], [])
    for text in ds:
        up, dn = parse(text)
        lens.append(len(up) + len(dn))
        if up or dn:
            upfracs.append(len(up) / (len(up) + len(dn)))
        for g in D["tracked"]:
            if g in up:
                up_hits[g] += 1
                # rank WITHIN its own list -> invariant to list polarity
                ranks[g].append((up.index(g) + 1) / max(len(up), 1))
            if g in dn:
                dn_hits[g] += 1
    rec = {"cmpd": c["n"], "ctx": x["id"], "line": x["line"], "n_draws": N,
           "up_frac_mean": round(sum(upfracs) / len(upfracs), 3) if upfracs else None,
           "len_mean": round(sum(lens) / len(lens), 1),
           "len_min": min(lens), "len_max": max(lens),
           "up": {g: up_hits[g] for g in D["tracked"] if up_hits[g]},
           "down": {g: dn_hits[g] for g in D["tracked"] if dn_hits[g]},
           "rank": {g: round(sum(v) / len(v), 3) for g, v in ranks.items()},
           "raw0": ds[0][:2000]}
    fh.write(json.dumps(rec) + "\n"); fh.flush()
    print("REC " + json.dumps({k: v for k, v in rec.items() if k != "raw0"},
                              separators=(",", ":")), flush=True)
    if i == 0:
        print("--- draw 1 of pair 1, verbatim ---")
        print(ds[0][:800])
        print("--- end ---")
        per = time.time() - t0
        print("pair 1 (%d draws) took %.0f s -> %d pairs ~= %.0f min"
              % (N, per, len(todo), per * len(todo) / 60))
        print("   NOTE: this projection is from a VEHICLE pair, whose lists are"
              " short. Drug pairs are slower.", flush=True)
    el = time.time() - t0
    print("%d/%d  %.0f s/pair  eta %.0f min"
          % (i + 1, len(todo), el / (i + 1), (len(todo) - i - 1) * el / (i + 1) / 60),
          flush=True)
fh.close()

# ---------------------------------------------------------------- verdict
R = {}
for ln in open(OUTF):
    r = json.loads(ln); R[(r["cmpd"], r["ctx"])] = r
VEH = D["cmpd"][0]["n"]

print("\n" + "=" * 72)
print("NUISANCE VARIABLE FIRST (run 6's antigen signal was entirely this)")
print("=" * 72)
print("%-12s %-14s %8s %9s %9s" % ("compound", "context", "up_frac", "len_mean", "len_rng"))
for (c, x), r in sorted(R.items()):
    print("%-12s %-14s %8s %9.1f  %d-%d"
          % (c, x, r["up_frac_mean"], r["len_mean"], r["len_min"], r["len_max"]))

def test(c, x, g):
    """Fisher exact: g named up in c's draws vs the vehicle's, same context."""
    a = R.get((c, x)); b = R.get((VEH, x))
    if not a or not b:
        return None
    ka, kb = a["up"].get(g, 0), b["up"].get(g, 0)
    if ka == kb == 0:
        return (ka, kb, 1.0)
    _, p = fisher_exact([[ka, N - ka], [kb, N - kb]], alternative="greater")
    return (ka, kb, p)

print("\n" + "=" * 72)
print("PRE-REGISTERED TESTS  (k = draws of %d naming the gene UP)" % N)
print("=" * 72)
print("%-12s %-14s %-9s %6s %6s %9s %s" %
      ("compound", "context", "gene", "k_cmpd", "k_veh", "p", "verdict"))
hits = tested = 0
for c, gs in D["canon"].items():
    for x in [cx["id"] for cx in D["ctx"]]:
        for g in gs:
            t = test(c, x, g)
            if t is None:
                continue
            ka, kb, p = t
            ok = p < 0.05 and ka > kb
            hits += ok; tested += 1
            print("%-12s %-14s %-9s %6d %6d %9.4f %s"
                  % (c, x, g, ka, kb, p, "HIT" if ok else "miss"))
print("  -> %d hit / %d tested" % (hits, tested))

print("\n" + "=" * 72)
print("WRONG-PATHWAY CONTROLS  (any HIT here invalidates the ones above)")
print("=" * 72)
fp = 0
for c, gs in D["wrong"].items():
    for x in [cx["id"] for cx in D["ctx"]]:
        for g in gs:
            t = test(c, x, g)
            if t is None:
                continue
            ka, kb, p = t
            if p < 0.05 and ka > kb:
                fp += 1
                print("%-12s %-14s %-9s %6d %6d %9.4f  FALSE POSITIVE"
                      % (c, x, g, ka, kb, p))
if not fp:
    print("  none -- no wrong-pathway gene moved. This is the result that")
    print("  distinguishes pharmacology from a list that drifted upward.")
print("  -> %d false positive(s)" % fp)

print("\n" + "=" * 72)
print("NEVER-EXPRESSED NULLS  (a hit here means the window itself is biased)")
print("=" * 72)
nf = 0
for c in [cc["n"] for cc in D["cmpd"] if cc["n"] != VEH]:
    for x in [cx["id"] for cx in D["ctx"]]:
        for g in D["nulls"]:
            t = test(c, x, g)
            if t is None:
                continue
            ka, kb, p = t
            if p < 0.05 and ka > kb:
                nf += 1
                print("%-12s %-14s %-9s %6d %6d %9.4f  NULL FIRED"
                      % (c, x, g, ka, kb, p))
print("  -> %d null hit(s)%s" % (nf, "" if nf else "  (good)"))

print("\n" + "=" * 72)
print("VERDICT")
print("=" * 72)
if tested == 0:
    print("no test ran -- check the records above.")
elif fp or nf:
    print("NOT INTERPRETABLE: %d wrong-pathway and %d null hit(s)." % (fp, nf))
    print("Whatever the pre-registered column says, the screen is firing on")
    print("genes that cannot respond. Do not read the antigen panel.")
elif hits == 0:
    print("NEGATIVE: no pre-registered response, and controls clean.")
    print("That is a real answer about CellGemma in this format, not a bug:")
    print("the model carries no usable pharmacology here. STOP building on it.")
elif hits >= tested * 0.5:
    print("POSITIVE: %d/%d pre-registered hits, controls clean." % (hits, tested))
    print("The model does carry pharmacology. The antigen screen is now worth")
    print("running properly -- with these same controls in it.")
else:
    print("WEAK: %d/%d pre-registered hits, controls clean." % (hits, tested))
    print("Some signal, not enough to build on. More draws per pair before")
    print("spending anything on a wider panel.")
print("\nrecords: %d | file: %s" % (len(R), OUTF))'''


MD = """# Phanetra stage 2 - multi-draw rank screen

Run 6 gave 3 pre-registered hits of 7, all from one compound, **and** a false
positive of equal size (TRETINOIN raised CYP24A1 by +0.899 -- that is vitamin
D's gene). The antigen results tracked one nuisance variable almost perfectly:
the fraction of the emitted list that was upregulated.

The documented sampling is stochastic, so a single generation is a *draw*, not
an estimate. This notebook takes **8 draws per pair** and asks a question with
a real null: in how many draws is the gene named upregulated, versus vehicle in
the same context? Fisher's exact test, 3 compounds x 2 cell lines.

No ExpressionDecoder: its `len(up)`/`len(down)` features are corrupted by token
truncation, which hit 4 of 7 run-6 records. Ranks are taken inside a fixed
512-token window applied identically to every arm.

**Read the control blocks before the pre-registered column.** Wrong-pathway
genes and never-expressed nulls are what separate pharmacology from a list that
drifted upward, and a hit in either one voids the rest.

Cells: deps (GPU check first) -> model -> run. Records stream as `REC` lines and
the run resumes from its checkpoint.
"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {},
         "source": src.splitlines(keepends=True)}
    if kind == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


def build(blob):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                    "language": "python"},
                     "language_info": {"name": "python"},
                     "accelerator": "GPU"},
        "cells": [cell(MD, "markdown"), cell(CELL_DEPS), cell(CELL_MODEL),
                  cell(CELL_RUN.replace("__BLOB__", blob))],
    }


if __name__ == "__main__":
    p = payload()
    blob = base64.b64encode(zlib.compress(
        json.dumps(p, separators=(",", ":")).encode(), 9)).decode()
    nb = build(blob)
    path = OUT / "phanetra_stage2_draws.ipynb"
    path.write_text(json.dumps(nb, indent=1))
    print("written %s (%d KB, blob %d KB)"
          % (path, path.stat().st_size // 1024, len(blob) // 1024))
    print("panel: %s | contexts: %s"
          % ([c["n"] for c in p["cmpd"]], [c["line"] for c in p["ctx"]]))
    print("draws %d x pairs %d = %d generations"
          % (p["n_draws"], len(p["cmpd"]) * len(p["ctx"]),
             p["n_draws"] * len(p["cmpd"]) * len(p["ctx"])))
    if p["absent"]:
        print("NOT SCORABLE:", p["absent"])
