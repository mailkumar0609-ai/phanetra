#!/usr/bin/env python3
"""Build the genome-wide LOGIT screen: one forward pass per pair, every gene.

Why this instrument instead of generation
-----------------------------------------
Generation only shows the genes the model chooses to emit. In run 7 the three
target antigens (MSLN, IL13RA2, CD276) were named in 0 of 64 draws, and run 6
confirms it is not truncation: CALCITRIOL produced a 3,983-gene up-list with no
CYP24A1 in it. If the product's targets are never emitted, a generation screen
can never measure them, however many draws it takes.

The logit readout does not need them emitted. A single forward pass on
prompt + "+" yields the full next-token distribution AT that position, so
logP("+GENE") is read off directly for every gene that is one token after "+".
A gene at rank 5,000 is scored exactly as precisely as the top hit.

Three consequences, all good:

  1. The whole transcriptome comes free. One pass gives ~18k genes, so the null
     distribution is genome-wide instead of the five hand-picked nulls. Each
     gene of interest gets an empirical percentile against every other gene
     measured in the same pass.

  2. It is deterministic. No sampling, so no draw-to-draw variance -- run 7
     saw single draws ranging from 10 to 255 genes for one pair.

  3. It is cheaper. 18 forward passes (~8 min) replaces 64 generations
     (~10 min) and covers 18k genes instead of 250.

What this fixes about run 4
---------------------------
Run 4 used this readout and still failed, because its effect was
    lift = mean_pos logP - mean_neu logP
across arms, which confounded a per-compound GLOBAL OFFSET with gene-specific
signal. The variance decomposition was decisive: the compound main effect was
exactly equal to that offset, i.e. zero gene-specific signal, and a bitter
taste receptor beat nine immune genes.

Here the contrast is compound vs VEHICLE in the SAME context, and the z-score
is taken against the genome-wide effect distribution OF THAT SAME PAIR. A
global offset shifts every gene together, so it cancels in the z exactly. That
is the statistical fix run 4 needed and did not have.

Readout
-------
For pair (c, x) and gene g:
    effect(c,x,g) = logP(+g | c, x) - logP(+g | vehicle, x)
    z(c,x,g)      = (effect - median(effect over all genes)) / (1.4826 * MAD)
    pct(c,x,g)     = fraction of all measured genes with a smaller effect

Robust centre and scale, because the effect distribution has heavy tails. A
pre-registered gene must clear the 99th percentile in BOTH cell lines to count,
which puts the per-test false-positive rate at 1% by construction.
"""
from __future__ import annotations

import base64
import glob
import json
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

CANON = {
    "CALCITRIOL": ["CYP24A1"], "CHOLECALCIFEROL": ["CYP24A1"],
    "ERGOCALCIFEROL": ["CYP24A1"],
    "TRETINOIN": ["CYP26A1", "RARB"], "ADAPALENE": ["CYP26A1", "RARB"],
    "TAZAROTENE": ["CYP26A1", "RARB"],
    "VORINOSTAT": ["CDKN1A"], "ROMIDEPSIN": ["CDKN1A"],
}
WRONG = {
    "CALCITRIOL": ["CYP26A1", "RARB"], "CHOLECALCIFEROL": ["CYP26A1", "RARB"],
    "ERGOCALCIFEROL": ["CYP26A1", "RARB"],
    "TRETINOIN": ["CYP24A1"], "ADAPALENE": ["CYP24A1"], "TAZAROTENE": ["CYP24A1"],
    "VORINOSTAT": ["CYP24A1", "CYP26A1", "RARB"],
    "ROMIDEPSIN": ["CYP24A1", "CYP26A1", "RARB"],
}
# the commercial targets -- what the product actually has to predict
ANTIGEN = ["GPNMB", "MSLN", "IL13RA2", "TACSTD2", "CD276", "ERBB2", "EGFR",
           "CEACAM5", "FOLR1", "DLL3", "STEAP1", "CLDN18", "ROR1", "MUC1",
           "CD70", "PTK7", "FOLH1", "EPCAM", "AXL", "MET", "GPC3", "LRRC15",
           "CDH17"]
NULLS = ["TAS2R43", "OR2T1", "KRTAP4-1", "DEFB118", "OR5K1"]
VEHICLE = {"n": "DMSO", "c": "0 uM", "s": "CS(=O)C"}


def tables() -> tuple:
    sm, conc = {}, {}
    for f in sorted(glob.glob(str(ROOT / "data/*.csv"))):
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if "compound" not in df.columns:
            continue
        for i, name in enumerate(df["compound"]):
            k = str(name).upper()
            if "smiles" in df.columns:
                v = df["smiles"].iloc[i]
                if isinstance(v, str) and v.strip():
                    sm.setdefault(k, v.strip())
            if "concentration" in df.columns:
                v = df["concentration"].iloc[i]
                if isinstance(v, str) and v.strip():
                    conc.setdefault(k, v.strip())
    return sm, conc


def payload() -> dict:
    md = json.loads((ROOT / "assets/tahoe/mean_delta_global.json").read_text())
    t = pd.read_csv(ROOT / "data/thyroid_expression_log2tpm.csv", index_col=0)
    genes = sorted({g for g in t.columns if g in md})

    ctx = [json.loads(l) for l in open(ROOT / "out/contexts_neu.jsonl")]
    ctx = [c for c in ctx if c["cell_line"] in t.index]
    assert len(ctx) >= 2, "need both cell lines"

    sm, conc = tables()
    cmpd = [dict(VEHICLE)]
    for n in CANON:
        assert n in sm, "no SMILES for %s" % n
        cmpd.append({"n": n, "c": conc.get(n, "0.5 uM"), "s": sm[n]})

    interest = sorted(set(sum(CANON.values(), []) + sum(WRONG.values(), [])
                          + ANTIGEN + NULLS))
    return {
        "genes": genes,
        "interest": interest,
        "absent": [g for g in interest if g not in genes],
        "ctx": [{"id": c["context"], "line": c["cell_line"],
                 "src": c["source"], "mg": c["mean_global"]} for c in ctx],
        "cmpd": cmpd,
        "canon": CANON, "wrong": WRONG, "antigen": ANTIGEN, "nulls": NULLS,
    }


CELL_DEPS = '''# Phanetra - genome-wide logit screen. Dependencies.
# GPU check FIRST: a CPU runtime discovered after pip wastes a minute and, if
# interrupted, leaves transformers uninstalled-but-not-reinstalled.
import os, sys
# Must be set BEFORE torch initialises CUDA. Run 8's OOM report named this:
# 2.28 GiB was reserved-but-unallocated, i.e. lost to fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
try:
    import torch
except Exception as e:
    raise SystemExit("torch is not importable (%s)." % e)
print("python", sys.version.split()[0], "| torch", torch.__version__,
      "| cuda", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit(
        "\\nNO GPU ATTACHED.\\n"
        "Kaggle: Settings -> Accelerator -> GPU T4 x2, Internet: On.\\n"
        "Colab:  Runtime -> Change runtime type -> T4 GPU.\\n"
        "On a COMMITTED Kaggle run a CPU image means the accelerator did not\\n"
        "carry into the commit, or the weekly GPU quota is spent.")
print("GPUs:", torch.cuda.device_count(), "|", torch.cuda.get_device_name(0))

import shutil, socket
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
    raise SystemExit("\\nNO INTERNET (%s: %s)\\nKaggle: Settings -> Internet -> On."
                     % (type(e).__name__, e))

print("\\ninstalling deps - do not interrupt (~40 s)", flush=True)
%pip install -q -U "bitsandbytes>=0.46.1" "transformers>=4.46" accelerate safetensors
import transformers
print("transformers", transformers.__version__)'''


CELL_MODEL = '''# Load CellGemma in 4-bit. bf16 MANDATORY: fp16 overflows Gemma activations
# -> inf -> NaN -> a CUDA device-side assert that looks unrelated.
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
print("loaded in %.0f s" % (time.time() - t0), flush=True)'''


CELL_RUN = r'''# Phanetra - GENOME-WIDE LOGIT SCREEN.
# One forward pass per (compound, context) scores every single-token gene.
import os, json, time, base64, zlib, torch

D = json.loads(zlib.decompress(base64.b64decode("__BLOB__")).decode())
print("genes %d | contexts %d | compounds %d (incl. vehicle)"
      % (len(D["genes"]), len(D["ctx"]), len(D["cmpd"])))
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
print("turn markers are real tokens", flush=True)

def build(c, x):
    pert = ("Drug name: " + c["n"] + "\nDrug SMILES: " + c["s"] +
            "\nConcentration: " + c["c"])
    return WRAP % (PRE + "\n\n" + pert + "\n\nSource: " + x["src"] +
                   "\n\nMean Global prediction: " + x["mg"] + "\nTarget: ")

# ---- plan: which genes are one token after "+" (scored free, in one pass)
plus = tok("+", add_special_tokens=False)["input_ids"]
assert len(plus) == 1, "'+' is not a single token: %r" % plus
PLUS = plus[0]
fast, slow = {}, []
for g in D["genes"]:
    ids = tok("+" + g, add_special_tokens=False)["input_ids"]
    if len(ids) == 2 and ids[0] == PLUS:
        fast[g] = ids[1]
    else:
        slow.append(g)
# genes of interest that are NOT single-token must still be scored, or they
# would read as a silent negative. A handful of extra passes is affordable.
slow_interest = [g for g in D["interest"] if g in set(slow)]
print("single-token genes: %d of %d (%.1f%%) | slow genes of interest: %d"
      % (len(fast), len(D["genes"]), 100 * len(fast) / len(D["genes"]),
         len(slow_interest)))
missing = [g for g in D["interest"] if g not in fast and g not in slow_interest]
if missing:
    print("WARNING: not scorable at all:", missing)

# Only the LAST FEW logit rows are ever used, so only those get computed.
#
# A full forward returns logits for every position: ~2,000 prompt tokens x
# ~282,000 vocab, and Gemma's final_logit_softcapping then makes two more
# copies of that tensor (divide, tanh). That is a 2.16 GiB allocation on a
# 14.56 GiB T4 that already holds the weights -- it OOMs, which is exactly
# what happened on pass 1 of run 8. logits_to_keep=k computes only the last k
# rows, cutting that by ~1000x. The kwarg was renamed from
# num_logits_to_keep, so try both before giving up.
_KEEP_KW = None
def _fwd(full, keep):
    global _KEEP_KW
    if _KEEP_KW is None:
        for name in ("logits_to_keep", "num_logits_to_keep"):
            try:
                out = model(full, **{name: keep})
            except TypeError:
                continue
            # A forward that takes **kwargs can ACCEPT an unknown name and
            # silently ignore it, returning the full tensor -- which would
            # OOM a few passes later for no visible reason. Only trust the
            # name if the tensor actually came back trimmed.
            if full.shape[1] > keep and out.logits.shape[1] == keep:
                _KEEP_KW = name
                print("   (using %s=%d, logits trimmed to %d rows)"
                      % (name, keep, out.logits.shape[1]), flush=True)
                return out
        _KEEP_KW = ""   # unsupported: fall back to the full tensor
        print("   WARNING: logits could not be trimmed (no logits_to_keep /"
              " num_logits_to_keep). The full tensor is ~%d x vocab and will"
              " probably OOM on a T4." % full.shape[1], flush=True)
    if _KEEP_KW:
        return model(full, **{_KEEP_KW: keep})
    return model(full)

@torch.no_grad()
def pass_all(prompt):
    """logP('+g') for every fast gene, from ONE forward pass.

    Rows: position n-1 predicts the token at n. So the row before '+' gives
    logP('+'), and the row AT '+' is the distribution over what follows it.
    logP('+g') = logP('+') + logP(g | ... '+').

    With logits_to_keep=2 those two rows are the only ones returned, so index
    them from the END rather than by absolute position.
    """
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    pid = enc["input_ids"]
    full = torch.cat([pid, torch.tensor([[PLUS]], device=pid.device)], dim=1)
    lg = _fwd(full, 2).logits
    n = pid.shape[1]
    # last two rows when trimmed, absolute positions when not
    i_plus, i_after = (-2, -1) if lg.shape[1] == 2 else (n - 1, n)
    lp_plus = torch.log_softmax(lg[0, i_plus].float(), -1)[PLUS].item()
    after = torch.log_softmax(lg[0, i_after].float(), -1)
    idx = torch.tensor([fast[g] for g in FAST_ORDER], device=after.device)
    out = (after[idx] + lp_plus).cpu().numpy()
    del lg, after
    torch.cuda.empty_cache()
    return out

@torch.no_grad()
def pass_one(prompt, gene):
    """Teacher-forced logP('+GENE') for a multi-token gene."""
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    pid = enc["input_ids"]
    cont = tok("+" + gene, add_special_tokens=False)["input_ids"]
    full = torch.cat([pid, torch.tensor([cont], device=pid.device)], dim=1)
    k = len(cont) + 1
    lg = _fwd(full, k).logits
    n = pid.shape[1]
    base = lg.shape[1] - k if lg.shape[1] == k else n - 1
    total = sum(torch.log_softmax(lg[0, base + i].float(), -1)[t].item()
                for i, t in enumerate(cont))
    del lg
    torch.cuda.empty_cache()
    return total

FAST_ORDER = sorted(fast)
GI = {g: i for i, g in enumerate(FAST_ORDER)}

OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
OUTF = os.path.join(OUTDIR, "phanetra_logit.npz")
CKDIR = os.path.join(OUTDIR, "logit_ck")
os.makedirs(CKDIR, exist_ok=True)
import numpy as np

# Per-pair checkpoints. Run 8 OOMed on pass 1 of 18 and lost everything,
# because results only reached disk after the loop. 18 x 18,668 float32 is
# 1.3 MB in total, so there is no reason not to write each pass immediately.
def ckpath(c, x):
    return os.path.join(CKDIR, ("%s__%s.npy" % (c, x)).replace("/", "_"))

def ckslow(c, x):
    # The multi-token genes must be checkpointed TOO. Restoring only the
    # genome-wide vector and leaving these empty silently drops those genes
    # from every control and pre-registered block -- a resumed run then
    # reports fewer tests than it ran, which is precisely the kind of quiet
    # shrinkage this project keeps getting burned by.
    return os.path.join(CKDIR, ("%s__%s.slow.json" % (c, x)).replace("/", "_"))

pairs = [(c, x) for c in D["cmpd"] for x in D["ctx"]]
print("passes: %d (+ %d slow x %d pairs) | ~20 s each"
      % (len(pairs), len(slow_interest), len(pairs)), flush=True)

LP, SLOWLP = {}, {}
t0, n_new = time.time(), 0
for i, (c, x) in enumerate(pairs):
    key = (c["n"], x["id"])
    cp = ckpath(*key)
    sp = ckslow(*key)
    if os.path.exists(cp) and (not slow_interest or os.path.exists(sp)):
        LP[key] = np.load(cp)
        SLOWLP[key] = json.load(open(sp)) if os.path.exists(sp) else {}
        print("%d/%d  %s x %s  (from checkpoint)"
              % (i + 1, len(pairs), c["n"], x["line"]), flush=True)
        continue
    p = build(c, x)
    try:
        LP[key] = pass_all(p)
    except torch.cuda.OutOfMemoryError:
        # Run 8 died here with nothing on disk. Now every completed pass is
        # checkpointed, so say exactly what is already saved and what to try.
        # Same reasoning: diagnostics must not mask the real error, so the
        # whole block is best-effort and the OOM is always re-raised.
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        print("\nCUDA OUT OF MEMORY on %s x %s (pass %d of %d)."
              % (c["n"], x["line"], i + 1, len(pairs)))
        print("  %d pass(es) are already checkpointed in %s and will be"
              " reused -- re-running resumes from there." % (len(LP), CKDIR))
        print("  prompt tokens: %d | trim kwarg: %r"
              % (len(tok(p, add_special_tokens=False)["input_ids"]), _KEEP_KW))
        if not _KEEP_KW:
            print("  CAUSE: logits could not be trimmed, so the full"
                  " ~prompt x vocab logit tensor was materialised.")
        print("  Options: load in 8-bit instead of 4-bit; split across both"
              " T4s; or shorten the Source/Mean Global sentences (which"
              " departs from the documented top-1000 format).")
        raise
    np.save(cp, LP[key])
    SLOWLP[key] = {g: pass_one(p, g) for g in slow_interest}
    if slow_interest:
        json.dump(SLOWLP[key], open(sp, "w"))
    n_new += 1
    if n_new == 1 and torch.cuda.is_available():
        # Headroom report. The fix is meant to make the logit tensor
        # negligible; if peak is still close to total, say so now rather
        # than OOMing on pass 14.
        #
        # Wrapped because this branch cannot run on a CPU dry run, so it is
        # the one piece of this cell no test covers. Reporting must never be
        # what kills a screen that is otherwise working.
        try:
            pk = torch.cuda.max_memory_allocated() / 1e9
            tot = torch.cuda.get_device_properties(0).total_memory / 1e9
            print("   peak GPU %.2f / %.2f GB after pass 1 (%.0f%% used)"
                  % (pk, tot, 100 * pk / tot), flush=True)
            if pk / tot > 0.92:
                print("   WARNING: under 8%% headroom; a later pass may OOM."
                      " Checkpoints make a restart cheap.", flush=True)
        except Exception as _e:
            print("   (memory report unavailable: %s)" % _e, flush=True)
    el = time.time() - t0
    print("%d/%d  %s x %s  %.0f s/pass  eta %.0f min"
          % (i + 1, len(pairs), c["n"], x["line"], el / n_new,
             (len(pairs) - i - 1) * el / n_new / 60), flush=True)

np.savez_compressed(OUTF, genes=np.array(FAST_ORDER),
                    **{"%s|%s" % k: v for k, v in LP.items()})
print("saved", OUTF, flush=True)

# -------------------------------------------------------------- statistics
VEH = D["cmpd"][0]["n"]

def effects(c, x):
    """compound minus vehicle, same context -> per-gene effect, robust z, pct.

    Returns None if either pass is missing, so a partial run reports a gap
    instead of raising KeyError inside the verdict and losing the whole
    analysis of the passes that DID complete.
    """
    if (c, x) not in LP or (VEH, x) not in LP:
        return None
    e = LP[(c, x)] - LP[(VEH, x)]
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) * 1.4826
    # A degenerate pair (every gene identical) would divide by zero; nan
    # propagates to z and every comparison is then False, i.e. no hit.
    return e, med, (mad if mad > 0 else float("nan"))

def stat(c, x, g):
    eff = effects(c, x)
    if eff is None:
        return None
    e, med, scale = eff
    if g in GI:
        v = float(e[GI[g]])
    elif g in SLOWLP.get((c, x), {}):
        v = SLOWLP[(c, x)][g] - SLOWLP[(VEH, x)][g]
    else:
        return None
    z = (v - med) / scale
    pct = float((e < v).mean())
    return v, z, pct

CTX = [c["id"] for c in D["ctx"]]
PCT_BAR = 0.99

print("\n" + "=" * 78)
print("GLOBAL OFFSET PER PAIR  (run 4 died of this; the z absorbs it)")
print("=" * 78)
print("%-18s %-8s %9s %9s" % ("compound", "line", "median", "MAD*1.4826"))
for c in [k["n"] for k in D["cmpd"] if k["n"] != VEH]:
    for x in CTX:
        eff = effects(c, x)
        if eff is None:
            print("%-18s %-8s %9s %9s" % (c, x[5:], "-", "(pass missing)"))
            continue
        print("%-18s %-8s %+9.4f %9.4f" % (c, x[5:], eff[1], eff[2]))

def block(title, mapping, bar_is_hit):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print("%-18s %-9s %-8s %8s %7s %7s %s"
          % ("compound", "gene", "line", "effect", "z", "pct", ""))
    n_ok = n_tot = 0
    per = {}
    for c, gs in mapping.items():
        for g in gs:
            res = [stat(c, x, g) for x in CTX]
            if any(r is None for r in res):
                continue
            both = all(r[2] >= PCT_BAR for r in res)
            n_tot += 1
            n_ok += both
            per[(c, g)] = both
            for x, r in zip(CTX, res):
                print("%-18s %-9s %-8s %+8.3f %7.2f %7.3f %s"
                      % (c, g, x[5:], r[0], r[1], r[2],
                         ("BOTH>=%.0f%%" % (PCT_BAR * 100)) if both else ""))
    return n_ok, n_tot, per

hits, tested, _ = block(
    "PRE-REGISTERED  (must clear the %.0fth pct in BOTH lines)" % (PCT_BAR * 100),
    D["canon"], True)
print("  -> %d / %d pre-registered responses" % (hits, tested))

fp, wtot, _ = block(
    "WRONG-PATHWAY CONTROLS  (any pass here voids the column above)",
    D["wrong"], False)
print("  -> %d / %d wrong-pathway genes cleared the bar" % (fp, wtot))

nulls_map = {c["n"]: D["nulls"] for c in D["cmpd"] if c["n"] != VEH}
nf, ntot, _ = block("NEVER-EXPRESSED NULLS  (bar is 1% by construction)",
                    nulls_map, False)
print("  -> %d / %d nulls cleared the bar" % (nf, ntot))

print("\n" + "=" * 78)
print("THE COMMERCIAL QUESTION: are the target antigens measurable AND moved?")
print("=" * 78)
print("%-10s %-18s %-8s %8s %7s %7s" %
      ("antigen", "compound", "line", "effect", "z", "pct"))
best = {}
for g in D["antigen"]:
    rows = []
    for c in [k["n"] for k in D["cmpd"] if k["n"] != VEH]:
        res = [stat(c, x, g) for x in CTX]
        if any(r is None for r in res):
            continue
        if all(r[2] >= PCT_BAR for r in res):
            rows.append((c, res))
    best[g] = rows
    for c, res in rows:
        for x, r in zip(CTX, res):
            print("%-10s %-18s %-8s %+8.3f %7.2f %7.3f"
                  % (g, c, x[5:], r[0], r[1], r[2]))
n_ant = sum(1 for g, r in best.items() if r)
print("  -> %d of %d antigens moved reproducibly by at least one compound"
      % (n_ant, len(D["antigen"])))

print("\n" + "=" * 78)
print("VERDICT")
print("=" * 78)
exp_fp = (1 - PCT_BAR) ** 2
print("per-test false-positive rate at this bar: %.4f (both lines)" % exp_fp)
if tested == 0:
    print("no test ran -- check the records above.")
elif fp or nf:
    print("NOT INTERPRETABLE: %d wrong-pathway and %d null gene(s) cleared the"
          " bar." % (fp, nf))
    print("The readout is firing on genes that cannot respond. Ignore the")
    print("antigen table entirely.")
elif hits == 0:
    print("NEGATIVE, controls clean. The logit readout reaches every gene and")
    print("still finds no pre-registered pharmacology. Combined with run 7")
    print("this is not a measurement problem -- the model does not carry it.")
    print("Rebuild the product on MEASURED data (Tahoe-100M) and use a model")
    print("only to extrapolate beyond what was measured.")
elif hits >= tested * 0.5:
    print("POSITIVE: %d/%d pre-registered, controls clean." % (hits, tested))
    print("The model carries pharmacology reachable by logit readout even where")
    print("generation never names the gene. THIS is the screen to build on.")
else:
    print("PARTIAL: %d/%d pre-registered, controls clean." % (hits, tested))
    print("Real but narrow. Check WHICH classes worked: if one drug class")
    print("carries all the signal, scope the product to it rather than")
    print("claiming a general screener.")
print("\npairs: %d | file: %s" % (len(pairs), OUTF))'''


MD = """# Phanetra - genome-wide logit screen

Run 7 showed the three target antigens (MSLN, IL13RA2, CD276) were named in
**0 of 64 draws**, and run 6 rules out truncation: CALCITRIOL emitted 3,983
up-genes with no CYP24A1 among them. A generation screen cannot measure a gene
the model never emits.

This screen does not need them emitted. One forward pass on `prompt + "+"`
gives the full next-token distribution at that position, so `logP("+GENE")` is
read directly for every gene that is one token after `+` — a gene at rank 5,000
as precisely as the top hit. The whole transcriptome therefore comes free in
the same pass, which is what supplies a **genome-wide null distribution**.

**What this fixes about run 4.** Run 4 used this readout and still failed,
because it contrasted arms (`mean_pos − mean_neu`) and so confounded a
per-compound global offset with gene-specific signal — the offset *was* the
entire compound effect. Here the contrast is compound vs vehicle in the same
context, and the z-score is taken against the genome-wide effect distribution
of that same pair, so an offset that shifts every gene together cancels exactly.
The first output block prints those offsets so you can see them being absorbed.

18 forward passes, ~8 minutes, ~18k genes — against 64 generations, ~10
minutes, 250 genes.

**Read the two control blocks before the pre-registered column.** The bar is
the 99th percentile in *both* cell lines, so the per-test false-positive rate
is 1-in-10,000 by construction.
"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {},
         "source": src.splitlines(keepends=True)}
    if kind == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


if __name__ == "__main__":
    p = payload()
    blob = base64.b64encode(zlib.compress(
        json.dumps(p, separators=(",", ":")).encode(), 9)).decode()
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                      "language": "python"},
                       "language_info": {"name": "python"},
                       "accelerator": "GPU"},
          "cells": [cell(MD, "markdown"), cell(CELL_DEPS), cell(CELL_MODEL),
                    cell(CELL_RUN.replace("__BLOB__", blob))]}
    path = OUT / "phanetra_logit_screen.ipynb"
    path.write_text(json.dumps(nb, indent=1))
    print("written %s (%d KB, blob %d KB)"
          % (path, path.stat().st_size // 1024, len(blob) // 1024))
    print("compounds: %s" % [c["n"] for c in p["cmpd"]])
    print("passes: %d | genes of interest: %d | universe: %d"
          % (len(p["cmpd"]) * len(p["ctx"]), len(p["interest"]), len(p["genes"])))
    if p["absent"]:
        print("NOT SCORABLE:", p["absent"])
