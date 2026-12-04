import json, csv, zlib, base64

CTX_KEEP = ["pos__GSM9367324_11A","pos__GSM9367330_1A","pos__GSM9367326_12A",
            "pos__GSM9367327_12B","neu__BCPAP","neu__IHH4"]
rows = [json.loads(l) for l in open('out/contexts_gpnmb.jsonl')]
ctxs = [r for r in rows if r['context'] in CTX_KEEP]
assert len(ctxs) == 6

TRUTH = ["NVP-BHG712","MARIMASTAT","DMH-1","TESAGLITAZAR","TGX-221"]
lib = list(csv.DictReader(open('data/compounds_priority.csv')))
by = {r['compound']: r for r in lib}
picked = [by[t] for t in TRUTH]
seen = set(TRUTH)
for r in lib:
    if len(picked) >= 30: break
    if r['compound'] in seen: continue
    picked.append(r); seen.add(r['compound'])
assert len(picked) == 30

DATA = {
    "ctx": [{"id": r['context'], "arm": r['arm'], "src": r['source'], "mg": r['mean_global']} for r in ctxs],
    "cmpd": [{"n": r['compound'], "c": r['concentration'], "m": r['mechanism']} for r in picked],
    "truth": TRUTH,
}
blob = base64.b64encode(zlib.compress(json.dumps(DATA, separators=(",", ":")).encode(), 9)).decode()

C1 = """# Phanetra - dependencies.
# %pip (magic), NOT !pip: the magic installs into the kernel actually running
# this notebook. Verbose on purpose - a silent pip failure here surfaces much
# later as a confusing "requires bitsandbytes" ImportError from transformers.
%pip install -U "bitsandbytes>=0.46.1" "transformers>=4.46" accelerate

# Verify for real. transformers reports bitsandbytes as merely "unavailable"
# whether it is missing OR installed-but-broken, so check it ourselves.
import importlib, sys, traceback
import torch

print("\\npython", sys.version.split()[0], "| torch", torch.__version__,
      "| cuda", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit(
        "\\nNO GPU ATTACHED - nothing below this will work.\\n"
        "torch reports CUDA unavailable (" + torch.__version__ + ").\\n\\n"
        "Colab:  Runtime -> Change runtime type -> T4 GPU -> Save, then Run all.\\n"
        "Kaggle: Settings -> Accelerator -> GPU T4 x2, and Internet: On.\\n\\n"
        "If Colab refuses with 'Cannot connect to GPU backend', the free quota\\n"
        "is spent. Do NOT pick 'Connect without GPU' - this model cannot run on\\n"
        "CPU in any useful time. Use Kaggle instead (~30 GPU-hours a week).")
print("GPUs:", torch.cuda.device_count(), "|", torch.cuda.get_device_name(0))

HAVE_BNB = False
try:
    bnb_mod = importlib.import_module("bitsandbytes")
    HAVE_BNB = True
    print("bitsandbytes", bnb_mod.__version__, "OK")
except Exception:
    print("\\n--- bitsandbytes import failed, real traceback: ---")
    traceback.print_exc()
    print("---")
    print("If this says a RESTART is needed, or you just upgraded transformers:")
    print("  Runtime -> Restart session, then run this cell again (it will skip")
    print("  the reinstall) and continue. Do NOT use Run all after restarting.")
    print("If there is no wheel for this Python, use the next cell's bf16")
    print("fallback - it needs 2 GPUs (Kaggle 'GPU T4 x2').")

import transformers
print("transformers", transformers.__version__)"""

C2 = '''# Phanetra - load CellGemma (4-bit) and health-check it.
# bf16 compute is MANDATORY: fp16 overflows Gemma activations -> inf -> NaN
# -> CUDA device-side assert in torch.multinomial.
import torch, time

# Cheap check before the heavy import: no GPU means nothing below can work.
if not torch.cuda.is_available():
    raise SystemExit("NO GPU ATTACHED - see the message from the first cell. "
                     "Attach a GPU and run the notebook again.")

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "google/cellgemma-e4b"
print("GPU:", torch.cuda.get_device_name(0),
      "| free GB: %.1f" % (torch.cuda.mem_get_info()[0] / 1e9), flush=True)

try:
    import bitsandbytes          # noqa: F401
    HAVE_BNB = True
except Exception:
    HAVE_BNB = False

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"          # mandatory for batched decoder-only generation
t0 = time.time()

if HAVE_BNB:
    # Preferred: 4-bit on one GPU. ~9.6 GB, fits a single 15 GB T4.
    print("loading 4-bit (bitsandbytes)", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},        # NOT "auto": auto offloads to CPU and bitsandbytes fails
    )
else:
    # Fallback: unquantized bf16 sharded across GPUs. ~15.5 GB of weights, so
    # this needs two cards (Kaggle "GPU T4 x2"); it will OOM on one.
    total = sum(torch.cuda.get_device_properties(i).total_memory
                for i in range(torch.cuda.device_count())) / 1e9
    print("bitsandbytes unavailable -> bf16 fallback | %d GPU(s), %.1f GB total"
          % (torch.cuda.device_count(), total), flush=True)
    assert total > 17, (
        "Need ~17+ GB of VRAM without 4-bit quantization. Fix bitsandbytes, or "
        "switch the accelerator to 'GPU T4 x2' (Kaggle).")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto",
    )
model.eval()
used = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count()))
print("loaded %ds | %.1f GB resident" % (time.time() - t0, used / 1e9), flush=True)

with torch.no_grad():
    probe = tok("Source: GAPDH ACTB\\nTarget: ", return_tensors="pt").to(model.device)
    lg = model(**probe).logits
assert torch.isfinite(lg).all(), "NON-FINITE LOGITS - wrong dtype"
print("health check PASSED | logits [%.1f, %.1f]" % (lg.min(), lg.max()), flush=True)'''

C3 = '''# Phanetra - control panel.
#
# Run 2 gave a null on GPNMB with a readout that works (it recovers a planted
# signal, and it separates the two arms cleanly). GPNMB sat ~15 log-units below
# the model's first-choice gene and never entered the top 10, so the suspicion
# is that we were reading jitter in the far tail where the model holds almost no
# mass on GPNMB.
#
# This run tests that, and two other things, from the same forward passes:
#
#   NULL      genes with no expected effect, matched to GPNMB's tail position.
#             If their lift spread matches GPNMB's, the "signal" is tail noise
#             and the ceiling is a property of the method.
#   HIGHMASS  genes the model clearly represents. CXCL13 in particular is an
#             immune gene and the pos arm is the immune-rich one, so it SHOULD
#             show a large positive lift. If the design cannot detect that, the
#             design is broken rather than the target.
#   TARGETS   the rest of the CAR-T antigen panel, to see which are represented
#             well enough to be worth screening at all.
import os, json, time, gc, zlib, base64, torch

if "model" not in dir() or "tok" not in dir():
    raise SystemExit(
        "The model is not loaded, so this cell has nothing to run against.\\n"
        "The cell above it failed - scroll up and read that error first.\\n"
        "Most often: no GPU attached.")

D = json.loads(zlib.decompress(base64.b64decode("__BLOB__")).decode())

PANEL = [
    ("GPNMB",    "target"),
    ("OR2T1",    "null"), ("KRTAP4-1", "null"), ("TAS2R43", "null"),
    ("DEFB118",  "null"), ("SPRR2G",   "null"),
    ("CXCL13",   "highmass"), ("TFF1", "highmass"),
    ("CYP1B1",   "highmass"), ("CRYAB", "highmass"),
    ("MSLN", "target"), ("ERBB2", "target"), ("CD276", "target"),
    ("CLDN18", "target"), ("DLL3", "target"), ("TACSTD2", "target"),
    ("EGFR", "target"),
]

# If the fast path fails we fall back to one full forward pass per gene, which
# at ~3 s each only finishes in reasonable time for a smaller panel. These are
# the genes that actually decide the question: the target, two matched nulls,
# the immune-gene positive control, and two further targets for triage.
CORE = [("GPNMB", "target"), ("OR2T1", "null"), ("KRTAP4-1", "null"),
        ("CXCL13", "highmass"), ("TFF1", "highmass"),
        ("MSLN", "target"), ("ERBB2", "target")]

PRE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
       "to the perturbation under the stated experimental conditions. "
       "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
       "and you need to predict the residual from that mean to the true final expression.")

def build(pert, src, mg):
    return (PRE + "\\n\\n" + pert + "\\n\\nSource: " + src +
            "\\n\\nMean Global prediction: " + mg + "\\nTarget: ")

def score_slow(prompt, gene):
    """Reference implementation: one full forward pass over prompt + '+GENE'."""
    enc = tok(prompt, return_tensors="pt").to(model.device)
    pid = enc["input_ids"]
    cont = tok("+" + gene, add_special_tokens=False)["input_ids"]
    full = torch.cat([pid, torch.tensor([cont], device=pid.device)], dim=1)
    with torch.no_grad():
        lg = model(full).logits
    n = pid.shape[1]
    return sum(torch.log_softmax(lg[0, n + i - 1].float(), -1)[t].item()
               for i, t in enumerate(cont))

def score_panel(prompt, panel):
    """Same numbers, but the 4k-token prompt is encoded once and reused."""
    enc = tok(prompt, return_tensors="pt").to(model.device)
    pid = enc["input_ids"]; n = pid.shape[1]
    with torch.no_grad():
        out = model(**enc, use_cache=True)
    past = out.past_key_values
    first = torch.log_softmax(out.logits[0, -1].float(), -1)
    if not hasattr(past, "crop"):
        return None                      # caller falls back to score_slow
    res = {}
    for gene, _ in panel:
        cont = tok("+" + gene, add_special_tokens=False)["input_ids"]
        lp = first[cont[0]].item()
        if len(cont) > 1:
            ids = torch.tensor([cont[:-1]], device=pid.device)
            cpos = torch.arange(n, n + len(cont) - 1, device=pid.device)
            with torch.no_grad():
                try:
                    o2 = model(ids, past_key_values=past, use_cache=True,
                               cache_position=cpos)
                except TypeError:
                    o2 = model(ids, past_key_values=past, use_cache=True)
            lg = torch.log_softmax(o2.logits[0].float(), -1)
            for j, t in enumerate(cont[1:]):
                lp += lg[j, t].item()
            past.crop(n)                 # undo this gene before the next one
        res[gene] = lp
    return res

OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
OUT = os.path.join(OUTDIR, "phanetra_controls.jsonl")
print("checkpoint:", OUT, flush=True)

done = set()
if os.path.exists(OUT):
    for ln in open(OUT):
        try:
            r = json.loads(ln); done.add((r["cmpd"], r["ctx"]))
        except Exception:
            pass
print("resuming, already done:", len(done), flush=True)

pairs = [(c, x) for c in D["cmpd"] for x in D["ctx"]]
todo = [p for p in pairs if (p[0]["n"], p[1]["id"]) not in done]
print("total pairs", len(pairs), "todo", len(todo), "| genes per pair", len(PANEL), flush=True)

USE_CACHE = True
t0 = time.time(); fh = open(OUT, "a")
for i, (c, x) in enumerate(todo):
    pert = ("Perturbation: " + c["n"] + " at " + c["c"] +
            ". Mechanism: " + c["m"] + ". Cell line: " + x["id"].split("__")[1] + ".")
    prompt = build(pert, x["src"], x["mg"])

    vals = None
    if USE_CACHE:
        try:
            vals = score_panel(prompt, PANEL)
            if vals is not None and i == 0:
                # Verify the fast path against the reference before the other
                # ~3000 scores rely on it. A mismatch means the cache is
                # returning wrong numbers, which is worse than being slow.
                for g in ("GPNMB", "CXCL13"):
                    ref = score_slow(prompt, g)
                    if abs(ref - vals[g]) >= 1e-3:
                        raise ValueError("cache mismatch %s: %.4f vs %.4f"
                                         % (g, ref, vals[g]))
                print("cache path verified against full forward pass", flush=True)
        except Exception as e:
            print("cache path unusable (%s: %s) -> full passes on the reduced "
                  "panel" % (type(e).__name__, e), flush=True)
            vals = None
        if vals is None:
            USE_CACHE = False
            PANEL = CORE            # keep the slow path finishable
            print("panel reduced to %d decisive genes: %s"
                  % (len(PANEL), ", ".join(g for g, _ in PANEL)), flush=True)
    if vals is None:
        vals = {g: score_slow(prompt, g) for g, _ in PANEL}

    rec = {"cmpd": c["n"], "ctx": x["id"], "arm": x["arm"],
           "logp": {g: round(vals[g], 5) for g, _ in PANEL}}
    fh.write(json.dumps(rec) + "\\n"); fh.flush()
    print("REC " + json.dumps(rec, separators=(",", ":")), flush=True)
    if (i + 1) % 20 == 0 or i == 0:
        el = time.time() - t0
        print("%d/%d  %.1f s/pair  eta %.1f min" % (
            i + 1, len(todo), el / (i + 1),
            (len(todo) - i - 1) * el / (i + 1) / 60), flush=True)
    gc.collect(); torch.cuda.empty_cache()
fh.close()
print("CONTROLS COMPLETE", flush=True)

# ---- summary: lift spread per gene class ----
import statistics as stat
recs = [json.loads(l) for l in open(OUT)]
PANEL = [(g, k) for g, k in PANEL if all(g in r["logp"] for r in recs)]
lifts = {}
for g, _ in PANEL:
    per = {}
    for r in recs:
        per.setdefault(r["cmpd"], {"pos": [], "neu": []})[r["arm"]].append(r["logp"][g])
    vals = [sum(v["pos"]) / len(v["pos"]) - sum(v["neu"]) / len(v["neu"])
            for v in per.values() if v["pos"] and v["neu"]]
    lifts[g] = vals

print("\\n=== CONTROL PANEL ===", flush=True)
print("gene,kind,mean_logp,mean_lift,sd_lift", flush=True)
for g, k in PANEL:
    base = stat.mean([r["logp"][g] for r in recs])
    v = lifts[g]
    print("%s,%s,%.2f,%.3f,%.3f" % (g, k, base, stat.mean(v), stat.pstdev(v)), flush=True)

print("\\n--- read it like this ---", flush=True)
print("If sd_lift for GPNMB is within the range of the null genes, the GPNMB", flush=True)
print("result was tail noise. If CXCL13 shows a large positive mean_lift, the", flush=True)
print("conditional-lift design detects real effects and the problem is which", flush=True)
print("targets the model represents, not the design.", flush=True)
'''

C3 = C3.replace("__BLOB__", blob)

MD_KAGGLE = """# Phanetra — GPNMB CAR-T antigen booster screen

Replication of a published GPNMB-booster result using Google's CellGemma,
scored as a **conditional lift**: the response in immune-rich tumour samples
minus the response in isolated cell lines.

**Before running:** Settings → Accelerator → **GPU T4 x2**, and Settings →
**Internet: On** (needed to download the model).

Expected: `NVP-BHG712` at or near the top; `MARIMASTAT` and `DMH-1` mid;
`TESAGLITAZAR` and `TGX-221` should *not* rank — those are the negatives.

Runtime ≈ 1.9 h. Every generation prints a `REC` line, so results survive
the session dying."""

MD_COLAB = MD_KAGGLE.replace(
    """**Before running:** Settings → Accelerator → **GPU T4 x2**, and Settings →
**Internet: On** (needed to download the model).""",
    """**Before running:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all.

Free-tier GPU quota is a few hours a day and is **not** restored by reconnecting;
if you see "Cannot connect to GPU backend", the allowance is spent — wait, or
run this same file on Kaggle, which allows ~30 GPU-hours a week.""")


def cell(src, kind="code"):
    lines = src.split("\n")
    src_list = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    if kind == "code":
        return {"cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": src_list}
    return {"cell_type": "markdown", "metadata": {}, "source": src_list}

def build(md):
  return {
    "cells": [cell(md, "markdown"), cell(C1), cell(C2), cell(C3)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 4,
  }

for name, md in (("kaggle", MD_KAGGLE), ("colab", MD_COLAB)):
    path = "notebooks/phanetra_gpnmb_%s.ipynb" % name
    open(path, "w").write(json.dumps(build(md), indent=1))
    print("written", path)
