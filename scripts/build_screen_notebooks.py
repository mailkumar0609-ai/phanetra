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
print("GPUs:", torch.cuda.device_count(),
      "|", (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"))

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

C3 = '''# Phanetra - GPNMB conditional-lift screen (30 compounds x 6 contexts).
import os, json, time, gc, zlib, base64, torch

D = json.loads(zlib.decompress(base64.b64decode("__BLOB__")).decode())

W = ["GPNMB","MSLN","ERBB2","CD276","CLDN18","DLL3","TACSTD2","EGFR",
     "HLA-A","HLA-B","HLA-C","B2M","TAP1","TAP2","NLRC5","PSMB8","PSMB9",
     "IL2","IFNG","GZMB","PRF1","TNF","IL7R","TCF7","SELL","BCL2"]

# Exact prompt format from the CellGemma model card. CellGemma predicts a
# RESIDUAL from a dataset-wide mean, so both Source: and Mean Global
# prediction: are required. Note the SINGLE newline before "Target:".
PRE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
       "to the perturbation under the stated experimental conditions. "
       "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
       "and you need to predict the residual from that mean to the true final expression.")

def build(pert, src, mg):
    return (PRE + "\\n\\n" + pert + "\\n\\nSource: " + src +
            "\\n\\nMean Global prediction: " + mg + "\\nTarget: ")

def parse(txt):
    # Whitespace split, keep only tokens starting +/-. A regex here invents
    # genes ("1.5-fold" -> FOLD).
    up, dn = [], []
    for t in txt.split():
        if t.startswith("+") and t[1:]: up.append(t[1:].upper())
        elif t.startswith("-") and t[1:]: dn.append(t[1:].upper())
    return up, dn

OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
OUT = os.path.join(OUTDIR, "phanetra_gpnmb.jsonl")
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
print("total pairs", len(pairs), "todo", len(todo), flush=True)

t0 = time.time(); fh = open(OUT, "a")
for i, (c, x) in enumerate(todo):
    pert = ("Perturbation: " + c["n"] + " at " + c["c"] +
            ". Mechanism: " + c["m"] + ". Cell line: " + x["id"].split("__")[1] + ".")
    ids = tok(build(pert, x["src"], x["mg"]), return_tensors="pt").to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=256, do_sample=True,
                           temperature=0.7, top_k=64, top_p=0.95,
                           pad_token_id=tok.eos_token_id)
    txt = tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    up, dn = parse(txt)
    rk = {}
    for j, g in enumerate(up):
        if g in W: rk[g] = j + 1
    for j, g in enumerate(dn):
        if g in W: rk[g] = -(j + 1)
    rec = {"cmpd": c["n"], "ctx": x["id"], "arm": x["arm"],
           "n_up": len(up), "n_dn": len(dn), "rk": rk,
           "up20": up[:20], "dn20": dn[:20]}
    fh.write(json.dumps(rec) + "\\n"); fh.flush()
    # Printed as well as written: notebook output survives the runtime dying,
    # the working directory does not. This is the durable copy.
    print("REC " + json.dumps(rec, separators=(",", ":")), flush=True)
    if (i + 1) % 10 == 0 or i == 0:
        el = time.time() - t0
        print("%d/%d  %.1f s/gen  eta %.1f h" % (
            i + 1, len(todo), el / (i + 1),
            (len(todo) - i - 1) * el / (i + 1) / 3600), flush=True)
    del o, ids; gc.collect(); torch.cuda.empty_cache()
fh.close()
print("SCREEN COMPLETE", flush=True)

recs = [json.loads(l) for l in open(OUT)]
agg = {}
for r in recs:
    agg.setdefault(r["cmpd"], {"pos": [], "neu": []})[r["arm"]].append(r["rk"].get("GPNMB", 0))

def sc(v):
    # signed rank -> bounded score; 0 means GPNMB was not called at all
    return 0.0 if v == 0 else (1.0 - (abs(v) - 1) / 128.0) * (1 if v > 0 else -1)

print("\\n=== GPNMB CONDITIONAL LIFT ===", flush=True)
print("compound,pos,neu,lift,truth", flush=True)
out = []
for k, v in agg.items():
    p = sum(sc(z) for z in v["pos"]) / max(len(v["pos"]), 1)
    n = sum(sc(z) for z in v["neu"]) / max(len(v["neu"]), 1)
    out.append((p - n, k, p, n))
out.sort(reverse=True)
for lift, k, p, n in out:
    print("%s,%.4f,%.4f,%.4f,%s" % (k, p, n, lift, "Y" if k in D["truth"] else ""), flush=True)'''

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
