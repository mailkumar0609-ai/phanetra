#!/usr/bin/env python3
"""Build the stage-2 screen notebook: generate -> rank -> decode -> contrast.

Every earlier screen used stage 1 only, and read it through a keyhole:
logP("+GENE") for a gene of our choosing. CellGemma emits a ranked DEG list and
the shipped ExpressionDecoder turns rank into a calibrated delta. This notebook
uses both stages.

It runs on the CELL-LINE arm only. The immune-rich arm's numeric expression is
not in the repo (sentences only), and the decoder's clamp is non-linear in
control_expression, so a guessed baseline would silently distort every delta.

The primary readout is not the antigen panel. It is a pharmacology sanity
check with compounds whose transcriptional response is textbook:

    vitamin D  (CALCITRIOL, CHOLECALCIFEROL, ERGOCALCIFEROL) -> CYP24A1
    retinoids  (TRETINOIN, ADAPALENE, TAZAROTENE)            -> CYP26A1, RARB
    HDAC inh.  (VORINOSTAT, ROMIDEPSIN)                      -> CDKN1A

If those do not move against vehicle, the model carries no usable pharmacology
in this format and no amount of redesign downstream will help.
"""
from __future__ import annotations

import base64
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

# compounds whose response is textbook, and the genes that must move
CANON = {
    "CALCITRIOL": ["CYP24A1"], "CHOLECALCIFEROL": ["CYP24A1"],
    "ERGOCALCIFEROL": ["CYP24A1"],
    "TRETINOIN": ["CYP26A1", "RARB"], "ADAPALENE": ["CYP26A1", "RARB"],
    "TAZAROTENE": ["CYP26A1", "RARB"],
    "VORINOSTAT": ["CDKN1A"], "ROMIDEPSIN": ["CDKN1A"],
}
REPORT = ["CYP24A1", "CYP26A1", "RARB", "CDKN1A",
          "GPNMB", "ERBB2", "EGFR", "MSLN", "IL13RA2", "TACSTD2", "CD276",
          "TAS2R43", "OR2T1", "KRTAP4-1", "DEFB118", "OR5K1"]

VEHICLE = {"n": "DMSO", "c": "0 uM", "s": "CS(=O)C",
           "m": "DMSO vehicle control, no active compound"}


def smiles_table() -> dict:
    """compound -> SMILES, from our own CSVs.

    The SMILES were on disk all along; the earlier prompt simply dropped them.
    The model card asks for `Drug SMILES:` as its own line, and for a chemical
    perturbation the structure is most of what the model has to go on.
    """
    import glob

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


def payload() -> dict:
    """Everything the notebook needs, so it checks out nothing and needs no auth."""
    md = json.loads((ROOT / "assets/tahoe/mean_delta_global.json").read_text())
    t = pd.read_csv(ROOT / "data/thyroid_expression_log2tpm.csv", index_col=0)
    genes = [g for g in t.columns if g in md]

    ctx = [json.loads(l) for l in open(ROOT / "out/contexts_neu.jsonl")]
    ctx = [c for c in ctx if c["cell_line"] in t.index]

    # baselines: log2(TPM+1) -> log1p(CP10K); float32 is plenty and halves the blob
    base = {c["cell_line"]: np.log1p(np.clip(np.exp2(
        t.loc[c["cell_line"], genes].to_numpy(float)) - 1.0, 0, None) / 100.0
    ).astype(np.float32) for c in ctx}

    cmp_src = re.search(
        r'b64decode\("([A-Za-z0-9+/=]+)"\)',
        "".join(json.load(open(OUT / "phanetra_gpnmb_kaggle.ipynb"))["cells"][-1]["source"]),
    ).group(1)
    D = json.loads(zlib.decompress(base64.b64decode(cmp_src)).decode())

    # attach SMILES; a canonical compound without one would silently gut the
    # very test this notebook exists to run, so that is a hard failure.
    # Scope: vehicle + the canonical compounds only.
    #
    # Raising the cap from 512 to the documented 8192 makes each generation up
    # to 16x longer, and 30 compounds x 2 lines would no longer fit a Kaggle
    # session. The canonical set IS the primary readout (see the module
    # docstring) -- the antigen panel cannot be interpreted until the
    # pharmacology check passes. 9 x 2 = 18 pairs.
    sm = smiles_table()
    cmpd = [dict(VEHICLE)]
    for c in D["cmpd"]:
        if c["n"].upper() not in CANON:
            continue
        c = dict(c)
        c["s"] = sm.get(c["n"].upper(), "")
        cmpd.append(c)
    missing = [c["n"] for c in cmpd if not c["s"]]
    assert not missing, "no SMILES for: %s" % missing
    bad_canon = [k for k in CANON if k not in {c["n"].upper() for c in cmpd}]
    assert not bad_canon, "canonical compounds absent from panel: %s" % bad_canon

    dec_w = base64.b64encode((ROOT / "assets/tahoe/model.safetensors").read_bytes()).decode()
    return {
        "genes": genes,
        "base": {k: base64.b64encode(v.tobytes()).decode() for k, v in base.items()},
        "ctx": [{"id": c["context"], "line": c["cell_line"],
                 "src": c["source"], "mg": c["mean_global"]} for c in ctx],
        "cmpd": cmpd,
        "dec_cfg": json.loads((ROOT / "assets/tahoe/config.json").read_text()),
        "dec_w": dec_w,
        "canon": CANON,
        "report": REPORT,
    }


CELL_DEPS = '''# Phanetra stage 2 - dependencies.
#
# The GPU check comes FIRST: installing onto a CPU runtime and only then
# discovering there is no GPU wastes a minute and, if interrupted, leaves
# transformers uninstalled-but-not-reinstalled.
import sys, importlib, traceback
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
        "On a COMMITTED Kaggle run (Save & Run All) a CPU image also means the\\n"
        "accelerator did not carry into the commit, or the weekly GPU quota is\\n"
        "spent: check kaggle.com/settings, set the accelerator, save, re-commit.")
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
        "Kaggle: Settings -> Internet -> On. If greyed out the account needs\\n"
        "phone verification first; Internet is OFF by default on Kaggle." %
        (type(e).__name__, e))

print("\\ninstalling deps - do not interrupt (~40 s)", flush=True)
%pip install -U "bitsandbytes>=0.46.1" "transformers>=4.46" accelerate safetensors

try:
    import bitsandbytes as _b
    print("bitsandbytes", _b.__version__, "OK")
except Exception:
    print("\\n--- bitsandbytes import failed, real traceback: ---")
    traceback.print_exc()
import transformers
print("transformers", transformers.__version__)'''


CELL_MODEL = '''# Phanetra stage 2 - load CellGemma (4-bit). bf16 compute is MANDATORY:
# fp16 overflows Gemma activations -> inf -> NaN -> CUDA device-side assert.
import os, torch, time
if not torch.cuda.is_available():
    raise SystemExit("NO GPU - see cell 1.")
if os.path.isdir("/kaggle/working"):
    os.environ.setdefault("HF_HOME", "/kaggle/temp/hf")
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
print("HF cache:", os.environ.get("HF_HOME", "default"))

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
MODEL_ID = "google/cellgemma-e4b"
try:
    import bitsandbytes          # noqa: F401
    HAVE_BNB = True
except Exception:
    HAVE_BNB = False

tok = AutoTokenizer.from_pretrained(MODEL_ID)
t0 = time.time()
if HAVE_BNB:
    print("loading 4-bit", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
else:
    total = sum(torch.cuda.get_device_properties(i).total_memory
                for i in range(torch.cuda.device_count())) / 1e9
    assert total > 17, "need 17+ GB without 4-bit, or fix bitsandbytes"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto")
model.eval()
print("loaded %ds | %.1f GB resident" % (
    time.time() - t0,
    sum(torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())) / 1e9), flush=True)
with torch.no_grad():
    lg = model(**tok("Source: GAPDH ACTB\\nTarget: ", return_tensors="pt").to(model.device)).logits
assert torch.isfinite(lg).all(), "NON-FINITE LOGITS - wrong dtype"
print("health check PASSED | logits [%.1f, %.1f]" % (lg.min(), lg.max()), flush=True)'''


CELL_RUN = r'''# Phanetra - STAGE 2 screen: generate -> rank -> decode -> compound vs vehicle.
#
# Stage 1 emits a ranked DEG list. The shipped ExpressionDecoder turns
#   [is_up, rank, len(up), len(down)] + task_one_hot  (+ control expression)
# into a per-gene delta. Rank and list length only exist if the model actually
# emits the list, so earlier screens -- which teacher-forced logP("+GENE") for a
# gene of our choosing -- were reading a quantity this architecture does not
# produce. That is why GPNMB looked null and a bitter-taste receptor outscored
# nine immune genes.
#
# Contrast is compound vs VEHICLE in the SAME context, so the context cancels
# exactly. Run 4's decomposition showed the old between-arm contrast was 56%
# gene identity and 24% a global per-compound offset, with context choice
# carrying 5.5x the compound-level uncertainty.
import os, json, time, gc, zlib, base64, numpy as np, torch

if "model" not in dir() or "tok" not in dir():
    raise SystemExit("Model not loaded - the cell above failed. Scroll up.")

D = json.loads(zlib.decompress(base64.b64decode("__BLOB__")).decode())
GENES = D["genes"]; GIDX = {g: i for i, g in enumerate(GENES)}; KNOWN = set(GENES)
BASE = {k: np.frombuffer(base64.b64decode(v), dtype=np.float32)
        for k, v in D["base"].items()}
print("gene universe %d | contexts %d | compounds %d (incl. vehicle)"
      % (len(GENES), len(D["ctx"]), len(D["cmpd"])), flush=True)

# ---- the shipped decoder, as a faithful numpy reimplementation --------------
BN_EPS, EPS, MAX_EXP = 1e-5, 1e-6, 88.0
TASK = [0.0] * 7 + [1.0]
from safetensors.numpy import load as _sload
W = _sload(base64.b64decode(D["dec_w"])); HID = D["dec_cfg"]["hidden_dims"]

def _mlp(x):
    x = ((x - W["mlp.0.running_mean"]) / np.sqrt(W["mlp.0.running_var"] + BN_EPS)
         ) * W["mlp.0.weight"] + W["mlp.0.bias"]
    i = 1
    for _ in HID:
        x = np.maximum(x @ W["mlp.%d.weight" % i].T + W["mlp.%d.bias" % i], 0.0)
        i += 2
    return x @ W["mlp.%d.weight" % i].T + W["mlp.%d.bias" % i]

def decode(feats, ctrl):
    ctrl = np.asarray(ctrl, np.float32).reshape(-1, 1)
    x = _mlp(np.concatenate([np.asarray(feats, np.float32), ctrl], 1))
    cs = ctrl - np.where(x >= 0, EPS, -EPS)
    neg = cs * (np.exp(np.clip(x / cs, None, MAX_EXP)) - 1.0)
    return (np.where(x > 0, x, neg) + EPS).ravel()

def residual(text, baseline):
    """Ranked DEG text -> per-gene delta. Unnamed genes stay exactly 0."""
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    dn = [t[1:].upper() for t in toks if t.startswith("-")]
    up = [g for g in up if g in KNOWN]; dn = [g for g in dn if g in KNOWN]
    r = np.zeros(len(GENES), np.float32)
    if up or dn:
        feats, ctrl, idx = [], [], []
        for is_up, lst in ((1.0, up), (0.0, dn)):
            for rank, g in enumerate(lst):
                i = GIDX[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(dn))] + TASK)
                ctrl.append(baseline[i]); idx.append(i)
        r[idx] = decode(np.array(feats, np.float32), np.array(ctrl, np.float32))
    return r, len(up), len(dn)

# ---- self-test before spending any GPU time --------------------------------
_b = BASE[D["ctx"][0]["line"]]
_r1, _, _ = residual("+%s +%s" % (GENES[0], GENES[1]), _b)
_r2, _, _ = residual("+%s +%s" % (GENES[1], GENES[0]), _b)
assert _r1[GIDX[GENES[0]]] != _r2[GIDX[GENES[0]]], "decoder ignores rank - STOP"
_u, _ = residual("+%s" % GENES[0], _b)[0], None
_d = residual("-%s" % GENES[0], _b)[0]
assert _u[GIDX[GENES[0]]] > 0 > _d[GIDX[GENES[0]]], "decoder signs wrong - STOP"
print("decoder self-test PASSED (rank matters, signs correct)", flush=True)

PRE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
       "to the perturbation under the stated experimental conditions. "
       "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
       "and you need to predict the residual from that mean to the true final expression.")

# The template is FIXED. Every earlier run in this project deviated from it in
# four ways at once, and got lists that never contained a single -GENE:
#   1. the prompt was never wrapped in the turn markers;
#   2. one free-text "Perturbation:" line replaced the three documented ones,
#      so the model never saw the molecular structure at all;
#   3. greedy decoding, where the card specifies sampling at 0.7;
#   4. a 512-token cap, which truncated 37% of the lists.
# Do not reword the preamble, add a system prompt, or insert a <|think|> token.
WRAP = "<bos><|turn>user\n%s<turn|>\n<|turn>model\n"

def build(c, x):
    pert = ("Drug name: " + c["n"] +
            "\nDrug SMILES: " + c["s"] +
            "\nConcentration: " + c["c"])
    return (PRE + "\n\n" + pert + "\n\nSource: " + x["src"] +
            "\n\nMean Global prediction: " + x["mg"] + "\nTarget: ")

# Fail loudly if the turn markers are not real tokens: wrapping the prompt in
# them as plain text would be worse than not wrapping it at all.
for _m in ("<bos>", "<|turn>", "<turn|>"):
    _ids = tok(_m, add_special_tokens=False)["input_ids"]
    assert len(_ids) == 1, "%r is not a single token (%r) - STOP" % (_m, _ids)
print("turn markers are real tokens", flush=True)

# Stop on BOTH eos and <turn|>, as the card's generate() does. Without the
# <turn|> stop an 8192-token cap is not a cap but a target: the model finishes
# its list, emits the turn marker, and would then ramble to the limit. This is
# the difference between a 90-minute run and one that cannot finish.
EOS = [tok.eos_token_id]
_turn = tok.convert_tokens_to_ids("<turn|>")
if _turn is not None and _turn >= 0:
    EOS.append(_turn)
print("stop ids:", EOS, flush=True)

MAX_NEW = 8192
@torch.no_grad()
def generate(prompt):
    # add_special_tokens=False, or <bos> is added twice.
    enc = tok(WRAP % prompt, return_tensors="pt",
              add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_NEW,
                         do_sample=True, temperature=0.7, top_k=64, top_p=0.95,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id,
                         eos_token_id=EOS)
    new = out[0, enc["input_ids"].shape[1]:]
    hit_cap = int(new.shape[0]) >= MAX_NEW
    return tok.decode(new, skip_special_tokens=True), hit_cap

OUTDIR = next((d for d in ("/kaggle/working", "/content") if os.path.isdir(d)), ".")
OUT = os.path.join(OUTDIR, "phanetra_stage2.jsonl")
done = set()
if os.path.exists(OUT):
    for ln in open(OUT):
        try:
            r = json.loads(ln); done.add((r["cmpd"], r["ctx"]))
        except Exception:
            pass
print("checkpoint:", OUT, "| already done:", len(done), flush=True)

pairs = [(c, x) for c in D["cmpd"] for x in D["ctx"]]
todo = [p for p in pairs if (p[0]["n"], p[1]["id"]) not in done]
print("pairs %d | todo %d" % (len(pairs), len(todo)), flush=True)
print("cap is now %d tokens (was 512), so per-pair time is measured, not"
      " assumed - projection prints after the first pair." % MAX_NEW, flush=True)

fh = open(OUT, "a"); t0 = time.time(); caps = 0
for i, (c, x) in enumerate(todo):
    # Sampling is what the card specifies, so seed per pair: the run stays
    # reproducible and a resumed checkpoint regenerates identically.
    torch.manual_seed(zlib.crc32((c["n"] + "|" + x["id"]).encode()) & 0x7FFFFFFF)
    text, hit = generate(build(c, x))
    r, n_up, n_dn = residual(text, BASE[x["line"]])
    caps += hit
    rec = {"cmpd": c["n"], "ctx": x["id"], "line": x["line"],
           "n_up": n_up, "n_down": n_dn, "hit_cap": hit,
           # Raw generation, kept this time. Its absence is what forced the
           # last diagnostic round: with only counts we could not tell an
           # unnamed gene from an unparseable output.
           "raw": text[:4000],
           "d": {g: round(float(r[GIDX[g]]), 6) for g in D["report"] if g in GIDX}}
    fh.write(json.dumps(rec) + "\n"); fh.flush()
    # The file keeps `raw`; the console line does not, or 62 lists of up to
    # 8192 tokens would bury the run's own progress output.
    print("REC " + json.dumps({k: v for k, v in rec.items() if k != "raw"},
                              separators=(",", ":")), flush=True)
    if i == 0:
        print("--- first generation, verbatim (prompt contract check) ---")
        print(text[:1500])
        print("--- end ---")
        per = time.time() - t0
        print("first pair took %.0f s -> %d pairs ~= %.1f h"
              % (per, len(todo), per * len(todo) / 3600))
        if per * len(todo) > 8 * 3600:
            print("WARNING: projected over 8 h. The checkpoint resumes, so a"
                  " timeout loses nothing, but expect to re-commit.")
        if n_dn == 0:
            print("NOTE: still no -GENE in the first list. If that holds across"
                  " the run, the prompt contract was not the cause.")
        print(flush=True)
    if (i + 1) % 10 == 0 or i == 0:
        el = time.time() - t0
        print("%d/%d  %.1f s/gen  eta %.1f min  truncated so far %d"
              % (i + 1, len(todo), el / (i + 1),
                 (len(todo) - i - 1) * el / (i + 1) / 60, caps), flush=True)
    gc.collect(); torch.cuda.empty_cache()
fh.close()
print("STAGE 2 COMPLETE | truncated %d/%d generations" % (caps, len(todo)), flush=True)

# ---- verdict: does the model carry textbook pharmacology? ------------------
recs = [json.loads(l) for l in open(OUT)]
by = {}
for r in recs:
    by.setdefault(r["ctx"], {})[r["cmpd"]] = r["d"]

VEH = D["cmpd"][0]["n"]   # payload puts the vehicle first; never hardcode it
print("\n=== PHARMACOLOGY SANITY CHECK (compound minus %s, per context) ===" % VEH)
print("compound,context,gene,delta_vs_vehicle")
hits = 0; tests = 0
for ctx, m in by.items():
    if VEH not in m:
        continue
    for cmpd, want in D["canon"].items():
        if cmpd not in m:
            continue
        for g in want:
            if g not in m[cmpd]:
                continue
            e = m[cmpd][g] - m[VEH][g]
            tests += 1; hits += e > 0
            print("%s,%s,%s,%+.6f" % (cmpd, ctx, g, e), flush=True)
print("\ncanonical responses in the right direction: %d/%d" % (hits, tests), flush=True)
if tests and hits <= tests * 0.5:
    print("  -> the model does NOT reproduce textbook drug responses here.", flush=True)
    print("     Nothing downstream of this is worth building. Stop.", flush=True)
else:
    print("\n=== ANTIGEN PANEL (compound minus vehicle, averaged over contexts) ===")
    rows = []
    for g in D["report"]:
        es = [m[c][g] - m[VEH][g] for m in by.values() if VEH in m
              for c in m if c != VEH and g in m[c]]
        if es:
            rows.append((g, float(np.mean(es)), float(np.std(es)),
                         int(sum(1 for e in es if e != 0)), len(es)))
    rows.sort(key=lambda r: -r[1])
    print("gene,mean_effect,sd,n_nonzero/n")
    for g, m_, s_, nz, n in rows:
        print("%s,%+.6f,%.6f,%d/%d" % (g, m_, s_, nz, n), flush=True)'''


def cell(src, kind="code"):
    lines = src.split("\n")
    body = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    if kind == "code":
        return {"cell_type": "code", "execution_count": None,
                "metadata": {}, "outputs": [], "source": body}
    return {"cell_type": "markdown", "metadata": {}, "source": body}


MD = """# Phanetra — stage 2: generate → rank → decode

Every earlier screen used **stage 1 only**, and read it through a keyhole:
`logP("+GENE")` for a gene we chose. CellGemma emits a **ranked DEG list**, and
the shipped `ExpressionDecoder` turns `[is_up, rank, len(up), len(down)]` into a
calibrated per-gene delta. Rank and list length only exist if the model actually
emits the list — which is why GPNMB looked null and a bitter-taste receptor
outscored nine immune genes.

**Primary readout is not the antigen panel.** It is a pharmacology sanity check:

| compounds | gene that must move |
|---|---|
| CALCITRIOL, CHOLECALCIFEROL, ERGOCALCIFEROL | CYP24A1 |
| TRETINOIN, ADAPALENE, TAZAROTENE | CYP26A1, RARB |
| VORINOSTAT, ROMIDEPSIN | CDKN1A |

If those don't move against vehicle, the model carries no usable pharmacology in
this format and nothing downstream is worth building. The notebook says so and
stops.

**Cell-line arm only.** The immune-rich arm's numeric expression isn't in the
repo (gene-name sentences only), and the decoder's output clamp is non-linear in
`control_expression`, so a guessed baseline would silently distort every delta.

**Before running:** Accelerator **GPU T4 x2**, **Internet: On**. ~62 generations
at ~37 s ≈ 40 min. Every record prints as a `REC` line, so results survive the
session dying."""


def main() -> None:
    blob = base64.b64encode(zlib.compress(
        json.dumps(payload(), separators=(",", ":")).encode(), 9)).decode()
    nb = {"cells": [cell(MD, "markdown"), cell(CELL_DEPS), cell(CELL_MODEL),
                    cell(CELL_RUN.replace("__BLOB__", blob))],
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                     # Without this Kaggle can commit the notebook on a CPU
                     # image even when the interactive session had a GPU --
                     # which is exactly what happened to one earlier run
                     # (torch 2.11.0+cpu in the commit, GPU interactively).
                     "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.mkdir(exist_ok=True)
    p = OUT / "phanetra_stage2.ipynb"
    p.write_text(json.dumps(nb, indent=1))
    print("written %s (%.0f KB, blob %.0f KB)" % (p, p.stat().st_size / 1e3, len(blob) / 1e3))


if __name__ == "__main__":
    main()
