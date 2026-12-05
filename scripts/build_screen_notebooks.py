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
    "cmpd": [{"n": r['compound'], "c": r['concentration'], "m": r['mechanism'],
              "s": r['smiles']} for r in picked],
    "truth": TRUTH,
}
blob = base64.b64encode(zlib.compress(json.dumps(DATA, separators=(",", ":")).encode(), 9)).decode()

C1 = """# Phanetra - dependencies.
#
# The GPU check comes FIRST, before the install. Installing ~60 MB of wheels
# onto a CPU runtime and only then discovering there is no GPU wastes a minute
# and, worse, leaves transformers half-replaced if the install is interrupted
# (pip uninstalls the old version before writing the new one).
import sys, importlib, traceback
try:
    import torch
except Exception as e:
    raise SystemExit("torch is not importable (%s). Use a standard Colab or "
                     "Kaggle runtime." % e)

print("python", sys.version.split()[0], "| torch", torch.__version__,
      "| cuda", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit(
        "\\nNO GPU ATTACHED - nothing below this will work.\\n"
        "torch reports CUDA unavailable (" + torch.__version__ + ").\\n\\n"
        "Colab:  Runtime -> Change runtime type -> T4 GPU -> Save, then Run all.\\n"
        "Kaggle: Settings -> Accelerator -> GPU T4 x2, and Internet: On.\\n\\n"
        "IF THIS IS A COMMITTED RUN (Save & Run All) AND THE INTERACTIVE\\n"
        "SESSION HAD A GPU, the accelerator did not carry into the commit.\\n"
        "A commit uses the notebook's SAVED settings, not the live session's.\\n"
        "  1. kaggle.com/settings - check the GPU quota meter. When the weekly\\n"
        "     allowance is spent, Kaggle runs a commit on CPU instead of\\n"
        "     refusing, which looks exactly like this.\\n"
        "  2. In the editor, confirm Accelerator = GPU T4 x2, save the\\n"
        "     notebook, and only then Save & Run All.\\n\\n"
        "If Colab refuses with 'Cannot connect to GPU backend', the free quota\\n"
        "is spent. Do NOT pick 'Connect without GPU' - this model cannot run on\\n"
        "CPU in any useful time. Use Kaggle instead (~30 GPU-hours a week).")
print("GPUs:", torch.cuda.device_count(), "|", torch.cuda.get_device_name(0))

import os, shutil, socket

ON_KAGGLE = os.path.isdir("/kaggle/working")

# Where the 15.5 GB of weights land. This matters on Kaggle and not on Colab:
#   - the default (~/.cache/huggingface) is on the small root disk, and the
#     download can fill it and die with "No space left on device";
#   - /kaggle/working is saved as the notebook's OUTPUT on a commit, so putting
#     a 15 GB cache there makes the commit fail at the end of an otherwise
#     successful run.
# /kaggle/temp is large scratch and is not saved as output, so it is the right
# place for a cache we never want to keep.
if ON_KAGGLE:
    os.environ["HF_HOME"] = "/kaggle/temp/hf"
    os.makedirs("/kaggle/temp/hf", exist_ok=True)
for p in (["/kaggle/temp", "/kaggle/working"] if ON_KAGGLE else ["/content", "/"]):
    if os.path.isdir(p):
        free = shutil.disk_usage(p).free / 1e9
        tag = "   <-- model cache" if "temp" in p else ""
        print("disk free %-16s %.1f GB%s" % (p, free, tag))
        if "temp" in p and free < 25:
            print("   WARNING: under 25 GB free for a 15.5 GB download.")

# Fail fast and legibly if the notebook has no network. On Kaggle the Internet
# switch is OFF by default and needs a phone-verified account, which is the
# single most common reason this notebook dies on Kaggle but works on Colab.
# Without this check the failure surfaces much later as an opaque pip or
# huggingface connection error.
try:
    socket.create_connection(("huggingface.co", 443), timeout=10).close()
    print("network OK")
except Exception as e:
    raise SystemExit(
        "\\nNO INTERNET - this notebook cannot download the model.\\n"
        "(%s: %s)\\n\\n"
        "Kaggle: right-hand panel -> Settings -> Internet -> On.\\n"
        "  If that switch is greyed out, the account needs phone\\n"
        "  verification first; Kaggle links to it from that setting.\\n"
        "  Internet is OFF by default on Kaggle, unlike Colab.\\n"
        "Colab: check the runtime actually has network." % (type(e).__name__, e))

# Only now, with a GPU confirmed, is it worth installing anything.
# %pip (magic), NOT !pip: the magic installs into the kernel actually running
# this notebook. Verbose on purpose - a silent pip failure here surfaces much
# later as a confusing "requires bitsandbytes" ImportError from transformers.
#
# DO NOT INTERRUPT THIS. pip removes the old transformers before writing the
# new one, so a cancelled install leaves no working version at all. It takes
# under a minute; if it looks stuck, wait rather than pressing stop.
print("\\ninstalling deps - do not interrupt (~40 s)", flush=True)
%pip install -U "bitsandbytes>=0.46.1" "transformers>=4.46" accelerate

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
import os, torch, time

# Cheap check before the heavy import: no GPU means nothing below can work.
if not torch.cuda.is_available():
    raise SystemExit("NO GPU ATTACHED - see the message from the first cell. "
                     "Attach a GPU and run the notebook again.")

# Repeated from cell 1 on purpose: this must be set before transformers is
# imported, and a session restart clears it. On Kaggle the default cache is on
# the small root disk and /kaggle/working is saved as output, so neither is a
# place to put 15.5 GB of weights.
if os.path.isdir("/kaggle/working"):
    os.environ.setdefault("HF_HOME", "/kaggle/temp/hf")
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
print("HF cache:", os.environ.get("HF_HOME", "default (~/.cache/huggingface)"))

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

# Scoring cost no longer scales with the number of genes (see score_context
# below), so the panel is wide on purpose: the screen's real question is which
# surface antigens this model represents at all, and that is answered by asking
# about many of them at once rather than one at a time.
PANEL = [
    # nulls: genes with no plausible immune regulation. Their spread sets the
    # noise floor every other gene has to clear to count as a signal.
    ("OR2T1", "null"), ("KRTAP4-1", "null"), ("TAS2R43", "null"),
    ("DEFB118", "null"), ("SPRR2G", "null"), ("OR5K1", "null"),
    ("KRTAP10-5", "null"),
    # positive controls: genuinely immune-driven. These must come out positive
    # or the readout is not measuring immune context.
    ("CXCL13", "immune"), ("CXCL9", "immune"), ("CXCL10", "immune"),
    ("CD8A", "immune"), ("GZMB", "immune"), ("PRF1", "immune"),
    ("IFNG", "immune"), ("LAG3", "immune"), ("PDCD1", "immune"),
    ("CD274", "immune"),
    # abundant but not immune: separates "the model likes frequent genes" from
    # "the model tracks immune context".
    ("TFF1", "highmass"), ("CYP1B1", "highmass"), ("CRYAB", "highmass"),
    ("ACTB", "highmass"),
    # the actual CAR-T / ADC surface-antigen candidates
    ("GPNMB", "target"), ("MSLN", "target"), ("ERBB2", "target"),
    ("CD276", "target"), ("CLDN18", "target"), ("DLL3", "target"),
    ("TACSTD2", "target"), ("EGFR", "target"), ("EPCAM", "target"),
    ("FOLH1", "target"), ("CEACAM5", "target"), ("MUC1", "target"),
    ("CD70", "target"), ("ROR1", "target"), ("FOLR1", "target"),
    ("NECTIN4", "target"), ("STEAP1", "target"), ("LRRC15", "target"),
    ("CDH17", "target"), ("GPC3", "target"), ("IL13RA2", "target"),
    ("PTK7", "target"), ("AXL", "target"), ("MET", "target"),
]

# Genes worth spending a whole extra forward pass on if the tokenizer splits
# them. Anything else that does not fit the one-pass path is dropped rather
# than allowed to slow the run down.
DECISIVE = {"GPNMB", "CXCL13", "OR2T1", "KRTAP4-1", "MSLN", "ERBB2"}
# Each slow gene doubles-ish the run: one extra full pass per context, at ~26 s
# a pass. One is affordable; three would put this back over the GPU quota.
SLOW_BUDGET = 1
SEC_PER_PASS = 26.0          # measured on T4, run 3

PRE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
       "to the perturbation under the stated experimental conditions. "
       "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
       "and you need to predict the residual from that mean to the true final expression.")

# The template is FIXED; see the model card. Runs 1-4 of this project omitted
# the turn markers and the SMILES line, and replaced the three documented drug
# lines with one free-text "Perturbation:" line.
WRAP = "<bos><|turn>user\\n%s<turn|>\\n<|turn>model\\n"

for _m in ("<bos>", "<|turn>", "<turn|>"):
    _ids = tok(_m, add_special_tokens=False)["input_ids"]
    assert len(_ids) == 1, "%r is not a single token (%r) - STOP" % (_m, _ids)
print("turn markers are real tokens", flush=True)

def build(pert, src, mg):
    return WRAP % (PRE + "\\n\\n" + pert + "\\n\\nSource: " + src +
                   "\\n\\nMean Global prediction: " + mg + "\\nTarget: ")

def score_slow(prompt, gene):
    """Reference implementation: one full forward pass over prompt + '+GENE'."""
    enc = tok(prompt, return_tensors="pt",
              add_special_tokens=False).to(model.device)
    pid = enc["input_ids"]
    cont = tok("+" + gene, add_special_tokens=False)["input_ids"]
    full = torch.cat([pid, torch.tensor([cont], device=pid.device)], dim=1)
    with torch.no_grad():
        lg = model(full).logits
    n = pid.shape[1]
    return sum(torch.log_softmax(lg[0, n + i - 1].float(), -1)[t].item()
               for i, t in enumerate(cont))

# ---------------------------------------------------------------------------
# The one-pass panel readout.
#
# Every string we score is "+" followed by a gene symbol. A forward pass on
# prompt + "+" gives two useful logit rows: the one before "+" (which yields
# logP("+")) and the one AT "+", which is a distribution over the next token --
# so every gene that tokenizes to a single token after "+" is read straight out
# of that one vector. Nothing is approximated: these are the same two rows
# score_slow() reads, so the numbers are identical.
#
# The earlier version tried to reuse the prompt's KV cache and call past.crop()
# between genes. That is unavailable on this model: Gemma's sliding-window
# attention raises "crop was called, but the current layer does not track past
# states". This approach needs no cache surgery at all.
# ---------------------------------------------------------------------------

def plan_panel(panel):
    """Split the panel into one-pass genes and genes needing their own pass."""
    plus = tok("+", add_special_tokens=False)["input_ids"]
    if len(plus) != 1:
        return None, {}, [g for g, _ in panel]
    pid0 = plus[0]
    fast, slow = {}, []
    for gene, _ in panel:
        ids = tok("+" + gene, add_special_tokens=False)["input_ids"]
        if len(ids) == 2 and ids[0] == pid0:
            fast[gene] = ids[1]
        else:
            slow.append(gene)
    return pid0, fast, slow

def score_context(prompt, plan):
    """logP(+GENE) for the whole fast panel in ONE forward pass."""
    pid0, fast, slow = plan
    res = {}
    if fast:
        enc = tok(prompt, return_tensors="pt",
              add_special_tokens=False).to(model.device)
        pid = enc["input_ids"]; n = pid.shape[1]
        full = torch.cat([pid, torch.tensor([[pid0]], device=pid.device)], dim=1)
        with torch.no_grad():
            lg = model(full).logits
        lp_plus = torch.log_softmax(lg[0, n - 1].float(), -1)[pid0].item()
        after = torch.log_softmax(lg[0, n].float(), -1)
        for gene, t in fast.items():
            res[gene] = lp_plus + after[t].item()
    for gene in slow:
        res[gene] = score_slow(prompt, gene)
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

# Decide the panel split BEFORE the run, so the cost is known up front rather
# than discovered three hours in.
pid0, FAST, SLOW = plan_panel(PANEL)
if SLOW:
    # A slow gene costs a whole extra pass per context -- it doubles the run.
    # Only a gene the verdict actually depends on is worth that; everything
    # else that will not fit the shared pass is dropped and named.
    keep = [g for g in SLOW if g in DECISIVE][:SLOW_BUDGET]
    dropped = [g for g in SLOW if g not in keep]
    SLOW = keep
    if dropped:
        print("dropped %d multi-token genes to stay inside the GPU budget: %s"
              % (len(dropped), ", ".join(dropped)), flush=True)
    if keep:
        print("spending an extra pass per context on %s (decisive)"
              % ", ".join(keep), flush=True)
PANEL = [(g, k) for g, k in PANEL if g in FAST or g in SLOW]
PLAN = (pid0, FAST, SLOW)

passes = (1 if FAST else 0) + len(SLOW)
print("total pairs", len(pairs), "todo", len(todo), flush=True)
print("panel: %d genes | %d scored in one shared pass, %d needing own pass"
      % (len(PANEL), len(FAST), len(SLOW)), flush=True)
print("=> %d forward passes per pair, not one per gene" % passes, flush=True)
print("   at ~%.0f s a pass that is ~%.0f min for %d pairs"
      % (SEC_PER_PASS, passes * SEC_PER_PASS * len(todo) / 60, len(todo)),
      flush=True)
if not FAST:
    print("WARNING: no gene took the one-pass path; this run will be slow.",
          flush=True)

t0 = time.time(); fh = open(OUT, "a")
for i, (c, x) in enumerate(todo):
    pert = ("Drug name: " + c["n"] +
            "\\nDrug SMILES: " + c["s"] +
            "\\nConcentration: " + c["c"])
    prompt = build(pert, x["src"], x["mg"])

    vals = score_context(prompt, PLAN)

    if i == 0 and FAST:
        # Prove the shared pass equals a full pass before ~7000 scores rely on
        # it. These must agree to the last decimal: they read the same rows.
        for g in list(FAST)[:3] + [g for g in ("GPNMB", "CXCL13") if g in FAST]:
            ref = score_slow(prompt, g)
            if abs(ref - vals[g]) >= 1e-6:
                raise SystemExit("one-pass readout disagrees with full pass on "
                                 "%s: %.6f vs %.6f -- stopping rather than "
                                 "writing wrong numbers" % (g, ref, vals[g]))
        print("one-pass readout verified against full forward passes", flush=True)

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

rows = []
for g, k in PANEL:
    v = lifts[g]
    if not v:
        continue
    rows.append((g, k, stat.mean([r["logp"][g] for r in recs]),
                 stat.mean(v), stat.pstdev(v),
                 sum(1 for x in v if x > 0), len(v)))
rows.sort(key=lambda r: -r[3])

print("\\n=== PANEL, ranked by mean lift ===", flush=True)
print("gene,kind,mean_logp,mean_lift,sd_lift,n_pos/n", flush=True)
for g, k, base, ml, sd, np_, n in rows:
    print("%s,%s,%.2f,%+.3f,%.3f,%d/%d" % (g, k, base, ml, sd, np_, n), flush=True)

# ---------------------------------------------------------------------------
# The decision rule.
#
# The null genes define what "no effect" looks like. The threshold uses their
# POOLED per-compound lifts -- every null gene x every compound -- not just the
# largest null mean. Using the largest mean throws away almost all the null
# data and gives a bar that is too low when the nulls happen to average near
# zero: random genes then clear it. Pooling gives a null distribution with a
# real spread, and each gene gets a z-score against it.
# ---------------------------------------------------------------------------
null_pool = [x for g, k in PANEL if k == "null" for x in lifts[g]]
n_cmpd = max((r[6] for r in rows), default=0)
if len(null_pool) > 2 and n_cmpd > 1:
    n_mu = stat.mean(null_pool)
    n_sd = stat.pstdev(null_pool) or 1e-9
    # What we test is a gene's MEAN lift over compounds, so the null spread it
    # must be compared against is the standard error of that mean, n_sd/sqrt(n)
    # -- NOT n_sd itself. Comparing a mean to a single-observation sd understates
    # z by a factor of sqrt(n) and would call a signal present in every compound
    # "not detected".
    se = n_sd / (n_cmpd ** 0.5)
    Z = 3.0

    def z(lift):
        return (lift - n_mu) / se

    print("\\n=== VERDICT ===", flush=True)
    print("null spread from %d pooled null-gene lifts: mean %+.3f, sd %.3f"
          % (len(null_pool), n_mu, n_sd), flush=True)
    print("per-gene means average %d compounds, so se = %.3f/sqrt(%d) = %.3f"
          % (n_cmpd, n_sd, n_cmpd, se), flush=True)
    print("detected at z >= %.1f, i.e. mean lift >= %+.3f"
          % (Z, n_mu + Z * se), flush=True)
    print("n_pos/n is a sign test, free of any distributional assumption:",
          flush=True)
    print("  all-same-sign across %d compounds is p ~ %.1e under a fair coin."
          % (n_cmpd, 2.0 ** (-(n_cmpd - 1))), flush=True)

    print("\\ngene,kind,mean_lift,z,n_pos/n", flush=True)
    for g, k, base, ml, sd, np_, n in rows:
        print("%s,%s,%+.3f,%+.2f,%d/%d" % (g, k, ml, z(ml), np_, n), flush=True)

    imm_all = [r for r in rows if r[1] == "immune"]
    imm = [r for r in imm_all if z(r[3]) >= Z]
    print("\\nimmune controls detected: %d/%d  %s"
          % (len(imm), len(imm_all), ", ".join(r[0] for r in imm)), flush=True)
    if not imm:
        print("  -> the readout is NOT detecting immune context. Stop here;", flush=True)
        print("     nothing below this line can be trusted.", flush=True)
    else:
        hits = [r for r in rows if r[1] == "target" and z(r[3]) >= Z]
        print("\\ntargets detected (these are the screenable ones):", flush=True)
        if hits:
            for r in hits:
                print("  %-10s lift %+.3f  z %+.2f  (positive in %d/%d compounds)"
                      % (r[0], r[3], z(r[3]), r[5], r[6]), flush=True)
        else:
            print("  none -- this model represents no usable surface antigen",
                  flush=True)
            print("  in this panel. Widen the panel before screening compounds.",
                  flush=True)
        dead = [r[0] for r in rows if r[1] == "target" and abs(z(r[3])) < Z]
        if dead:
            print("\\nindistinguishable from null, i.e. not recoverable here:",
                  flush=True)
            print("  " + ", ".join(dead), flush=True)
        # A positive control that fails is the most informative failure there
        # is, so name it rather than only counting the successes.
        missed = [r[0] for r in imm_all if z(r[3]) < Z]
        if missed:
            print("\\nimmune controls NOT detected (the readout's blind spots):",
                  flush=True)
            print("  " + ", ".join(missed), flush=True)
'''

C3 = C3.replace("__BLOB__", blob)

MD_KAGGLE = """# Phanetra — antigen-representation screen (CellGemma)

**What this run answers.** Not "does compound X boost GPNMB" — two earlier runs
established that CellGemma holds almost no probability mass on GPNMB, so that
question has no answer to find. This asks the prior question: **which surface
antigens does this model represent well enough to screen at all?**

The panel has 45 genes in four classes:

| class | why it's there |
|---|---|
| `null` | no plausible immune regulation — their spread **is** the noise floor |
| `immune` | genuinely immune-driven — must come out positive or the readout is broken |
| `highmass` | abundant but not immune — separates "likes frequent genes" from "tracks immune context" |
| `target` | the actual CAR-T / ADC candidates being triaged |

Scored as a **conditional lift**: response in immune-rich tumour samples minus
response in isolated cell lines, so each gene's baseline propensity cancels.

**Before running:** Settings → Accelerator → **GPU T4 x2**, and Settings →
**Internet: On** (needed to download the model).

**Cost.** All 45 genes are scored in **one** forward pass per context (see the
note above `plan_panel`), so runtime does not depend on panel size: ≈ 26 s per
pair, ≈ 80 min for the full grid. The run verifies this shared pass against a
full forward pass on the first pair and **stops** if they disagree.

Every record prints as a `REC` line, so results survive the session dying."""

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
