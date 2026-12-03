"""Everything that can be checked without a GPU. Run before spending one.

    python tests/preflight.py

Exits non-zero if anything would waste a GPU session.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

results: list[tuple[str, bool, str]] = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")
    return bool(cond)


def section(t):
    print(f"\n{t}\n" + "-" * len(t))


# --------------------------------------------------------------------------
section("1. modules import")
for m in ["backends", "cellsentence", "score", "screen", "store", "validate"]:
    try:
        __import__(m)
        check(f"import {m}", True)
    except Exception as e:
        check(f"import {m}", False, f"{type(e).__name__}: {e}")

section("2. command-line entry points")
for s in ["src/cellsentence.py", "src/screen.py", "src/score.py", "src/store.py",
          "src/validate.py", "scripts/build_data.py", "scripts/build_pos_contexts.py",
          "scripts/train_decoder.py", "scripts/gpu_smoke_test.py"]:
    r = subprocess.run([sys.executable, str(ROOT / s), "--help"],
                       capture_output=True, text=True, timeout=120)
    check(f"{s} --help", r.returncode == 0, r.stderr.strip().splitlines()[-1] if r.returncode else "")

# --------------------------------------------------------------------------
section("3. data integrity")
import pandas as pd

lib = pd.read_csv(ROOT / "data/compounds_priority.csv")
truth = pd.read_csv(ROOT / "data/truth_gpnmb.csv")
check("compound library non-trivial", len(lib) >= 300, f"{len(lib)} compounds")
check("every compound has SMILES", lib.smiles.astype(str).str.len().gt(5).all())
check("concentration carries units",
      lib.concentration.astype(str).str.contains(" ").all(), str(lib.concentration.iloc[0]))
missing = set(truth.compound) - set(lib.compound)
check("ALL truth compounds are in the library", not missing,
      f"missing: {missing}" if missing else f"{len(truth)} present")
check("truth set has negatives too", (truth.measured == 0).any(),
      f"{(truth.measured==0).sum()} negatives, {(truth.measured>0).sum()} positives")

nt = pd.read_csv(ROOT / "data/normal_tissue.csv")
check("safety table is genome-scale", len(nt) > 10000, f"{len(nt)} genes")
check("safety scores in range", nt.risk.between(0, 1).all())

section("4. contexts")
for f in ["out/contexts_gpnmb.jsonl", "out/contexts_pos.jsonl", "out/contexts_neu.jsonl"]:
    p = ROOT / f
    if not p.exists():
        check(f"{f} exists", False); continue
    recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    need = {"context", "cell_line", "arm", "source", "mean_global"}
    check(f"{f} schema", all(need <= set(r) for r in recs), f"{len(recs)} records")
    if f.endswith("gpnmb.jsonl"):
        arms = {r["arm"] for r in recs}
        check("GPNMB screen has BOTH arms", arms == {"pos", "neu"}, str(sorted(arms)))
        lens = [len(r["source"].split()) for r in recs]
        check("source sentences ~1000 genes", all(300 <= n <= 1000 for n in lens),
              f"min {min(lens)} max {max(lens)}")
        fallback = sum(r["source"] == r["mean_global"] for r in recs)
        check("mean_global built from the REAL mean_delta_global", fallback == 0,
              f"{fallback}/{len(recs)} still identical to source"
              if fallback else "all contexts use the tahoe baseline")

section("5. decoder assets")
from decoder import ExpressionDecoder, load_mean_delta, reconstruct
import numpy as np
try:
    dec = ExpressionDecoder.load(ROOT / "assets/tahoe")
    check("tahoe decoder loads", True, f"hidden {dec.hidden_dims}")
    md = load_mean_delta(ROOT / "assets/tahoe/mean_delta_global.json")
    check("mean_delta_global present", len(md) > 10000, f"{len(md)} genes")
    g = ["ACTB", "GPNMB", "ERBB2"]
    ctrl = np.array([8.0, 0.4, 3.0], dtype=np.float32)
    base = np.maximum(0.0, ctrl + np.array([md.get(x, 0.0) for x in g], dtype=np.float32))
    pred, lfc = reconstruct("+GPNMB -ERBB2", g, ctrl, base, dec)
    check("decoder produces calibrated deltas",
          lfc[1] > 0 and lfc[2] < 0 and (pred >= 0).all(),
          f"GPNMB {lfc[1]:+.3f}, ERBB2 {lfc[2]:+.3f} ln-fold")
except Exception as e:
    check("tahoe decoder", False, f"{type(e).__name__}: {e}")

section("6. notebooks")
for nb in ["notebooks/cellgemma_smoke_test.ipynb", "notebooks/gpnmb_replication_screen.ipynb"]:
    p = ROOT / nb
    try:
        d = json.loads(p.read_text())
        code = [c for c in d["cells"] if c["cell_type"] == "code"]
        bad = []
        for i, c in enumerate(code):
            s = c["source"]
            if s.lstrip().startswith("%pip") or "!" in s:
                continue
            try:
                compile(s, "<nb>", "exec")
            except SyntaxError as e:
                bad.append(f"cell {i}: {e}")
        check(f"{nb} valid", not bad, "; ".join(bad) or f"{len(code)} code cells")
    except Exception as e:
        check(f"{nb} valid", False, str(e))

section("7. end-to-end pipeline (mock backend)")
import tempfile
tmp = Path(tempfile.mkdtemp())
cmds = [
    [sys.executable, "src/screen.py", "--contexts", "out/contexts_gpnmb.jsonl",
     "--compounds", "data/compounds_priority.csv", "--target", "GPNMB",
     "--backend", "mock", "--planted", "/tmp/_plant.csv",
     "--out", str(tmp / "raw.parquet")],
    [sys.executable, "src/score.py", "--raw", str(tmp / "raw.parquet"),
     "--out", str(tmp / "ranked.parquet")],
    [sys.executable, "src/validate.py", "--ranked", str(tmp / "ranked.parquet"),
     "--truth", "data/truth_gpnmb.csv", "--out", str(tmp / "val.csv")],
]
Path("/tmp/_plant.csv").write_text(
    "compound,gene,shift\nNVP-BHG712,GPNMB,1.5\nMARIMASTAT,GPNMB,0.9\nDMH-1,GPNMB,0.8\n")
ok = True
for c in cmds:
    r = subprocess.run(c, cwd=ROOT, capture_output=True, text=True, timeout=900)
    step = Path(c[1]).name
    if r.returncode != 0:
        ok = False
        check(f"pipeline: {step}", False, (r.stderr.strip().splitlines() or [""])[-1])
    else:
        check(f"pipeline: {step}", True)
if ok:
    v = pd.read_csv(tmp / "val.csv")
    e = float(v["enrichment@20"].iloc[0])
    check("harness recovers planted hits", e >= 3.0, f"enrichment@20 = {e}x")

section("8. GPU budget")
ctx = sum(1 for _ in (ROOT / "out/contexts_gpnmb.jsonl").open())
for sec in (10, 20, 40):
    h = len(lib) * ctx * 2 * sec / 3600
    print(f"  at {sec:>2}s/generation: {len(lib)} x {ctx} contexts x 2 samples = {h:5.1f} h")
print("  Colab free drops after a few hours; Kaggle gives ~30 GPU-h/week in 12h sessions.")
print("  screen.py checkpoints and --resume works, so a drop costs minutes.")

# --------------------------------------------------------------------------
bad = [r for r in results if not r[1]]
print("\n" + "=" * 70)
print(f"{len(results)-len(bad)}/{len(results)} checks passed")
if bad:
    print("\nFAILURES:")
    for n, _, d in bad:
        print(f"  - {n}: {d}")
    print("\nRESULT: fix these before spending GPU time")
else:
    print("RESULT: everything that can be verified without a GPU is verified.")
    print("The only untested thing is whether CellGemma accepts the prompt format.")
    print("That is exactly what the smoke test exists to answer.")
print("=" * 70)
sys.exit(1 if bad else 0)
