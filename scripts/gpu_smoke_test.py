"""Step 2: prove the real model loads and answers, on a FREE 16 GB GPU.

Runs on Colab (T4) or Kaggle (T4 / P100) with no payment and no credit card.

What it checks, in order -- each failure tells you something different:
  1. GPU present and big enough
  2. model downloads and loads in 4-bit
  3. the documented prompt format is accepted
  4. output actually looks like `+GENE -GENE`, not prose
  5. the parser extracts signed shifts for your target antigens
  6. throughput, so you can size a real screen before wasting a free quota

IMPORTANT ON FREE TIERS:
  T4 and P100 are pre-Ampere and have NO bfloat16. Use float16 as the 4-bit
  compute dtype or you get silent garbage or a hard error. This script sets it
  from the detected GPU -- do not hardcode bf16 from the model card examples.

Usage:
    python gpu_smoke_test.py                 # built-in demo context
    python gpu_smoke_test.py --contexts out/contexts.jsonl --compounds data/compounds.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

MODEL_ID = "google/cellgemma-e4b"

# A tiny stand-in context so the test runs with no repo data at all.
DEMO_GENES = (
    "ACTB GAPDH TMSB4X EEF1A1 FTL FTH1 B2M TPT1 RPL13A RPS18 VIM MT-CO1 "
    "HLA-A HLA-B HLA-C TAP1 PSMB9 KRT18 KRT8 CD74 LGALS1 S100A4 MSLN GPNMB"
)
DEMO_COMPOUNDS = [
    {"name": "Vorinostat", "smiles": "ONC(=O)CCCCCCC(=O)Nc1ccccc1", "concentration": "1 uM"},
    {"name": "Decitabine", "smiles": "NC1=NC(=O)N(C=N1)[C@H]1C[C@H](O)[C@@H](CO)O1",
     "concentration": "0.5 uM"},
    {"name": "Silmitasertib", "smiles": "OC(=O)c1cccc2c1cccc2Nc1ccnc2cc(Cl)ccc12",
     "concentration": "5 uM"},
]
TARGETS = ["GPNMB", "MSLN", "ERBB2", "CD276", "CLDN18", "DLL3", "TACSTD2", "EGFR",
           "HLA-A", "HLA-B", "B2M", "TAP1"]


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        sys.exit(
            "No GPU.\n"
            "  Colab:  Runtime > Change runtime type > T4 GPU\n"
            "  Kaggle: Settings > Accelerator > GPU T4 x2"
        )
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {name}  |  {total:.1f} GB  |  bf16 supported: {bf16}")
    if total < 14:
        print("WARNING: under 14 GB. 4-bit may still fit but expect OOM on long outputs.")
    return torch.float16 if not bf16 else torch.bfloat16


def load_model(compute_dtype, model_id=MODEL_ID):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"\nloading {model_id} in 4-bit (compute dtype {compute_dtype})...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
    )
    model.eval()
    print(f"loaded in {time.time() - t0:.0f}s, "
          f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB allocated")
    return tok, model


def eos_ids(tok):
    ids = [tok.eos_token_id]
    turn = tok.convert_tokens_to_ids("<turn|>")
    if turn is not None and turn >= 0 and turn != tok.unk_token_id:
        ids.append(turn)
    else:
        print("NOTE: '<turn|>' not in the tokenizer vocab -- stopping on EOS only. "
              "Check the model card if outputs run long.")
    return ids


def generate(tok, model, prompt, max_new_tokens=1024, temperature=0.7):
    import torch

    import backends as B

    wrapped = B.CHAT_WRAP.format(prompt=prompt)
    ids = tok(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **ids,
            do_sample=True,
            temperature=temperature,
            top_k=64,
            top_p=0.95,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_ids(tok),
        )
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, time.time() - t0, int(ids["input_ids"].shape[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contexts", help="out/contexts.jsonl from cellsentence.py")
    p.add_argument("--compounds", help="CSV with compound,smiles[,concentration]")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--n-compounds", type=int, default=3)
    a = p.parse_args()

    import backends as B

    dtype = check_gpu()
    tok, model = load_model(dtype, a.model)

    # --- assemble contexts -------------------------------------------------
    if a.contexts and Path(a.contexts).exists():
        ctxs = [json.loads(l) for l in Path(a.contexts).read_text().splitlines() if l.strip()][:2]
        print(f"\nusing {len(ctxs)} contexts from {a.contexts}")
    else:
        ctxs = [{"context": "demo", "arm": "pos", "source": DEMO_GENES, "mean_global": DEMO_GENES}]
        print("\nusing the built-in demo context (no --contexts given)")

    if a.compounds and Path(a.compounds).exists():
        import pandas as pd

        df = pd.read_csv(a.compounds).head(a.n_compounds)
        comps = [
            {"name": r.compound, "smiles": getattr(r, "smiles", ""),
             "concentration": getattr(r, "concentration", "0.5 uM")}
            for r in df.itertuples()
        ]
    else:
        comps = DEMO_COMPOUNDS[: a.n_compounds]

    # --- test 1: one real call --------------------------------------------
    print("\n" + "=" * 70)
    print("TEST 1  one call, raw output")
    print("=" * 70)
    prompt = B.build_prompt(
        B.drug_block(comps[0]["name"], comps[0]["smiles"], comps[0]["concentration"]),
        ctxs[0]["source"], ctxs[0]["mean_global"],
    )
    text, secs, n_in = generate(tok, model, prompt, a.max_new_tokens)
    print(f"prompt tokens: {n_in}   generation: {secs:.1f}s")
    print(f"\nraw output (first 400 chars):\n{text[:400]}\n")

    looks_right = text.count("+") + text.count("-") >= 5
    print(f"CHECK output looks like +GENE/-GENE: {'PASS' if looks_right else 'FAIL'}")
    if not looks_right:
        print("  -> prose instead of gene tokens usually means the prompt format is off.\n"
              "     Re-check the preamble wording and section order against the model card.")

    parsed = B.parse_response(text, TARGETS)
    nonzero = {g: v for g, v in parsed.items() if v != 0}
    print(f"CHECK parser found {len(nonzero)}/{len(TARGETS)} readout genes: "
          f"{'PASS' if nonzero else 'FAIL'}")
    for g, v in sorted(nonzero.items(), key=lambda x: -abs(x[1]))[:8]:
        print(f"    {g:<10} {v:+.4f}")

    # --- test 2: throughput, to size the real screen -----------------------
    print("\n" + "=" * 70)
    print("TEST 2  throughput")
    print("=" * 70)
    times = [secs]
    for c in comps[1:]:
        pr = B.build_prompt(
            B.drug_block(c["name"], c["smiles"], c["concentration"]),
            ctxs[0]["source"], ctxs[0]["mean_global"],
        )
        _, s, _ = generate(tok, model, pr, a.max_new_tokens)
        times.append(s)
        print(f"  {c['name']:<16} {s:.1f}s")

    per_call = sum(times) / len(times)
    print(f"\nmean {per_call:.1f}s per generation")
    for n_comp, n_ctx, n_s in [(100, 4, 2), (500, 4, 2), (2000, 4, 2)]:
        hrs = per_call * n_comp * n_ctx * n_s / 3600
        print(f"  {n_comp:>5} compounds x {n_ctx} contexts x {n_s} samples = {hrs:6.1f} h")
    print(
        "\nFree-quota reality: Colab free sessions drop after a few hours and Kaggle\n"
        "gives ~30 GPU-hours a week. Size the first real screen to fit INSIDE one\n"
        "session, and checkpoint to disk between batches."
    )

    print("\n" + "=" * 70)
    print("PASS" if (looks_right and nonzero) else "FAIL -- fix the prompt before step 3")
    print("=" * 70)


if __name__ == "__main__":
    main()
