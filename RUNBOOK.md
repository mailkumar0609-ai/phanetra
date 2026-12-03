# Runbook — from here to a validated result, on free GPUs

Every step below has been verified as far as it can be without a GPU.
`python tests/preflight.py` re-runs those checks: 34 assertions covering
imports, CLIs, data integrity, context schemas, notebook validity and a full
mock pipeline. `python tests/simulate_notebook.py` executes the smoke-test
notebook's real code against a stubbed model — 16 assertions on prompt
structure, sampling parameters and parsing.

The only thing neither can test is whether CellGemma accepts the prompt
format. That is what step 1 is for.

---

## MEASURED on a T4 (2026-12-03)

The smoke test **passed** — the prompt format is confirmed correct and the
model returns `+GENE -GENE` as documented. It also returned a number that
invalidates the budget below: **1184 s per generation**, 59x slower than the
20 s this plan assumed. At that rate even 50 compounds x 4 contexts is 66 h.

I first blamed emulated bf16 and switched to fp16. **That was wrong and it
broke the model**: fp16 compute crashes inside `torch.multinomial` with a CUDA
device-side assert. multinomial asserts when its probabilities contain NaN or
inf — Gemma-family models were trained in bf16 and carry activations that
overflow fp16's 65504 range, so logits go to inf and softmax yields NaN. bf16
is required for correctness, emulated or not.

The real cost driver was never the dtype. 1184 s produced roughly 8192 tokens,
i.e. ~6.9 tok/s. **The token cap is the lever**: at the same rate a 512-token
cap is ~74 s and a 256-token cap ~37 s, before any batching.

Three fixes are now in the code, and `notebooks/throughput_tuning.ipynb`
measures each rather than assuming:

1. **bf16 always** — fp16 is not an option for this model, at any speed
2. **Batched generation** (`--batch-size`, default 8). At batch 1 a GPU spends
   most of its time moving weights rather than computing, so throughput scales
   close to linearly until memory runs out. Left padding is set, which is
   mandatory for decoder-only batching.
3. **Token cap — the main lever.** The card's 8192 ranks essentially the whole
   transcriptome and costs ~1184 s. A compound that lifts your antigen into the
   top few hundred residual genes is a strong hit; weaker movers are not what
   you are screening for. The sweep now covers 128 / 256 / 512.

**Run the tuning notebook before the screen.** It prints the best configuration
and the real budget. Until that number exists, every estimate below is fiction.

## The budget problem, and the fix

At 20s per generation, the naive screen is **35 GPU-hours** — more than
Kaggle's ~30/week, and triple a 12-hour session. Two changes bring it inside
one week with room to spare:

**Two-stage screening.** Rank cheaply, then confirm precisely.

| | compounds | contexts | samples | generations | at 20s |
|---|---|---|---|---|---|
| naive | 350 | 9 | 2 | 6,300 | 35.0 h |
| **stage 1** | 350 | 5 | 1 | 1,750 | **9.7 h** |
| **stage 2** | ~55 | 9 | 3 | 1,485 | **8.3 h** |
| total | | | | | **18.0 h** |

Stage 1 is noisy but sufficient to rank. Stage 2 spends the precision only
where it matters. Each stage fits inside one 12-hour Kaggle session.

`--top-from` carries stage 1's winners into stage 2, and `--truth` guarantees
the five validation compounds survive the cut whatever their stage-1 rank.
Without that guarantee you would measure zero recovery and conclude the model
failed, when in fact you never asked it.

---

## Step 1 — smoke test (20 min, Colab free)

Open `notebooks/cellgemma_smoke_test.ipynb`, set Runtime → T4 GPU, run top to
bottom. Record **seconds per generation** from the last cell; every budget
below scales off it.

Pass condition: output is `+GENE -GENE` tokens and the parser extracts
non-zero shifts. Prose instead of gene tokens means the prompt format is
wrong — stop, and check the three `VERIFY` items in `src/backends.py`, most
likely the preamble whitespace.

## Step 2 — fetch the one missing asset

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
import glob
p = snapshot_download('google/cellgemma-e4b', allow_patterns=['decoders/*','*.json'])
print(glob.glob(p + '/decoders/**/mean_delta_global.json', recursive=True))
PY
```

**Do not skip this.** Without `mean_delta_global.json` both arms fall back to
the control sentence, the model predicts a residual against the wrong
baseline, and the run completes with plausible, meaningless numbers. Preflight
flags this: it currently reports 9/9 contexts using the fallback.

Then rebuild contexts with `--mean-delta-global <path>`.

## Step 3 — stage 1 (Kaggle, ~10 h)

Trim contexts to 3 pos + 2 neu first — stage 1 does not need all nine.

```bash
python src/screen.py --contexts out/contexts_stage1.jsonl \
    --compounds data/compounds_priority.csv --target GPNMB \
    --backend cellgemma --four-bit --n-samples 1 \
    --batch-size 16 --out out/stage1.parquet --resume
python src/score.py --raw out/stage1.parquet --out out/ranked1.parquet
```

Re-run the same command after any session drop; `--resume` skips completed work.

## Step 4 — stage 2 (Kaggle, ~8 h)

```bash
python src/screen.py --contexts out/contexts_gpnmb.jsonl \
    --compounds data/compounds_priority.csv --target GPNMB \
    --backend cellgemma --four-bit --n-samples 3 \
    --top-from out/ranked1.parquet --top-n 50 --truth data/truth_gpnmb.csv \
    --out out/stage2.parquet --resume
python src/score.py --raw out/stage2.parquet --out out/ranked_gpnmb.parquet
python src/validate.py --ranked out/ranked_gpnmb.parquet --truth data/truth_gpnmb.csv
```

That last command prints the number the whole project rests on.

---

## Training — only after the diagnosis says to

`validate.py` names the failure mode. Each needs a different fix, and they are
indistinguishable from the headline number. Training before you know which one
you have is how a solo project burns a month and returns to the same score.

| diagnosis | what it means | fix | cost |
|---|---|---|---|
| no failure, enrichment ≥3× | it works | build the product | 0 |
| **RANKING** | model found the hits, your weights buried them | re-weight `score.py` flags | seconds |
| **DISCRIMINATION** | tested duds outrank confirmed hits | re-weight first; almost never the model | seconds |
| **MAGNITUDE** | ranks fine, effect sizes don't track | **train the stage-2 decoder** | hours, free GPU |
| **CONTEXT** | works on one target, fails another | **QLoRA adapter** | days, free GPU |

### If MAGNITUDE — train the ExpressionDecoder

This is the legitimate training target and the only one worth doing early. It
is a small MLP, not the 8B model. Google ships decoders per assay (`tahoe` for
drugs, `k562` for CRISPR); you train your own when your readout differs from
both, which it does if you measure surface protein on your own lines.

Data: run `screen.py` over a slice of **Tahoe-100M** (CC0 — no restrictions,
100M+ cells, 50 cancer lines, 1,100+ drugs), keeping the lines closest to your
indication. A few hundred thousand rows is plenty.

```bash
python scripts/train_decoder.py --data out/decoder_train.parquet \
    --genes out/gene_vocab.json --epochs 10
```

Watch the Spearman against measured effect. If it does not clear 0.4, the
problem was never magnitude — go back to the diagnosis and stop training.

### If CONTEXT — QLoRA, and only then

4-bit QLoRA on a T4 is feasible over a few days of Kaggle quota. Train on the
Tahoe-100M slice matching the failing indication. Do this last: it is the most
expensive option and the one most likely to be solving a problem you created
in scoring.

### What not to train

Continued pretraining of CellGemma itself. It saw over 564 million cell states
and recovers ~49% of achievable signal against 31% for the best published
alternative. You cannot improve that on free hardware, and your error budget
lives almost entirely outside the weights.

### The training asset that is actually yours

Once you have flow cytometry results, build the mapping from *predicted
transcriptional shift* to *measured surface protein*. Hundreds of rows, not
millions. Nobody has that dataset — not Google. It closes the one gap this
whole approach has, and it is the only training here that competitors cannot
replicate.
