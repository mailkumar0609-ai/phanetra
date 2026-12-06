# Phanetra

*From Greek* phainein *— to bring to light.*

**Which drug classes raise which CAR-T / ADC target antigens, and which of those
associations are specific rather than an artifact of dying cells.**

## The paper

**HDAC inhibition specifically induces NCAM1 across 50 cancer cell lines**
Munna Kumar, 2026. DOI: [10.5281/zenodo.24899445](https://doi.org/10.5281/zenodo.24899445)

90 antigens across 56,827 drug-dose-cell-line conditions from the published
pseudobulk differential-expression tables of Tahoe-100M (CC0). Of 659 raw
mechanism-antigen associations, one survives correction against its own
mechanism class's transcriptional background: HDAC inhibition raises NCAM1
(CD56), median +1.67 log2, in 43 of 50 lines and 13 tumour types, carried by
four structurally independent inhibitors, dose-dependent, and *stronger* where
cells survive — which rules out cytotoxic stress. The largest raw signal in the
dataset (CLDN6 under protein-synthesis inhibitors) is reported as a failure
because it occurs only in dying cells.

The result is transcript-level. Flow cytometry is required before this can be
called a change in surface antigen.

### Reproducing it

| What | Where |
|---|---|
| Manuscript source and PDF | `manuscript/` |
| Figures 1 and 2 | `figures/` |
| Tahoe extraction notebook builder | `scripts/build_tahoe_probe_notebook.py` |
| Mechanism-class map (the analysis) | `scripts/build_mechanism_map_notebook.py` |
| Generated notebooks, as run | `notebooks/tahoe_antigen_extract.ipynb`, `notebooks/tahoe_mechanism_map.ipynb` |
| Integration tests against live Tahoe data | `tests/integration_tahoe.py`, `tests/integration_mechanism.py` |
| Prior-art review | `docs/novelty-check.md` |
| Data licences | `DATA_LICENSES.md` |

The notebooks fetch Tahoe-100M shards directly from HuggingFace; no local copy
of the 88.9 GB dataset is needed. Each shard is downloaded whole and queried
locally — a remote filtered read is ~70x slower, because `gene_name` carries no
row-group statistics.

---

# Earlier work: the CellGemma screen (superseded)

Everything below describes the project's original thesis — using Google's
CellGemma to *predict* antigen-boosting compounds. It is kept because the code
runs and the negative result is informative, but it is **not** the method behind
the paper above. Nine runs across two instruments recovered 1 of 11
pre-registered signals; the approach was abandoned in favour of measured data.




Find small molecules predicted to raise a CAR-T / ADC target antigen on resistant
solid tumour cells — so a lab can pretreat the tumour and make it visible to the
therapy.

Built on **CellGemma** (Google DeepMind, released 2026-12-01; Gemma 4 E4B,
Apache 2.0, ~18 GB VRAM in bf16, 4-bit fits a 16 GB card). The method is the
**dual-context virtual screen** published with the model, where DeepMind and Penn
ran over a million simulations against GPNMB and found compounds that let CAR-T
cells kill previously resistant thyroid cancer lines.

**What this repo is:** that workflow turned into a tool, for any target, with the
safety and consensus filters the published demonstration did not need but a
customer will. GPU is used offline only; the product serves precomputed rows.

---

## Architecture

```
scRNA-seq (.h5ad/.csv)
   └─ cellsentence.py ──► out/contexts.jsonl      ranked gene-symbol sentences,
                                                  split into two arms:
                                                    pos = immune-context-positive
                                                    neu = immune-context-neutral
compound library (.csv)
   └─ screen.py ────────► out/raw_predictions.parquet   GPU step, hours
   └─ score.py ─────────► out/ranked.parquet            CPU, seconds, re-runnable
   └─ store.py ─────────► out/screens.duckdb
   └─ api.py + web/ ────► web UI + plate-map CSV        $20/mo box, no GPU
   └─ validate.py ──────► out/validation.csv            top-k recovery metrics
```

Scoring is deliberately separate from inference: re-weighting the axes for a
customer costs seconds, not another GPU run.

## Run it now (no GPU, mock backend)

```bash
pip install -r requirements.txt
python scripts/make_synthetic.py
python src/cellsentence.py --matrix data/synth_matrix.csv --groups data/synth_groups.csv \
       --out out/contexts.jsonl
python src/screen.py --contexts out/contexts.jsonl --compounds data/compounds.csv \
       --planted data/truth_synth.csv --backend mock
python src/score.py
python src/store.py
python src/validate.py --truth data/truth_synth_eval.csv
uvicorn api:app --app-dir src --reload    # http://127.0.0.1:8000/
```

The mock backend returns deterministic pseudo-predictions. It proves the
plumbing, the scoring and the UI work. **It is not biology** — the 12x
enrichment it reports is measuring that planted truth comes back out, nothing more.

## Verified against the model card

Everything below the model boundary is checked against Google's reference
implementation, not inferred. `tests/test_prompt.py` and
`tests/simulate_notebook.py` assert it and fail if anyone "tidies" it.

Three bugs that comparison caught, each of which fails silently:

1. **`\n\n` before `Target:`** where the card uses a single `\n`. The first
   four sections are separated by blank lines, `Target:` is not. CellGemma was
   trained on that asymmetry.
2. **A regex parser** that read `1.5-fold` as a downregulated gene called
   `FOLD`. The card splits on whitespace and keeps tokens that *start* with
   `+`/`-`.
3. **Wrong expression space.** `mean_delta_global` lives in log1p of
   library-normalised counts. Ranking is invariant to the transform, so
   `Source:` looked fine while `Mean Global prediction:` was quietly
   meaningless. DepMap log2(TPM+1) now converts properly, and the pos arm
   pseudobulks raw counts *before* normalising, as the card specifies.

## Stage 2: the decoder (no training needed)

CellGemma is two stages. Stage 1 emits ranked `+GENE`/`-GENE`; stage 2 turns
ranks into real deltas. Google ships a trained decoder per assay, and `tahoe`
is for small-molecule screens in cancer lines — exactly this use case. It is
**12 KB** and runs on CPU.

`src/decoder.py` is a faithful numpy reimplementation of the card's
`ExpressionDecoder`, verified against Google's actual weights: BatchNorm,
three ReLU layers, and the ELU-like output transform that keeps
`baseline + delta >= 0`. Tested output on a log1p control — GPNMB +0.100,
ERBB2 -0.332 ln-fold, no negative expression.

So the earlier advice stands and gets cheaper: **do not train anything.** The
decoder you need already exists. Train one only if your assay stops matching
`tahoe` — a different normalisation or sequencing technology, per the card.

## The prompt format (implemented)

CellGemma is **not conversational**. It predicts the *residual* from a
dataset-wide mean response, so each prompt carries two ranked gene lists. The
documented structure, implemented in `src/backends.py` and asserted in
`tests/test_prompt.py`:

```
<fixed preamble — do not reword>

Drug name: <name>
Drug SMILES: <canonical smiles>
Concentration: 0.5 uM            <- explicit units required

Source: <control cell's top 1,000 expressed genes, highest first>

Mean Global prediction: <top 1,000 of max(0, control_expr + mean_delta_global)>

Target:                          <- final line, nothing after it
```

wrapped as `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`, tokenized with
`add_special_tokens=False` so `<bos>` isn't doubled. No system prompt and no
`<|think|>` token — both degrade predictions. Output is a ranked list of
residual DEGs, `+GENE -GENE ...`, ordered by magnitude.

Other perturbation types: cytokines are the gene name plus its sentence from
`kg_sentences.json`; knockdowns use `Gene knockdown:` plus that sentence;
combinations stack the blocks. Pass any of these via `{"raw": "<block>"}`.

**Three things still to verify against the model card** (marked `VERIFY` in
`src/backends.py`):

1. exact whitespace inside the fixed preamble — the docs quote it in four
   pieces; joined with single spaces here
2. the `<turn|>` token id on your tokenizer build
3. whether to run stage 2, the **ExpressionDecoder** — a dataset-specific MLP
   (`tahoe` for drugs, `k562` for CRISPR) that converts the `+GENE`/`-GENE`
   ranks into calibrated per-gene deltas. Without it, `parse_response()` derives
   magnitude from rank position, which ranks compounds fine but gives you no
   real log-fold changes. Add it when a customer asks "how much".

Two run-time notes that matter more than they look:

- **Sampling is stochastic** (`do_sample=True`, temperature 0.7, top-k 64,
  top-p 0.95). One generation per compound is a draw, not an estimate.
  `--n-samples 3` averages; this is the cheapest accuracy on the project.
- **`mean_delta_global.json`** ships in `decoders/<dataset>/`. Without it
  `cellsentence.py` falls back to the control sentence and prints a warning.
  Fine for plumbing tests, worthless for real predictions.

Then:

```bash
python src/cellsentence.py --h5ad data/tumour.h5ad \
       --mean-delta-global decoders/tahoe/mean_delta_global.json --out out/contexts.jsonl
python src/screen.py --contexts out/contexts.jsonl --compounds data/chembl_approved.csv \
       --backend cellgemma --four-bit --n-samples 3 --batch-size 64
```

## Running the real model for free

No payment and no credit card needed to confirm the model works:

| | GPU | Session | Quota | Best for |
|---|---|---|---|---|
| **Colab free** | T4 16 GB | drops after a few hours | informal | the smoke test |
| **Kaggle** | T4 x2 / P100 16 GB | 12 h | ~30 GPU-h/week | the first real screen |
| **Google AI Studio** | — | — | — | poking at the model, no pipeline |

4-bit CellGemma is ~5–6 GB on the card, so a 16 GB T4 has headroom.

```
notebooks/cellgemma_smoke_test.ipynb       step 2 -- does the model load and answer?
notebooks/gpnmb_replication_screen.ipynb   step 4 -- does it recover the lab result?
scripts/gpu_smoke_test.py                  the smoke test as a script
```

**The screen is checkpointed and resumable**, which is not optional on free
hardware: a 15-hour run cannot survive a 12-hour Kaggle session or a Colab
disconnect. `screen.py` flushes shards as it goes and `--resume` skips every
pair already done, so a dropped session costs minutes. Each run writes shards
under its own timestamped prefix — restarting the numbering would overwrite the
shards that survived the crash you are resuming from, silently deleting
completed work while reporting success.

**The one trap:** T4 and P100 are pre-Ampere and have **no bfloat16**. Copying
`bf16` from the model card examples gives you a hard error or silent garbage.
Both files detect the GPU and set `float16` compute dtype automatically.

The smoke test passes when the output is `+GENE -GENE` tokens and the parser
extracts non-zero shifts for your targets. Prose instead of gene tokens means
the prompt format is wrong — fix that before anything else. It also times
generation and extrapolates to screen sizes, so you can fit the first real run
inside one free session instead of losing a week's quota halfway through.

## The four scoring axes

| Axis | What it catches | Why a customer cares |
|---|---|---|
| **conditional** | lift in the pos arm minus the neu arm | a compound that works in both arms is usually a generic stressor, not a booster |
| **consensus** | fraction of cell lines where the antigen rose | the published lab result itself varied by line; single-line hits are flukes |
| **safety** | normal-tissue expression, weighted by how bad a hit there is | raising an antigen that is also on heart or lung is a toxicity, not a hit |
| **tcell** | predicted suppression of effector T-cell genes | a booster that kills the CAR-T is useless |

Axes 3 and 4 are the product. Axis 1 is a published method anyone can copy.

## Before you sell anything

1. **Reproduce the published GPNMB result — the truth set is built.**
   `data/truth_gpnmb.csv` holds all five compounds the lab actually tested,
   positives *and* negatives:

   | compound | mechanism | reported result |
   |---|---|---|
   | NVP-BHG712 | EphB4 / VEGFR2 inhibitor | raised GPNMB in all three lines; improved CAR-T killing in two |
   | Marimastat | broad MMP inhibitor | effect confined to B-CPAP |
   | DMH-1 | BMP type I (ALK2/3) inhibitor | effect confined to B-CPAP |
   | Tesaglitazar | PPAR α/γ dual agonist | no discernible effect |
   | TGX-221 | PI3Kβ inhibitor | no discernible effect |

   The two negatives matter as much as the hits. A screener that puts a known
   dud in its top 20 wastes a bench slot every time, and precision@k cannot
   see that — it only counts what you got right. `validate.py` checks for it
   separately (DISCRIMINATION).

   All five are merged into `data/compounds_priority.csv`; without them in the
   library the validation cannot run at all. The experimental lines were
   B-CPAP, IHH-4 and TPC-1 — note these are **papillary**, not anaplastic.
   BCPAP and IHH4 are in DepMap and are the neu arm; TPC-1 is not in DepMap.
2. **Know your ceiling.** The preprint reports the model recovers 49% of the
   recoverable biological signal, against 33% for a population average and 31%
   for the best published broad-coverage model. Best in class, and still about
   half the signal. Sell top-k enrichment — "15,000 compounds down to 20 worth a
   bench slot" — never accuracy.
3. **mRNA is not surface protein.** CellGemma predicts transcriptional shifts.
   CAR-T killing depends on surface density and trafficking. The output is a
   flow-cytometry shortlist. The UI says so on every screen; keep it there.
4. **Research use only.** No clinical or diagnostic framing, ever. That line is
   the difference between a software product and a regulated device.

## Real data sources

| Need | Source |
|---|---|
| pos-arm contexts | CELLxGENE, GEO, HTAN — tumour scRNA-seq with TIL infiltration |
| neu-arm contexts | DepMap / CCLE cell lines |
| compounds | **done** — `data/compounds_priority.csv`, 345 clinical-stage compounds with SMILES |
| normal-tissue risk | **done** — `data/normal_tissue.csv`, 20,151 genes from HPA |
| target bottlenecks | ClinicalTrials.gov active phase 1/2 solid-tumour CAR-T and ADC trials |

That last row replaces customer interviews: the targets companies are spending
millions on are public, and `config/targets.yaml` is already seeded from them.

## Thyroid data (built, for the GPNMB replication)

Both arms exist for the replication target:

**neu arm** — 22 DepMap thyroid lines, 19,193 genes (`data/depmap_matrix.csv`).
A useful check fell out of it: GPNMB sits at 0.4-3.0 TPM across the anaplastic
lines (CAL62, 8505C, BCPAP, BHT101, 8305C) -- effectively undetectable, exactly
the starting condition the published work describes. The replication target is
sound and the ingestion is correct.

**pos arm** — GEO **GSE313389**, human thyroid tumours with tumour-infiltrating
leukocytes. 10 samples in, 7 contexts out (`scripts/build_pos_contexts.py`).

That script enforces the thing that quietly ruins this screen: the pos arm must
be the TUMOUR cell's transcriptome sitting in an immune-rich microenvironment.
Not the immune cells themselves, and not a sorted tumour population with the
immune compartment discarded -- either one is a neu-arm context wearing a pos
label, and the dual-context contrast collapses without erroring. So each sample
is marker-scored, doublets dropped, and a sample is REJECTED when immune
fraction is too low or tumour cells too few. Three of the ten were rejected (2,
7 and 37 tumour cells -- lymph-node samples that are nearly all leukocytes).
Kept samples run 30-47% immune.

Note DepMap is CC BY 4.0 -- attribution only, no share-alike. Safer to
redistribute than ChEMBL or HPA.

## The safety table (built)

`data/normal_tissue.csv` covers 20,151 genes, scored 0-1 on an absolute scale:
0 = undetectable in normal tissue, 1 = high everywhere.

Two things make it more useful than a plain expression lookup:

- **Critical tissues are weighted up.** Heart and brain count 3x, lung 2.5x,
  liver and kidney 2x. A CAR-T that cross-reacts with heart kills the patient;
  one that hits skin is a manageable toxicity. A flat mean across 63 tissues
  calls those equal, which is the mistake that gets a trial halted.
- **RNA fills the IHC gaps.** About 9,000 genes have no HPA antibody data —
  GPNMB and DLL3 among them. Those fall back to HPA RNA consensus, mapped onto
  the *same absolute scale*, not a percentile rank. (A percentile is actively
  wrong here: most genes sit near zero nTPM, so a genuinely restricted target
  like DLL3 lands mid-pack and gets penalised as if it were ubiquitous.)

`worst_critical_tissue` is kept alongside the score, because a mean can hide a
gene that is High in one organ and absent everywhere else.

**Licence:** HPA is CC BY-SA. Keep this file as a local working copy and ship
`scripts/build_data.py` rather than baking the table into a distributed
container.

## Economics

One screen = a few GPU-hours on a rented 24 GB card (~$1–2/hr). Serving is a
DuckDB file on a small VM. A self-hosted container needs no GPU at the customer
end, because the screen is already computed — that is the tier a hospital or a
privacy-sensitive biotech will pay most for.
