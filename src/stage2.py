"""Stage 2: turn CellGemma's DEG list into calibrated expression deltas.

Every screen in this project so far has used stage 1 only, and used it wrong:
it teacher-forced logP("+GENE") for a gene of our choosing. That is not an
output of this architecture. CellGemma emits a RANKED LIST of `+GENE`/`-GENE`,
and the shipped ExpressionDecoder turns

    [is_up, rank_within_its_list, len(up), len(down)] + task_one_hot

into a per-gene delta. Rank and list length only exist if the model actually
emits the list, so a gene the model never names has no rank, no delta, and no
meaningful score -- which is exactly the case for GPNMB. Far-tail token
log-probabilities reflect tokenizer and corpus frequency, not biology, which is
why a bitter-taste receptor outscored nine immune genes in run 4.

This module does the part that was missing.

Baselines
---------
The decoder takes `control_expression` as an input feature, so the delta
depends on it. cellsentence.py states the required scale: log1p of
library-size-normalised counts, "tops out around 8-12".

The repo ships the cell-line arm as log2(TPM+1) (data/thyroid_expression_log2tpm.csv).
`baseline_from_log2tpm` converts it. The immune-rich arm's numeric expression
is NOT in the repo -- only its gene-name sentences -- so stage 2 cannot run on
that arm until the GEO matrix is rebuilt. Do not substitute a guessed baseline:
the decoder's output clamp is non-linear in control_expression, so a wrong
baseline silently distorts every delta.
"""
from __future__ import annotations

import numpy as np

# TPM is per million; counts-per-10k is per ten thousand.
TPM_PER_CP10K = 100.0


def baseline_from_log2tpm(v: np.ndarray) -> np.ndarray:
    """log2(TPM+1) -> log1p(counts per 10k), the scale the decoder expects.

        TPM   = 2**v - 1
        CP10K = TPM / 100
        out   = log1p(CP10K)

    Exact zeros stay zero, which is what an unexpressed gene should be.
    """
    v = np.asarray(v, dtype=np.float64)
    tpm = np.exp2(v) - 1.0
    tpm = np.clip(tpm, 0.0, None)
    return np.log1p(tpm / TPM_PER_CP10K).astype(np.float32)


def check_log1p(x: np.ndarray, label: str = "baseline") -> str:
    """One line describing whether the vector looks like log1p data."""
    mx = float(np.max(x))
    ok = 3.0 <= mx <= 14.0
    return "%s: max %.2f, nonzero %.0f%% -- %s" % (
        label, mx, 100.0 * np.mean(x > 0),
        "looks like log1p" if ok else "DOES NOT look like log1p",
    )


def residual_from_text(text, genes, baseline, decoder, reconstruct):
    """Decode one generation into a per-gene residual vector.

    `reconstruct` is src.decoder.reconstruct, passed in so this module has no
    import cycle and so a notebook can supply its own copy. Using
    ctrl_expr == baseline makes the returned lfc equal the decoded residual,
    which is the quantity we compare between compounds.
    """
    baseline = np.asarray(baseline, dtype=np.float32)
    _, lfc = reconstruct(text, genes, baseline, baseline, decoder)
    return lfc


def effect(residual_compound: np.ndarray, residual_vehicle: np.ndarray) -> np.ndarray:
    """Compound effect within one context: delta(compound) - delta(vehicle).

    Both are decoded against the same baseline and the same context sentence,
    so the context cancels exactly. This is the contrast the variance
    decomposition of run 4 argued for: it removes the gene main effect (56% of
    lift variance) and the context-pairing sensitivity (5.5x the compound-level
    uncertainty), leaving only the drug x gene interaction.
    """
    return np.asarray(residual_compound) - np.asarray(residual_vehicle)


def parse_stats(text: str, known: set) -> dict:
    """What the model actually emitted -- for detecting truncation.

    Run 1 capped generation at 256 tokens and 57% of outputs hit a 127-gene
    cap; whether a gene was named then tracked how long the list happened to
    be, not biology. Every generation must record these so truncation is
    visible instead of silent.
    """
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    down = [t[1:].upper() for t in toks if t.startswith("-")]
    return {
        "n_up": len(up),
        "n_down": len(down),
        "n_up_known": sum(1 for g in up if g in known),
        "n_down_known": sum(1 for g in down if g in known),
        "n_tokens": len(toks),
    }
