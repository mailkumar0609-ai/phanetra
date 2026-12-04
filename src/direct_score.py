"""Deterministic readout for the antigen-booster screen.

The first screen sampled 256 tokens and asked whether the target gene appeared
in the list. That readout failed for reasons that had nothing to do with the
biology: whether a gene was named tracked how many genes the model happened to
emit on that draw (2% of short outputs vs 34% of outputs truncated at the cap),
and a single sample at temperature 0.7 is close to a coin flip.

This scores the target gene directly instead: teacher-force "+GENE" after the
prompt and read its log-probability. One forward pass, no sampling, no
truncation, no dependence on list length.

The quantity we report is a DIFFERENCE between arms for the same compound and
gene, so the gene's baseline propensity -- which is large and uninteresting --
cancels out:

    lift(compound) = mean_pos logP(+GENE) - mean_neu logP(+GENE)
"""
from __future__ import annotations


def gene_logprob(model, tok, prompt: str, gene: str, torch) -> float:
    """Total log-probability the model assigns to emitting '+GENE' next.

    Teacher-forced: the continuation is appended to the prompt and each of its
    tokens is scored against the position before it.
    """
    enc = tok(prompt, return_tensors="pt").to(model.device)
    pid = enc["input_ids"]
    cont = tok("+" + gene, add_special_tokens=False)["input_ids"]
    cid = torch.tensor([cont], device=pid.device)
    full = torch.cat([pid, cid], dim=1)

    with torch.no_grad():
        logits = model(full).logits

    n_prompt = pid.shape[1]
    total = 0.0
    for i, t in enumerate(cont):
        # logits at position p predict the token at p+1
        step = torch.log_softmax(logits[0, n_prompt + i - 1].float(), dim=-1)
        total += step[t].item()
    return total


def lift(pos_scores, neu_scores):
    """Conditional lift: how much more the immune-rich arm wants this gene."""
    if not pos_scores or not neu_scores:
        return float("nan")
    return sum(pos_scores) / len(pos_scores) - sum(neu_scores) / len(neu_scores)
