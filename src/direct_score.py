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


def plan_panel(tok, genes):
    """Split a panel into genes that can be scored for free and genes that cannot.

    Every gene string we score is "+" followed by the gene symbol. If the
    tokenizer splits "+GENE" into exactly ["+", <one token>], then a single
    forward pass on prompt + "+" scores that gene: the logits at the "+"
    position are a distribution over the next token, so every such gene's
    log-probability is read straight out of that one vector.

    This is exact, not an approximation -- it returns the same number
    gene_logprob() would, by reading the same two logit rows.

    Genes that need two or more tokens after "+" cannot share the pass and are
    returned separately so the caller can score them the slow way.

    Returns (plus_id, fast, slow) where fast maps gene -> token id.
    """
    plus = tok("+", add_special_tokens=False)["input_ids"]
    if len(plus) != 1:
        # No single "+" token: nothing can take the fast path.
        return None, {}, list(genes)
    plus_id = plus[0]

    fast, slow = {}, []
    for g in genes:
        ids = tok("+" + g, add_special_tokens=False)["input_ids"]
        if len(ids) == 2 and ids[0] == plus_id:
            fast[g] = ids[1]
        else:
            slow.append(g)
    return plus_id, fast, slow


def score_context(model, tok, prompt: str, plan, torch) -> dict:
    """logP(+GENE) for a whole panel in ONE forward pass (plus one per slow gene).

    Cost is independent of how many fast genes are in the panel.
    """
    plus_id, fast, slow = plan
    out = {}

    if fast:
        enc = tok(prompt, return_tensors="pt").to(model.device)
        pid = enc["input_ids"]
        full = torch.cat(
            [pid, torch.tensor([[plus_id]], device=pid.device)], dim=1
        )
        with torch.no_grad():
            logits = model(full).logits
        n = pid.shape[1]
        # logits at position p predict the token at p+1
        lp_plus = torch.log_softmax(logits[0, n - 1].float(), dim=-1)[plus_id].item()
        after_plus = torch.log_softmax(logits[0, n].float(), dim=-1)
        for g, t in fast.items():
            out[g] = lp_plus + after_plus[t].item()

    for g in slow:
        out[g] = gene_logprob(model, tok, prompt, g, torch)
    return out


def lift(pos_scores, neu_scores):
    """Conditional lift: how much more the immune-rich arm wants this gene."""
    if not pos_scores or not neu_scores:
        return float("nan")
    return sum(pos_scores) / len(pos_scores) - sum(neu_scores) / len(neu_scores)
