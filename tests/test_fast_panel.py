"""The one-pass panel readout must return exactly what the slow readout returns.

The fast path reads log-probabilities out of a single forward pass on
prompt + "+". That is only valid if the model is causal -- logits at a position
must not depend on tokens that come after it. The stub below enforces that
explicitly: each position's logits are seeded from the prefix up to and
including that position, so if the fast path ever read a position whose value
depended on later tokens, the two paths would disagree and the test would fail.
"""
import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.direct_score import gene_logprob, plan_panel, score_context  # noqa: E402

VOCAB = 64
PLUS = 1
# "+GENE" -> [PLUS, id]  : eligible for the one-pass path
SINGLE = {"AAA": 10, "BBB": 11, "CCC": 12}
# "+GENE" -> [PLUS, id, id] : needs its own pass
MULTI = {"LONGONE": [13, 14]}
# "+GENE" -> [id, id], no leading "+" token : needs its own pass
FUSED = {"WEIRD": [20, 21]}


class Enc(dict):
    """Stands in for transformers' BatchEncoding, which has .to(device)."""

    def to(self, device):
        return self


class StubTok:
    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        if text == "+":
            ids = [PLUS]
        elif text.startswith("+"):
            g = text[1:]
            if g in SINGLE:
                ids = [PLUS, SINGLE[g]]
            elif g in MULTI:
                ids = [PLUS] + MULTI[g]
            elif g in FUSED:
                ids = FUSED[g]
            else:
                raise KeyError(g)
        else:
            # the prompt
            ids = [2, 3, 4, 5, 6]
        if return_tensors == "pt":
            return Enc(input_ids=torch.tensor([ids]))
        return Enc(input_ids=ids)


class Out:
    def __init__(self, logits):
        self.logits = logits


class StubModel:
    """Causal by construction: position p depends only on ids[:p+1]."""

    device = "cpu"

    def __call__(self, input_ids):
        n = input_ids.shape[1]
        rows = []
        for p in range(n):
            prefix = tuple(input_ids[0, : p + 1].tolist())
            g = torch.Generator().manual_seed(hash(prefix) % (2**31))
            rows.append(torch.randn(VOCAB, generator=g))
        return Out(torch.stack(rows).unsqueeze(0))


def test_fast_path_matches_slow_path_exactly():
    tok, model = StubTok(), StubModel()
    prompt = "PROMPT"
    genes = list(SINGLE) + list(MULTI) + list(FUSED)

    plan = plan_panel(tok, genes)
    plus_id, fast, slow = plan
    assert plus_id == PLUS
    assert set(fast) == set(SINGLE), "only single-token genes take the fast path"
    assert set(slow) == set(MULTI) | set(FUSED), "others must fall back"

    got = score_context(model, tok, prompt, plan, torch)
    for g in genes:
        want = gene_logprob(model, tok, prompt, g, torch)
        assert abs(got[g] - want) < 1e-9, (g, got[g], want)


def test_no_plus_token_degrades_to_all_slow():
    class NoPlus(StubTok):
        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            if text == "+":
                # tokenizer has no standalone "+" token
                return Enc(input_ids=[7, 8])
            return super().__call__(text, return_tensors, add_special_tokens)

    plus_id, fast, slow = plan_panel(NoPlus(), list(SINGLE))
    assert plus_id is None and fast == {} and set(slow) == set(SINGLE)


if __name__ == "__main__":
    test_fast_path_matches_slow_path_exactly()
    test_no_plus_token_degrades_to_all_slow()
    print("both tests passed")
