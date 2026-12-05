#!/usr/bin/env python3
"""Execute the multi-draw stage-2 run cell on CPU against stubs.

What this proves before any GPU time is spent:

  1. the cell runs end to end -- no NameError, no bad kwarg, no crash in the
     verdict (run 5 and run 6 both reached the GPU with defects this catches);
  2. the prompt contract holds on EVERY generation: turn markers, the three
     documented drug lines with SMILES, add_special_tokens=False;
  3. batched draws are actually requested (num_return_sequences=N), because
     the whole cost argument for N draws depends on one prefill;
  4. a planted canonical signal is recovered and the verdict says POSITIVE;
  5. the wrong-pathway and null control blocks stay CLEAN when nothing is
     planted in them -- the check that run 6 lacked, and the reason its
     antigen numbers were uninterpretable.

Test 2 is the one that matters most. The old harness checked only that the
notebook executed, which is why a four-way-malformed prompt passed it twice.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import zlib

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "phanetra_stage2_draws.ipynb"

# genes planted as a real response, per compound; mirrors CANON exactly
PLANT = {
    "TRETINOIN": {"CYP26A1": 7, "RARB": 6},   # hits in 7 and 6 of 8 draws
    "VORINOSTAT": {"CDKN1A": 7},
    "CALCITRIOL": {"CYP24A1": 7},
}
TEXTS: list = []          # draw index -> generated text


class Enc(dict):
    def to(self, device):
        return self


class StubTok:
    eos_token_id = 1
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "right"
    MARKERS = {"<bos>": 2, "<|turn>": 3, "<turn|>": 106}

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        n = 1 if text in self.MARKERS else 64
        return Enc(input_ids=torch.zeros((1, n), dtype=torch.long))

    def convert_tokens_to_ids(self, t):
        return self.MARKERS.get(t, -1)

    def decode(self, ids, skip_special_tokens=True):
        # generate() returns o[plen:]; row i carries its draw index
        i = int(ids[0]) if len(ids) else 0
        return TEXTS[i] if i < len(TEXTS) else ""


class StubModel:
    """Emits ranked DEG lists with a planted, compound-specific response.

    Nothing is planted for wrong-pathway genes or nulls, so the control blocks
    must come back empty. up_frac is varied per compound on purpose: the point
    of the rank statistic is that a drifting list polarity must NOT by itself
    manufacture a hit.
    """

    device = "cpu"
    prompt = ""

    def __init__(self, filler):
        self.filler = filler
        self.last_kw = {}

    def eval(self):
        return self

    def generate(self, input_ids=None, attention_mask=None,
                 num_return_sequences=1, max_new_tokens=512, **kw):
        self.last_kw = dict(num_return_sequences=num_return_sequences,
                            max_new_tokens=max_new_tokens, **kw)
        m = re.search(r"Drug name: ([^\n]+)", self.prompt)
        cmpd = m.group(1).strip() if m else "?"
        # a different polarity per compound, none of it informative
        up_frac = {"DMSO": 0.30, "TRETINOIN": 1.00,
                   "VORINOSTAT": 0.50, "CALCITRIOL": 0.98}.get(cmpd, 0.5)

        TEXTS.clear()
        for d in range(num_return_sequences):
            planted = [g for g, k in PLANT.get(cmpd, {}).items() if d < k]
            n_tot = 40
            n_up = max(len(planted) + 1, int(n_tot * up_frac))
            # planted genes sit near the top of the up list
            pool = [g for g in self.filler if g not in planted]
            up = planted + pool[d:d + max(n_up - len(planted), 0)]
            down = pool[200 + d:200 + d + (n_tot - n_up)]
            TEXTS.append(" ".join(["+" + g for g in up] +
                                  ["-" + g for g in down]))
        rows = [torch.tensor([i], dtype=torch.long)
                for i in range(num_return_sequences)]
        return torch.stack(rows)


def run():
    nb = json.loads(NB.read_text())
    src = "".join(nb["cells"][-1]["source"])
    blob = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', src).group(1)
    D = json.loads(zlib.decompress(base64.b64decode(blob)).decode())

    tracked = set(D["tracked"])
    filler = [g for g in D["genes"] if g not in tracked][:400]
    assert len(filler) > 300, "not enough filler genes"

    tok, model = StubTok(), StubModel(filler)
    seen_prompts = []

    orig = StubTok.__call__

    def traced(self, text, return_tensors=None, add_special_tokens=True):
        if text not in StubTok.MARKERS:
            model.prompt = text
            seen_prompts.append(text)
            assert text.startswith("<bos><|turn>user\n"), \
                "prompt not wrapped in turn markers"
            assert text.endswith("Target: <turn|>\n<|turn>model\n"), \
                "wrap does not close after 'Target: '"
            assert not add_special_tokens, \
                "add_special_tokens must be False or <bos> doubles"
            assert "\nDrug SMILES: " in text, "no SMILES line"
            assert "\nConcentration: " in text, "no concentration line"
            assert "Perturbation:" not in text, "old free-text line still present"
            assert "Mechanism:" not in text, "undocumented Mechanism: line"
            assert "<|think|>" not in text, "think token must not appear"
        return orig(self, text, return_tensors, add_special_tokens)

    StubTok.__call__ = traced
    buf = io.StringIO()
    cwd = os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as td:
            # never in the repo root: an earlier dry run wrote 180 stub
            # records into it and they looked like real results
            os.chdir(td)
            g = {"__name__": "__main__", "tok": tok, "model": model,
                 "torch": torch}
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, "stage2_draws", "exec"), g)
            except SystemExit as e:
                print(buf.getvalue()[-3000:])
                raise AssertionError("cell exited: %s" % e)
            except Exception:
                print(buf.getvalue()[-3000:])
                raise
    finally:
        StubTok.__call__ = orig
        os.chdir(cwd)

    out = buf.getvalue()
    print(out[-4200:])

    def ck(name, cond, detail=""):
        print("  %s  %s%s" % ("PASS" if cond else "FAIL", name,
                              "  -- " + detail if detail else ""))
        if not cond:
            raise AssertionError(name)

    n_pairs = len(D["cmpd"]) * len(D["ctx"])
    print("\n" + "=" * 72)
    print("ASSERTIONS")
    print("=" * 72)
    ck("every pair generated", len(seen_prompts) >= n_pairs,
       "%d prompts for %d pairs" % (len(seen_prompts), n_pairs))
    ck("draws are batched (one prefill per pair)",
       model.last_kw.get("num_return_sequences") == D["n_draws"],
       "num_return_sequences=%s" % model.last_kw.get("num_return_sequences"))
    ck("cap applied as configured",
       model.last_kw.get("max_new_tokens") == D["cap"],
       "max_new_tokens=%s" % model.last_kw.get("max_new_tokens"))
    ck("sampling per the card",
       model.last_kw.get("do_sample") and model.last_kw.get("temperature") == 0.7
       and model.last_kw.get("top_k") == 64 and model.last_kw.get("top_p") == 0.95)
    ck("stops on eos AND <turn|>",
       106 in (model.last_kw.get("eos_token_id") or []),
       "eos_token_id=%s" % (model.last_kw.get("eos_token_id"),))
    ck("all %d records written" % n_pairs,
       re.search(r"records: (\d+)", out)
       and int(re.search(r"records: (\d+)", out).group(1)) == n_pairs)

    n_tested = int(re.search(r"-> (\d+) hit / (\d+) tested", out).group(2))
    n_hit = int(re.search(r"-> (\d+) hit / (\d+) tested", out).group(1))
    ck("pre-registered tests actually ran", n_tested == 8,
       "%d tests" % n_tested)
    ck("planted canonical signal recovered", n_hit == n_tested,
       "%d/%d" % (n_hit, n_tested))
    ck("wrong-pathway controls clean", "-> 0 false positive(s)" in out)
    ck("never-expressed nulls clean", "-> 0 null hit(s)" in out)
    ck("verdict is POSITIVE", "POSITIVE:" in out)
    ck("nuisance variable reported", "up_frac" in out)
    ck("polarity alone did not create a hit",
       "FALSE POSITIVE" not in out,
       "TRETINOIN ran at up_frac 1.00 and still fired no wrong-pathway gene")

    print("\nmulti-draw notebook executed cleanly and the verdict is sound")


if __name__ == "__main__":
    run()
