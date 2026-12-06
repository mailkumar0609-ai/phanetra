#!/usr/bin/env python3
"""Execute the genome-wide logit screen on CPU against stubs.

Proves, before any GPU time:
  1. the cell runs end to end, verdict included;
  2. the prompt contract holds on EVERY pass;
  3. a planted canonical signal is recovered at the 99th-percentile bar;
  4. the controls stay clean when nothing is planted in them;
  5. THE KEY PROPERTY -- a per-compound GLOBAL OFFSET of +5 log-units on every
     gene produces NO hits. That offset is exactly what killed run 4, where
     the compound main effect was the offset and a bitter taste receptor beat
     nine immune genes. If the z absorbs it, the instrument is sound.

Run with --mutate to plant run 4's artifact and confirm the verdict refuses it.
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

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "phanetra_logit_screen.ipynb"

PLANT = {                      # compound -> {gene: log-unit bump}
    "CALCITRIOL": {"CYP24A1": 4.0},
    "CHOLECALCIFEROL": {"CYP24A1": 4.0},
    "ERGOCALCIFEROL": {"CYP24A1": 4.0},
    "TRETINOIN": {"CYP26A1": 4.0, "RARB": 3.5},
    "ADAPALENE": {"CYP26A1": 4.0, "RARB": 3.5},
    "TAZAROTENE": {"CYP26A1": 4.0, "RARB": 3.5},
    "VORINOSTAT": {"CDKN1A": 4.0},
    "ROMIDEPSIN": {"CDKN1A": 4.0},
}
# every non-vehicle compound also gets a large global offset on EVERY gene.
# Nothing gene-specific; run 4 mistook exactly this for signal.
GLOBAL_OFFSET = 5.0
PROMPT_TOKENS = 2000          # realistic: two 1,000-gene sentences
# --notrim makes the stub ignore logits_to_keep, as a forward taking **kwargs
# would. That exercises the absolute-position indexing fallback, which is the
# branch a real transformers rename would route us into.
NOTRIM = "--notrim" in sys.argv
if NOTRIM:
    PROMPT_TOKENS = 200       # full tensor returned; keep CPU cost sane
RESUME = "--resume" in sys.argv
MUTATE = "--mutate" in sys.argv
if MUTATE:
    # run 4's artifact: a null gene riding the offset to the top
    PLANT = {c: {"TAS2R43": 6.0} for c in PLANT}


class Enc(dict):
    def to(self, device):
        return self


class StubTok:
    MARKERS = {"<bos>": 2, "<|turn>": 3, "<turn|>": 106}
    PLUS = 7

    def __init__(self):
        self.ids, self.nxt = {}, 1000

    def gene_id(self, g):
        if g not in self.ids:
            self.ids[g] = self.nxt
            self.nxt += 1
        return self.ids[g]

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        if text in self.MARKERS:
            ids = [self.MARKERS[text]]
        elif text == "+":
            ids = [self.PLUS]
        elif text.startswith("+") and len(text) > 1:
            g = text[1:]
            # a few genes are deliberately multi-token, to exercise slow path
            ids = ([self.PLUS, self.gene_id(g)] +
                   ([self.gene_id(g + "#2")] if g.endswith("1") and
                    len(g) > 6 else []))
        else:
            # A REALISTIC prompt length. The real prompt is two 1,000-gene
            # sentences, ~2,000 tokens. The index arithmetic in pass_all
            # (row n-1 vs row n, and -2 vs -1 when trimmed) is only
            # meaningfully exercised when the prompt is much longer than the
            # number of rows kept; a 6-token stub prompt hid that entirely.
            h = zlib.crc32(text.encode())
            ids = ([2, 3] + [11 + (h >> (4 * i)) % 50 for i in range(4)]
                   + [17] * (PROMPT_TOKENS - 6))
        if return_tensors == "pt":
            return Enc(input_ids=torch.tensor([ids], dtype=torch.long))
        return Enc(input_ids=ids)


class Logits:
    def __init__(self, t):
        self.logits = t


class StubModel:
    device = "cpu"
    prompt = ""

    def __init__(self, tok, vocab):
        self.tok, self.vocab = tok, vocab

    def eval(self):
        return self

    kept = []          # records the logits_to_keep values actually requested

    def __call__(self, input_ids, logits_to_keep=None):
        # Mirrors transformers: only the last k rows come back. The screen
        # then has to index from the END, which is what this exercises.
        L = input_ids.shape[1]
        if logits_to_keep:
            StubModel.kept.append(int(logits_to_keep))
        rows = L if (NOTRIM or not logits_to_keep) else int(logits_to_keep)

        # Where each bump belongs, in ABSOLUTE positions, as in a real model:
        # row p predicts the token at p+1. The continuation appended to the
        # prompt is klen tokens long, so the row predicting "+" is
        # L-klen-1, and the row predicting continuation token i is
        # L-klen-1+i. pass_all appends just "+" (klen=1) and reads the gene
        # from the row after it; pass_one appends "+GENE" (klen=2 or 3).
        # Both paths therefore expect the gene at absolute row L-klen.
        klen = max(L - PROMPT_TOKENS, 1)
        off = L - rows                      # absolute -> index in the tensor
        i_plus = L - klen - 1 - off
        def i_tok(j):
            return L - klen - 1 + j - off

        m = re.search(r"Drug name: ([^\n]+)", self.prompt)
        c = m.group(1).strip() if m else "?"
        src = re.search(r"Source: ([^\n]+)", self.prompt)
        ctx = src.group(1)[:80] if src else ""

        # Gene propensities are a property of the CONTEXT, not the compound --
        # large, uninteresting, and identical between a compound and its
        # vehicle, so the paired subtraction cancels them. That is the whole
        # reason the screen contrasts within a context.
        gb = torch.Generator().manual_seed(zlib.crc32(ctx.encode()) & 0x7FFFFFFF)
        lg = torch.randn((1, rows, self.vocab), generator=gb) * 2.0

        # Small per-pair jitter, so the effect distribution has a real spread
        # and MAD is non-zero.
        gj = torch.Generator().manual_seed(
            zlib.crc32(self.prompt.encode()) & 0x7FFFFFFF)
        lg += torch.randn((1, rows, self.vocab), generator=gj) * 0.1

        # ROW IDENTITY MATTERS, as it does in a real model. The row that
        # predicts "+" is NOT the row that follows it, so the planted signal
        # lives ONLY in the final row and the "+" mass ONLY in the one before.
        # If pass_all read the wrong row, the planted genes would be missed --
        # which is how the planted-signal assertion doubles as a test of the
        # -2/-1 vs n-1/n index arithmetic.
        lg[0, i_plus, self.tok.PLUS] += 3.0
        if c != "DMSO":
            # Run 4's artifact, planted deliberately: a per-compound global
            # shift carried on the "+" token, which lands on EVERY gene's
            # score as a constant (logP('+g') = logP('+') + logP(g|'+')).
            # Median-centring must absorb it, or the instrument is unsound.
            lg[0, i_plus, self.tok.PLUS] += GLOBAL_OFFSET
            for gene, bump in PLANT.get(c, {}).items():
                for j, suf in enumerate(("", "#2"), start=1):
                    k = gene + suf
                    if k in self.tok.ids and 0 <= i_tok(j) < rows:
                        lg[0, i_tok(j), self.tok.ids[k]] += bump
        return Logits(lg)


def run():
    nb = json.loads(NB.read_text())
    src = "".join(nb["cells"][-1]["source"])
    blob = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', src).group(1)
    D = json.loads(zlib.decompress(base64.b64decode(blob)).decode())

    tok = StubTok()
    for gg in D["genes"]:                 # assign ids up front
        tok.gene_id(gg)
        if gg.endswith("1") and len(gg) > 6:
            tok.gene_id(gg + "#2")
    model = StubModel(tok, tok.nxt + 10)

    seen = []
    orig = StubTok.__call__

    def traced(self, text, return_tensors=None, add_special_tokens=True):
        if text not in StubTok.MARKERS and not text.startswith("+"):
            model.prompt = text
            seen.append(text)
            assert text.startswith("<bos><|turn>user\n"), "not wrapped"
            assert text.endswith("Target: <turn|>\n<|turn>model\n"), \
                "wrap does not close after 'Target: '"
            assert not add_special_tokens, "add_special_tokens must be False"
            assert "\nDrug SMILES: " in text, "no SMILES line"
            assert "Perturbation:" not in text, "old free-text line present"
        return orig(self, text, return_tensors, add_special_tokens)

    StubTok.__call__ = traced
    buf, cwd = io.StringIO(), os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            # RESUME runs the cell twice in the same directory. The second
            # pass must load every checkpoint and reach an identical verdict:
            # run 8 lost all 18 passes to one OOM because nothing reached
            # disk until the loop finished, so the resume path is new code
            # and has never executed.
            n_exec = 2 if RESUME else 1
            for attempt in range(n_exec):
                buf2 = io.StringIO()
                g = {"__name__": "__main__", "tok": tok, "model": model,
                     "torch": torch, "np": np}
                try:
                    with contextlib.redirect_stdout(buf2):
                        exec(compile(src, "logit_screen", "exec"), g)
                except SystemExit as e:
                    print(buf2.getvalue()[-3000:])
                    raise AssertionError("cell exited: %s" % e)
                except Exception:
                    print(buf2.getvalue()[-3000:])
                    raise
                if attempt == 0:
                    first = buf2.getvalue()
                buf = buf2
            if RESUME:
                a = re.search(r"-> (\d+) / (\d+) pre-registered", first)
                b = re.search(r"-> (\d+) / (\d+) pre-registered", buf.getvalue())
                assert a and b, "no pre-registered line in one of the runs"
                assert a.groups() == b.groups(), (
                    "resume changed the verdict: %s vs %s"
                    % (a.groups(), b.groups()))
                assert "(from checkpoint)" in buf.getvalue(), \
                    "second run did not load any checkpoint"
                n_ck = buf.getvalue().count("(from checkpoint)")
                assert n_ck == len(D["cmpd"]) * len(D["ctx"]), (
                    "only %d of %d pairs resumed from checkpoint"
                    % (n_ck, len(D["cmpd"]) * len(D["ctx"])))
    finally:
        StubTok.__call__ = orig
        os.chdir(cwd)

    out = buf.getvalue()
    print(out[-4500:])

    def ck(name, cond, detail=""):
        print("  %s  %s%s" % ("PASS" if cond else "FAIL", name,
                              "  -- " + detail if detail else ""))
        if not cond:
            raise AssertionError(name)

    n_pairs = len(D["cmpd"]) * len(D["ctx"])
    pre = re.search(r"-> (\d+) / (\d+) pre-registered", out)
    wrong = re.search(r"-> (\d+) / (\d+) wrong-pathway", out)
    null = re.search(r"-> (\d+) / (\d+) nulls", out)

    print("\n" + "=" * 70)
    print("ASSERTIONS" + ("  (MUTATION RUN)" if MUTATE else ""))
    print("=" * 70)
    ck("every pair scored", len(seen) >= n_pairs,
       "%d prompts / %d pairs" % (len(seen), n_pairs))
    ck("global offsets printed", "GLOBAL OFFSET PER PAIR" in out)
    ck("pre-registered block ran", pre is not None)
    ck("control blocks ran", wrong is not None and null is not None)

    if MUTATE:
        ck("planted artifact caught as a null hit", int(null.group(1)) > 0,
           "%s/%s nulls cleared the bar" % null.groups())
        ck("verdict refuses the run", "NOT INTERPRETABLE" in out)
        print("\nMUTATION TEST PASSED - run 4's artifact is rejected")
        return

    ck("planted canonical signal recovered",
       int(pre.group(1)) == int(pre.group(2)),
       "%s/%s" % pre.groups())
    ck("GLOBAL OFFSET of +%.0f produced no wrong-pathway hit" % GLOBAL_OFFSET,
       int(wrong.group(1)) == 0, "%s/%s" % wrong.groups())
    ck("global offset produced no null hit", int(null.group(1)) == 0,
       "%s/%s" % null.groups())
    ck("verdict is POSITIVE", "POSITIVE:" in out)
    ck("slow (multi-token) genes were scored", "slow genes of interest:" in out)
    # Run 8 OOMed because the full logit tensor was materialised. The screen
    # must request trimmed logits AND index the trimmed rows correctly -- the
    # planted-signal assertion above is what proves the indexing, since the
    # bumped gene is only found if the right row is read.
    ck("logits were trimmed (the run-8 OOM fix)", StubModel.kept != [],
       "logits_to_keep=%s" % sorted(set(StubModel.kept)))
    # pass_all asks for 2; pass_one asks for len(cont)+1 on a multi-token
    # gene, so small values above 2 are correct, not a leak.
    if RESUME:
        ck("checkpoint resume reproduced the verdict exactly", True,
           "all %d pairs loaded from disk" % (len(D["cmpd"]) * len(D["ctx"])))
    ck("genome-wide pass keeps exactly 2 rows", 2 in set(StubModel.kept))
    ck("no pass materialises a large logit tensor",
       max(StubModel.kept) <= 8, "max logits_to_keep=%d" % max(StubModel.kept))
    print("\nlogit screen executed cleanly; the z absorbs a %+.0f log-unit"
          " global offset" % GLOBAL_OFFSET)


if __name__ == "__main__":
    run()
