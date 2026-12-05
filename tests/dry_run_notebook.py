"""Execute the screen notebook's control-panel cell end-to-end against stubs.

The point is to catch what a unit test on src/ cannot: a NameError, a bad
format string, or a wrong variable in the notebook's own driver loop. The real
notebook's last runs failed on exactly that class of bug, after the GPU was
already paid for. This runs the cell for real, with a stub model and the full
grid, so those bugs surface in seconds on CPU.

It also checks the two claims the redesign rests on:

  1. the shared one-pass readout returns exactly what a full forward pass
     returns -- the cell asserts this itself on the first pair, and we confirm
     the assertion is reached and passes;
  2. the verdict recovers a planted immune signal, and says so loudly when
     there is none.

Two stub design notes, both learned the hard way:

  * Python's hash() is salted per process for str, so seeding from it made this
    test non-deterministic and the planted-signal check became a coin flip.
    Everything seeds from crc32 instead.
  * log_softmax normalises, so raising a few tokens depresses all the others.
    With a small vocabulary that depression appeared as a large negative lift
    on the null genes -- a noise floor high enough to hide the planted signal.
    The vocabulary is therefore large relative to the bump, which is also the
    realistic case: a real effect on ten genes does not measurably move a
    250k-token distribution.
"""
import contextlib
import io
import os
import tempfile
import json
import pathlib
import re
import zlib

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
VOCAB = 20000
BUMP = 3.0          # planted pos-arm advantage for immune genes
ARM_POS, ARM_NEU = 777, 778


def _pos_src_prefixes():
    """Distinctive head of each pos-arm Source: sentence, from the notebook's
    own payload -- so the stub identifies the arm the same way the model must.
    """
    import base64
    import json as _j
    import re as _re
    import zlib as _z

    out = []
    for name in ("phanetra_gpnmb_kaggle.ipynb", "phanetra_gpnmb_colab.ipynb"):
        p = ROOT / "notebooks" / name
        if not p.exists():
            continue
        src = "".join(_j.loads(p.read_text())["cells"][-1]["source"])
        m = _re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', src)
        if not m:
            continue
        D = _j.loads(_z.decompress(base64.b64decode(m.group(1))).decode())
        out += [c["src"][:60] for c in D["ctx"] if c.get("arm") == "pos"]
        break
    assert out, "no pos-arm contexts found in the payload"
    return out


POS_SRC = _pos_src_prefixes()

IMMUNE = ["CXCL13", "CXCL9", "CXCL10", "CD8A", "GZMB", "PRF1", "IFNG",
          "LAG3", "PDCD1", "CD274"]
# Genes the stub tokenizer deliberately splits, to exercise the slow path and
# the SLOW_BUDGET drop logic.
MULTI = {"KRTAP10-5", "IL13RA2", "TAS2R43", "NECTIN4"}


def h(x):
    """Stable across processes, unlike hash() on str."""
    return zlib.crc32(repr(x).encode())


class Enc(dict):
    """Stands in for transformers' BatchEncoding, which has .to(device)."""

    def to(self, device):
        return self


class StubTok:
    """One '+' token, then one unique token per gene (a few genes split)."""

    PLUS = 1

    def __init__(self):
        self._ids = {}
        self._next = 1000          # keep clear of the arm markers

    def gene_id(self, g):
        # Unique per gene: colliding ids made two different genes score
        # identically, which looked like a real finding.
        if g not in self._ids:
            self._ids[g] = self._next
            self._next += 1
        return self._ids[g]

    # The real tokenizer carries the turn markers as single added tokens, and
    # the screen cell asserts exactly that before it spends a GPU hour.
    MARKERS = {"<bos>": 2, "<|turn>": 3, "<turn|>": 4}

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        if text in self.MARKERS:
            ids = [self.MARKERS[text]]
        elif text == "+":
            ids = [self.PLUS]
        elif text.startswith("+") and len(text) > 1:
            g = text[1:]
            ids = [self.PLUS, self.gene_id(g)]
            if g in MULTI:
                ids.append(self.gene_id(g + "#2"))
        else:
            # Encode the prompt's content so different contexts get different
            # logits, and mark which arm it belongs to.
            hv = h(text)
            # Which arm this prompt belongs to must be read from the Source:
            # gene list, because that is the only place the information lives.
            # This used to key on "GSM" in the text, which worked only because
            # the old non-compliant prompt carried a "Cell line:" line holding
            # the GEO sample id. The documented template has no such field, so
            # the real model -- like this stub -- can only tell the arms apart
            # by their expression profiles.
            arm = ARM_POS if any(p in text for p in POS_SRC) else ARM_NEU
            ids = [3, arm] + [9 + (hv >> (4 * i)) % 300 for i in range(4)]
        if return_tensors == "pt":
            return Enc(input_ids=torch.tensor([ids]))
        return Enc(input_ids=ids)


class Out:
    def __init__(self, logits):
        self.logits = logits


class StubModel:
    """Causal by construction, with a planted immune advantage in the pos arm.

    Each position's logits are seeded from the prefix up to and including that
    position. So if the fast path ever read a position whose value depended on
    later tokens, it would disagree with the slow path and the cell's own
    assertion would fire.
    """

    device = "cpu"

    def __init__(self, tok):
        self.bump = [tok.gene_id(g) for g in IMMUNE]

    def __call__(self, input_ids, **kw):
        ids = input_ids[0].tolist()
        rows = []
        for p in range(len(ids)):
            prefix = tuple(ids[: p + 1])
            g = torch.Generator().manual_seed(h(prefix) % (2**31))
            row = torch.randn(VOCAB, generator=g)
            if ARM_POS in prefix:
                for t in self.bump:
                    row[t] += BUMP
            rows.append(row)
        return Out(torch.stack(rows).unsqueeze(0))


def run(path):
    nb = json.loads(pathlib.Path(path).read_text())
    return _run_src(nb, path)


def _run_src(nb, path):
    # The cell writes its checkpoint to OUTDIR, which falls back to "." when
    # neither /content nor /kaggle/working exists -- i.e. the repo root. Run it
    # in a throwaway directory so stub numbers never land in the repo, and so a
    # leftover checkpoint cannot make the resume logic skip the loop and leave
    # this test asserting nothing.
    with tempfile.TemporaryDirectory() as td:
        here = os.getcwd()
        os.chdir(td)
        try:
            return _exec(nb, path)
        finally:
            os.chdir(here)


def _exec(nb, path):
    src = "".join(nb["cells"][-1]["source"])
    # Drop the "did the model load" guard -- we inject stubs instead.
    src = re.sub(r"if .*model.* not in .*globals\(\).*:\n(    .*\n)+", "", src)
    src = re.sub(r"^\s*raise SystemExit\(\s*\n(\s+\".*\n)+\s*\)\n", "",
                 src, flags=re.M)

    tok = StubTok()
    g = {"__name__": "__main__", "model": StubModel(tok), "tok": tok,
         "torch": torch}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, str(path), "exec"), g)
    except SystemExit as e:
        print(buf.getvalue()[-3000:])
        raise AssertionError("cell called SystemExit: %s" % e)
    except Exception:
        print(buf.getvalue()[-2000:])
        raise

    out = buf.getvalue()

    def need(s, why):
        if s not in out:
            print(out[-2500:])
            raise AssertionError(why)

    need("one-pass readout verified against full forward passes",
         "the fast-path/slow-path equality assertion was never reached")
    need("CONTROLS COMPLETE", "driver loop did not finish")
    need("=== VERDICT ===", "summary block did not run")
    # The stub plants a real arm difference on immune genes, so the verdict
    # must take its success branch.
    if "immune controls detected: 0/" in out or \
            "the readout is NOT detecting immune context" in out:
        print(out[out.index("=== VERDICT"):])
        raise AssertionError("verdict missed a planted immune signal")
    need("targets detected", "success branch of the verdict never ran")

    print(out[out.index("panel:"):out.index("REC {")])
    print(out[out.index("=== VERDICT"):])
    n = out.count("REC {")
    print("records written:", n)
    assert n > 0
    return out


if __name__ == "__main__":
    for nbp in ("notebooks/phanetra_gpnmb_colab.ipynb",
                "notebooks/phanetra_gpnmb_kaggle.ipynb"):
        print("=" * 70, "\n", nbp)
        run(ROOT / nbp)
    print("\nboth notebooks executed cleanly against stubs")
