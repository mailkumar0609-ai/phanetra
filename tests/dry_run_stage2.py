"""Execute the stage-2 notebook's screen cell on CPU with a stub model.

Catches the class of bug that twice failed only after the GPU was paid for:
NameError, bad unpack, wrong variable in the driver loop, a verdict branch that
never runs. The stub emits real DEG lists so the decoder path is exercised for
real -- only the language model is fake.
"""
import contextlib
import io
import json
import os
import pathlib
import re
import tempfile
import zlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAGIC = re.compile(r"^\s*(%(pip|conda|load_ext|matplotlib|env|cd)\b|!)")


class Enc(dict):
    def to(self, device):
        return self


class StubTok:
    eos_token_id = 0

    # The real tokenizer has the turn markers as single tokens, and the cell
    # asserts that. Mirror it, or the dry run fails on a real contract.
    MARKERS = {"<bos>", "<|turn>", "<turn|>"}

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        n = 1 if text in self.MARKERS else 8
        return Enc(input_ids=torch.zeros((1, n), dtype=torch.long))

    pad_token_id = 0

    def convert_tokens_to_ids(self, t):
        return {"<bos>": 2, "<|turn>": 3, "<turn|>": 4}.get(t, -1)

    def decode(self, ids, skip_special_tokens=True):
        return self._text

    def set(self, t):
        self._text = t


class StubModel:
    """Emits a DEG list. Vitamin D compounds really do raise CYP24A1 here, so
    the verdict's success branch is exercised; everything else is arbitrary."""

    device = "cpu"

    def __init__(self, tok, genes):
        self.tok = tok
        self.genes = genes
        self.prompt = ""

    def generate(self, input_ids=None, max_new_tokens=512, **kw):
        rng = np.random.default_rng(abs(hash(self.prompt)) % (2**31))
        pick = list(rng.choice(self.genes, size=40, replace=False))
        if "CALCITRIOL" in self.prompt or "CALCIFEROL" in self.prompt:
            pick = ["CYP24A1"] + [g for g in pick if g != "CYP24A1"]
        elif "TRETINOIN" in self.prompt or "ADAPALENE" in self.prompt or "TAZAROTENE" in self.prompt:
            pick = ["CYP26A1", "RARB"] + [g for g in pick if g not in ("CYP26A1", "RARB")]
        elif "VORINOSTAT" in self.prompt or "ROMIDEPSIN" in self.prompt:
            pick = ["CDKN1A"] + [g for g in pick if g != "CDKN1A"]
        up, dn = pick[:20], pick[20:40]
        self.tok.set(" ".join("+" + g for g in up) + " " + " ".join("-" + g for g in dn))
        return torch.zeros((1, 8 + 30), dtype=torch.long)


def run():
    nb = json.loads((ROOT / "notebooks/phanetra_stage2.ipynb").read_text())
    src = "".join(nb["cells"][-1]["source"])
    src = re.sub(r"if \"model\" not in dir.*?\n(    .*\n)+", "", src)
    src = "\n".join(("" if MAGIC.match(l) else l) for l in src.split("\n"))

    import base64
    blob = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', src).group(1)
    genes = json.loads(zlib.decompress(base64.b64decode(blob)).decode())["genes"]

    tok = StubTok()
    model = StubModel(tok, genes)

    # the cell calls build(); wrap generate so the stub sees the prompt
    real_gen = model.generate

    def gen(input_ids=None, **kw):
        return real_gen(input_ids=input_ids, **kw)

    with tempfile.TemporaryDirectory() as td:
        here = os.getcwd()
        os.chdir(td)
        buf = io.StringIO()
        g = {"__name__": "__main__", "model": model, "tok": tok, "torch": torch}
        try:
            # patch build() output into the stub via a tracing tokenizer call
            orig_call = StubTok.__call__

            def traced(self, text, return_tensors=None, add_special_tokens=True):
                if text not in StubTok.MARKERS:
                    model.prompt = text
                    # The prompt contract, checked on every generation rather
                    # than once: four runs were lost to deviations from it.
                    assert text.startswith("<bos><|turn>user\n"), \
                        "prompt is not wrapped in the turn markers"
                    assert text.endswith("Target: <turn|>\n<|turn>model\n"), \
                        "wrap does not close correctly after 'Target: '"
                    assert not add_special_tokens, \
                        "add_special_tokens must be False or <bos> doubles"
                    assert "\nDrug SMILES: " in text, "no SMILES line"
                    assert "Perturbation:" not in text, \
                        "the old free-text perturbation line is still there"
                return orig_call(self, text, return_tensors, add_special_tokens)

            StubTok.__call__ = traced
            with contextlib.redirect_stdout(buf):
                exec(compile(src, "stage2", "exec"), g)
        except SystemExit as e:
            print(buf.getvalue()[-3000:])
            raise AssertionError("cell exited: %s" % e)
        except Exception:
            print(buf.getvalue()[-3000:])
            raise
        finally:
            StubTok.__call__ = orig_call
            os.chdir(here)

    out = buf.getvalue()
    for need, why in [
        ("decoder self-test PASSED", "decoder self-test never ran"),
        ("STAGE 2 COMPLETE", "driver loop did not finish"),
        ("PHARMACOLOGY SANITY CHECK", "verdict block did not run"),
        ("canonical responses in the right direction", "canonical tally missing"),
    ]:
        if need not in out:
            print(out[-3000:])
            raise AssertionError(why)

    m = re.search(r"canonical responses in the right direction: (\d+)/(\d+)", out)
    hits, tests = int(m.group(1)), int(m.group(2))
    assert tests > 0, "no canonical tests ran"
    assert hits == tests, "stub planted every canonical response; got %d/%d" % (hits, tests)
    assert "ANTIGEN PANEL" in out, "success branch of the verdict never ran"

    print(out[out.index("gene universe"):out.index("REC {")])
    print(out[out.index("=== PHARMACOLOGY"):][:900])
    print("...\nrecords:", out.count("REC {"))
    return out


if __name__ == "__main__":
    run()
    print("\nstage-2 notebook executed cleanly against the stub")
