"""Run the smoke-test notebook's REAL code against a stubbed model.

Why this exists: a glue bug in the notebook -- a wrong variable name, a
tokenizer call with the wrong argument, a parser that silently returns nothing
-- costs you a full download and GPU session to discover. This executes the
notebook's own code cells with `transformers` and `torch` replaced by stubs,
so every line except the model's actual weights is exercised on a laptop.

What it CANNOT tell you: whether CellGemma accepts the prompt format. Only the
real model answers that. What it CAN tell you: that if the model answers, the
notebook will handle the answer correctly.

Run: python tests/simulate_notebook.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import types
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks" / "cellgemma_smoke_test.ipynb"

# A realistic CellGemma reply: ranked residual DEGs, '+' up and '-' down.
FAKE_OUTPUT = (
    "+GPNMB -ERBB2 +HLA-A +B2M -MSLN +TAP1 +PSMB9 -CD276 +HLA-B "
    + " ".join(f"{'+' if i % 2 else '-'}GENE{i}" for i in range(200))
)


# --------------------------------------------------------------------------
# Stubs
# --------------------------------------------------------------------------
class _Ids(dict):
    def to(self, *_a, **_k):
        return self

    @property
    def shape(self):
        return (1, 64)


class FakeTokenizer:
    eos_token_id = 1
    pad_token_id = 0
    unk_token_id = 3
    calls: list = []

    def __call__(self, text, return_tensors=None, add_special_tokens=None):
        FakeTokenizer.calls.append(
            {"len": len(text), "add_special_tokens": add_special_tokens, "text": text}
        )
        return _Ids({"input_ids": _Ids()})

    def convert_tokens_to_ids(self, tok):
        return 7 if tok == "<turn|>" else 3

    def decode(self, *_a, **_k):
        return FAKE_OUTPUT


class FakeModel:
    device = "cuda:0"
    gen_kwargs: list = []

    def eval(self):
        return self

    def generate(self, **kw):
        FakeModel.gen_kwargs.append(kw)
        return [[0] * 128]


def install_stubs() -> None:
    psutil = types.ModuleType("psutil")
    psutil.virtual_memory = lambda: types.SimpleNamespace(percent=42.0)
    sys.modules["psutil"] = psutil

    torch = types.ModuleType("torch")
    torch.float16, torch.bfloat16 = "float16", "bfloat16"
    class _NoGrad:
        def __enter__(self): return None
        def __exit__(self, *a): return False
    torch.no_grad = _NoGrad

    class _Cuda:
        @staticmethod
        def is_available(): return True
        @staticmethod
        def is_bf16_supported(): return False          # T4 behaviour
        @staticmethod
        def get_device_name(_=0): return "Tesla T4 (stub)"
        @staticmethod
        def max_memory_allocated(): return 5.4e9
        @staticmethod
        def get_device_properties(_=0):
            return types.SimpleNamespace(name="Tesla T4 (stub)", total_memory=15.8e9)
        @staticmethod
        def get_device_capability(_=0): return (7, 5)   # Turing: no native bf16
    torch.cuda = _Cuda
    sys.modules["torch"] = torch

    tf = types.ModuleType("transformers")
    tf.__version__ = "4.99.0-stub"
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer())
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel())
    tf.BitsAndBytesConfig = lambda **k: dict(k)

    class _Streamer:
        """Yields the fake reply in pieces, like TextIteratorStreamer."""
        def __init__(self, *_a, **_k): pass
        def __iter__(self):
            toks = FAKE_OUTPUT.split()
            return iter(" ".join(toks[i:i+5]) + " " for i in range(0, len(toks), 5))
    tf.TextIteratorStreamer = _Streamer
    sys.modules["transformers"] = tf

    hub = types.ModuleType("huggingface_hub")
    hub.model_info = lambda rid: types.SimpleNamespace(id=rid, siblings=[1] * 51, gated=False)
    hub.login = lambda *a, **k: None

    def _snapshot(_rid, allow_patterns=None, **_k):
        """Fake the decoder-asset download into a temp tree."""
        import json as _j, tempfile
        root = tempfile.mkdtemp()
        for ds in ("tahoe", "k562", "sciplex"):
            d = pathlib.Path(root) / "decoders" / ds
            d.mkdir(parents=True, exist_ok=True)
            (d / "mean_delta_global.json").write_text(_j.dumps({"ACTB": 0.1, "GPNMB": -0.2}))
        return root
    hub.snapshot_download = _snapshot
    sys.modules["huggingface_hub"] = hub


# --------------------------------------------------------------------------
def main() -> int:
    install_stubs()
    nb = json.loads(NB.read_text())
    cells = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    ns: dict = {}
    failures = []

    print(f"simulating {len(cells)} code cells from {NB.name}\n")
    for i, src in enumerate(cells, 1):
        if src.lstrip().startswith("%pip"):
            print(f"  cell {i}: skipped (pip install)")
            continue
        try:
            exec(compile(src, f"<cell {i}>", "exec"), ns)
            print(f"  cell {i}: ok")
        except Exception as e:
            failures.append((i, f"{type(e).__name__}: {e}"))
            print(f"  cell {i}: FAILED  {type(e).__name__}: {e}")

    print("\n" + "=" * 68)
    print("ASSERTIONS ON WHAT THE NOTEBOOK ACTUALLY DID")
    print("=" * 68)
    checks = []

    def ck(name, cond, detail=""):
        checks.append((name, cond, detail))
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")

    prompts = [c["text"] for c in FakeTokenizer.calls]
    ck("model was actually called", bool(FakeModel.gen_kwargs),
       f"{len(FakeModel.gen_kwargs)} generate() calls")

    if prompts:
        p = prompts[0]
        ck("prompt uses the documented chat wrap",
           p.startswith("<bos><|turn>user\n") and p.endswith("<|turn>model\n"))
        ck("prompt ends with 'Target: ' before the wrap", "Target: <turn|>" in p)
        ck("SINGLE newline before Target: (card's separator, not a typo)",
           "\nTarget: " in p and "\n\nTarget: " not in p)
        ck("Source: precedes Mean Global prediction:",
           0 < p.index("Source:") < p.index("Mean Global prediction:"))
        ck("drug block present with units",
           all(k in p for k in ("Drug name:", "Drug SMILES:", "Concentration:")))
        ck("no system prompt or think token",
           "<|think|>" not in p and "system" not in p[:120].lower())
        ck("tokenized with add_special_tokens=False (no double BOS)",
           all(c["add_special_tokens"] is False for c in FakeTokenizer.calls))

    if FakeModel.gen_kwargs:
        g = FakeModel.gen_kwargs[0]
        ck("sampling matches the docs",
           g.get("do_sample") is True and g.get("temperature") == 0.7
           and g.get("top_k") == 64 and g.get("top_p") == 0.95,
           f"do_sample={g.get('do_sample')} T={g.get('temperature')} "
           f"top_k={g.get('top_k')} top_p={g.get('top_p')}")
        eos = g.get("eos_token_id")
        ck("stops on both EOS and <turn|>", isinstance(eos, list) and len(eos) >= 2,
           f"eos_token_id={eos}")

    parsed = ns.get("parsed") or {}
    nz = {k: v for k, v in parsed.items() if v}
    ck("parser extracted non-zero shifts", bool(nz), f"{len(nz)} genes: {list(nz)[:5]}")
    ck("GPNMB parsed as UP from the stub reply", parsed.get("GPNMB", 0) > 0,
       f"GPNMB={parsed.get('GPNMB')}")
    ck("ERBB2 parsed as DOWN", parsed.get("ERBB2", 0) < 0, f"ERBB2={parsed.get('ERBB2')}")
    ck("rank decay applied (earlier gene scores higher)",
       abs(parsed.get("GPNMB", 0)) > abs(parsed.get("HLA-B", 1)))
    ck("notebook's own verdict says PASS", ns.get("looks_right") is True)

    # cross-check against the repo implementation
    sys.path.insert(0, str(NB.parent.parent / "src"))
    import backends as B
    ck("notebook preamble identical to repo", ns.get("PREAMBLE") == B.PREAMBLE)
    ck("notebook parser identical to repo",
       ns.get("parse_response", lambda *a: None)(FAKE_OUTPUT, ["GPNMB", "ERBB2"])
       == B.parse_response(FAKE_OUTPUT, ["GPNMB", "ERBB2"]))

    bad = [c for c in checks if not c[1]]
    print("\n" + "=" * 68)
    if failures:
        print(f"{len(failures)} cell(s) raised:")
        for i, e in failures:
            print(f"   cell {i}: {e}")
    print(f"{len(checks) - len(bad)}/{len(checks)} assertions passed")
    ok = not failures and not bad
    print("RESULT:", "notebook logic is sound -- safe to spend GPU time"
          if ok else "DO NOT RUN ON GPU UNTIL FIXED")
    print("=" * 68)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
