"""Checks on the CellGemma prompt format and output parser.

Run: python tests/test_prompt.py
These assert the documented structure, so they fail loudly if someone
'tidies' the preamble or reorders sections -- both of which silently degrade
predictions rather than raising an error.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import backends as B


def test_section_order():
    p = B.build_prompt(B.drug_block("Vorinostat", "ONC(=O)CCCCCCC(=O)Nc1ccccc1", "1 uM"),
                       "ACTB GAPDH MSLN", "ACTB GAPDH B2M")
    secs = p.replace("\nTarget: ", "\n\nTarget: ").split("\n\n")
    assert secs[0] == B.PREAMBLE, "preamble must come first, verbatim"
    assert secs[1].startswith("Drug name:"), "perturbation metadata before Source:"
    assert "Drug SMILES:" in secs[1] and "Concentration:" in secs[1]
    assert secs[2].startswith("Source: ")
    assert secs[3].startswith("Mean Global prediction: ")
    assert secs[4] == "Target: ", "Target: must be last with nothing after it"
    # the card separates the first four sections with blank lines but uses a
    # SINGLE newline before Target:. Verified against the official build_prompt.
    assert p.endswith("Mean Global prediction: ACTB GAPDH B2M\nTarget: "), repr(p[-50:])
    assert "\n\nTarget: " not in p, "double newline before Target: is wrong"
    assert "<|think|>" not in p and "system" not in p.lower().split("source:")[0][:40]
    print("ok  section order and labels")


def test_chat_wrap():
    w = B.CHAT_WRAP.format(prompt="X")
    assert w == "<bos><|turn>user\nX<turn|>\n<|turn>model\n"
    assert w.count("<bos>") == 1, "tokenize with add_special_tokens=False"
    print("ok  chat wrap")


def test_parser_sign_and_rank():
    text = "+MSLN -ERBB2 +GPNMB -B2M +CD276"
    genes = ["MSLN", "ERBB2", "GPNMB", "B2M", "CD276", "DLL3"]
    r = B.parse_response(text, genes)
    assert r["MSLN"] > 0 and r["GPNMB"] > 0
    assert r["ERBB2"] < 0 and r["B2M"] < 0
    assert r["DLL3"] == 0.0, "unlisted gene means no predicted residual"
    assert r["MSLN"] > r["GPNMB"], "earlier in the ranked list = larger magnitude"
    print("ok  parser sign and rank ordering")


def test_parser_ignores_noise():
    r = B.parse_response("some preamble +MSLN junk 1.5 -ERBB2", ["MSLN", "ERBB2"])
    assert r["MSLN"] > 0 and r["ERBB2"] < 0
    print("ok  parser ignores non-gene tokens")


def test_parser_rejects_mid_word_signs():
    """'1.5-fold' must not become a downregulated gene called FOLD.

    The card splits on whitespace and keeps tokens that START with + or -.
    A regex over the whole string does not, and quietly invents genes."""
    r = B.parse_response("changed 1.5-fold and 2+ULK1 here +MSLN", ["FOLD", "ULK1", "MSLN"])
    assert r["FOLD"] == 0.0 and r["ULK1"] == 0.0, r
    assert r["MSLN"] > 0
    print("ok  parser ignores signs inside words")


def test_decay_range():
    long_text = " ".join(f"+G{i}" for i in range(1000)) + " +MSLN"
    r = B.parse_response(long_text, ["MSLN"] + [f"G{i}" for i in range(1000)])
    assert 0 < r["MSLN"] < 0.03, "rank 1000 should decay to near zero"
    print("ok  rank decay spans the 1,000-gene list")


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("\nall prompt-format checks passed")
