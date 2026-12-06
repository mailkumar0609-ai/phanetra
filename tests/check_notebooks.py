#!/usr/bin/env python3
"""Static checks on every built notebook, before any GPU time.

The magic-stripper requires a KNOWN magic name at the start of an
unindented line. An earlier version matched any line whose first non-space
character was '%', which swallowed continuation lines like
    % (type(e).__name__, e))
and reported a false syntax error. IPython itself tokenises properly and
handles those correctly -- run 8 executed them -- so the checker was wrong,
not the notebooks.
"""
import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
# '!' introduces a shell command at any indentation, so strip the whole line.
# '%' needs a KNOWN magic name: requiring only a leading '%' swallowed
# continuation lines such as "% (type(e).__name__, e))" and reported a false
# syntax error. IPython tokenises properly; run 8 executed those lines fine.
SHELL = re.compile(r'^\s*!')
MAGIC = re.compile(r'^\s*%(pip|conda|load_ext|matplotlib|env|cd|ls|time|timeit)\b')

def strip_magics(src):
    """Replace magic/shell lines with an indentation-preserving `pass`.

    Indentation must be kept, or a stripped `!cmd` that was the only
    statement in an `if` body yields a bogus "expected an indented block".
    A shell line ending in a backslash continues, so its continuation lines
    are blanked too -- otherwise they are left orphaned and read as an
    "unexpected indent".
    """
    out, cont = [], False
    for l in src.split("\n"):
        if cont:
            out.append("")
            cont = l.rstrip().endswith("\\")
            continue
        if SHELL.match(l) or MAGIC.match(l):
            indent = l[:len(l) - len(l.lstrip())]
            out.append(indent + "pass")
            cont = l.rstrip().endswith("\\")
        else:
            out.append(l)
    return "\n".join(out)

def check(path):
    nb = json.loads(path.read_text())
    errs = []
    n_code = 0
    for i, c in enumerate(nb.get("cells", [])):
        if c.get("cell_type") != "code":
            continue
        n_code += 1
        src = "".join(c["source"])
        try:
            ast.parse(strip_magics(src))
        except SyntaxError as e:
            errs.append("cell %d: %s (line %s)" % (i, e.msg, e.lineno))
        # a magic must be at column 0, or IPython in a script context may not
        # transform it
        for j, l in enumerate(src.split("\n"), 1):
            if re.match(r'^\s+(%|!)(pip|conda|load_ext)\b', l):
                errs.append("cell %d line %d: indented magic %r" % (i, j, l.strip()))
    # Require accelerator metadata only where a GPU is actually used.
    # Without it Kaggle can commit a notebook on a CPU image even when the
    # interactive session had a GPU -- which is what happened to one earlier
    # run (torch 2.11.0+cpu in the commit). A pure data job needs no GPU and
    # must not be flagged for lacking the metadata.
    all_src = "\n".join("".join(c["source"]) for c in nb.get("cells", [])
                        if c.get("cell_type") == "code")
    uses_gpu = ("torch.cuda" in all_src or "device_map" in all_src
                or "load_in_4bit" in all_src)
    if uses_gpu and nb.get("metadata", {}).get("accelerator") != "GPU":
        errs.append("uses a GPU but metadata.accelerator is not GPU")
    return n_code, errs

if __name__ == "__main__":
    bad = 0
    for p in sorted((ROOT / "notebooks").glob("*.ipynb")):
        n, errs = check(p)
        if errs:
            bad = 1
            print("FAIL %s (%d code cells)" % (p.name, n))
            for e in errs:
                print("   ", e)
        else:
            print("ok   %s (%d code cells parse)" % (p.name, n))
    sys.exit(bad)
