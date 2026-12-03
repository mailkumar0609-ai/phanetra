"""Generate synthetic inputs so the pipeline runs end-to-end with no GPU.

Produces:
  data/synth_matrix.csv   genes x cells expression
  data/synth_groups.csv   cell_id, cell_line, arm
  data/compounds.csv      a small compound library
  data/truth_synth.csv    planted ground truth, for the validation harness

Replace all of this with real data before believing any output:
  * expression  -> CELLxGENE / GEO / HTAN tumour scRNA-seq for the 'pos' arm,
                   DepMap/CCLE lines for the 'neu' arm
  * compounds   -> ChEMBL or DrugBank-open, filtered to approved + phase 2/3
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

TARGETS = ["GPNMB", "MSLN", "ERBB2", "CD276", "CLDN18", "DLL3", "TACSTD2", "EGFR"]
AP = ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "NLRC5", "PSMB8", "PSMB9"]
TC = ["IL2", "IFNG", "GZMB", "PRF1", "TNF", "IL7R", "TCF7", "SELL", "BCL2"]
FILLER = [f"GENE{i:04d}" for i in range(300)]
GENES = TARGETS + AP + TC + FILLER

LINES = ["CAL62", "SW1736", "8505C", "BCPAP"]
ARMS = ["pos", "neu"]

# cells
groups, cols = [], []
for line in LINES:
    for arm in ARMS:
        for i in range(25):
            cid = f"{line}_{arm}_{i}"
            groups.append({"cell_id": cid, "cell_line": line, "arm": arm})
            cols.append(cid)

mat = pd.DataFrame(
    rng.lognormal(mean=0.2, sigma=1.0, size=(len(GENES), len(cols))).round(3),
    index=GENES,
    columns=cols,
)
# make the antigens genuinely low at baseline -- that is the clinical problem
for g in TARGETS:
    mat.loc[g] = (mat.loc[g] * 0.04).round(3)

mat.to_csv(DATA / "synth_matrix.csv")
pd.DataFrame(groups).to_csv(DATA / "synth_groups.csv", index=False)

# compounds
mechs = [
    "HDAC inhibitor", "DNMT inhibitor", "EZH2 inhibitor", "BET inhibitor",
    "CK2 inhibitor", "MEK inhibitor", "mTOR inhibitor", "proteasome inhibitor",
    "GSK3 inhibitor", "gamma-secretase inhibitor", "CDK4/6 inhibitor", "PARP inhibitor",
]
comps = []
for i in range(120):
    comps.append(
        {
            "compound": f"CPD-{i:03d}",
            # placeholder structures; pull real canonical SMILES from ChEMBL
            "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
            "concentration": "0.5 uM",
            "mechanism": mechs[i % len(mechs)],
            "max_phase": int(rng.choice([1, 2, 3, 4], p=[0.3, 0.3, 0.25, 0.15])),
        }
    )
# planted conditional boosters: these should surface at the top for GPNMB
truth = []
for i, comp in enumerate(["CPD-003", "CPD-017", "CPD-041", "CPD-088"]):
    truth.append({"gene": "GPNMB", "compound": comp, "shift": 1.4 - i * 0.15})
for comp in ["CPD-011", "CPD-059"]:
    truth.append({"gene": "MSLN", "compound": comp, "shift": 1.2})

pd.DataFrame(comps).to_csv(DATA / "compounds.csv", index=False)
pd.DataFrame(truth).to_csv(DATA / "truth_synth.csv", index=False)
pd.DataFrame(truth)[["gene", "compound"]].to_csv(DATA / "truth_synth_eval.csv", index=False)

print(f"genes={len(GENES)} cells={len(cols)} lines={len(LINES)} compounds={len(comps)}")
print(f"planted truth: {len(truth)} pairs -> data/truth_synth.csv")
