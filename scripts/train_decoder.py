"""Stage-2 ExpressionDecoder -- train ONLY if diagnosis says MAGNITUDE.

Run `python src/validate.py --truth ...` first. If the verdict is anything
other than a MAGNITUDE failure, this script is the wrong tool and you will
spend GPU hours fixing a problem you do not have.

What it is
----------
A small dataset-specific MLP. It takes the rank features implied by
CellGemma's `+GENE` / `-GENE` output, concatenated with baseline expression,
and predicts per-gene residual deltas. A soft clamp keeps baseline + delta at
or above zero. Predicted expression = baseline + residual; predicted log-fold
change = predicted expression - control expression.

Google ships decoders per assay (`tahoe` for drugs, `k562` for CRISPR). You
train your own when your assay differs from both -- which it does, if your
readout is surface protein on your own cell lines.

Training data
-------------
A parquet with one row per (cell, perturbation):
    ranks        list[str]    the model's +GENE/-GENE output, in order
    baseline     dict/json    gene -> baseline expression
    target       dict/json    gene -> measured post-perturbation expression

Build it by running screen.py over a perturbation dataset where you already
know the answer -- Tahoe-100M (CC0, 50 cancer lines, 1,100+ drugs) is the
obvious source. Start with the cell lines closest to your indication; a few
hundred thousand rows is plenty, and fits a free T4.

This is small-model training: hours, not days, and no GPU rental.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def rank_features(ranks: list[str], gene_index: dict[str, int], n_genes: int,
                  decay: float = 0.004) -> np.ndarray:
    """Signed, rank-decayed feature vector over the gene vocabulary."""
    v = np.zeros(n_genes, dtype=np.float32)
    for pos, tok in enumerate(ranks):
        if not tok or tok[0] not in "+-":
            continue
        idx = gene_index.get(tok[1:])
        if idx is not None and v[idx] == 0:
            v[idx] = (1.0 if tok[0] == "+" else -1.0) * np.exp(-decay * pos)
    return v


def build_model(n_genes: int, hidden: int):
    import torch.nn as nn

    class ExpressionDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_genes * 2, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, n_genes),
            )

        def forward(self, feats, baseline):
            import torch

            delta = self.net(torch.cat([feats, baseline], dim=-1))
            # soft clamp: baseline + delta stays >= 0, without a hard kink
            floor = -baseline
            return floor + nn.functional.softplus(delta - floor)

    return ExpressionDecoder()


def main() -> None:
    p = argparse.ArgumentParser(description="Train the stage-2 ExpressionDecoder.")
    p.add_argument("--data", required=True, help="parquet: ranks, baseline, target")
    p.add_argument("--genes", required=True, help="json list of the gene vocabulary")
    p.add_argument("--out", default="out/decoder.pt")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val-frac", type=float, default=0.1)
    a = p.parse_args()

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    genes = json.loads(Path(a.genes).read_text())
    gi = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    print(f"gene vocabulary: {n}")

    df = pd.read_parquet(a.data)
    print(f"{len(df)} training rows")

    def as_vec(obj) -> np.ndarray:
        d = json.loads(obj) if isinstance(obj, str) else obj
        v = np.zeros(n, dtype=np.float32)
        for g, val in d.items():
            i = gi.get(g)
            if i is not None:
                v[i] = float(val)
        return v

    X = np.stack([rank_features(list(r), gi, n) for r in df["ranks"]])
    B = np.stack([as_vec(b) for b in df["baseline"]])
    Y = np.stack([as_vec(t) for t in df["target"]]) - B  # residual, not absolute

    ds = TensorDataset(torch.tensor(X), torch.tensor(B), torch.tensor(Y))
    n_val = max(1, int(len(ds) * a.val_frac))
    tr, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val])
    dl_tr = DataLoader(tr, batch_size=a.batch_size, shuffle=True)
    dl_va = DataLoader(va, batch_size=a.batch_size)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(n, a.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    lossf = torch.nn.MSELoss()
    print(f"device {dev} | {sum(p_.numel() for p_ in model.parameters())/1e6:.1f}M params")

    best = float("inf")
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for xb, bb, yb in dl_tr:
            xb, bb, yb = xb.to(dev), bb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(model(xb, bb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)

        model.eval()
        vtot, preds, trues = 0.0, [], []
        with torch.no_grad():
            for xb, bb, yb in dl_va:
                xb, bb, yb = xb.to(dev), bb.to(dev), yb.to(dev)
                out = model(xb, bb)
                vtot += lossf(out, yb).item() * len(xb)
                preds.append(out.cpu().numpy())
                trues.append(yb.cpu().numpy())

        pv, tv = np.concatenate(preds).ravel(), np.concatenate(trues).ravel()
        rho = pd.Series(pv).corr(pd.Series(tv), method="spearman")
        vl = vtot / len(va)
        print(f"epoch {ep:>2}  train {tot/len(tr):.4f}  val {vl:.4f}  spearman {rho:.3f}")

        if vl < best:
            best = vl
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": model.state_dict(), "genes": genes, "hidden": a.hidden}, a.out
            )

    print(f"\nbest val loss {best:.4f} -> {a.out}")
    print(
        "\nNow re-run validate.py with the decoder in the loop. If Spearman against\n"
        "measured effect has not moved above 0.4, the problem was never magnitude --\n"
        "go back to the diagnosis and stop training."
    )


if __name__ == "__main__":
    main()
