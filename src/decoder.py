"""Stage-2 ExpressionDecoder — calibrated deltas instead of rank proxies.

CellGemma is a two-stage system. Stage 1 emits ranked residual DEGs
(`+GENE` / `-GENE`); stage 2 turns those ranks into actual expression deltas.
Without stage 2 you can rank compounds but cannot say how much an antigen
moves — and "how much" is the first question a lab asks.

Google ships trained decoders with the weights, one per assay. For small-
molecule screens in cancer lines that is `tahoe`, which is exactly our case,
so **no training is required** — the matching decoder already exists.

This is a faithful numpy reimplementation of the card's `ExpressionDecoder`:
BatchNorm(input_dim+1) -> [Linear, ReLU] x len(hidden_dims) -> Linear(.., 1),
followed by the ELU-like output transform that keeps baseline + delta >= 0.
numpy rather than torch so it runs anywhere, including the CPU box that serves
the API; the decoder is 12 KB and needs no GPU.

Features per gene, matching the card exactly (input_dim 12):
    [is_up, rank_within_its_list, len(up), len(down)] + task_one_hot(8)
where the task one-hot is [0]*7 + [1] for the mean-global residual task.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TASK_ONE_HOT = [0.0] * 7 + [1.0]   # mean_global residual task
BN_EPS = 1e-5                      # torch BatchNorm1d default
EPS = 1e-6
MAX_EXP_ARG = 88.0


class ExpressionDecoder:
    def __init__(self, weights: dict, hidden_dims: list[int]):
        self.w = weights
        self.hidden_dims = hidden_dims

    # -- loading ------------------------------------------------------------
    @classmethod
    def load(cls, directory: str | Path) -> "ExpressionDecoder":
        """Load a decoder directory holding config.json + model.safetensors."""
        from safetensors import safe_open

        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text())
        with safe_open(d / "model.safetensors", "np") as f:
            w = {k: f.get_tensor(k) for k in f.keys()}
        return cls(w, cfg["hidden_dims"])

    # -- layers -------------------------------------------------------------
    def _batchnorm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        w = self.w
        return (
            (x - w[f"{prefix}.running_mean"])
            / np.sqrt(w[f"{prefix}.running_var"] + BN_EPS)
        ) * w[f"{prefix}.weight"] + w[f"{prefix}.bias"]

    def _mlp(self, x: np.ndarray) -> np.ndarray:
        # mlp.0 is the BatchNorm, then Linear/ReLU pairs, then a final Linear.
        x = self._batchnorm(x, "mlp.0")
        idx = 1
        for _ in self.hidden_dims:
            x = x @ self.w[f"mlp.{idx}.weight"].T + self.w[f"mlp.{idx}.bias"]
            x = np.maximum(x, 0.0)          # ReLU
            idx += 2                        # skip the activation module
        return x @ self.w[f"mlp.{idx}.weight"].T + self.w[f"mlp.{idx}.bias"]

    # -- forward ------------------------------------------------------------
    def __call__(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        """Returns one delta per row, in the same expression space as control."""
        ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
        x = self._mlp(np.concatenate([np.asarray(features, dtype=np.float32), ctrl], axis=1))
        # Keep baseline + delta >= 0 without a hard kink: positives pass
        # through, negatives are squashed by an exponential floored at -ctrl.
        ctrl_safe = ctrl - np.where(x >= 0, EPS, -EPS)
        exp_term = np.clip(x / ctrl_safe, None, MAX_EXP_ARG)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return (np.where(x > 0, x, neg_delta) + EPS).ravel()


# --------------------------------------------------------------------------
def parse_genes(text: str, known: set[str]) -> tuple[list[str], list[str]]:
    """Split model output into known up/down gene lists, order preserved."""
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    down = [t[1:].upper() for t in toks if t.startswith("-")]
    return [g for g in up if g in known], [g for g in down if g in known]


def reconstruct(
    text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted_expression, predicted_logfold_change).

    predicted_expr = baseline + residual; lfc = predicted_expr - ctrl_expr,
    both in log1p space, so the lfc is a natural-log fold change.
    """
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, set(gene_to_idx))
    residual = np.zeros_like(baseline, dtype=np.float32)

    if up or down:
        feats, ctrl_vals, idxs = [], [], []
        for is_up, lst in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(lst):
                i = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))]
                             + TASK_ONE_HOT)
                ctrl_vals.append(baseline[i])
                idxs.append(i)
        deltas = decoder(np.array(feats, dtype=np.float32),
                         np.array(ctrl_vals, dtype=np.float32))
        residual[idxs] = deltas

    predicted = baseline + residual
    return predicted, predicted - ctrl_expr


def load_mean_delta(path: str | Path) -> dict[str, float]:
    obj = json.loads(Path(path).read_text())
    if isinstance(obj, dict) and "genes" in obj and "deltas" in obj:
        obj = dict(zip(obj["genes"], obj["deltas"]))
    return {str(k).upper(): float(v) for k, v in obj.items()}
