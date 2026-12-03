"""Turn raw predictions into a defensible ranking.

Four axes, each computed per (target, compound):

  conditional   mean shift in the "pos" arm minus mean shift in the "neu" arm.
                High = conditional amplifier. This is the axis the published
                dual-context screen keys on.
  consensus     fraction of cell lines where the pos-arm shift clears
                --consensus-threshold. Kills single-line flukes, which matter
                because the published lab result itself varied by cell line.
  safety        penalty for on-target/off-tumour risk: the target's
                normal-tissue expression breadth. A booster that raises an
                antigen already present in heart or gut is a toxicity, not a hit.
  tcell         penalty if the compound is predicted to suppress effector
                T-cell fitness genes. A booster that kills your CAR-T is useless.

composite = w_c*z(conditional) + w_n*consensus - w_s*safety - w_t*tcell

Weights are CLI flags on purpose: let the customer re-weight. A black-box
single score is the fastest way to lose a scientist's trust.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and not np.isclose(sd, 0) else s * 0.0


def normal_tissue_risk(cfg: dict, table: str | None) -> dict[str, float]:
    risk = {t["gene"]: float(t.get("normal_tissue_risk", 0.5)) for t in cfg["targets"]}
    if table and Path(table).exists():
        df = pd.read_csv(table)
        # expected columns: gene, risk  (0-1, derived from HPA/GTEx breadth)
        risk.update({r.gene: float(r.risk) for r in df.itertuples()})
    return risk


def score(raw: pd.DataFrame, cfg: dict, args) -> pd.DataFrame:
    risk = normal_tissue_risk(cfg, args.normal_tissue)
    tgt = raw[raw.gene_class == "target"]
    n_lines = tgt.cell_line.nunique()

    # --- mean shift per (target, compound, context)
    keys = ["gene", "compound", "mechanism", "max_phase"]
    per_ctx = tgt.groupby(keys + ["arm", "cell_line"])["shift"].mean().reset_index()
    pos = per_ctx[per_ctx.arm == "pos"]
    neu = per_ctx[per_ctx.arm == "neu"]

    # Conditional lift = pos minus neu. HOW we subtract depends on the data:
    #
    #   paired   the same cell line appears in both arms (e.g. a line assayed
    #            with and without immune co-culture). Subtract within line --
    #            it cancels line-specific baseline differences.
    #   unpaired the usual case: the pos arm is patient tumour samples and the
    #            neu arm is cell lines, so NO identifier appears in both. Then
    #            the only valid comparison is group mean against group mean.
    #
    # Getting this wrong is silent: a paired subtraction on unpaired data
    # yields NaN for every compound, and the ranking collapses to whatever the
    # other axes happen to say.
    shared = set(pos.cell_line) & set(neu.cell_line)

    a_pos = pos.groupby(keys).agg(
        pos_mean=("shift", "mean"),
        lines_tested=("cell_line", "nunique"),
        lines_hit=("shift", lambda s: int((s > args.consensus_threshold).sum())),
    ).reset_index()
    a_neu = neu.groupby(keys).agg(neu_mean=("shift", "mean")).reset_index()
    agg = a_pos.merge(a_neu, on=keys, how="left")
    agg["neu_mean"] = agg.neu_mean.fillna(0.0)

    if shared:
        paired = (
            per_ctx[per_ctx.cell_line.isin(shared)]
            .pivot_table(index=keys + ["cell_line"], columns="arm", values="shift")
            .reset_index()
        )
        if {"pos", "neu"}.issubset(paired.columns):
            paired["delta"] = paired["pos"] - paired["neu"]
            agg = agg.merge(
                paired.groupby(keys)["delta"].mean().rename("conditional").reset_index(),
                on=keys, how="left",
            )
            print(f"paired conditional lift over {len(shared)} shared line(s)")
    if "conditional" not in agg.columns:
        print(
            f"unpaired conditional lift: {pos.cell_line.nunique()} pos contexts vs "
            f"{neu.cell_line.nunique()} neu contexts (no shared identifiers)"
        )
        agg["conditional"] = np.nan
    agg["conditional"] = agg.conditional.fillna(agg.pos_mean - agg.neu_mean)

    if agg.conditional.isna().all():
        raise SystemExit("conditional lift is NaN for every compound -- check arm labels")

    agg["consensus"] = agg.lines_hit / agg.lines_tested.clip(lower=1)

    # --- T-cell fitness penalty: mean suppression of effector genes, pos arm
    tc = raw[(raw.gene_class == "tcell_fitness") & (raw.arm == "pos")]
    tc_pen = (
        tc.groupby("compound")["shift"].mean().rename("tcell_shift").reset_index()
        if len(tc)
        else pd.DataFrame(columns=["compound", "tcell_shift"])
    )
    agg = agg.merge(tc_pen, on="compound", how="left")
    agg["tcell_shift"] = agg.tcell_shift.fillna(0.0)
    agg["tcell_penalty"] = (-agg.tcell_shift).clip(lower=0)  # only suppression is penalised

    # --- antigen-presentation bonus (reported, not scored, unless asked)
    ap = raw[(raw.gene_class == "antigen_presentation") & (raw.arm == "pos")]
    if len(ap):
        agg = agg.merge(
            ap.groupby("compound")["shift"].mean().rename("ap_shift").reset_index(),
            on="compound",
            how="left",
        )
    else:
        agg["ap_shift"] = 0.0
    agg["ap_shift"] = agg.ap_shift.fillna(0.0)

    agg["safety_risk"] = agg.gene.map(risk).fillna(0.5)

    agg["composite"] = (
        args.w_conditional * agg.groupby("gene")["conditional"].transform(zscore)
        + args.w_consensus * agg.consensus
        - args.w_safety * agg.safety_risk
        - args.w_tcell * agg.tcell_penalty
    )

    # Non-conditional = rises in the context-neutral arm too, with little extra
    # lift in the immune-context-positive arm. Usually a generic stressor.
    agg["flag"] = np.where(
        (agg.neu_mean > args.consensus_threshold) & (agg.conditional < args.consensus_threshold),
        "non-conditional (generic stressor?)",
        np.where(agg.tcell_penalty > 0.2, "T-cell suppressive", ""),
    )

    agg = agg.sort_values(["gene", "composite"], ascending=[True, False])
    agg["rank_in_target"] = agg.groupby("gene").cumcount() + 1
    agg.attrs["n_lines"] = n_lines
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description="Score a dual-context screen.")
    p.add_argument("--raw", default="out/raw_predictions.parquet")
    p.add_argument("--targets", default="config/targets.yaml")
    p.add_argument("--normal-tissue", default="data/normal_tissue.csv")
    p.add_argument("--consensus-threshold", type=float, default=0.15)
    p.add_argument("--w-conditional", type=float, default=1.0)
    p.add_argument("--w-consensus", type=float, default=0.6)
    p.add_argument("--w-safety", type=float, default=0.5)
    p.add_argument("--w-tcell", type=float, default=0.8)
    p.add_argument("--out", default="out/ranked.parquet")
    a = p.parse_args()

    raw = pd.read_parquet(a.raw)
    cfg = yaml.safe_load(Path(a.targets).read_text())
    ranked = score(raw, cfg, a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ranked.to_parquet(a.out, index=False)
    print(f"scored {len(ranked)} target-compound pairs across {ranked.gene.nunique()} targets")
    print(ranked.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
