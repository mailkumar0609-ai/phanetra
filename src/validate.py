"""Validation + failure diagnosis.

Two jobs:

  evaluate()  does the ranking recover known boosters?
  diagnose()  if not, WHICH part is broken?

The second matters more than it looks. The three failure modes need completely
different fixes, and they are indistinguishable from the headline number:

  RANKING   known hits exist in the screen but score badly -> your scoring
            weights are wrong. Fix: re-weight score.py. Costs nothing.
  MAGNITUDE hits rank fine but predicted sizes don't track measured effect
            -> rank features are too coarse. Fix: train the stage-2
            ExpressionDecoder. Hours on a free GPU.
  CONTEXT   works on one target/indication, fails on another -> the base model
            generalises poorly to your slice. Fix: QLoRA adapter. Days.

Training before you know which one you have is how a solo project burns a
month and ends up at the same number it started from.

Truth-set file: CSV with gene,compound[,measured][,note]
  `measured` is optional -- a lab-measured effect size (e.g. fold change in
  surface protein by flow). Without it, MAGNITUDE cannot be assessed and the
  diagnosis says so rather than guessing.

  measured == 0 marks a NEGATIVE: a compound the lab tested and found did
  nothing. Negatives matter as much as hits. A screener that puts a known dud
  in its top 20 will waste a bench slot every time, and precision@k alone
  cannot see that -- it only counts what it got right.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

MIN_ENRICHMENT = 3.0  # below this, the ranking is not worth shipping


def evaluate(ranked: pd.DataFrame, truth: pd.DataFrame, ks=(10, 20, 50)) -> pd.DataFrame:
    rows = []
    if "measured" in truth.columns:
        truth = truth.copy()
        truth["_is_hit"] = truth.measured > 0
    else:
        truth = truth.assign(_is_hit=True)

    for gene, t in truth.groupby("gene"):
        hits = set(t[t._is_hit].compound)
        if not hits:
            rows.append({"gene": gene, "note": "truth set has no positives for this target"})
            continue
        sub = (
            ranked[ranked.gene == gene]
            .sort_values("composite", ascending=False)
            .reset_index(drop=True)
        )
        if sub.empty:
            rows.append({"gene": gene, "note": "target not in screen"})
            continue
        present = hits & set(sub.compound)
        if not present:
            rows.append({"gene": gene, "note": "no truth compounds present in screen"})
            continue
        n_total, n_hits = len(sub), len(present)
        base = n_hits / n_total
        rec = {"gene": gene, "compounds_screened": n_total, "known_hits": n_hits}
        for k in ks:
            top = set(sub.head(k).compound)
            p = len(top & hits) / k
            rec[f"precision@{k}"] = round(p, 3)
            rec[f"recall@{k}"] = round(len(top & hits) / n_hits, 3)
            rec[f"enrichment@{k}"] = round(p / base, 2) if base else None
        ranks = [int(sub.index[sub.compound == c][0]) + 1 for c in present]
        rec["median_rank_of_known_hits"] = int(np.median(ranks))
        rows.append(rec)
    return pd.DataFrame(rows)


def diagnose(ranked: pd.DataFrame, truth: pd.DataFrame, res: pd.DataFrame) -> list[str]:
    """Return human-readable findings, each naming the fix."""
    out: list[str] = []
    failed: list[str] = []  # which modes fired, in fix order
    scored = res[res.get("enrichment@20").notna()] if "enrichment@20" in res else pd.DataFrame()
    if scored.empty:
        return ["No target had both a screen and known hits -- nothing to diagnose."]

    # ---------- RANKING: are hits penalised by the composite, not the model? ----
    rank_problems = []
    for gene, t in truth.groupby("gene"):
        sub = ranked[ranked.gene == gene]
        if sub.empty:
            continue
        hits = set(t.compound) & set(sub.compound)
        if not hits:
            continue
        by_comp = sub.sort_values("composite", ascending=False).reset_index(drop=True)
        by_cond = sub.sort_values("conditional", ascending=False).reset_index(drop=True)
        for c in hits:
            r_comp = int(by_comp.index[by_comp.compound == c][0]) + 1
            r_cond = int(by_cond.index[by_cond.compound == c][0]) + 1
            if r_cond <= 20 < r_comp:
                row = sub[sub.compound == c].iloc[0]
                rank_problems.append(
                    f"    {gene}/{c}: rank {r_cond} on raw conditional lift but "
                    f"{r_comp} after scoring "
                    f"(safety_risk={row.safety_risk:.2f}, tcell_penalty={row.tcell_penalty:.2f})"
                )
    if rank_problems:
        failed.append("RANKING")
        out.append(
            "RANKING failure -- the model found these, your scoring buried them:\n"
            + "\n".join(rank_problems[:8])
            + "\n  FIX: lower --w-safety / --w-tcell in score.py and re-run. "
            "Costs seconds. Do NOT train anything for this."
        )

    # ---------- MAGNITUDE: do predicted sizes track measured effect? ------------
    if "measured" in truth.columns and truth.measured.notna().any():
        m = truth.dropna(subset=["measured"])[["gene", "compound", "measured"]].merge(
            ranked[["gene", "compound", "conditional"]], on=["gene", "compound"], how="inner"
        )
        if len(m) >= 5:
            rho = m.conditional.corr(m.measured, method="spearman")
            if pd.isna(rho):
                out.append(
                    "MAGNITUDE unassessable -- the correlation is undefined, which means "
                    "predicted values have no variance across the truth compounds. That is "
                    "a RANKING problem upstream, not a magnitude one. Fix scoring first."
                )
            elif rho < 0.4:
                failed.append("MAGNITUDE")
                out.append(
                    f"MAGNITUDE failure -- Spearman(predicted, measured) = {rho:.2f} "
                    f"over {len(m)} pairs.\n"
                    "  Ranks are too coarse to express effect size.\n"
                    "  FIX: train the stage-2 ExpressionDecoder "
                    "(scripts/train_decoder.py). Hours on a free GPU."
                )
            else:
                out.append(
                    f"Magnitude OK -- Spearman(predicted, measured) = {rho:.2f} "
                    f"over {len(m)} pairs."
                )
        else:
            out.append(
                f"MAGNITUDE unassessed -- only {len(m)} truth rows carry a `measured` "
                "column. Need 5+. Add measured effect sizes from flow cytometry."
            )
    else:
        out.append(
            "MAGNITUDE unassessed -- truth set has no `measured` column, so whether "
            "predicted sizes track real ones is unknown. Add one before considering "
            "decoder training."
        )

    # ---------- DISCRIMINATION: are tested duds ranked below tested hits? -------
    if "measured" in truth.columns:
        neg = truth[truth.measured == 0]
        pos = truth[truth.measured > 0]
        if len(neg) and len(pos):
            bad = []
            for gene in truth.gene.unique():
                sub = (ranked[ranked.gene == gene]
                       .sort_values("composite", ascending=False)
                       .reset_index(drop=True))
                if sub.empty:
                    continue
                def rk(c):
                    i = sub.index[sub.compound == c]
                    return int(i[0]) + 1 if len(i) else None
                pr = {c: rk(c) for c in pos[pos.gene == gene].compound}
                nr = {c: rk(c) for c in neg[neg.gene == gene].compound}
                pr = {k: v for k, v in pr.items() if v}
                nr = {k: v for k, v in nr.items() if v}
                if not pr or not nr:
                    continue
                inversions = [(n, v, p, pv) for n, v in nr.items()
                              for p, pv in pr.items() if v < pv]
                worst_pos = max(pr.values())
                for n, v, p, pv in inversions[:4]:
                    bad.append(f"    {gene}: dud {n} ranks {v}, above confirmed hit {p} at {pv}")
                if not inversions:
                    out.append(
                        f"Discrimination OK ({gene}) -- every tested dud ranks below every "
                        f"confirmed hit (hits worst at {worst_pos}, duds at "
                        f"{sorted(nr.values())})."
                    )
            if bad:
                failed.append("DISCRIMINATION")
                out.append(
                    "DISCRIMINATION failure -- compounds the lab tested and found inert "
                    "are outranking confirmed hits:\n" + "\n".join(bad)
                    + "\n  This is invisible to precision@k, which only counts what you got "
                    "right.\n  FIX: it is almost always the scoring weights, not the model. "
                    "Re-weight first."
                )

    # ---------- CONTEXT: does performance swing between targets? ----------------
    if len(scored) >= 2:
        e = scored["enrichment@20"].astype(float)
        good = scored[e >= MIN_ENRICHMENT].gene.tolist()
        bad = scored[e < MIN_ENRICHMENT].gene.tolist()
        if good and bad:
            failed.append("CONTEXT")
            out.append(
                f"CONTEXT failure -- works on {good}, fails on {bad}.\n"
                "  The base model generalises unevenly across your slice.\n"
                "  FIX: QLoRA adapter on perturbation data for the failing context "
                "(Tahoe-100M, CC0). Days, not hours -- and only worth it once "
                "RANKING above is clean."
            )
        elif not bad:
            out.append(
                f"Context OK -- all {len(scored)} targets clear {MIN_ENRICHMENT}x "
                "enrichment@20."
            )

    # ---------- verdict ---------------------------------------------------------
    worst = float(scored["enrichment@20"].astype(float).min())
    if not failed and worst >= MIN_ENRICHMENT:
        out.append(
            f"VERDICT: ship it. Worst enrichment@20 = {worst:.1f}x, no failure mode fired. "
            "No training needed -- spend the time on data coverage instead."
        )
    elif failed == ["MAGNITUDE"] and worst >= MIN_ENRICHMENT:
        out.append(
            f"VERDICT: ranking is sound (worst enrichment@20 = {worst:.1f}x) but effect "
            "sizes are not. This is the one case where training IS the right call: "
            "train the stage-2 decoder, nothing larger."
        )
    else:
        order = " then ".join(failed) if failed else "scoring"
        out.append(
            f"VERDICT: do not train the base model. Worst enrichment@20 = {worst:.1f}x. "
            f"Fix {order} -- in that order, cheapest first. Re-run this after each fix; "
            "a later mode often disappears once an earlier one is fixed."
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Measure recovery of known boosters and diagnose.")
    p.add_argument("--ranked", default="out/ranked.parquet")
    p.add_argument("--truth", required=True, help="CSV: gene,compound[,measured]")
    p.add_argument("--out", default="out/validation.csv")
    p.add_argument("--no-diagnose", action="store_true")
    a = p.parse_args()

    ranked = pd.read_parquet(a.ranked)
    truth = pd.read_csv(a.truth)
    res = evaluate(ranked, truth)
    res.to_csv(a.out, index=False)
    print(res.to_string(index=False))

    if not a.no_diagnose:
        print("\n" + "=" * 72)
        print("DIAGNOSIS")
        print("=" * 72)
        for line in diagnose(ranked, truth, res):
            print("\n" + line)

    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
