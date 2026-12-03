"""Dual-context virtual screen driver.

For every (compound x context) pair, ask the model how the readout genes shift.
Contexts come in two arms:

    arm = "pos"   immune-context-positive  (tumour with TIL infiltration /
                  weak interferon tone, or your CAR-T co-culture state)
    arm = "neu"   immune-context-neutral   (isolated tumour line, no immune
                  context)

A compound that raises the antigen in BOTH arms is usually a generic stressor.
A compound that raises it only in "pos" is a conditional amplifier -- that is
the class the published work found, and the class worth a bench slot.

Output: one parquet of long-form predictions. No scoring here; scoring is a
separate step so you can re-weight without re-running the GPU.

TWO-STAGE SCREENING (how to fit a free GPU quota)
-------------------------------------------------
A full screen at high confidence does not fit 30 GPU-hours. Split it:

  stage 1  every compound, --n-samples 1, fewest contexts. Noisy, but enough
           to rank. ~1/6 the cost.
  stage 2  only the top candidates from stage 1, --n-samples 3, all contexts.
           Precise where precision matters.

    python src/screen.py ... --n-samples 1 --out out/stage1.parquet
    python src/score.py --raw out/stage1.parquet --out out/ranked1.parquet
    python src/screen.py ... --n-samples 3 --top-from out/ranked1.parquet \
        --top-n 60 --out out/stage2.parquet

--top-from always keeps the truth-set compounds regardless of their stage-1
rank. Dropping them would make validation silently impossible -- you would
measure zero and conclude the model failed, when in fact you never asked it.

CHECKPOINTING
-------------
A real screen runs for hours. Free GPUs do not: Colab drops sessions without
warning and Kaggle caps at 12h. So results are flushed to a shard directory as
they are produced, and --resume skips every (compound, context) pair already
done. A dropped session costs you minutes, not the whole run.

    python src/screen.py ... --out out/raw.parquet          # start
    python src/screen.py ... --out out/raw.parquet --resume # after a drop
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml

import backends


def load_contexts(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_compounds(path: str) -> pd.DataFrame:
    """CSV: compound[,smiles,concentration,mechanism,max_phase].

    `smiles` matters -- CellGemma's drug block takes Drug name, Drug SMILES and
    an explicit-unit Concentration. Pull SMILES from ChEMBL when you build the
    real library; a missing one weakens the prompt.
    """
    df = pd.read_csv(path)
    if "compound" not in df.columns:
        raise SystemExit("compounds csv needs a 'compound' column")
    for col, default in (
        ("mechanism", ""),
        ("max_phase", 0),
        ("smiles", ""),
        ("concentration", "0.5 uM"),
    ):
        if col not in df.columns:
            df[col] = default
    if (df["smiles"].astype(str).str.len() == 0).all():
        print("WARNING: no SMILES in the compound library -- prompts will omit structure.")
    return df


def readout_genes(cfg: dict, targets: list[str] | None) -> tuple[list[str], dict]:
    wanted = [t["gene"] for t in cfg["targets"]]
    if targets:
        wanted = [g for g in wanted if g in set(targets)]
        if not wanted:
            raise SystemExit(f"none of {targets} are in config/targets.yaml")
    ap = cfg.get("antigen_presentation_set", [])
    tc = cfg.get("tcell_fitness_set", [])
    classes = {g: "target" for g in wanted}
    classes.update({g: "antigen_presentation" for g in ap})
    classes.update({g: "tcell_fitness" for g in tc})
    return list(dict.fromkeys(wanted + ap + tc)), classes


def run(args) -> None:
    cfg = yaml.safe_load(Path(args.targets).read_text())
    contexts = load_contexts(args.contexts)
    compounds = load_compounds(args.compounds)
    genes, gene_class = readout_genes(cfg, args.target)

    planted = {}
    if args.planted:
        pl = pd.read_csv(args.planted)
        planted = {(r.compound, r.gene): float(r.shift) for r in pl.itertuples()}

    backend = (
        backends.MockBackend(planted=planted)
        if args.backend == "mock"
        else backends.CellGemmaBackend(four_bit=args.four_bit, n_samples=args.n_samples)
    )

    # --- stage 2: restrict to what stage 1 ranked highly --------------------
    if args.top_from:
        prev = pd.read_parquet(args.top_from)
        keep = set(
            prev.sort_values("composite", ascending=False)
            .groupby("gene").head(args.top_n).compound
        )
        protected = set()
        if args.truth:
            protected = set(pd.read_csv(args.truth).compound)
            keep |= protected
        before = len(compounds)
        compounds = compounds[compounds.compound.isin(keep)]
        print(f"stage 2: {len(compounds)}/{before} compounds "
              f"(top {args.top_n} per target" +
              (f" + {len(protected & set(compounds.compound))} truth compounds)" if protected else ")"))
        if protected:
            missing = protected - set(compounds.compound)
            if missing:
                print(f"  WARNING: truth compounds absent from the library: {missing}")

    pairs = [(c, ctx) for c in compounds.itertuples() for ctx in contexts]
    print(
        f"{len(compounds)} compounds x {len(contexts)} contexts = {len(pairs)} calls, "
        f"{len(genes)} readout genes, backend={args.backend}"
    )

    # --- resume: drop pairs already on disk ---------------------------------
    shard_dir = Path(args.out).with_suffix("") / "shards"
    done: set[tuple[str, str]] = set()
    if args.resume and shard_dir.exists():
        prev = [pd.read_parquet(f) for f in sorted(shard_dir.glob("*.parquet"))]
        if prev:
            d = pd.concat(prev, ignore_index=True)
            done = set(zip(d.compound, d.context))
            print(f"resuming: {len(done)} pairs already done in {shard_dir}")
    elif shard_dir.exists() and any(shard_dir.glob("*.parquet")):
        raise SystemExit(
            f"{shard_dir} already holds shards from an earlier run.\n"
            "Pass --resume to continue it, or delete the directory to start over."
        )
    if done:
        before = len(pairs)
        pairs = [(c, ctx) for c, ctx in pairs if (c.compound, ctx["context"]) not in done]
        print(f"  {before - len(pairs)} skipped, {len(pairs)} remaining")
        if not pairs:
            print("nothing left to do")
            _merge(shard_dir, args.out)
            return
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Each run gets its own shard prefix. Restarting the numbering would
    # overwrite the shards that survived the crash you are resuming from --
    # which silently DELETES completed work while reporting success.
    run_id = time.strftime("%Y%m%d-%H%M%S")
    rows, shard_n, t0 = [], 0, time.time()
    for i in range(0, len(pairs), args.batch_size):
        chunk = pairs[i : i + args.batch_size]
        preds = backend.predict_batch(
            [ctx["source"] for _, ctx in chunk],
            [ctx["mean_global"] for _, ctx in chunk],
            [
                {
                    "name": c.compound,
                    "smiles": str(c.smiles),
                    "concentration": str(c.concentration),
                }
                for c, _ in chunk
            ],
            genes,
            metas=[{"arm": ctx["arm"], "cell_line": ctx["cell_line"]} for _, ctx in chunk],
        )
        for (c, ctx), pred in zip(chunk, preds):
            for gene, shift in pred.items():
                rows.append(
                    {
                        "compound": c.compound,
                        "mechanism": c.mechanism,
                        "max_phase": c.max_phase,
                        "context": ctx["context"],
                        "cell_line": ctx["cell_line"],
                        "arm": ctx["arm"],
                        "gene": gene,
                        "gene_class": gene_class[gene],
                        "shift": shift,
                    }
                )
        n_done = min(i + args.batch_size, len(pairs))
        if len(rows) >= args.checkpoint_rows or n_done >= len(pairs):
            shard = shard_dir / f"shard_{run_id}_{shard_n:05d}.parquet"
            pd.DataFrame(rows).to_parquet(shard, index=False)
            shard_n += 1
            rows = []
            rate = n_done / max(time.time() - t0, 1e-6)
            eta = (len(pairs) - n_done) / rate / 3600 if rate else 0
            print(f"  {n_done}/{len(pairs)} pairs | {rate*3600:.0f}/h | "
                  f"eta {eta:.1f}h | checkpointed -> {shard.name}", flush=True)

    _merge(shard_dir, args.out)


def _merge(shard_dir: Path, out: str) -> None:
    shards = sorted(shard_dir.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {shard_dir}")
    df = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
    o = Path(out)
    o.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(o, index=False)
    print(f"\nmerged {len(shards)} shards -> {len(df)} prediction rows in {o}")
    print(f"(shards kept in {shard_dir} -- delete when you are happy with the merge)")


def main() -> None:
    p = argparse.ArgumentParser(description="Run a dual-context virtual screen.")
    p.add_argument("--contexts", required=True, help="JSONL from cellsentence.py")
    p.add_argument("--compounds", required=True, help="CSV with compound[,mechanism,max_phase]")
    p.add_argument("--targets", default="config/targets.yaml")
    p.add_argument("--target", action="append", help="limit to one gene (repeatable)")
    p.add_argument("--backend", choices=["mock", "cellgemma"], default="mock")
    p.add_argument("--four-bit", action="store_true", help="4-bit load (16GB card)")
    p.add_argument(
        "--n-samples",
        type=int,
        default=3,
        help="generations averaged per call; sampling is stochastic (temp 0.7)",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--planted", help="mock only: CSV compound,gene,shift ground truth")
    p.add_argument("--top-from", help="stage 2: a ranked parquet from stage 1")
    p.add_argument("--top-n", type=int, default=60, help="compounds per target to carry forward")
    p.add_argument("--truth", help="truth CSV whose compounds are never dropped by --top-from")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")
    p.add_argument("--checkpoint-rows", type=int, default=5000,
                   help="flush a shard after this many prediction rows")
    p.add_argument("--out", default="out/raw_predictions.parquet")
    run(p.parse_args())


if __name__ == "__main__":
    main()
