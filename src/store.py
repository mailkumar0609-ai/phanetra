"""Load the ranked screen into DuckDB -- the whole serving layer.

One file, no DB server, queries in milliseconds. The GPU is only ever used in
the offline screen; the product serves precomputed rows. That is what makes
this runnable by one person at $20/month of hosting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def build(ranked: str, raw: str | None, db: str) -> None:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db)
    con.execute("DROP TABLE IF EXISTS ranked")
    con.execute(f"CREATE TABLE ranked AS SELECT * FROM read_parquet('{ranked}')")
    con.execute("CREATE INDEX IF NOT EXISTS idx_gene ON ranked(gene)")
    if raw and Path(raw).exists():
        con.execute("DROP TABLE IF EXISTS raw_predictions")
        con.execute(f"CREATE TABLE raw_predictions AS SELECT * FROM read_parquet('{raw}')")
    n, t = con.execute("SELECT count(*), count(DISTINCT gene) FROM ranked").fetchone()
    con.close()
    print(f"built {db}: {n} ranked rows across {t} targets")


def main() -> None:
    p = argparse.ArgumentParser(description="Build the DuckDB serving file.")
    p.add_argument("--ranked", default="out/ranked.parquet")
    p.add_argument("--raw", default="out/raw_predictions.parquet")
    p.add_argument("--db", default="out/screens.duckdb")
    a = p.parse_args()
    build(a.ranked, a.raw, a.db)


if __name__ == "__main__":
    main()
