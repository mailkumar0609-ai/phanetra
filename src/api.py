"""FastAPI serving layer + plate-map export.

Run:  uvicorn api:app --reload --app-dir src
Then: http://127.0.0.1:8000/
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

DB = os.environ.get("SCREEN_DB", "out/screens.duckdb")
WEB = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="Phanetra", version="0.1.0")

DISCLAIMER = (
    "Research use only. Hypothesis-generating predictions from a computational "
    "model; not validated results and not for clinical or diagnostic use. "
    "Every candidate requires wet-lab confirmation of surface protein by flow cytometry."
)


def q(sql: str, params: list | None = None) -> pd.DataFrame:
    if not Path(DB).exists():
        raise HTTPException(503, f"{DB} not built yet -- run the pipeline first")
    con = duckdb.connect(DB, read_only=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()


@app.get("/")
def index():
    f = WEB / "index.html"
    if not f.exists():
        raise HTTPException(404, "web/index.html missing")
    return FileResponse(f)


@app.get("/api/targets")
def targets():
    df = q(
        # ordered by strongest conditional signal, so the first thing a visitor
        # sees is the target with something to show
        "SELECT gene, count(*) AS compounds, max(lines_tested) AS lines, "
        "round(max(safety_risk),2) AS safety_risk, round(max(conditional),3) AS top_lift "
        "FROM ranked GROUP BY gene ORDER BY top_lift DESC, gene"
    )
    return {"disclaimer": DISCLAIMER, "targets": df.to_dict("records")}


@app.get("/api/screen")
def screen(target: str, limit: int = 25, hide_flagged: bool = False):
    sql = (
        "SELECT rank_in_target AS rank, compound, mechanism, max_phase, "
        "round(composite,3) AS score, round(conditional,3) AS conditional, "
        "round(consensus,2) AS consensus, lines_hit, lines_tested, "
        "round(ap_shift,3) AS antigen_presentation, round(tcell_penalty,3) AS tcell_penalty, "
        "flag FROM ranked WHERE gene = ? "
    )
    if hide_flagged:
        sql += "AND flag = '' "
    sql += "ORDER BY composite DESC LIMIT ?"
    df = q(sql, [target, limit])
    if df.empty:
        raise HTTPException(404, f"no results for target {target}")
    return {"target": target, "disclaimer": DISCLAIMER, "rows": df.to_dict("records")}


@app.get("/api/platemap.csv")
def platemap(target: str, top: int = 20, replicates: int = 3):
    """96-well layout: top-N candidates x replicates, plus vehicle controls.

    This is the thing a lab actually uses tomorrow morning -- the ranking is
    only the means to it.
    """
    df = q(
        "SELECT compound, mechanism, round(composite,3) AS score FROM ranked "
        "WHERE gene = ? ORDER BY composite DESC LIMIT ?",
        [target, top],
    )
    if df.empty:
        raise HTTPException(404, f"no results for target {target}")

    wells, rows_, cols = [], "ABCDEFGH", range(1, 13)
    items = [(r.compound, r.mechanism, r.score) for r in df.itertuples()] * replicates
    items += [("VEHICLE (DMSO)", "control", 0.0)] * 6
    for i, (comp, mech, sc) in enumerate(items[: len(rows_) * len(cols)]):
        wells.append(
            {
                "well": f"{rows_[i // 12]}{(i % 12) + 1}",
                "target": target,
                "compound": comp,
                "mechanism": mech,
                "score": sc,
                "replicate": i // top + 1 if comp != "VEHICLE (DMSO)" else "",
                "readout": "surface protein by flow cytometry at 48h",
            }
        )
    buf = io.StringIO()
    pd.DataFrame(wells).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="platemap_{target}.csv"'},
    )
