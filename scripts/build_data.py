"""Turn the real downloads into the files the pipeline expects.

Four subcommands, each independent -- run whichever you have data for:

  compounds   ChEMBL API      -> data/compounds.csv       (name, SMILES, phase)
  safety      HPA tsv         -> data/normal_tissue.csv   (gene, risk 0-1)
  depmap      DepMap csv      -> data/depmap_matrix.csv + groups  (neu arm)
  h5ad        tumour .h5ad    -> annotated arm column     (pos arm)

Run from the repo root. Nothing here needs a GPU.

Note on the ChEMBL step: it pages the public API rather than bulk-downloading,
so you redistribute no ChEMBL-derived table with your product -- which keeps
the share-alike question out of your container. Ship this script, not its output.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# HPA Level -> weight. 'risk' = how broadly/strongly a target sits on normal tissue.
LEVEL_WEIGHT = {"High": 1.0, "Medium": 0.6, "Low": 0.25, "Not detected": 0.0}

# Tissues where an on-target/off-tumour hit is not survivable, weighted up.
# Everything unlisted weighs 1.0.
CRITICAL_TISSUES = {
    "heart": 3.0, "cardiac": 3.0,
    "lung": 2.5, "bronchus": 2.0,
    "liver": 2.0, "kidney": 2.0,
    "cerebral": 2.5, "cerebellum": 2.5, "hippocamp": 2.5, "brain": 2.5, "glial": 2.0,
    "bone marrow": 2.5,
    "esophagus": 1.5, "stomach": 1.5, "duodenum": 1.5, "small intestine": 1.5,
    "pancreas": 1.5, "adrenal": 1.5, "thyroid": 1.2,
}


# --------------------------------------------------------------------------
def cmd_compounds(a) -> None:
    """Page the ChEMBL API for approved / late-phase molecules with SMILES."""
    import urllib.parse
    import urllib.request
    import json

    base = "https://www.ebi.ac.uk/chembl/api/data"

    def get(path: str, params: dict, tries: int = 4):
        """ChEMBL's public API returns transient 500s. Retry before giving up."""
        url = f"{base}/{path}?{urllib.parse.urlencode(params)}"
        for i in range(tries):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    return json.load(r)
            except Exception as e:
                if i == tries - 1:
                    print(f"  giving up on {path} offset {params.get('offset')}: {e}")
                    return None
                time.sleep(2 * (i + 1))
        return None

    rows, offset = [], 0
    print(f"querying ChEMBL for max_phase >= {a.min_phase} ...")
    while len(rows) < a.limit:
        payload = get("molecule.json",
                      {"max_phase__gte": a.min_phase, "limit": a.page, "offset": offset})
        if payload is None:
            print("  download the ChEMBL SQLite dump instead and export the same columns.")
            break
        mols = payload.get("molecules", [])
        if not mols:
            break
        for m in mols:
            smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
            name = m.get("pref_name") or m.get("molecule_chembl_id")
            if not smi or not name:
                continue
            rows.append(
                {
                    "compound": name,
                    "smiles": smi,
                    "concentration": a.concentration,
                    "mechanism": "",  # fill from ChEMBL mechanism endpoint if wanted
                    "max_phase": m.get("max_phase") or 0,
                    "chembl_id": m.get("molecule_chembl_id"),
                }
            )
        offset += a.page
        print(f"  {len(rows)} molecules with SMILES")
        time.sleep(0.2)  # be polite to a free public API

    if not rows:
        sys.exit("no molecules retrieved -- nothing written")
    df = pd.DataFrame(rows).drop_duplicates("compound").head(a.limit)

    # --- mechanism of action: how you prioritise, since a full library will
    # --- never fit a free GPU quota. Epigenetic agents first for antigen work.
    if not a.skip_mechanism:
        print("\nfetching mechanisms of action ...")
        mech, off = {}, 0
        while True:
            payload = get("mechanism.json", {"limit": a.page, "offset": off})
            if payload is None:
                break
            recs = payload.get("mechanisms", [])
            if not recs:
                break
            for m in recs:
                cid, moa = m.get("molecule_chembl_id"), m.get("mechanism_of_action")
                if cid and moa and cid not in mech:
                    mech[cid] = moa
            off += a.page
            print(f"  {len(mech)} mechanisms")
            if off > 20000:
                break
            time.sleep(0.2)
        df["mechanism"] = df.chembl_id.map(mech).fillna("")
        known = int((df.mechanism != "").sum())
        print(f"  annotated {known}/{len(df)} compounds")

    out = DATA / "compounds.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {len(df)} compounds to {out}")
    if "mechanism" in df and (df.mechanism != "").any():
        top = df[df.mechanism != ""].mechanism.value_counts().head(8)
        print("\nmost common mechanisms:")
        print(top.to_string())


# --------------------------------------------------------------------------
def cmd_safety(a) -> None:
    """HPA normal_tissue -> a 0-1 breadth score per gene."""
    src = Path(a.hpa)
    if not src.exists():
        sys.exit(f"{src} not found. Download normal_tissue.tsv.zip -- see config/sources.yaml")

    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            inner = [n for n in z.namelist() if n.endswith(".tsv")][0]
            with z.open(inner) as fh:
                hpa = pd.read_csv(fh, sep="\t")
    else:
        hpa = pd.read_csv(src, sep="\t")

    gene_col = "Gene name" if "Gene name" in hpa.columns else hpa.columns[1]
    hpa = hpa[hpa.get("Reliability", "Approved").isin(
        ["Enhanced", "Supported", "Approved"]
    )] if "Reliability" in hpa.columns else hpa

    # Drop gradient/unusable annotations rather than scoring them as zero.
    hpa = hpa[hpa["Level"].isin(LEVEL_WEIGHT)]
    hpa["w"] = hpa["Level"].map(LEVEL_WEIGHT)

    # Weight by how badly you want to avoid hitting that tissue. A CAR-T that
    # cross-reacts with heart or lung kills the patient; one that hits skin or
    # colon is a manageable toxicity. A flat mean across 63 tissues would call
    # those equal, which is the mistake that gets a trial halted.
    tw = hpa["Tissue"].map(
        lambda t: next((w for k, w in CRITICAL_TISSUES.items() if k in str(t).lower()), 1.0)
    )
    hpa = hpa.assign(tw=tw, ww=hpa["w"] * tw)

    g = hpa.groupby(gene_col)
    risk = (g["ww"].sum() / g["tw"].sum()).clip(0, 1).round(3).rename("risk").reset_index()
    risk.columns = ["gene", "risk"]

    # Keep the worst single critical tissue visible -- a mean can hide a gene
    # that is High in heart and absent everywhere else.
    crit = hpa[hpa.tw > 1.0]
    worst = (
        crit.sort_values("w", ascending=False)
        .groupby(gene_col)
        .first()[["Tissue", "Level"]]
        .reset_index()
    )
    worst.columns = ["gene", "worst_critical_tissue", "worst_critical_level"]
    risk = risk.merge(worst, on="gene", how="left")
    risk["basis"] = "HPA normal_tissue IHC, critical-tissue-weighted mean"

    import yaml as _yaml
    tcfg = ROOT / "config" / "targets.yaml"
    targets = (
        [t["gene"] for t in _yaml.safe_load(tcfg.read_text())["targets"]]
        if tcfg.exists() else []
    )
    # --- RNA fallback: ~4,000 genes have no IHC antibody data at all, GPNMB and
    # --- DLL3 among them. Without this the safety axis silently scores them 0.5.
    if a.rna and Path(a.rna).exists():
        if Path(a.rna).suffix == ".zip":
            with zipfile.ZipFile(a.rna) as z:
                inner = [n for n in z.namelist() if n.endswith(".tsv")][0]
                with z.open(inner) as fh:
                    rna = pd.read_csv(fh, sep="\t")
        else:
            rna = pd.read_csv(a.rna, sep="\t")

        rcol = "Gene name" if "Gene name" in rna.columns else rna.columns[1]
        rna["tw"] = rna["Tissue"].map(
            lambda t: next((w for k, w in CRITICAL_TISSUES.items() if k in str(t).lower()), 1.0)
        )
        # Map nTPM onto the SAME absolute weights as the IHC levels, so an RNA
        # gene and an IHC gene mean the same thing. A percentile rank here is
        # actively wrong: most genes sit near zero nTPM, so a genuinely
        # restricted target like DLL3 (mean ~1.6 nTPM) lands mid-pack and gets
        # penalised as if it were broadly expressed.
        rna["w"] = pd.cut(
            rna["nTPM"],
            bins=[-1, 1, 5, 20, float("inf")],
            labels=[0.0, 0.25, 0.6, 1.0],
        ).astype(float)
        gr = rna.groupby(rcol)
        rna_risk = (
            gr.apply(lambda d: (d.w * d.tw).sum() / d.tw.sum(), include_groups=False)
        ).rename("rna_raw").reset_index()
        rna_risk.columns = ["gene", "rna_raw"]

        have = set(risk.gene)
        extra = rna_risk[~rna_risk.gene.isin(have)].copy()
        extra["risk"] = extra.rna_raw.clip(0, 1).round(3)
        extra["worst_critical_tissue"] = ""
        extra["worst_critical_level"] = ""
        extra["basis"] = "HPA RNA consensus (no IHC data), critical-tissue-weighted"
        risk = pd.concat([risk, extra[risk.columns]], ignore_index=True)
        print(f"added {len(extra)} genes from RNA consensus that have no IHC data")

    # Both populations stay on the same ABSOLUTE 0-1 scale: 0 = undetectable in
    # normal tissue, 1 = high everywhere, critical tissues weighted up. Most
    # genes land low, which is correct -- raise --w-safety in score.py rather
    # than stretching the scale and destroying its meaning.

    out = DATA / "normal_tissue.csv"
    if len(risk) < 1000:
        print(f"WARNING: only {len(risk)} genes parsed -- the real HPA file has ~13,000.")
        print("Refusing to overwrite the panel file with a partial table.")
        out = DATA / "normal_tissue_partial.csv"
    risk.to_csv(out, index=False)
    print(f"wrote {len(risk)} genes to {out}")
    if targets:
        sub = risk[risk.gene.isin(targets)]
        print("\nyour panel, recomputed from HPA (compare against the old guesses):")
        print(sub.to_string(index=False))


# --------------------------------------------------------------------------
def cmd_depmap(a) -> None:
    """DepMap expression -> matrix + groups csv for the neu arm."""
    expr = pd.read_csv(a.expression, index_col=0)
    expr.columns = [c.split(" (")[0].strip() for c in expr.columns]  # drop Entrez suffix
    expr = expr.loc[:, ~expr.columns.duplicated()]

    if a.models and Path(a.models).exists():
        models = pd.read_csv(a.models)
        id_col = "ModelID" if "ModelID" in models.columns else models.columns[0]
        name_col = next(
            (c for c in ["StrippedCellLineName", "CellLineName", "stripped_cell_line_name"]
             if c in models.columns),
            None,
        )
        if name_col:
            mapping = dict(zip(models[id_col], models[name_col]))
            expr.index = [str(mapping.get(i, i)) for i in expr.index]

    if a.lines:
        want = {l.upper() for l in a.lines}
        keep = [i for i in expr.index if str(i).upper() in want]
        if not keep:
            sys.exit(f"none of {a.lines} found. First few ids: {list(expr.index[:5])}")
        expr = expr.loc[keep]
        print(f"kept {len(keep)} lines: {keep}")

    # DepMap ships log2(TPM+1). CellGemma wants log1p (natural log) of
    # library-size-normalised expression, because mean_delta_global lives in
    # that space. Ranking is invariant to the base, but Mean Global prediction
    # is NOT -- so convert properly: log2 -> TPM -> ln(TPM+1).
    tpm = (2 ** expr - 1).clip(lower=0)
    mat = np.log1p(tpm).T.round(4)
    mat.index.name = "gene"
    mat.to_csv(DATA / "depmap_matrix.csv")

    groups = pd.DataFrame(
        {"cell_id": mat.columns, "cell_line": mat.columns, "arm": "neu"}
    )
    groups.to_csv(DATA / "depmap_groups.csv", index=False)
    print(f"wrote data/depmap_matrix.csv ({mat.shape[0]} genes x {mat.shape[1]} lines), "
          f"log1p space, max {float(mat.max().max()):.1f}")
    print("wrote data/depmap_groups.csv (all arm=neu)")
    print("\nnext: python src/cellsentence.py --matrix data/depmap_matrix.csv "
          "--groups data/depmap_groups.csv --mean-delta-global <path> --out out/contexts_neu.jsonl")


# --------------------------------------------------------------------------
def cmd_h5ad(a) -> None:
    """Tag a tumour .h5ad with the arm column cellsentence.py expects."""
    import anndata

    ad = anndata.read_h5ad(a.h5ad)
    print(f"{ad.n_obs} cells x {ad.n_vars} genes")
    print(f"obs columns: {list(ad.obs.columns)[:20]}")

    if a.celltype_key not in ad.obs:
        sys.exit(f"--celltype-key '{a.celltype_key}' not in obs. Pick one from the list above.")

    counts = ad.obs[a.celltype_key].value_counts()
    print(f"\ncell types:\n{counts.head(15).to_string()}")

    immune = [c for c in counts.index if any(
        k in str(c).lower() for k in ["t cell", "t-cell", "tcell", "nk", "myeloid",
                                      "macrophage", "dendritic", "b cell", "lymph"]
    )]
    frac = counts[immune].sum() / counts.sum() if immune else 0.0
    print(f"\nimmune-looking types: {immune}")
    print(f"immune fraction: {frac:.1%}")

    if frac < 0.02:
        print("\nWARNING: almost no immune cells. This sample cannot serve as a pos-arm "
              "context -- there is no immune signalling to amplify. Find another.")
    else:
        print("\nOK as a pos-arm context.")

    if a.tumour_key and a.tumour_key in ad.obs and a.tumour_value:
        keep = ad.obs[a.tumour_key].astype(str) == a.tumour_value
        ad = ad[keep].copy()
        print(f"\nsubset to {a.tumour_value}: {ad.n_obs} cells")

    ad.obs["arm"] = a.arm
    if a.line_key and a.line_key in ad.obs:
        ad.obs["cell_line"] = ad.obs[a.line_key].astype(str)
    else:
        ad.obs["cell_line"] = a.label

    out = Path(a.out)
    ad.write_h5ad(out)
    print(f"\nwrote {out} with arm='{a.arm}'")
    print("next: python src/cellsentence.py --h5ad "
          f"{out} --mean-delta-global <path> --out out/contexts_pos.jsonl")



# --------------------------------------------------------------------------
# Mechanism classes plausibly able to move surface-antigen expression.
# Epigenetic first -- that is where published antigen-induction precedent sits.
ANTIGEN_RELEVANT = [
    "histone deacetylase", "hdac", "histone methyltransferase", "demethylase",
    "bromodomain", "dna methyltransferase", "ezh2", "lysine methyltransferase",
    "proteasome", "gamma-secretase", "notch", "sirtuin",
    "interferon", "jak", "stat", "toll-like receptor", "sting",
    "mek", "erk", "raf", "mtor", "pi3k", "akt", "cdk", "gsk-3", "casein kinase",
    "aurora", "parp", "hsp90", "hdm2", "mdm2", "retinoic acid receptor",
    "vitamin d receptor", "ppar", "topoisomerase", "tyrosine kinase",
]


def cmd_prioritise(a) -> None:
    """Build a screening-ready library: mechanisms that plausibly move antigens.

    A full approved-drug library will never fit a free GPU quota, and most of
    it (antibiotics, antihistamines) has no plausible route to changing surface
    antigen expression. This narrows by mechanism BEFORE you spend GPU time.
    """
    import json
    import urllib.parse
    import urllib.request

    base = "https://www.ebi.ac.uk/chembl/api/data"

    def get(path, params, tries=4):
        url = f"{base}/{path}?{urllib.parse.urlencode(params)}"
        for i in range(tries):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    return json.load(r)
            except Exception as e:
                if i == tries - 1:
                    print(f"  failed {path} {params.get('offset','')}: {e}")
                    return None
                time.sleep(2 * (i + 1))
        return None

    print("scanning ChEMBL mechanisms ...")
    hits, off = {}, 0
    while True:
        payload = get("mechanism.json", {"limit": 1000, "offset": off})
        if payload is None:
            break
        recs = payload.get("mechanisms", [])
        if not recs:
            break
        for m in recs:
            moa = (m.get("mechanism_of_action") or "").lower()
            cid = m.get("molecule_chembl_id")
            if cid and any(k in moa for k in ANTIGEN_RELEVANT):
                hits.setdefault(cid, m.get("mechanism_of_action"))
        off += 1000
        if off % 3000 == 0:
            print(f"  scanned {off}, kept {len(hits)}")
        if off > 30000:
            break
        time.sleep(0.15)
    print(f"  {len(hits)} molecules with antigen-relevant mechanisms")

    print("\nfetching structures ...")
    rows, ids = [], list(hits)
    for i in range(0, len(ids), 50):
        chunk = ids[i : i + 50]
        payload = get("molecule.json",
                      {"molecule_chembl_id__in": ",".join(chunk), "limit": 50})
        if payload is None:
            continue
        for m in payload.get("molecules", []):
            smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
            if not smi:
                continue
            cid = m.get("molecule_chembl_id")
            rows.append({
                "compound": m.get("pref_name") or cid,
                "smiles": smi,
                "concentration": a.concentration,
                "mechanism": hits.get(cid, ""),
                "max_phase": m.get("max_phase") or 0,
                "chembl_id": cid,
            })
        time.sleep(0.1)

    if not rows:
        sys.exit("nothing retrieved")
    df = pd.DataFrame(rows).drop_duplicates("compound")
    # ChEMBL returns max_phase as str in some records
    df["max_phase"] = pd.to_numeric(df["max_phase"], errors="coerce").fillna(0)
    if a.min_phase:
        before = len(df)
        df = df[df.max_phase >= a.min_phase]
        print(f"  phase >= {a.min_phase}: {len(df)}/{before} kept")
    out = DATA / a.out_name
    df.to_csv(out, index=False)
    print(f"\nwrote {len(df)} compounds to {out}")
    print(df.mechanism.value_counts().head(12).to_string())


# --------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Build real pipeline inputs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compounds", help="ChEMBL -> data/compounds.csv")
    c.add_argument("--min-phase", type=int, default=2)
    c.add_argument("--limit", type=int, default=3000)
    c.add_argument("--concentration", default="0.5 uM")
    c.add_argument("--page", type=int, default=1000, help="API page size")
    c.add_argument("--skip-mechanism", action="store_true")
    c.set_defaults(fn=cmd_compounds)

    s = sub.add_parser("safety", help="HPA -> data/normal_tissue.csv")
    s.add_argument("--hpa", required=True, help="normal_tissue.tsv or .zip")
    s.add_argument("--rna", help="rna_tissue_consensus.tsv.zip -- fallback for genes with no IHC")
    s.set_defaults(fn=cmd_safety)

    d = sub.add_parser("depmap", help="DepMap -> neu-arm matrix + groups")
    d.add_argument("--expression", required=True)
    d.add_argument("--models", help="Model.csv, to map ACH ids to names")
    d.add_argument("--lines", nargs="*", help="e.g. CAL62 SW1736 8505C BCPAP")
    d.set_defaults(fn=cmd_depmap)

    h = sub.add_parser("h5ad", help="tag tumour h5ad for the pos arm")
    h.add_argument("--h5ad", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--arm", default="pos")
    h.add_argument("--celltype-key", default="cell_type")
    h.add_argument("--tumour-key", help="obs column to subset on")
    h.add_argument("--tumour-value", help="value to keep")
    h.add_argument("--line-key", help="obs column holding sample/line id")
    h.add_argument("--label", default="tumour", help="used when --line-key is absent")
    h.set_defaults(fn=cmd_h5ad)

    pr = sub.add_parser("prioritise", help="mechanism-filtered screening library")
    pr.add_argument("--min-phase", type=int, default=0, help="0 keeps tool compounds too")
    pr.add_argument("--concentration", default="0.5 uM")
    pr.add_argument("--out-name", default="compounds_priority.csv")
    pr.set_defaults(fn=cmd_prioritise)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
