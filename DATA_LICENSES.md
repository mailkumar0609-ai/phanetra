# Data provenance and licences

Write this down now, not when a customer's lawyer asks. Every dataset below is
free to use for research; they are **not** equally free to redistribute inside a
commercial product, and that distinction decides what can ship in a self-hosted
container.

| Source | Used for | Licence | Can it ship inside a paid product? |
|---|---|---|---|
| **CellGemma** (Google DeepMind) | the model itself | Apache 2.0 | **Yes.** Commercial use permitted, no share-alike. Keep the attribution. |
| **`assets/tahoe/`** (Google DeepMind) | stage-2 decoder + `mean_delta_global` | Apache 2.0 | **Yes.** Vendored here (692 KB) because without the baseline every prompt is wrong. |
| **Tahoe-100M** (Vevo / Arc Institute) | optional decoder or LoRA training | CC0 1.0 | **Yes.** Public domain dedication, no restrictions at all. |
| **DepMap / CCLE** (Broad Institute) | `neu` arm cell-line expression | CC BY 4.0 | **Yes, with attribution.** Credit the Broad and the release version. |
| **ChEMBL** (EMBL-EBI) | compound library, SMILES | CC BY-SA | **Caution.** Share-alike attaches to derived databases. Ship `scripts/build_data.py` and let the customer fetch, rather than baking the table in. |
| **Human Protein Atlas** | normal-tissue safety axis | CC BY-SA | **Caution.** Same reasoning as ChEMBL. `data/normal_tissue.csv` is a local working copy. |
| **GEO GSE313389** | `pos` arm tumour scRNA-seq | per-submitter terms; NCBI data generally unrestricted for research | **Check the series page.** GEO itself places no licence, but individual submissions can carry conditions. Verify before redistributing derived contexts. |

## The practical rule

Two tiers, and the line between them is share-alike:

- **Ships freely:** the code, the model weights, anything derived from Tahoe-100M,
  and DepMap-derived tables with attribution.
- **Fetched by the customer, not shipped:** ChEMBL and HPA derived tables. The
  build scripts exist precisely so the data lands on their machine from the
  original source, which keeps the share-alike obligation off your product.

`scripts/build_data.py compounds` queries the ChEMBL API rather than bulk-downloading
for this reason. It is a licensing decision, not a performance one.

## Before the first paying customer

Have a lawyer confirm the two CC BY-SA readings above. Share-alike on derived
databases is genuinely contested — the EU database right and US copyright treat
compilations differently, and reasonable people disagree about where a "derived
database" ends. An hour of advice now is cheaper than renegotiating a contract.

## Attribution block

Reproduce this wherever the product is distributed:

> Built on CellGemma (Google DeepMind, Apache 2.0). Cell line expression from the
> Cancer Dependency Map, Broad Institute (CC BY 4.0). Normal-tissue expression
> from the Human Protein Atlas. Compound data from ChEMBL, EMBL-EBI. Tumour
> single-cell data from NCBI GEO.
