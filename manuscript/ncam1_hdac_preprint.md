---
title: "HDAC inhibition specifically induces NCAM1 across 50 cancer cell lines"
author:
  - Munna Kumar
date: "7 December 2026 (v2)"
geometry: margin=2.5cm
fontsize: 11pt
linestretch: 1.15
colorlinks: true
linkcolor: NavyBlue
urlcolor: NavyBlue
header-includes:
  - \usepackage{microtype}
  - \usepackage{caption}
  - \captionsetup[figure]{font=small,labelfont=bf}
  - \usepackage{float}
---

\begin{center}
\small
Independent Researcher, Patna, Bihar, India\\[2pt]
ORCID: \href{https://orcid.org/0009-0008-7913-7056}{0009-0008-7913-7056} \quad Correspondence: \href{mailto:mail.kumar0609@gmail.com}{\texttt{mail.kumar0609@gmail.com}}\\[2pt]
Preprint DOI: \href{https://doi.org/10.5281/zenodo.24899445}{10.5281/zenodo.24899445}
\end{center}

\vspace{1em}

## Abstract

Chimeric antigen receptor (CAR) T cells require a threshold density of their
target antigen, and relapse is frequently driven by antigen loss. Raising
antigen density pharmacologically is an established strategy, demonstrated
individually for CD22, carcinoembryonic antigen, NKG2D ligands and
cancer-testis antigens, but no systematic survey has established which
mechanism classes raise which clinical targets. Using the published pseudobulk
differential-expression tables of Tahoe-100M, I examined 90 genes across
56,827 drug-dose-cell-line conditions covering 379 drugs and 50 cancer cell
lines from 13 organs. Counting associations naively yields 659 candidate
mechanism-antigen pairs. Almost all are non-specific: most mechanism classes
raise antigens no more often than they raise genes in general, and several
raise them less. After scoring each antigen against its own mechanism class's
transcriptional background, one association survives. HDAC inhibition raises
NCAM1 (CD56) by a median of 1.67 log2 units, the largest effect among all 90
genes tested and 22 times the class's own median, in 43 of 50 cell lines and
13 tumour types, carried by four structurally independent HDAC inhibitors. The
effect is dose-dependent and strengthens as treated cells survive, which
excludes cytotoxic stress as its cause. The strongest raw signal in the
dataset, CLDN6 under protein synthesis inhibitors, is reported here as a
failure because it occurs exclusively in dying cells. A second failure, SW 1271,
is reported for the same reason. The effect varies by tumour type: it is largest
in PANC-1, where NCAM1 is near-absent at baseline and rises dose-dependently to
a treated baseMean of 1018, and roughly a fifth of the panel median in SHP-77,
the one small-cell lung line in which the antigen is genuinely expressed. These
results are transcript-level; flow cytometry is required before NCAM1 induction
can be called a change in surface antigen.

\vspace{0.5em}

**Keywords:** CAR-T, antigen density, NCAM1, CD56, HDAC inhibitors, drug
repurposing, perturbation atlas

\vspace{1em}

## Background

CAR-T cells need a threshold density of their target antigen to kill, and
relapse after CAR-T therapy is frequently driven by antigen loss rather than
by loss of the T cells. Raising antigen density pharmacologically is therefore
an established strategy, demonstrated independently for several antigens.

Valproic acid raises NKG2D ligands on ovarian cancer cells and improves
killing by NKG2D CAR-T cells (Song et al., 2013), and the same drug raises
NKG2D ligands in acute myeloid leukaemia, improving CD123 and CLL-1 CAR-T
cytotoxicity (Wen et al., 2023). Sodium butyrate and 5-azacytidine induce
carcinoembryonic antigen on colorectal lines previously too antigen-low to be
killed, restoring anti-CEA CAR NK-92MI activity (Shiozawa et al., 2018). In a
phase II trial, azacitidine with vorinostat unmasked cancer-testis antigens on
patient AML blasts (Mussai et al., 2019). Chidamide, the HDAC inhibitor also
known as tucidinostat, raises surface CD22 across eight B-cell tumour lines,
and given orally as a priming therapy before CAR-T infusion it cleared
xenograft tumours that CAR-T alone did not (Yang et al., 2021). Class I HDAC
inhibitors separately improve CAR-T cells' own persistence and resistance to
exhaustion (Zhu et al., 2024).

Each of these studies examines one drug, one antigen and one disease. None
surveys the space systematically, so it is not known which of the many
available mechanism classes raise which clinical targets, in which tumour
types, or how often an apparent association is simply a drug switching on
transcription broadly. That is the question addressed here.

## Results

### Data and quality control

The analysis uses the published pseudobulk differential-expression tables of
Tahoe-100M, which report one DESeq2 result per drug, cell line and gene (Zhang
et al., 2025). Extracting 90 genes from all 1,026 shards returned 5,869,620
measured rows covering 379 drugs, 50 cancer cell lines drawn from 13 organs,
and 56,827 drug-dose-cell-line conditions.

Two filters were applied before any association was counted. Rows with a
DESeq2 adjusted *p*-value of NA, which arises from independent filtering, were
treated as untested rather than as non-significant. Rows with a baseMean below
10 were excluded as too lowly expressed to interpret: a gene with almost no
reads yields a large apparent fold change from very little evidence. The
necessity of the second filter is concrete. Mesothelin appeared at a log2 fold
change of 2.54 in one condition with a baseMean of 0.285, which is an assay
artifact rather than drug action. Across the dataset, 53.6% of rows carried an
NA adjusted *p*-value and 64.2% fell below the baseMean threshold.

Three controls establish that what remains is measurable signal. Eight genes
expressed in essentially no cancer line, comprising olfactory receptors, a
bitter taste receptor and keratin-associated proteins, were carried through
the whole analysis as nulls: of 521,744 null-gene rows, 775 passed the
expression and testability filters and 6 reached significance. The background
significant-up rate over all 1,860,562 tested gene-conditions was 4.78%.
Antigen-presentation genes behaved as known pharmacology predicts, with B2M,
HLA-A and TAP1 inducible across many conditions, while the cancer-testis
antigens CTAG1B, MAGEA1 and MAGEA3 were silent at baseline in most lines, as
they should be.

### Most mechanism-antigen associations are non-specific

Counting an association whenever at least two drugs of a mechanism class
significantly raised an antigen in at least five cell lines yields 659
class-antigen pairs across 50 antigens and 26 mechanism classes. Almost none
of them means what that count implies.

The reason is visible as soon as each class is compared against its own
transcriptional background. For every class, the rate at which it
significantly raises antigens can be set beside the rate at which it raises
the antigen-presentation control genes under identical conditions
(Table 1).

Table: Antigen induction against each mechanism class's own background.

| Mechanism class | Antigens raised | Control genes raised | Ratio |
|:----------------|----------------:|---------------------:|------:|
| HDAC inhibitor | 14.3% | 12.0% | 1.19 |
| MEK inhibitor | 9.6% | 17.1% | 0.56 |
| CDK inhibitor | 9.5% | 11.8% | 0.80 |
| Protein synthesis inhibitor | 9.0% | 12.4% | 0.72 |
| PI3K/AKT inhibitor | 7.5% | 11.2% | 0.67 |
| mTOR inhibitor | 5.6% | 6.9% | 0.82 |

Most classes raise antigens less often than they raise genes in general. A
class that appears to raise two thirds of the panel is usually a drug that
broadly increases transcription; cyclooxygenase inhibitors reaching 33 of 50
antigens in the uncorrected count is the clearest example. Asking whether a
class raises an antigen is the wrong question. The question that carries
information is whether it raises that antigen *more than it raises genes
generally*.

Each antigen was therefore rescored against the median and robust spread of
its own class's effects across all 90 genes, giving a specificity *z*. Of the
659 raw pairs, four reach a specificity *z* of 2 or more while being carried
by at least two drugs across at least ten cell lines.

### HDAC inhibition raises NCAM1 specifically

NCAM1 is the top-ranked gene of all 90 under HDAC inhibition, at a median log2
fold change of 1.67 against a class median across the panel of $-0.08$, which
is 22 times the class's own typical effect and a specificity *z* of 2.7
(Figure 1a). The association appears in 43 of 50 cell lines and across 13
tumour types, and is carried by four structurally independent HDAC inhibitors.
The second and third ranked genes, LYPD3 at 0.91 and IL3RA at 0.89, are far
behind, so the effect is not a general lift of surface antigens by this class.

![**NCAM1 induction is specific to the gene and is not explained by cytotoxicity.** (**a**) All 90 panel genes ranked by median log2 fold change across HDAC-inhibitor conditions that were expressed (baseMean $\geq$ 10) and testable (adjusted *p*-value not NA). NCAM1 is highlighted; the dashed line marks the class's own median across all genes. (**b**) NCAM1 log2 fold change under HDAC inhibitors, stratified by surviving cell fraction (treated / control cell counts). Points are drug-dose-cell-line conditions; bars are medians.](../figures/ncam1_specificity.png){width=100%}

The effect is dose-dependent in each drug that spans the dose range, which is
what distinguishes pharmacology from noise (Table 2).

Table: Dose-response for NCAM1, median log2 fold change.

| Drug | 0.05 $\mu$M | 0.5 $\mu$M | 5 $\mu$M |
|:-----|------------:|-----------:|---------:|
| Tucidinostat | +0.49 | +2.39 | +2.91 |
| Belinostat | +0.25 | +0.94 | +2.45 |
| Panobinostat | +2.15 | +2.26 | +2.65 |

Panobinostat is already near its maximum at the lowest dose, consistent with
its sub-nanomolar potency relative to the other two, so the ordering of the
three curves matches their known potencies rather than contradicting them.

The association also strengthens as treated cells survive, which is the
opposite of what a stress or death artifact produces (Figure 1b). Using the
ratio of treated to control cell counts recorded for each condition, the
median NCAM1 change rises from 1.50 below a survival ratio of 0.35, to 1.64
between 0.35 and 0.60, to 2.29 above 0.60, with the proportion of conditions
reaching significance rising from 61% to 69% to 84%. Across the dataset as a
whole the correlation between survival and log2 fold change is $-0.039$, so
cytotoxicity does not drive induction generally either.

The effect is a class effect rather than a property of one compound
(Figure 2). Three structurally independent HDAC inhibitors each raise NCAM1
across most cell lines, against a drug-background median of +0.48.

![**Three independent HDAC inhibitors raise NCAM1 across most cell lines.** Each point is one cell line; values are the median log2 fold change across that drug's doses. The comparator is the per-line median across all 376 non-HDAC-inhibitor drugs in the panel. The dashed line marks the dataset's significance threshold on $|\log_2$ fold change$|$; the solid line marks no change.](../figures/ncam1_hdac_class_effect.png){width=72%}

Whether the effect creates a target or amplifies an existing one depends on
the line. Splitting the 41 cell lines with at least two of the three HDAC
inhibitors measured at the median baseline, lines starting low rise from a
baseline of 15 to an estimated 53, while lines starting high rise from 121 to
1,035. Between 27% and 46% of lines cross a usable absolute threshold from
below, depending on where that threshold is placed.

### Findings that did not survive

Three of the four pairs reaching a specificity *z* of 2 fail on inspection,
and reporting why is as informative as the surviving result.

The strongest signal in the entire dataset is CLDN6 under protein synthesis
inhibitors, at a median log2 fold change of 3.98 and a specificity *z* of 7.1
across 24 cell lines. It is also inseparable from cell death. Every one of its
37 conditions carrying a survival measurement falls in the lowest survival
bin, below a treated-to-control ratio of 0.35, and there is no higher-survival
data for the pair at all. Its two contributing drugs, harringtonine and
homoharringtonine, belong to the same chemical family and are not independent.
On effect size alone this would have been the headline; on controls it cannot
be distinguished from a stress response.

CD22 under protein synthesis inhibitors reaches a specificity *z* of 2.4 but
behaves non-monotonically across survival bins, at 2.41, 0.23 and 2.38, which
no dose or exposure model explains. MAGEA3 under the drugs annotated as
mechanism unclear reaches a specificity *z* of 2.1, but that grouping contains
62 compounds with no shared mechanism and is not a class in any useful sense.

The antigens most prominent in the uncorrected ranking, including EPCAM,
CEACAM5, MET and TACSTD2, fall away entirely once scored against their
classes' own backgrounds. They are raised often, by many drugs, in many lines,
and no more often than genes in general.

## Discussion

The principal result is narrow by construction. Of 659 associations that a
conventional counting approach would report, one survives a specificity
correction and a cytotoxicity test. That attrition is the point: the published
literature on pharmacological antigen induction proceeds one drug and one
antigen at a time, and a systematic survey without a background correction
would mostly recover drugs that increase transcription broadly.

That HDAC inhibition raises surface antigens is established for CD22 and CD20.
The specific association with NCAM1 does not appear in the literature searched
here. Its plausibility rests on the same class effect, and its credibility on
the controls: dose-dependence in three drugs, a specificity *z* of 2.7 against
the class's own background, an anti-correlation with cytotoxicity, and
reproduction in 43 of 50 cell lines across 13 tumour types.

NCAM1 (CD56) is an active CAR target. If the transcript result translates to
surface protein, HDAC inhibitor priming before CAR-T infusion is a directly
testable combination, and the precedent for that trial design already exists
in the CD22 work.

## Tumour-type dependence and a cautionary line

Two lines named in the accompanying flow-cytometry protocol were examined
individually, together with the dataset's other small-cell lung line, because
the panel median conceals how much the effect varies by tumour type.

| Line | NCAM1 baseMean, all drugs | Rows passing baseMean $\geq$ 10 | HDACi median log2FC | Max treated baseMean | All-drug background |
|---|---|---|---|---|---|
| PANC-1 (pancreas) | 16.4 | 1038/1245 | **+4.41** | 1018 | +0.24 |
| SHP-77 (small cell lung) | 386.6 | 1268/1268 | **+0.38** | 1826 | $-$0.08 |
| SW 1271 (small cell lung) | 2.1 | 10/1265 | +4.16 | 39 | +4.10 |

PANC-1 shows the largest and cleanest effect in the dataset. NCAM1 is close to
absent at baseline and rises to a treated baseMean of 1018, with a monotonic
belinostat series of +0.58 at 0.05 $\mu$M (not significant), +1.90 at 0.5 $\mu$M
($p_{adj} = 3.5 \times 10^{-10}$) and +5.62 at 5 $\mu$M ($p_{adj} < 10^{-300}$).
The background across all drugs in that line is +0.24, so the effect is
specific as well as large.

SHP-77, in which NCAM1 is already well expressed, shows a much smaller increase:
+0.38, against a background of $-$0.08. The effect is therefore specific but
roughly a fifth of the panel median in the one small-cell lung line where the
antigen is genuinely present. Any clinical reading of this result should weigh
that: CD56 is a neuroendocrine marker, and the tumour type in which it is the
established target is the one where induction is weakest here.

SW 1271 is reported as a second failure, alongside CLDN6. Its apparent +4.16
is indistinguishable from its own all-drug background of +4.10, only ten of its
1265 NCAM1 rows clear the baseMean threshold, and no treated condition exceeds a
baseMean of 39. NCAM1 is not meaningfully expressed in that line, and the
fold changes are ratios of near-zero counts. The same filter that excluded the
MSLN artifact excludes this one.

A final note on annotation. Carbamazepine is assigned to the HDAC inhibitor
class in the dataset's own drug metadata. It is an anticonvulsant with marginal
HDAC activity, and it produced no NCAM1 change in either line ($-$0.11 in
PANC-1, $-$0.15 in SHP-77). It functions here as an unplanned negative control,
but its presence shows that mechanism-class assignments inherit the upstream
annotation's errors, and that class-level medians are diluted by members that
do not act through the stated mechanism.

Per-condition values for all three lines are in
`data/supplementary/supp_ncam1_protocol_lines.csv`.

## Limitations

This analysis measures transcripts, and CAR-T recognition depends on surface
protein. The gap between the two is not hypothetical here. Chidamide raises
surface CD22 more than twofold across eight B-cell lines while CD22 messenger
RNA, measured by qRT-PCR at three, six and nine days, does not change
significantly; the authors attribute the increase to post-transcriptional
effects on protein transport and distribution (Yang et al., 2021). A
differential-expression screen is therefore blind to that entire class of
effect, so absence from this map is not evidence of absence. The converse also
holds: the NCAM1 result reported here is a transcript result, and flow
cytometry is required before it can be called a change in surface antigen.

The data are cancer cell lines in monoculture. They carry no immune
compartment, no stroma and no pharmacokinetics, so the doses at which effects
appear here do not translate directly to exposures achievable in a patient.

The specificity score is computed against the 90-gene panel assayed, not the
whole transcriptome, so it measures how far an antigen stands above the other
panel genes under that mechanism rather than above all genes. A
whole-transcriptome background would be a stricter test.

Mechanism classes come from the dataset's own annotations. Groupings such as
"mechanism unclear" are heterogeneous, and at least one drug annotated as an
HDAC inhibitor, carbamazepine, is better known as an anticonvulsant with weak
HDAC activity; the NCAM1 result does not depend on it.

Finally, the design is observational across an existing atlas. Nothing here
establishes the mechanism by which HDAC inhibition acts on the NCAM1 locus.

## Methods

**Source data.** The pseudobulk differential-expression subset of Tahoe-100M
was read from its 1,026 published parquet shards. Each row is one DESeq2
result for a gene in one drug, dose and cell line, against the matched vehicle
control of the same plate. Drug annotations (targets, mechanism class,
approval status) and cell line annotations (organ, driver genes) were joined
from the dataset's own metadata tables.

**Gene panel.** 91 genes were requested and 90 returned: 70 clinical CAR-T,
antibody-drug-conjugate and T-cell-engager targets; 13 antigen-presentation
and pharmacology control genes; and 8 genes expressed in essentially no cancer
line, carried as nulls.

**Filters.** A row entered the analysis only with a baseMean of at least 10
and a non-missing adjusted *p*-value. An association required an adjusted
*p*-value below 0.05 and a log2 fold change above 0.5, the dataset's own
significance convention.

**Cytotoxicity.** Each condition's surviving fraction was taken as
`n_cells_trt` divided by `n_cells_ctrl`. The main analysis excludes conditions
below 0.35. Because the correlation between survival and log2 fold change is
$-0.039$ across the dataset, this threshold was kept deliberately lenient and
the pair count was recomputed at 0.00, 0.25, 0.35, 0.50 and 0.65 so that the
choice is visible rather than load-bearing.

**Specificity score.** For each mechanism class, the median and the median
absolute deviation of log2 fold change were computed across all panel genes
and all conditions of that class. Each gene's specificity *z* is its own
median effect minus the class median, divided by 1.4826 times that deviation.
A robust centre and scale were used because the effect distribution has heavy
tails. A pair was reported only at a *z* of at least 2 with at least two
distinct drugs of the class and at least ten cell lines.

**Extraction performance.** Filtered remote reads of these shards take about
215 seconds each, because the gene column carries no row-group statistics and
each shard holds 3,987 row groups, so a predicate pushdown degenerates into
roughly 32,000 range requests. Downloading each shard in a single stream and
querying it locally takes about 3 seconds, reducing the full extraction from
an estimated 61 hours to approximately 40 minutes.

## Declarations

**Competing interests.** The author is developing commercial applications of
pharmacological antigen-modulation screening.

**Funding.** This research received no specific grant from any funding agency
in the public, commercial or not-for-profit sectors.

**Data availability.** Tahoe-100M is publicly available and its dataset card
states a CC0 1.0 licence (Zhang et al., 2025). Derived tables supporting this
analysis, comprising the per-class specificity scores for all 1,695 class-gene
pairs, the uncorrected mechanism-antigen map, and the extracted 90-gene
differential-expression table, are available at \url{https://github.com/mailkumar0609-ai/phanetra}.

**Code availability.** Extraction and analysis notebooks, the statistical
controls and the integration tests are available at \url{https://github.com/mailkumar0609-ai/phanetra}.

## References

Mussai, F., Wheat, R., Sarrou, E., et al. (2019). Targeting the arginine
metabolic brake enhances immunotherapy for leukaemia. *International Journal
of Cancer*. https://doi.org/10.1002/ijc.32028

Shiozawa, M., Chang, C.-H., Huang, Y.-C., et al. (2018). Pharmacologically
upregulated carcinoembryonic antigen-expression enhances the cytolytic
activity of genetically-modified chimeric antigen receptor NK-92MI against
colorectal cancer cells. *BMC Immunology*.
https://doi.org/10.1186/s12865-018-0262-z

Song, D.-G., Ye, Q., Santoro, S., et al. (2013). Chimeric NKG2D CAR-expressing
T cell-mediated attack of human ovarian cancer is enhanced by histone
deacetylase inhibition. *Human Gene Therapy*.
https://doi.org/10.1089/hum.2012.143

Wen, J., Chen, Y., Yang, J., et al. (2023). Valproic acid increases CAR T cell
cytotoxicity against acute myeloid leukemia. *Journal for ImmunoTherapy of
Cancer*. https://doi.org/10.1136/jitc-2023-006857

Yang, X., Yu, Q., Xu, H., & Zhou, J. (2021). Upregulation of CD22 by Chidamide
promotes CAR T cells functionality. *Scientific Reports*.
https://doi.org/10.1038/s41598-021-00227-4

Zhang, J., Ubas, A., de Borja, R., Svensson, V., et al. (2025). Tahoe-100M: a
giga-scale single-cell perturbation atlas for context-dependent gene function
and cellular modeling. *bioRxiv*. https://doi.org/10.1101/2025.02.20.639398

Zhu, M., Han, Y., Gu, T., et al. (2024). Class I HDAC inhibitors enhance
antitumor efficacy and persistence of CAR-T cells by activation of the Wnt
pathway. *Cell Reports*. https://doi.org/10.1016/j.celrep.2024.114065
