# Novelty of HDAC-inhibitor-mediated antigen upregulation for CAR-T

## Verdict

Using epigenetic drugs to raise a CAR-T target antigen is an established,
actively published strategy, demonstrated independently for at least five
antigens since 2013. The specific instance this project found — HDAC
inhibitors raising NCAM1/CD56 on solid-tumour cells — does not appear in the
literature searched. The concept is not novel; this application of it may be.

## The mechanism is established

Pharmacological upregulation of a target antigen to rescue CAR-T efficacy has
been shown repeatedly, across different antigens, drug classes and diseases.
Valproic acid raises NKG2D ligands on ovarian cancer cells and improves killing
by NKG2D CAR-T cells
([Song 2013](https://doi.org/10.1089/hum.2012.143)) (not read in full), and the
same drug raises NKG2D ligands in AML, improving CD123 and CLL-1 CAR-T
cytotoxicity ([Wen 2023](https://doi.org/10.1136/jitc-2023-006857)) (not read in
full). Sodium butyrate and 5-azacytidine induce carcinoembryonic antigen on
colorectal lines that were previously too CEA-low to be killed, restoring
anti-CEA CAR NK-92MI activity
([Shiozawa 2018](https://doi.org/10.1186/s12865-018-0262-z)) (not read in full).
In a phase II trial, azacitidine plus vorinostat unmasked cancer-testis
antigens on AML blasts in patients
([Mussai 2019](https://doi.org/10.1002/ijc.32028)) (not read in full).

The closest prior work uses the same drug as this project's lead finding.
Chidamide — the international name for which is tucidinostat — raises surface
CD22 more than twofold across eight B-cell tumour lines and two primary patient
samples, and used as an oral priming therapy before CAR-T infusion it produced
complete tumour clearance in a xenograft model where CAR-T alone did not
([Yang 2021](https://doi.org/10.1038/s41598-021-00227-4)). That paper states it
combined chidamide with CAR-T therapy for the first time, and cites earlier work
showing entinostat raising surface CD20. Separately, class I HDAC inhibitors
including chidamide improve CAR-T cells' own persistence and resistance to
exhaustion through Wnt signalling
([Zhu 2024](https://doi.org/10.1016/j.celrep.2024.114065)) (not read in full),
so the drug class has two independent rationales for combination with CAR-T.

## NCAM1 specifically appears unreported

A PubMed search combining HDAC inhibitors with NCAM1 or CD56 returns ten
records, none of which reports an HDAC inhibitor raising NCAM1 on tumour cells
for therapeutic targeting. Most concern CD56 as a natural-killer-cell marker, a
different context. The nearest match is a microarray study of renal cell
carcinoma treated with valproic acid and interferon-alpha, where NCAM1 appears
in a list of modulated adhesion molecules alongside ICAM1 and VCAM1
([Juengel 2010](https://doi.org/10.1007/s00345-010-0582-y)) (not read in full);
it is one gene among many in a profiling result, not a targeting claim.

CD56 is nonetheless an actively pursued CAR target, with 56 records combining
it with chimeric antigen receptors, so the absence is not explained by the
antigen being uninteresting.

## The finding that matters most is a limitation

Yang 2021 measured CD22 messenger RNA by qRT-PCR at three, six and nine days
and found no significant change, while total and membrane CD22 protein rose
substantially. They attribute the surface increase to post-transcriptional
effects on protein transport and distribution rather than to transcription.

This bears directly on any transcript-based screen, including this project's.
An HDAC inhibitor can raise a surface antigen with no transcriptional signal at
all, so a screen built on differential expression will miss that class of
effect entirely; and conversely, a measured messenger-RNA increase is not
evidence that surface protein followed it. This project's data does show
tucidinostat raising CD22 transcript modestly in solid-tumour lines (median
log2 fold change +0.65, significant in 10 of 24 expressed conditions), but that
is a different cell context from the B-cell lines where the protein mechanism
was established, and it does not resolve the general point. Flow cytometry is
therefore not a confirmatory nicety for this work; it is the step that decides
whether any of it describes protein.

## What this leaves

The platform concept — screening drugs for antigen modulation to combine with
cell therapy — is occupied territory with multiple groups publishing in it. No
systematic survey across many drugs, antigens and cell lines was found in this
search; the published work proceeds one drug and one antigen at a time, which
is where a comprehensive measured map could contribute. Whether the NCAM1
instance supports a patent is a question for a patent attorney and not
answerable from the published literature alone: the mechanism is widely taught
for other antigens, which is the kind of prior art that bears on obviousness.

Coverage: except Yang 2021, which was read in full, the papers here were read
as abstracts and metadata, so a number or condition taken from them should be
checked against the paper before reuse. The search covered PubMed and PubMed
Central only; patent databases, conference abstracts and preprint servers were
not searched, and a patent search is what an IP question actually requires.
