# Cancer Epitranscriptomics Analysis

## Overview

A multi-omics investigation of NSUN2-mediated RNA methylation and SRSF2 RNA-binding alterations in cancer. This project integrates transcriptomic, RNA–protein interaction and RNA methylation data to investigate the relationship between m5C regulation, SRSF2 dysfunction and cancer-associated molecular changes.

## Dataset

Publicly available data from [GSE207643](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207643).

| Modality | Samples | Biological system |
|---|---:|---|
| RNA-seq | 12 | HeLa and K562 |
| PAR-CLIP | 10 | HeLa and K562 |
| m5C MeRIP-seq | 8 | HeLa |
| RNA bisulphite sequencing | 8 | CMML patient samples |
| **Total** | **38** | |

## Analytical Workflow

```mermaid
flowchart TD
    A[GSE207643] --> B[RNA-seq]
    A --> C[PAR-CLIP]
    A --> D[MeRIP-seq]
    A --> E[RNA bisulphite sequencing]
    B --> F[Differential expression]
    C --> G[Binding and motif analysis]
    D --> H[Regional methylation enrichment]
    E --> I[Clinical methylation analysis]
    F --> J[Multi-omics integration]
    G --> J
    H --> J
    I --> J
    J --> K[Candidate prioritisation]
    J --> L[Functional enrichment]
    L --> M[Background sensitivity analysis]
```

## Key Findings

- Identified 475,144 replicate-supported PAR-CLIP regions across five experimental conditions.
- Detected 25,470 K562 control binding regions absent from both NSUN2-depleted and SRSF2 P95H consensus profiles.
- Observed a 1.30-fold higher GGNG motif density in shared-loss regions relative to conserved regions.
- Identified an adjusted association between GGNG motif density and shared binding loss (OR = 1.076).
- Found that the initial association between MeRIP enrichment changes and binding loss was attenuated after covariate adjustment and was no longer statistically significant.
- Analysed 50,626 reported clinical RNA methylation observations across eight CMML patients.
- Prioritised ANKRD30A and XIST through integrated transcriptomic, binding and clinical methylation evidence.
- Identified two GO terms significant across all three enrichment backgrounds: histone modifying activity and cell projection membrane.

## Selected Results

### Shared RNA-binding disruptions

![Shared binding disruptions](figures/summary/02_shared_binding_disruptions.png)

### Adjusted sequence motif analysis

![Adjusted motif analysis](figures/summary/03_adjusted_motif_analysis.png)

### Multi-omics candidate prioritisation

![Candidate evidence](figures/summary/06_multiomics_candidates.png)

Additional figures and quantitative results are available in [figures/summary](figures/summary/) and [results/summary](results/summary/).

## Methods and Technologies

- **Transcriptomics:** DESeq2, differential expression and variance-stabilising transformation.
- **RNA-binding analysis:** replicate consensus, strand-specific genomic overlaps and transcript feature annotation.
- **Sequence analysis:** motif profiling and gene-clustered logistic regression.
- **Epitranscriptomics:** coverage-based MeRIP enrichment, RNA bisulphite sequencing and sensitivity analysis.
- **Functional enrichment:** Gene Ontology, KEGG, Reactome and alternative background populations.
- **Software:** Python, R, Bioconductor, PyRanges, Biopython and statsmodels.

## Repository Structure

```text
data/metadata/      Dataset metadata
scripts/python/     Python analysis scripts
scripts/R/          R and Bioconductor analysis scripts
figures/summary/    Selected visualisations
results/summary/    Quantitative results
requirements.txt   Python dependencies
```

## Reproducibility

Python 3.11 and R 4.4.1 were used for the analysis.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Large datasets and intermediate files are excluded from version control. Input data are available through GSE207643. Genomic analyses use the hg19/GRCh37 reference assembly.

R package versions are documented in [R_session_info.txt](results/summary/R_session_info.txt).

Further details are available in the [reproducibility documentation](docs/REPRODUCIBILITY.md).

## Limitations

The analysis uses publicly available processed sequencing data, limited biological replication and a small clinical cohort. Binding-region absence does not establish differential binding, and unreported methylation sites cannot be interpreted as unmethylated. Integrated candidates require independent experimental validation.

## Reference

Ma et al. (2023). SRSF2 plays an unexpected role as reader of m5C on mRNA, linking epitranscriptomics to cancer. *Molecular Cell*.

## Author

Janhavi Vanjari  
MSc Bioinformatics, Ghent University
