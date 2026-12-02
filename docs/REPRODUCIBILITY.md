# Reproducibility

## Environment

- Python 3.11
- R 4.4.1
- Bioconductor 3.19
- macOS (Apple Silicon)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Rscript scripts/R/install_dependencies.R
```

## Input Data

Download the supplementary archive from [GSE207643](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207643).

Extract the 38 supplementary files into:

```text
data/raw/GSE207643/
```

## Reference Genome

The analysis uses hg19/GRCh37.

Required reference files:

- UCSC hg19 genome FASTA
- UCSC hg19 chromosome sizes
- UCSC chr22 FASTA
- Ensembl GRCh37 release 87 GTF annotation

Store these files under `data/reference/hg19/`, with the GTF annotation in the `annotation/` subdirectory.

The uncompressed genome FASTA requires a FASTA index, which can be generated using pysam.

The reference annotation is assembly-compatible but differs from the original study's combined transcriptome annotation.

## Execution Order

Run scripts from the repository root using the numerical prefixes.

| Scripts | Analysis |
|---|---|
| 01–06 | RNA-seq processing and differential expression |
| 07–11 | PAR-CLIP consensus and binding analysis |
| 12–18 | Genomic annotation and motif modelling |
| 19–26 | MeRIP processing and integration |
| 35–36 | Adjusted MeRIP association models |
| 37–42 | Clinical RNA methylation analysis |
| 43–46 | Clinical binding and multi-omics integration |
| 47–48 | Functional enrichment and background sensitivity |

Python scripts are executed using `python` and R scripts using `Rscript`.

## Validation

- Python and R syntax checks completed.
- Python dependency consistency verified.
- PAR-CLIP consensus independently reproduced using Python and R.
- Statistical sensitivity analyses completed.

Selected results and figures are retained in the repository. Large datasets and intermediate outputs are excluded.

The complete workflow has not been independently rerun in a fresh environment. KEGG annotations are retrieved online and may change over time.
