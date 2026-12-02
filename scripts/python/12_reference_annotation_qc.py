from pathlib import Path
import pandas as pd
import pyranges as pr

GTF = Path(
    "data/reference/hg19/annotation/"
    "Homo_sapiens.GRCh37.87.gtf.gz"
)

OUT = Path("results/qc/annotation")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading reference annotation...")

gtf = pr.read_gtf(str(GTF)).df

print("\n" + "=" * 65)
print("REFERENCE ANNOTATION SUMMARY")
print("=" * 65)

print("Total annotation records:", len(gtf))

print("\nFeature counts:")
print(gtf.Feature.value_counts().to_string())

genes = gtf[
    gtf.Feature == "gene"
].copy()

print("\nTotal gene records:", len(genes))
print("Unique gene IDs:", genes.gene_id.nunique())

print("\nGene biotypes:")

if "gene_biotype" in genes.columns:
    print(
        genes.gene_biotype.value_counts()
        .head(20).to_string()
    )

# Harmonise chromosome names.
gtf["Chromosome"] = (
    gtf.Chromosome.astype(str)
    .str.replace(r"^chr", "", regex=True)
)

canonical = {
    str(i) for i in range(1, 23)
} | {"X", "Y"}

gtf = gtf[
    gtf.Chromosome.isin(canonical)
].copy()

gtf["Chromosome"] = "chr" + gtf.Chromosome

genes = gtf[
    gtf.Feature == "gene"
].copy()

assert (gtf.Start >= 0).all()
assert (gtf.End > gtf.Start).all()

print("\nCanonical annotation records:", len(gtf))
print("Canonical genes:", genes.gene_id.nunique())

# Compare annotation IDs against RNA-seq identifiers.
counts = pd.read_csv(
    "data/processed/rnaseq/gene_count_matrix.tsv",
    sep="\t",
    index_col=0
)

rna_ids = set(counts.index.astype(str))

ensembl_ids = {
    gene.split(".")[0]
    for gene in rna_ids
    if gene.startswith("ENSG")
}

annotation_ids = set(
    genes.gene_id.astype(str)
    .str.replace(r"\.\d+$", "", regex=True)
)

matched = ensembl_ids & annotation_ids
unmatched = ensembl_ids - annotation_ids

print("\n" + "=" * 65)
print("RNA-SEQ ANNOTATION COMPATIBILITY")
print("=" * 65)

print("Total RNA-seq identifiers:", len(rna_ids))
print("Ensembl gene identifiers:", len(ensembl_ids))
print("Matched Ensembl identifiers:", len(matched))
print("Unmatched Ensembl identifiers:", len(unmatched))

match_pct = (
    100 * len(matched) / len(ensembl_ids)
    if ensembl_ids else 0
)

print(f"Ensembl matching percentage: {match_pct:.2f}%")

summary = {
    "canonical_annotation_records": len(gtf),
    "canonical_genes": len(annotation_ids),
    "rnaseq_identifiers": len(rna_ids),
    "rnaseq_ensembl_ids": len(ensembl_ids),
    "matched_ensembl_ids": len(matched),
    "unmatched_ensembl_ids": len(unmatched),
    "ensembl_match_pct": match_pct
}

pd.DataFrame([summary]).to_csv(
    OUT / "annotation_compatibility.csv",
    index=False
)

pd.DataFrame({
    "gene_id": sorted(unmatched)
}).to_csv(
    OUT / "unmatched_ensembl_ids.tsv",
    sep="\t",
    index=False
)

gtf.Feature.value_counts().rename_axis(
    "feature"
).reset_index(name="records").to_csv(
    OUT / "annotation_feature_counts.csv",
    index=False
)

# Export gene-level BED annotation.
gene_bed = genes[
    ["Chromosome", "Start", "End", "gene_id", "Strand"]
].copy()

gene_bed.insert(4, "score", 0)

gene_bed.to_csv(
    GTF.parent / "hg19_canonical_genes.bed",
    sep="\t",
    header=False,
    index=False
)

print("\nReference annotation QC completed!")
