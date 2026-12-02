from pathlib import Path
import pandas as pd
import numpy as np
import pyranges as pr
import matplotlib.pyplot as plt

GTF = Path(
    "data/reference/hg19/annotation/"
    "Homo_sapiens.GRCh37.87.gtf.gz"
)

BASE = Path(
    "results/integration/parclip/shared_disruptions"
)

OUT = Path("results/integration/annotation")
FIG = Path("figures/annotation")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# Load binding regions.
regions = pd.read_csv(
    BASE / "K562_control_region_classification.tsv",
    sep="\t"
)

assert len(regions) == 110007
assert regions.region_id.is_unique

print("Binding regions:", len(regions))

# Load gene annotation.
gtf = pr.read_gtf(str(GTF)).df

genes = gtf.loc[
    gtf.Feature == "gene",
    [
        "Chromosome", "Start", "End", "Strand",
        "gene_id", "gene_name", "gene_biotype"
    ]
].copy()

canonical = {
    str(i) for i in range(1, 23)
} | {"X", "Y"}

genes["Chromosome"] = (
    genes.Chromosome.astype(str)
    .str.replace(r"^chr", "", regex=True)
)

genes = genes[
    genes.Chromosome.isin(canonical)
].copy()

genes["Chromosome"] = "chr" + genes.Chromosome

assert genes.gene_id.is_unique

print("Canonical genes:", len(genes))

# Prepare PyRanges intervals.
peaks = regions.rename(columns={
    "chromosome": "Chromosome",
    "start": "Start",
    "end": "End",
    "strand": "Strand"
})

# Remove unused categorical strand levels.
for df in [peaks, genes]:

    df["Strand"] = pd.Categorical(
        df["Strand"].astype(str),
        categories=["+", "-"]
    )

    assert df["Strand"].notna().all()
    assert df["Strand"].isin(["+", "-"]).all()

# Validate BED-compatible coordinates.
assert (peaks.Start >= 0).all()
assert (peaks.End > peaks.Start).all()
assert ((peaks.End - peaks.Start) == peaks.width).all()

assert (genes.Start >= 0).all()
assert (genes.End > genes.Start).all()

peak_gr = pr.PyRanges(peaks)
gene_gr = pr.PyRanges(genes)

print("Peak PyRanges stranded:", peak_gr.stranded)
print("Gene PyRanges stranded:", gene_gr.stranded)

assert peak_gr.stranded, "Peak strand validation failed"
assert gene_gr.stranded, "Gene strand validation failed"


print("Performing strand-specific gene annotation...")

hits = peak_gr.join(
    gene_gr,
    strandedness="same",
    suffix="_gene"
).df

# Calculate overlap lengths.
hits["gene_overlap_nt"] = (
    np.minimum(hits.End, hits.End_gene)
    - np.maximum(hits.Start, hits.Start_gene)
)

hits["gene_overlap_fraction"] = (
    hits.gene_overlap_nt /
    (hits.End - hits.Start)
)

assert (hits.gene_overlap_nt > 0).all()
assert (hits.gene_overlap_fraction <= 1).all()

# Retain multiple gene assignments.
hits = hits.drop_duplicates(
    ["region_id", "gene_id"]
)

hits.to_csv(
    OUT / "K562_region_gene_assignments.tsv",
    sep="\t",
    index=False
)

# Determine annotation status.
assignment_counts = (
    hits.groupby("region_id")
    .gene_id.nunique()
)

regions["assigned_genes"] = (
    regions.region_id.map(assignment_counts)
    .fillna(0).astype(int)
)

regions["annotation_status"] = np.select(
    [
        regions.assigned_genes == 0,
        regions.assigned_genes == 1
    ],
    [
        "Unassigned",
        "Unique_gene"
    ],
    default="Multiple_genes"
)

regions.to_csv(
    OUT / "K562_region_annotation_status.tsv",
    sep="\t",
    index=False
)

# Summarise annotation by binding category.
summary = []

for category, sub in regions.groupby("category"):

    annotated = sub.assigned_genes > 0

    category_hits = hits[
        hits.category == category
    ]

    summary.append({
        "category": category,
        "total_regions": len(sub),
        "annotated_regions": int(annotated.sum()),
        "unassigned_regions": int((~annotated).sum()),
        "unique_gene_regions": int(
            (sub.assigned_genes == 1).sum()
        ),
        "multiple_gene_regions": int(
            (sub.assigned_genes > 1).sum()
        ),
        "annotation_pct": 100 * annotated.mean(),
        "unique_target_genes":
            category_hits.gene_id.nunique()
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "gene_annotation_summary.csv",
    index=False
)

# Gene-level binding category counts.
gene_counts = (
    hits.groupby(
        ["gene_id", "category"],
        observed=True
    )
    .region_id.nunique()
    .unstack(fill_value=0)
)

categories = [
    "Shared_loss",
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Conserved_in_both"
]

gene_counts = gene_counts.reindex(
    columns=categories,
    fill_value=0
)

gene_counts["total_control_regions"] = (
    gene_counts[categories].sum(axis=1)
)

gene_counts["shared_loss_fraction"] = (
    gene_counts.Shared_loss /
    gene_counts.total_control_regions
)

gene_counts = gene_counts.reset_index()

gene_counts = gene_counts.merge(
    genes[
        ["gene_id", "gene_name", "gene_biotype"]
    ],
    on="gene_id",
    how="left",
    validate="one_to_one"
)

gene_counts = gene_counts.sort_values(
    ["Shared_loss", "shared_loss_fraction"],
    ascending=False
)

gene_counts.to_csv(
    OUT / "K562_gene_binding_profiles.tsv",
    sep="\t",
    index=False
)

# Extract shared-loss target genes.
shared_targets = gene_counts[
    gene_counts.Shared_loss > 0
].copy()

shared_targets.to_csv(
    OUT / "shared_loss_target_genes.tsv",
    sep="\t",
    index=False
)

# Gene biotype distribution.
biotypes = (
    shared_targets.gene_biotype.value_counts()
    .rename_axis("gene_biotype")
    .reset_index(name="genes")
)

biotypes.to_csv(
    OUT / "shared_loss_gene_biotypes.csv",
    index=False
)

# Figure 1: annotation success.
fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    summary.category,
    summary.annotation_pct
)

ax.bar_label(bars, fmt="%.1f%%")
ax.set_ylim(0, 110)
ax.set_ylabel("Annotated regions (%)")
ax.set_title("Gene annotation by SRSF2 binding category")

plt.xticks(rotation=20, ha="right")
fig.tight_layout()

fig.savefig(
    FIG / "01_gene_annotation_success.png",
    dpi=300
)

plt.close(fig)

# Figure 2: target gene biotypes.
top = biotypes.head(12).sort_values("genes")

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(top.gene_biotype, top.genes)
ax.set_xlabel("Unique target genes")
ax.set_title("Gene biotypes of shared candidate binding losses")

fig.tight_layout()

fig.savefig(
    FIG / "02_shared_loss_gene_biotypes.png",
    dpi=300
)

plt.close(fig)

# Figure 3: most frequently affected genes.
top = shared_targets.head(20).copy()

top["label"] = (
    top.gene_name.fillna(top.gene_id)
    + " (" + top.gene_id + ")"
)

top = top.sort_values("Shared_loss")

fig, ax = plt.subplots(figsize=(12, 9))

ax.barh(top.label, top.Shared_loss)
ax.set_xlabel("Shared candidate loss regions")
ax.set_title("Genes with the most shared candidate binding losses")

fig.tight_layout()

fig.savefig(
    FIG / "03_top_shared_loss_genes.png",
    dpi=300
)

plt.close(fig)

# Final validation.
assert summary.total_regions.sum() == len(regions)

assert (
    summary.annotated_regions +
    summary.unassigned_regions
    == summary.total_regions
).all()

print("\n" + "=" * 70)
print("GENE ANNOTATION SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nTotal region-gene assignments:", len(hits))
print("Total unique target genes:", hits.gene_id.nunique())
print("Shared-loss target genes:", len(shared_targets))

print("\nOverall annotation status:")
print(regions.annotation_status.value_counts())

print("\nSHARED-LOSS TARGET GENE BIOTYPES")
print(biotypes.head(15).to_string(index=False))

print("\nTOP 20 SHARED-LOSS TARGET GENES")

print(shared_targets[
    [
        "gene_id", "gene_name", "gene_biotype",
        "Shared_loss", "total_control_regions",
        "shared_loss_fraction"
    ]
].head(20).to_string(index=False))

print("\nGene annotation completed successfully!")
