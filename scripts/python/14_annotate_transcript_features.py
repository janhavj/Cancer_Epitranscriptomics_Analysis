from pathlib import Path
import pandas as pd
import numpy as np
import pyranges as pr
import matplotlib.pyplot as plt

GTF = Path(
    "data/reference/hg19/annotation/"
    "Homo_sapiens.GRCh37.87.gtf.gz"
)

BASE = Path("results/integration/annotation")
OUT = BASE / "transcript_features"
FIG = Path("figures/annotation")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

regions = pd.read_csv(
    BASE / "K562_region_annotation_status.tsv",
    sep="\t"
)

assignments = pd.read_csv(
    BASE / "K562_region_gene_assignments.tsv",
    sep="\t"
)

assert len(regions) == 110007
assert regions.region_id.is_unique

print("Loading transcript annotation...")

gtf = pr.read_gtf(str(GTF)).df

features = [
    "CDS",
    "five_prime_utr",
    "three_prime_utr",
    "exon"
]

annotation = gtf.loc[
    gtf.Feature.isin(features),
    [
        "Chromosome", "Start", "End",
        "Strand", "Feature", "gene_id"
    ]
].copy()

del gtf

canonical = {
    str(i) for i in range(1, 23)
} | {"X", "Y"}

annotation["Chromosome"] = (
    annotation.Chromosome.astype(str)
    .str.replace(r"^chr", "", regex=True)
)

annotation = annotation[
    annotation.Chromosome.isin(canonical)
].copy()

annotation["Chromosome"] = (
    "chr" + annotation.Chromosome
)

# Remove duplicate features across transcript isoforms.
annotation = annotation.drop_duplicates()

peaks = regions[
    [
        "region_id", "chromosome",
        "start", "end", "strand", "category"
    ]
].rename(columns={
    "chromosome": "Chromosome",
    "start": "Start",
    "end": "End",
    "strand": "Strand"
})

# Correct unused strand categories.
for df in [peaks, annotation]:

    df["Strand"] = pd.Categorical(
        df.Strand.astype(str),
        categories=["+", "-"]
    )

    assert df.Strand.notna().all()
    assert (df.End > df.Start).all()

print("Binding regions:", len(peaks))
print("Unique annotation intervals:", len(annotation))

peak_gr = pr.PyRanges(peaks)
annotation_gr = pr.PyRanges(annotation)

assert peak_gr.stranded
assert annotation_gr.stranded

print("Performing strand-specific feature overlap...")

hits = peak_gr.join(
    annotation_gr,
    strandedness="same",
    suffix="_feature"
).df

hits["overlap_nt"] = (
    np.minimum(hits.End, hits.End_feature)
    - np.maximum(hits.Start, hits.Start_feature)
)

assert (hits.overlap_nt > 0).all()

# Preserve all region-gene-feature associations.
feature_hits = hits[
    ["region_id", "gene_id", "Feature"]
].drop_duplicates()

feature_hits.to_csv(
    OUT / "region_gene_feature_assignments.tsv",
    sep="\t",
    index=False
)

# Build region-level feature indicators.
for feature in features:

    ids = set(
        feature_hits.loc[
            feature_hits.Feature == feature,
            "region_id"
        ]
    )

    regions["has_" + feature] = (
        regions.region_id.isin(ids)
    )

# Ensure every feature hit has a gene assignment.
valid_pairs = assignments[
    ["region_id", "gene_id"]
].drop_duplicates()

checked = feature_hits.merge(
    valid_pairs,
    on=["region_id", "gene_id"],
    how="left",
    indicator=True
)

assert (checked["_merge"] == "both").all()

# Mutually exclusive classification.
# Multiple coding/UTR features are retained as ambiguous.
specific_count = regions[
    [
        "has_CDS",
        "has_five_prime_utr",
        "has_three_prime_utr"
    ]
].sum(axis=1)

regions["primary_feature"] = np.select(
    [
        specific_count > 1,
        regions.has_CDS,
        regions.has_five_prime_utr,
        regions.has_three_prime_utr,
        regions.has_exon,
        regions.assigned_genes > 0
    ],
    [
        "Mixed_CDS_UTR",
        "CDS",
        "5UTR",
        "3UTR",
        "Other_exon",
        "Intronic_candidate"
    ],
    default="Unassigned"
)

regions.to_csv(
    OUT / "K562_region_feature_classification.tsv",
    sep="\t",
    index=False
)

# Mutually exclusive feature distribution.
feature_order = [
    "CDS",
    "5UTR",
    "3UTR",
    "Mixed_CDS_UTR",
    "Other_exon",
    "Intronic_candidate",
    "Unassigned"
]

counts = pd.crosstab(
    regions.category,
    regions.primary_feature
).reindex(
    columns=feature_order,
    fill_value=0
)

percentages = counts.div(
    counts.sum(axis=1),
    axis=0
) * 100

counts.to_csv(
    OUT / "feature_distribution_counts.csv"
)

percentages.to_csv(
    OUT / "feature_distribution_percentages.csv"
)

# Non-exclusive feature overlap summary.
flags = [
    "has_CDS",
    "has_five_prime_utr",
    "has_three_prime_utr",
    "has_exon"
]

nonexclusive = regions.groupby(
    "category"
)[flags].sum()

nonexclusive.to_csv(
    OUT / "nonexclusive_feature_counts.csv"
)

# Plot feature distribution.
colors = [
    "#4477AA",
    "#AA3377",
    "#228833",
    "#EE7733",
    "#66CCEE",
    "#CCBB44",
    "#AAAAAA"
]

ax = percentages.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 7),
    color=colors,
    width=0.7
)

ax.set_ylabel("Binding regions (%)")
ax.set_xlabel("")
ax.set_ylim(0, 100)
ax.set_title(
    "Transcript feature distribution of SRSF2 binding regions"
)

ax.legend(
    title="Transcript feature",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    FIG / "04_transcript_feature_distribution.png",
    dpi=300
)

plt.close()

# Compare shared-loss and conserved regions.
comparison = percentages.loc[
    ["Shared_loss", "Conserved_in_both"]
].T

comparison["difference_percentage_points"] = (
    comparison.Shared_loss
    - comparison.Conserved_in_both
)

comparison.to_csv(
    OUT / "shared_vs_conserved_features.csv"
)

ax = comparison[
    "difference_percentage_points"
].plot(
    kind="barh",
    figsize=(10, 6),
    color=[
        "#C65D5D" if x > 0 else "#4477AA"
        for x in comparison.difference_percentage_points
    ]
)

ax.axvline(0, color="black", linewidth=1)

ax.set_xlabel(
    "Shared loss minus conserved (percentage points)"
)

ax.set_title(
    "Transcript feature differences between binding categories"
)

plt.tight_layout()

plt.savefig(
    FIG / "05_shared_vs_conserved_features.png",
    dpi=300
)

plt.close()

# Final validation.
assert counts.to_numpy().sum() == 110007

assert np.allclose(
    percentages.sum(axis=1),
    100
)

print("\n" + "=" * 70)
print("TRANSCRIPT FEATURE COUNTS")
print("=" * 70)

print(counts.to_string())

print("\nTRANSCRIPT FEATURE PERCENTAGES")
print(percentages.round(2).to_string())

print("\nNON-EXCLUSIVE FEATURE COUNTS")
print(nonexclusive.to_string())

print("\nSHARED LOSS VS CONSERVED")
print(comparison.round(3).to_string())

print("\nTotal region-gene-feature assignments:",
      len(feature_hits))

print("\nTranscript feature annotation completed!")
