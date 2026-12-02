from pathlib import Path
import numpy as np
import pandas as pd
import pyranges as pr

BASE = Path("results/integration/merip_parclip")
OUT = BASE / "modelling"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load control binding regions
# --------------------------------------------------

regions = pd.read_csv(
    BASE / "parclip_region_integration.tsv.gz",
    sep="\t"
)

regions = regions[
    regions["binding_group"].isin([
        "Control_conserved",
        "Control_specific"
    ])
].copy()

assert regions["region_id"].is_unique
assert len(regions) == 90320

regions["binding_loss"] = (
    regions["binding_group"] == "Control_specific"
).astype(int)

print("Total control regions:", len(regions))

regions = regions[regions["eligible"]].copy()

print("MeRIP-eligible regions:", len(regions))

# --------------------------------------------------
# 2. Calculate overlap-weighted input coverage
# --------------------------------------------------

overlaps = pd.read_csv(
    BASE / "all_interval_overlaps.tsv.gz",
    sep="\t",
    usecols=[
        "region_id",
        "binding_group",
        "minimum_original_input",
        "overlap_nt"
    ]
)

overlaps = overlaps[
    overlaps["region_id"].isin(regions["region_id"])
].copy()

assert (overlaps["overlap_nt"] > 0).all()
assert overlaps["minimum_original_input"].notna().all()

overlaps["weighted_input"] = (
    overlaps["minimum_original_input"]
    * overlaps["overlap_nt"]
)

coverage = overlaps.groupby("region_id").agg(
    weighted_input_sum=("weighted_input", "sum"),
    total_overlap_nt=("overlap_nt", "sum")
)

coverage["weighted_input_coverage"] = (
    coverage["weighted_input_sum"]
    / coverage["total_overlap_nt"]
)

regions = regions.merge(
    coverage.reset_index(),
    on="region_id",
    how="left",
    validate="one_to_one"
)

assert regions["weighted_input_coverage"].notna().all()

assert (
    regions["total_overlap_nt"]
    == regions["eligible_overlap_nt"]
).all()

print("Input coverage integration: PASSED")

# --------------------------------------------------
# 3. Load reference gene annotation
# --------------------------------------------------

genes = pd.read_csv(
    "data/reference/hg19/annotation/"
    "hg19_canonical_genes.bed",
    sep="\t",
    header=None,
    names=[
        "Chromosome", "Start", "End",
        "gene_id", "gene_score", "Strand"
    ]
)

peaks = regions[[
    "chromosome", "start", "end",
    "strand", "region_id"
]].rename(columns={
    "chromosome": "Chromosome",
    "start": "Start",
    "end": "End",
    "strand": "Strand"
})

for df in [genes, peaks]:
    df["Strand"] = pd.Categorical(
        df["Strand"].astype(str),
        categories=["+", "-"]
    )

peak_gr = pr.PyRanges(peaks)
gene_gr = pr.PyRanges(genes)

assert peak_gr.stranded
assert gene_gr.stranded

hits = peak_gr.join(
    gene_gr,
    strandedness="same",
    suffix="_gene"
).df

hits = hits[
    ["region_id", "gene_id"]
].drop_duplicates()

gene_counts = hits.groupby(
    "region_id"
)["gene_id"].nunique()

regions["assigned_genes"] = (
    regions["region_id"]
    .map(gene_counts)
    .fillna(0)
    .astype(int)
)

# Retain uniquely assigned genes for primary modelling.

unique_ids = gene_counts[
    gene_counts == 1
].index

unique_hits = hits[
    hits["region_id"].isin(unique_ids)
]

regions = regions.merge(
    unique_hits,
    on="region_id",
    how="left",
    validate="one_to_one"
)

print("\nGene assignment distribution:")
print(
    regions["assigned_genes"]
    .value_counts()
    .sort_index()
    .to_string()
)

# --------------------------------------------------
# 4. Baseline HeLa gene expression
# --------------------------------------------------

expression = pd.read_csv(
    "data/processed/rnaseq/normalised_counts.tsv",
    sep="\t",
    index_col=0
)

assert expression.index.is_unique

expression["baseline_expression"] = expression[
    ["GSM6620512", "GSM6620513"]
].mean(axis=1)

regions["baseline_expression"] = (
    regions["gene_id"].map(
        expression["baseline_expression"]
    )
)

# --------------------------------------------------
# 5. Transcript feature annotation
# --------------------------------------------------

gtf = pr.read_gtf(
    "data/reference/hg19/annotation/"
    "Homo_sapiens.GRCh37.87.gtf.gz"
).df

features = gtf[
    gtf["Feature"].isin([
        "CDS",
        "five_prime_utr",
        "three_prime_utr",
        "exon"
    ])
][[
    "Chromosome", "Start", "End",
    "Strand", "Feature", "gene_id"
]].copy()

del gtf

features["Chromosome"] = (
    features["Chromosome"].astype(str)
)

features = features[
    features["Chromosome"].isin(
        [str(i) for i in range(1, 23)]
        + ["X", "Y"]
    )
].copy()

features["Chromosome"] = (
    "chr" + features["Chromosome"]
)

features["Strand"] = pd.Categorical(
    features["Strand"].astype(str),
    categories=["+", "-"]
)

features = features.drop_duplicates()

feature_hits = peak_gr.join(
    pr.PyRanges(features),
    strandedness="same",
    suffix="_feature"
).df

# Retain features belonging to the assigned gene.

feature_hits = feature_hits.merge(
    unique_hits.rename(
        columns={"gene_id": "assigned_gene_id"}
    ),
    on="region_id",
    how="inner"
)

feature_hits = feature_hits[
    feature_hits["gene_id"]
    == feature_hits["assigned_gene_id"]
]

feature_hits = feature_hits[
    ["region_id", "Feature"]
].drop_duplicates()

feature_sets = feature_hits.groupby(
    "region_id"
)["Feature"].agg(set).to_dict()

def classify_feature(row):
    if row["assigned_genes"] != 1:
        return "Ambiguous_or_unassigned"

    observed = feature_sets.get(
        row["region_id"], set()
    )

    coding_features = observed.intersection({
        "CDS",
        "five_prime_utr",
        "three_prime_utr"
    })

    if len(coding_features) > 1:
        return "Mixed_CDS_UTR"

    if len(coding_features) == 1:
        return next(iter(coding_features))

    if "exon" in observed:
        return "Other_exon"

    return "Intronic_candidate"

regions["transcript_feature"] = regions.apply(
    classify_feature,
    axis=1
)

# --------------------------------------------------
# 6. Construct transformed predictors
# --------------------------------------------------

regions["log2_width"] = np.log2(
    regions["width"]
)

regions["log2_input_coverage"] = np.log2(
    regions["weighted_input_coverage"] + 1
)

regions["log2_baseline_expression"] = np.log2(
    regions["baseline_expression"] + 1
)

# --------------------------------------------------
# 7. Define complete-case modelling cohort
# --------------------------------------------------

required = [
    "M0_weighted_delta",
    "M1_weighted_delta",
    "M2_weighted_delta",
    "log2_width",
    "log2_input_coverage",
    "log2_baseline_expression",
    "eligible_fraction",
    "gene_id"
]

complete = regions[
    regions["assigned_genes"] == 1
].dropna(subset=required).copy()

assert complete["region_id"].is_unique

assert np.isfinite(
    complete[
        [c for c in required if c != "gene_id"]
    ].to_numpy(dtype=float)
).all()

complete["genomic_block"] = (
    complete["chromosome"].astype(str)
    + "_"
    + (complete["start"] // 1000000).astype(str)
)

regions.to_csv(
    OUT / "all_eligible_control_regions.tsv.gz",
    sep="\t",
    index=False
)

complete.to_csv(
    OUT / "complete_case_model_dataset.tsv.gz",
    sep="\t",
    index=False
)

# --------------------------------------------------
# 8. Cohort attrition summary
# --------------------------------------------------

summary = []

for group, original_n in [
    ("Control_conserved", 56769),
    ("Control_specific", 33551)
]:
    eligible = regions[
        regions["binding_group"] == group
    ]

    unique = eligible[
        eligible["assigned_genes"] == 1
    ]

    final = complete[
        complete["binding_group"] == group
    ]

    summary.append({
        "binding_group": group,
        "original_regions": original_n,
        "merip_eligible": len(eligible),
        "unique_gene_assignment": len(unique),
        "expression_available": int(
            unique["baseline_expression"]
            .notna().sum()
        ),
        "complete_cases": len(final),
        "retention_pct": (
            100 * len(final) / original_n
        )
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "model_cohort_attrition.csv",
    index=False
)

print("\n" + "=" * 70)
print("MODEL COHORT ATTRITION")
print("=" * 70)
print(summary.to_string(index=False))

print("\n" + "=" * 70)
print("FINAL MODELLING DATASET")
print("=" * 70)

print("Regions:", len(complete))
print("Unique genes:", complete["gene_id"].nunique())
print("Genomic blocks:",
      complete["genomic_block"].nunique())

print("\nOutcome distribution:")
print(
    complete["binding_group"]
    .value_counts()
    .to_string()
)

print("\nTranscript features:")
print(pd.crosstab(
    complete["transcript_feature"],
    complete["binding_group"]
).to_string())

print("\nCovariate summary:")

print(
    complete.groupby("binding_group")[[
        "width",
        "weighted_input_coverage",
        "baseline_expression",
        "eligible_fraction",
        "M0_weighted_delta",
        "M1_weighted_delta",
        "M2_weighted_delta"
    ]].median().T.to_string()
)

print("\nMissing values in required variables:")
print(complete[required].isna().sum().to_string())

print("\nModelling dataset construction completed!")
