from pathlib import Path
import numpy as np
import pandas as pd
import pyranges as pr
import matplotlib.pyplot as plt
import seaborn as sns

OUT = Path("results/integration/clinical_annotation")
FIG = Path("figures/clinical_annotation")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ============================================================
# 1. Load clinical methylation sites
# ============================================================

sites = pd.read_csv(
    "results/integration/clinical_parclip/proximity/"
    "clinical_proximity_integration.tsv.gz",
    sep="\t"
)

assert len(sites) == 24971
assert sites["site_id"].is_unique

# Convert validated one-based positions to BED coordinates.

sites["start"] = sites["position"] - 1
sites["end"] = sites["position"]

assert (sites["end"] - sites["start"] == 1).all()
assert (sites["start"] >= 0).all()

# ============================================================
# 2. Load reference gene annotation
# ============================================================

gtf = pr.read_gtf(
    "data/reference/hg19/annotation/"
    "Homo_sapiens.GRCh37.87.gtf.gz"
).df

canonical = [
    str(i) for i in range(1, 23)
] + ["X", "Y"]

gtf = gtf.loc[
    gtf["Chromosome"].astype(str).isin(canonical)
].copy()

gtf["Chromosome"] = (
    "chr" + gtf["Chromosome"].astype(str)
)

genes = gtf.loc[
    gtf["Feature"].eq("gene"),
    [
        "Chromosome",
        "Start",
        "End",
        "Strand",
        "gene_id",
        "gene_name",
        "gene_biotype"
    ]
].copy()

genes = genes.drop_duplicates()

query = sites[[
    "site_id",
    "chromosome",
    "start",
    "end",
    "strand"
]].rename(columns={
    "chromosome": "Chromosome",
    "start": "Start",
    "end": "End",
    "strand": "Strand"
})

# Remove unused strand categories.

for df in [query, genes]:

    df["Strand"] = pd.Categorical(
        df["Strand"].astype(str),
        categories=["+", "-"]
    )

query_gr = pr.PyRanges(query)
gene_gr = pr.PyRanges(genes)

assert query_gr.stranded
assert gene_gr.stranded

print("=" * 70)
print("CLINICAL GENE ANNOTATION")
print("=" * 70)

print("Clinical sites:", len(query))
print("Reference genes:", genes["gene_id"].nunique())

# ============================================================
# 3. Strand-specific gene-body annotation
# ============================================================

hits = query_gr.join(
    gene_gr,
    strandedness="same",
    suffix="_gene"
).df

assignments = hits[[
    "site_id",
    "gene_id",
    "gene_name",
    "gene_biotype"
]].drop_duplicates()

assignments.to_csv(
    OUT / "clinical_site_gene_assignments.tsv",
    sep="\t",
    index=False
)

gene_counts = (
    assignments.groupby("site_id")["gene_id"]
    .nunique()
    .rename("assigned_genes")
)

sites = sites.merge(
    gene_counts,
    on="site_id",
    how="left",
    validate="one_to_one"
)

sites["assigned_genes"] = (
    sites["assigned_genes"]
    .fillna(0)
    .astype(int)
)

sites["annotation_status"] = np.select(
    [
        sites["assigned_genes"].eq(0),
        sites["assigned_genes"].eq(1)
    ],
    [
        "Unassigned",
        "Unique_gene"
    ],
    default="Multiple_genes"
)

# ============================================================
# 4. Transcript-feature annotation
# ============================================================

feature_names = [
    "CDS",
    "five_prime_utr",
    "three_prime_utr",
    "exon"
]

features = gtf.loc[
    gtf["Feature"].isin(feature_names),
    [
        "Chromosome",
        "Start",
        "End",
        "Strand",
        "Feature",
        "gene_id"
    ]
].drop_duplicates().copy()

features["Strand"] = pd.Categorical(
    features["Strand"].astype(str),
    categories=["+", "-"]
)

feature_gr = pr.PyRanges(features)

assert feature_gr.stranded

feature_hits = query_gr.join(
    feature_gr,
    strandedness="same"
).df

feature_hits = feature_hits[[
    "site_id",
    "gene_id",
    "Feature"
]].drop_duplicates()

# Every feature assignment must also have
# a corresponding gene-body assignment.

check = feature_hits.merge(
    assignments[["site_id", "gene_id"]],
    on=["site_id", "gene_id"],
    how="left",
    indicator=True,
    validate="many_to_one"
)

assert check["_merge"].eq("both").all()

feature_hits.to_csv(
    OUT / "clinical_site_gene_features.tsv",
    sep="\t",
    index=False
)

for feature in feature_names:

    ids = feature_hits.loc[
        feature_hits["Feature"].eq(feature),
        "site_id"
    ]

    sites[f"has_{feature}"] = (
        sites["site_id"].isin(ids)
    )

mixed = sites[[
    "has_CDS",
    "has_five_prime_utr",
    "has_three_prime_utr"
]].sum(axis=1).gt(1)

sites["primary_feature"] = np.select(
    [
        mixed,
        sites["has_CDS"],
        sites["has_five_prime_utr"],
        sites["has_three_prime_utr"],
        sites["has_exon"],
        sites["assigned_genes"].gt(0)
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

# ============================================================
# 5. Cohort annotation summaries
# ============================================================

cohorts = {
    "All_validated_sites":
        pd.Series(True, index=sites.index),

    "Recurrent_sites":
        sites["reported_at_least_3_per_group"],

    "Complete_sites":
        sites["reported_all_8"],

    "Exploratory_candidates":
        sites["exploratory_candidate"]
}

summary = []
feature_summary = []

for cohort, mask in cohorts.items():

    sub = sites.loc[mask]

    annotated = sub["assigned_genes"].gt(0)

    target_genes = assignments.loc[
        assignments["site_id"].isin(sub["site_id"]),
        "gene_id"
    ].nunique()

    summary.append({
        "cohort": cohort,
        "total_sites": len(sub),
        "annotated_sites": annotated.sum(),
        "unique_gene_sites":
            sub["assigned_genes"].eq(1).sum(),
        "multiple_gene_sites":
            sub["assigned_genes"].gt(1).sum(),
        "unassigned_sites": (~annotated).sum(),
        "annotation_pct": 100 * annotated.mean(),
        "target_genes": target_genes
    })

    counts = sub["primary_feature"].value_counts()

    for feature, count in counts.items():

        feature_summary.append({
            "cohort": cohort,
            "feature": feature,
            "sites": count,
            "percentage": 100 * count / len(sub)
        })

summary = pd.DataFrame(summary)
feature_summary = pd.DataFrame(feature_summary)

summary.to_csv(
    OUT / "clinical_annotation_summary.csv",
    index=False
)

feature_summary.to_csv(
    OUT / "clinical_feature_distribution.csv",
    index=False
)

# ============================================================
# 6. Gene-level clinical methylation profiles
# ============================================================

evidence = assignments.merge(
    sites[[
        "site_id",
        "reported_at_least_3_per_group",
        "reported_all_8",
        "exploratory_candidate",
        "direct_binding_overlap",
        "nearest_distance_nt",
        "distance_Shared_loss"
    ]],
    on="site_id",
    validate="many_to_one"
)

evidence["near_binding_100nt"] = (
    evidence["nearest_distance_nt"].le(100)
)

evidence["near_shared_loss_100nt"] = (
    evidence["distance_Shared_loss"].le(100)
)

profiles = evidence.groupby("gene_id").agg(
    clinical_sites=("site_id", "nunique"),
    recurrent_sites=(
        "reported_at_least_3_per_group", "sum"
    ),
    complete_sites=("reported_all_8", "sum"),
    exploratory_sites=("exploratory_candidate", "sum"),
    direct_binding_sites=("direct_binding_overlap", "sum"),
    near_binding_100nt=("near_binding_100nt", "sum"),
    near_shared_loss_100nt=("near_shared_loss_100nt", "sum")
).reset_index()

gene_info = genes[[
    "gene_id",
    "gene_name",
    "gene_biotype"
]].drop_duplicates("gene_id")

profiles = profiles.merge(
    gene_info,
    on="gene_id",
    validate="one_to_one"
)

profiles = profiles.sort_values(
    "clinical_sites",
    ascending=False
)

profiles.to_csv(
    OUT / "clinical_gene_profiles.tsv",
    sep="\t",
    index=False
)

# ============================================================
# 7. Annotate exploratory candidates
# ============================================================

candidates = sites.loc[
    sites["exploratory_candidate"]
].merge(
    assignments,
    on="site_id",
    how="left"
)

candidate_columns = [
    "site_id",
    "gene_id",
    "gene_name",
    "gene_biotype",
    "primary_feature",
    "annotation_status",
    "delta_methylation",
    "padj",
    "nearest_distance_nt",
    "distance_Shared_loss"
]

candidates[candidate_columns].to_csv(
    OUT / "exploratory_candidate_annotations.tsv",
    sep="\t",
    index=False
)

sites.to_csv(
    OUT / "annotated_clinical_sites.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# ============================================================
# 8. Visualisations
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=summary,
    x="annotation_pct",
    y="cohort",
    color="steelblue",
    ax=ax
)

ax.set_xlim(0, 100)
ax.set_xlabel("Gene-annotated sites (%)")
ax.set_ylabel("")
ax.set_title("Clinical methylation gene annotation")

fig.tight_layout()
fig.savefig(
    FIG / "01_clinical_gene_annotation.png",
    dpi=300
)
plt.close(fig)

pivot = feature_summary.pivot(
    index="cohort",
    columns="feature",
    values="percentage"
).fillna(0)

pivot = pivot.reindex(list(cohorts))

ax = pivot.plot(
    kind="bar",
    stacked=True,
    figsize=(11, 6),
    colormap="tab20"
)

ax.set_ylabel("Clinical sites (%)")
ax.set_xlabel("")
ax.set_title("Clinical m5C transcript-feature distribution")
ax.tick_params(axis="x", rotation=20)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

fig = ax.get_figure()
fig.tight_layout()
fig.savefig(
    FIG / "02_clinical_transcript_features.png",
    dpi=300
)
plt.close(fig)

top = profiles.head(20).copy()

top["label"] = (
    top["gene_name"].fillna(top["gene_id"])
    + " (" + top["gene_id"] + ")"
)

fig, ax = plt.subplots(figsize=(10, 8))

sns.barplot(
    data=top,
    x="clinical_sites",
    y="label",
    color="steelblue",
    ax=ax
)

ax.set_xlabel("Reported clinical methylation sites")
ax.set_ylabel("")
ax.set_title("Top genes by clinical m5C site count")

fig.tight_layout()
fig.savefig(
    FIG / "03_top_clinical_methylated_genes.png",
    dpi=300
)
plt.close(fig)

# ============================================================
# 9. Final validation and reporting
# ============================================================

assert len(sites) == 24971
assert sites["site_id"].is_unique
assert candidates["site_id"].nunique() == 9

print("\nANNOTATION SUMMARY")
print(summary.to_string(index=False))

print("\nTRANSCRIPT FEATURE DISTRIBUTION")
print(feature_summary.to_string(index=False))

print("\nTOP 20 CLINICAL METHYLATED GENES")
print(profiles.head(20).to_string(index=False))

print("\nEXPLORATORY CANDIDATE ANNOTATIONS")
print(candidates[candidate_columns].to_string(index=False))

print("\nClinical methylation annotation completed!")
