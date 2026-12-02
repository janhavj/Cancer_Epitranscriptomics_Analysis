from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUT = Path("results/integration/multiomics")
FIG = Path("figures/multiomics")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ============================================================
# 1. Reference gene universe
# ============================================================

genes = pd.read_csv(
    "results/integration/annotation/"
    "K562_gene_binding_profiles.tsv",
    sep="\t"
)

clinical = pd.read_csv(
    "results/integration/clinical_annotation/"
    "clinical_gene_profiles.tsv",
    sep="\t"
)

assert genes["gene_id"].is_unique
assert clinical["gene_id"].is_unique

gene_info = pd.concat([
    genes[["gene_id", "gene_name", "gene_biotype"]],
    clinical[["gene_id", "gene_name", "gene_biotype"]]
]).drop_duplicates("gene_id")

# ============================================================
# 2. Load differential expression results
# ============================================================

DE = Path("results/differential/rnaseq")

def load_contrast(prefix, label):

    files = sorted(DE.glob(f"{prefix}_*_all.csv"))

    assert len(files) == 1, files

    df = pd.read_csv(files[0])

    df = df.loc[
        df["gene"].str.fullmatch(
            r"ENSG[0-9]+", na=False
        )
    ].copy()

    assert df["gene"].is_unique

    df = df[[
        "gene",
        "baseMean",
        "log2FoldChange",
        "pvalue",
        "padj"
    ]].rename(columns={
        "gene": "gene_id",
        "baseMean": f"{label}_baseMean",
        "log2FoldChange": f"{label}_log2FC",
        "pvalue": f"{label}_pvalue",
        "padj": f"{label}_padj"
    })

    df[f"{label}_FDR_available"] = (
        df[f"{label}_padj"].notna()
    )

    df[f"{label}_DEG"] = (
        df[f"{label}_padj"].lt(0.05)
        & df[f"{label}_log2FC"].abs().ge(1)
    )

    print(label, "Ensembl genes:", len(df))

    return df

nsun2 = load_contrast("C03", "NSUN2")
p95h = load_contrast("C04", "P95H")

# ============================================================
# 3. Combine all evidence layers
# ============================================================

binding = genes.drop(
    columns=["gene_name", "gene_biotype"]
)

clinical = clinical.drop(
    columns=["gene_name", "gene_biotype"]
)

matrix = nsun2.merge(
    p95h,
    on="gene_id",
    how="outer",
    validate="one_to_one"
)

matrix = matrix.merge(
    binding,
    on="gene_id",
    how="outer",
    validate="one_to_one"
)

matrix = matrix.merge(
    clinical,
    on="gene_id",
    how="outer",
    validate="one_to_one"
)

matrix = matrix.merge(
    gene_info,
    on="gene_id",
    how="left",
    validate="one_to_one"
)

assert matrix["gene_id"].is_unique

# Preserve missing expression estimates.
# Missing binding or clinical counts indicate
# no recorded evidence, not biological absence.

count_columns = [
    "Shared_loss",
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Conserved_in_both",
    "total_control_regions",
    "clinical_sites",
    "recurrent_sites",
    "complete_sites",
    "exploratory_sites",
    "direct_binding_sites",
    "near_binding_100nt",
    "near_shared_loss_100nt"
]

for col in count_columns:
    matrix[col] = matrix[col].fillna(0).astype(int)

for col in [
    "NSUN2_DEG",
    "P95H_DEG",
    "NSUN2_FDR_available",
    "P95H_FDR_available"
]:
    matrix[col] = matrix[col].eq(True)

# ============================================================
# 4. Evidence classification
# ============================================================

matrix["both_RNAseq_testable"] = (
    matrix["NSUN2_FDR_available"]
    & matrix["P95H_FDR_available"]
)

matrix["both_DEG"] = (
    matrix["NSUN2_DEG"]
    & matrix["P95H_DEG"]
)

matrix["concordant_DEG"] = (
    matrix["both_DEG"]
    & (
        np.sign(matrix["NSUN2_log2FC"])
        == np.sign(matrix["P95H_log2FC"])
    )
)

matrix["discordant_DEG"] = (
    matrix["both_DEG"]
    & ~matrix["concordant_DEG"]
)

matrix["binding_evidence"] = (
    matrix["total_control_regions"].gt(0)
)

matrix["shared_loss_evidence"] = (
    matrix["Shared_loss"].gt(0)
)

matrix["clinical_evidence"] = (
    matrix["clinical_sites"].gt(0)
)

matrix["recurrent_clinical_evidence"] = (
    matrix["recurrent_sites"].gt(0)
)

matrix["direct_overlap_evidence"] = (
    matrix["direct_binding_sites"].gt(0)
)

matrix["near_shared_loss_evidence"] = (
    matrix["near_shared_loss_100nt"].gt(0)
)

# Three primary evidence layers.
# No weighting by raw site counts.

matrix["RNAseq_layer"] = matrix["concordant_DEG"]
matrix["PARCLIP_layer"] = matrix["shared_loss_evidence"]
matrix["Clinical_layer"] = matrix["clinical_evidence"]

layers = [
    "RNAseq_layer",
    "PARCLIP_layer",
    "Clinical_layer"
]

matrix["evidence_layer_count"] = (
    matrix[layers].sum(axis=1)
)

matrix["three_layer_evidence"] = (
    matrix["evidence_layer_count"].eq(3)
)

# ============================================================
# 5. Exploratory candidate tiers
# ============================================================

matrix["candidate_tier"] = np.select(
    [
        matrix["three_layer_evidence"],

        matrix["concordant_DEG"]
        & matrix["shared_loss_evidence"],

        matrix["shared_loss_evidence"]
        & matrix["clinical_evidence"],

        matrix["concordant_DEG"]
        & matrix["clinical_evidence"]
    ],
    [
        "Tier_1_three_layers",
        "Tier_2_expression_binding",
        "Tier_3_binding_clinical",
        "Tier_4_expression_clinical"
    ],
    default="Other"
)

matrix["minimum_absolute_log2FC"] = (
    matrix[[
        "NSUN2_log2FC",
        "P95H_log2FC"
    ]].abs().min(axis=1, skipna=False)
)

matrix = matrix.sort_values(
    [
        "evidence_layer_count",
        "recurrent_clinical_evidence",
        "direct_overlap_evidence",
        "near_shared_loss_evidence",
        "minimum_absolute_log2FC"
    ],
    ascending=False,
    na_position="last"
)

matrix.to_csv(
    OUT / "integrated_gene_evidence.tsv",
    sep="\t",
    index=False
)

# ============================================================
# 6. Export candidate subsets
# ============================================================

three = matrix.loc[
    matrix["three_layer_evidence"]
].copy()

three.to_csv(
    OUT / "three_layer_candidates.tsv",
    sep="\t",
    index=False
)

matrix.loc[
    matrix["concordant_DEG"]
    & matrix["shared_loss_evidence"]
].to_csv(
    OUT / "expression_binding_candidates.tsv",
    sep="\t",
    index=False
)

matrix.loc[
    matrix["shared_loss_evidence"]
    & matrix["clinical_evidence"]
].to_csv(
    OUT / "binding_clinical_candidates.tsv",
    sep="\t",
    index=False
)

matrix.loc[
    matrix["exploratory_sites"].gt(0)
].to_csv(
    OUT / "clinical_exploratory_gene_evidence.tsv",
    sep="\t",
    index=False
)

# ============================================================
# 7. Summary statistics
# ============================================================

metrics = {
    "Integrated_gene_universe": len(matrix),
    "Both_RNAseq_FDR_available":
        matrix["both_RNAseq_testable"].sum(),
    "NSUN2_DEGs": matrix["NSUN2_DEG"].sum(),
    "P95H_DEGs": matrix["P95H_DEG"].sum(),
    "Both_DEGs": matrix["both_DEG"].sum(),
    "Concordant_DEGs": matrix["concordant_DEG"].sum(),
    "Discordant_DEGs": matrix["discordant_DEG"].sum(),
    "Binding_genes": matrix["binding_evidence"].sum(),
    "Shared_loss_genes":
        matrix["shared_loss_evidence"].sum(),
    "Clinical_genes":
        matrix["clinical_evidence"].sum(),
    "Recurrent_clinical_genes":
        matrix["recurrent_clinical_evidence"].sum(),
    "Expression_and_binding":
        (
            matrix["concordant_DEG"]
            & matrix["shared_loss_evidence"]
        ).sum(),
    "Binding_and_clinical":
        (
            matrix["shared_loss_evidence"]
            & matrix["clinical_evidence"]
        ).sum(),
    "Expression_and_clinical":
        (
            matrix["concordant_DEG"]
            & matrix["clinical_evidence"]
        ).sum(),
    "Three_layer_candidates": len(three)
}

summary = pd.DataFrame(
    list(metrics.items()),
    columns=["metric", "genes"]
)

summary.to_csv(
    OUT / "integration_summary.csv",
    index=False
)

tiers = (
    matrix["candidate_tier"]
    .value_counts()
    .rename_axis("tier")
    .reset_index(name="genes")
)

tiers.to_csv(
    OUT / "candidate_tier_summary.csv",
    index=False
)

# ============================================================
# 8. Evidence combinations
# ============================================================

patterns = (
    matrix.groupby(layers)
    .size()
    .reset_index(name="genes")
)

patterns["pattern"] = patterns.apply(
    lambda r: " + ".join([
        label for col, label in [
            ("RNAseq_layer", "RNA-seq"),
            ("PARCLIP_layer", "PAR-CLIP"),
            ("Clinical_layer", "Clinical")
        ] if r[col]
    ]) or "None",
    axis=1
)

patterns.to_csv(
    OUT / "evidence_combinations.csv",
    index=False
)

# ============================================================
# 9. Visualisations
# ============================================================

plot = patterns.loc[
    patterns["pattern"].ne("None")
].sort_values("genes", ascending=False)

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=plot,
    x="genes",
    y="pattern",
    color="steelblue",
    ax=ax
)

ax.set_xlabel("Genes")
ax.set_ylabel("")
ax.set_title("Multi-omics evidence combinations")

for container in ax.containers:
    ax.bar_label(container, padding=4)

ax.margins(x=0.15)

fig.tight_layout()
fig.savefig(
    FIG / "01_evidence_combinations.png",
    dpi=300
)
plt.close(fig)

# Expression changes in concordant DEGs.

concordant = matrix.loc[
    matrix["concordant_DEG"]
].copy()

if not concordant.empty:

    fig, ax = plt.subplots(figsize=(8, 7))

    sns.scatterplot(
        data=concordant,
        x="NSUN2_log2FC",
        y="P95H_log2FC",
        hue="evidence_layer_count",
        palette="viridis",
        s=85,
        ax=ax
    )

    ax.axhline(0, color="grey", linestyle="--")
    ax.axvline(0, color="grey", linestyle="--")

    ax.set_xlabel("NSUN2 KD log2 fold change")
    ax.set_ylabel("SRSF2 P95H log2 fold change")
    ax.set_title("Concordant transcriptional responses")

    fig.tight_layout()
    fig.savefig(
        FIG / "02_concordant_expression.png",
        dpi=300
    )
    plt.close(fig)

# Binary evidence heatmap.

if not three.empty:

    top = three.head(30).copy()

    top["label"] = (
        top["gene_name"].fillna(top["gene_id"])
        + " (" + top["gene_id"] + ")"
    )

    heat = top.set_index("label")[[
        "NSUN2_DEG",
        "P95H_DEG",
        "shared_loss_evidence",
        "clinical_evidence",
        "recurrent_clinical_evidence",
        "direct_overlap_evidence",
        "near_shared_loss_evidence"
    ]].astype(int)

    heat.columns = [
        "NSUN2 DEG",
        "P95H DEG",
        "Shared loss",
        "Clinical m5C",
        "Recurrent m5C",
        "Direct overlap",
        "Near shared loss"
    ]

    fig, ax = plt.subplots(
        figsize=(11, max(4, len(top) * 0.4))
    )

    sns.heatmap(
        heat,
        cmap=["#eeeeee", "#32765c"],
        vmin=0,
        vmax=1,
        cbar=False,
        linewidths=0.5,
        annot=True,
        fmt="d",
        ax=ax
    )

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Three-layer candidate evidence")

    fig.tight_layout()
    fig.savefig(
        FIG / "03_candidate_evidence_heatmap.png",
        dpi=300
    )
    plt.close(fig)

# ============================================================
# 10. Validation and reporting
# ============================================================

assert matrix["gene_id"].is_unique
assert matrix["clinical_evidence"].sum() == 4023
assert matrix["shared_loss_evidence"].sum() == 8094

assert (
    matrix["complete_sites"]
    <= matrix["recurrent_sites"]
).all()

assert (
    matrix["recurrent_sites"]
    <= matrix["clinical_sites"]
).all()

assert patterns["genes"].sum() == len(matrix)

assert three[layers].all(axis=None)

print("\n" + "=" * 70)
print("MULTI-OMICS INTEGRATION SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nCANDIDATE TIERS")
print(tiers.to_string(index=False))

print("\nEVIDENCE COMBINATIONS")
print(patterns.to_string(index=False))

display_columns = [
    "gene_id",
    "gene_name",
    "NSUN2_log2FC",
    "NSUN2_padj",
    "P95H_log2FC",
    "P95H_padj",
    "Shared_loss",
    "shared_loss_fraction",
    "clinical_sites",
    "recurrent_sites",
    "direct_binding_sites",
    "near_shared_loss_100nt",
    "evidence_layer_count"
]

print("\nTHREE-LAYER CANDIDATES")
print(
    three[display_columns]
    .head(30)
    .to_string(index=False)
)

focus = [
    "TMEM219", "DANCR", "MIR4449",
    "TLE3", "AHNAK", "VARS", "CAMKK2",
    "RBM39", "JARID2", "TXNIP",
    "LYN", "HNRNPC", "NSUN2", "SRSF2"
]

print("\nBIOLOGICALLY INTERESTING GENES")

print(
    matrix.loc[
        matrix["gene_name"].isin(focus),
        display_columns
    ].to_string(index=False)
)

print("\nMulti-omics integration completed!")
