from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

OUT = Path("results/integration/motifs")
FIG = Path("figures/motifs")

FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    OUT / "K562_motif_analysis_eligible.tsv",
    sep="\t"
)

summary = pd.read_csv(
    OUT / "motif_summary_by_category.csv"
)

assert len(df) == 109347
assert df["region_id"].is_unique

ORDER = [
    "Conserved_in_both",
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Shared_loss"
]

LABELS = {
    "Conserved_in_both": "Conserved",
    "NSUN2_specific_loss": "NSUN2 loss",
    "P95H_specific_loss": "P95H loss",
    "Shared_loss": "Shared loss"
}

COLORS = {
    "Conserved": "#4477AA",
    "NSUN2 loss": "#228833",
    "P95H loss": "#EE9933",
    "Shared loss": "#AA3377"
}

MOTIFS = [
    "SSNG", "CCNG", "CGNG", "GCNG", "GGNG"
]

FEATURES = [
    "CDS",
    "5UTR",
    "3UTR",
    "Mixed_CDS_UTR",
    "Other_exon",
    "Intronic_candidate",
    "Unassigned"
]

df["group"] = df["category"].map(LABELS)
summary["group"] = summary["category"].map(LABELS)

GROUP_ORDER = [LABELS[x] for x in ORDER]

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

def save_plot(name):
    plt.tight_layout()
    plt.savefig(
        FIG / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

# 1. Sequence length distribution

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="group",
    y="sequence_length",
    hue="group",
    order=GROUP_ORDER,
    hue_order=GROUP_ORDER,
    palette=COLORS,
    showfliers=False,
    legend=False
)

plt.ylabel("Binding region length (nt)")
plt.xlabel("")
plt.title("Sequence length by binding category")

save_plot("01_sequence_length_distribution.png")

# 2. GC content distribution

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="group",
    y="gc_content",
    hue="group",
    order=GROUP_ORDER,
    hue_order=GROUP_ORDER,
    palette=COLORS,
    showfliers=False,
    legend=False
)

plt.ylabel("GC fraction")
plt.xlabel("")
plt.title("GC content by binding category")

save_plot("02_gc_content_distribution.png")

# 3. Motif presence

plt.figure(figsize=(11, 6))

sns.barplot(
    data=summary,
    x="motif",
    y="motif_positive_pct",
    hue="group",
    order=MOTIFS,
    hue_order=GROUP_ORDER,
    palette=COLORS,
    errorbar=None
)

plt.ylabel("Motif-positive regions (%)")
plt.xlabel("SRSF2 motif")
plt.title("Motif occurrence across binding categories")
plt.legend(title="Binding category")

save_plot("03_motif_presence.png")

# 4. Pooled motif density

plt.figure(figsize=(11, 6))

sns.barplot(
    data=summary,
    x="motif",
    y="pooled_density_per_100_windows",
    hue="group",
    order=MOTIFS,
    hue_order=GROUP_ORDER,
    palette=COLORS,
    errorbar=None
)

plt.ylabel("Motifs per 100 valid windows")
plt.xlabel("SRSF2 motif")
plt.title("Sequence-length-normalised motif density")
plt.legend(title="Binding category")

save_plot("04_motif_density.png")

# 5. Relative motif density

pivot = summary.pivot(
    index="motif",
    columns="category",
    values="pooled_density_per_100_windows"
)

relative = pivot.div(
    pivot["Conserved_in_both"],
    axis=0
)

relative = relative.reindex(
    index=MOTIFS,
    columns=ORDER
)

relative.to_csv(
    OUT / "relative_motif_density.csv"
)

plt.figure(figsize=(9, 6))

sns.heatmap(
    np.log2(relative),
    annot=True,
    fmt=".3f",
    cmap="RdBu_r",
    center=0,
    xticklabels=GROUP_ORDER,
    cbar_kws={
        "label": "Log2 density ratio vs conserved"
    }
)

plt.title("Relative SRSF2 motif density")
plt.xlabel("")
plt.ylabel("Motif")

save_plot("05_relative_motif_density.png")

# 6. Transcript-feature-stratified analysis

records = []

for (category, feature), group in df.groupby(
    ["category", "primary_feature"]
):

    for motif in MOTIFS:

        hits = group[f"{motif}_count"].sum()
        windows = group["valid_windows"].sum()

        records.append({
            "category": category,
            "primary_feature": feature,
            "motif": motif,
            "regions": len(group),
            "median_length": group[
                "sequence_length"
            ].median(),
            "mean_gc_content": group[
                "gc_content"
            ].mean(),
            "total_motif_occurrences": hits,
            "total_valid_windows": windows,
            "pooled_density": (
                100 * hits / windows
                if windows else np.nan
            ),
            "motif_positive_pct": (
                100 * group[f"{motif}_present"].mean()
            )
        })

stratified = pd.DataFrame(records)

stratified.to_csv(
    OUT / "motif_density_by_transcript_feature.csv",
    index=False
)

assert len(stratified) == 140

# Compare shared-loss and conserved regions
# separately within each transcript feature.

feature_pivot = stratified.pivot(
    index=["primary_feature", "motif"],
    columns="category",
    values="pooled_density"
)

feature_pivot["shared_vs_conserved_ratio"] = (
    feature_pivot["Shared_loss"]
    / feature_pivot["Conserved_in_both"]
)

feature_pivot.to_csv(
    OUT / "feature_stratified_density_ratios.csv"
)

heatmap = feature_pivot[
    "shared_vs_conserved_ratio"
].unstack("motif")

heatmap = heatmap.reindex(
    index=FEATURES,
    columns=MOTIFS
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    np.log2(heatmap),
    annot=True,
    fmt=".3f",
    cmap="RdBu_r",
    center=0,
    cbar_kws={
        "label": "Log2 shared/conserved density ratio"
    }
)

plt.title(
    "Feature-stratified SRSF2 motif representation"
)

plt.xlabel("Motif")
plt.ylabel("Transcript feature")

save_plot("06_feature_stratified_motifs.png")

# 7. GGNG-to-CCNG pooled motif count ratio

balance = summary.pivot(
    index="category",
    columns="motif",
    values="total_motif_occurrences"
).reindex(ORDER)

balance["GGNG_CCNG_ratio"] = (
    balance["GGNG"] / balance["CCNG"]
)

balance.to_csv(
    OUT / "motif_family_balance.csv"
)

plt.figure(figsize=(9, 6))

plt.bar(
    GROUP_ORDER,
    balance["GGNG_CCNG_ratio"],
    color=[COLORS[x] for x in GROUP_ORDER]
)

plt.axhline(
    1,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.ylabel("GGNG / CCNG occurrence ratio")
plt.title("Relative G-rich and C-rich motif representation")

save_plot("07_GGNG_CCNG_balance.png")

print("=" * 70)
print("RELATIVE MOTIF DENSITY")
print("=" * 70)
print(relative.round(4).to_string())

print("\nFEATURE-STRATIFIED SHARED/CONSERVED RATIOS")
print(heatmap.round(4).to_string())

print("\nGGNG / CCNG MOTIF BALANCE")
print(
    balance[
        ["GGNG", "CCNG", "GGNG_CCNG_ratio"]
    ].round(4).to_string()
)

print("\nTranscript-feature summary rows:", len(stratified))

print("\nGenerated figures:")

for path in sorted(FIG.glob("*.png")):
    print(path.name)

print("\nComparative motif analysis completed!")
