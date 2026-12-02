from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE = Path("results/differential/rnaseq")
OUT = Path("results/integration/rnaseq")
FIG = Path("figures/rnaseq/integration")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

contrasts = {
    "C01": "C01_HeLa_NSUN2_KD_vs_Control",
    "C02": "C02_HeLa_SRSF2_KD_vs_Control",
    "C03": "C03_K562_NSUN2_KD_vs_Control",
    "C04": "C04_K562_SRSF2_P95H_vs_Control"
}

datasets = {}

for cid, name in contrasts.items():

    df = pd.read_csv(BASE / f"{name}_all.csv")

    assert df["gene"].is_unique

    datasets[cid] = df

comparisons = [
    ("C01", "C02", "HeLa_NSUN2_vs_SRSF2"),
    ("C03", "C04", "K562_NSUN2_vs_SRSF2_P95H"),
    ("C01", "C03", "Cross_cell_line_NSUN2")
]

summary = []

for a, b, label in comparisons:

    print("\n" + "=" * 70)
    print(label)
    print("=" * 70)

    merged = datasets[a].merge(
        datasets[b],
        on="gene",
        suffixes=("_A", "_B"),
        validate="one_to_one"
    )

    merged = merged.dropna(
        subset=[
            "padj_A",
            "padj_B",
            "log2FoldChange_A",
            "log2FoldChange_B"
        ]
    ).copy()

    merged = merged[
        np.isfinite(merged["log2FoldChange_A"]) &
        np.isfinite(merged["log2FoldChange_B"])
    ].copy()

    merged["DEG_A"] = (
        (merged["padj_A"] < 0.05) &
        (merged["log2FoldChange_A"].abs() >= 1)
    )

    merged["DEG_B"] = (
        (merged["padj_B"] < 0.05) &
        (merged["log2FoldChange_B"].abs() >= 1)
    )

    merged["same_direction"] = (
        merged["log2FoldChange_A"] *
        merged["log2FoldChange_B"] > 0
    )

    shared = merged[
        merged["DEG_A"] & merged["DEG_B"]
    ].copy()

    concordant = shared[
        shared["same_direction"]
    ].copy()

    discordant = shared[
        ~shared["same_direction"]
    ].copy()

    rho = spearmanr(
        merged["log2FoldChange_A"],
        merged["log2FoldChange_B"]
    ).statistic

    union = (
        merged["DEG_A"] | merged["DEG_B"]
    ).sum()

    jaccard = len(shared) / union if union else np.nan

    row = {
        "comparison": label,
        "common_tested_genes": len(merged),
        "DEGs_A": int(merged["DEG_A"].sum()),
        "DEGs_B": int(merged["DEG_B"].sum()),
        "shared_DEGs": len(shared),
        "concordant_DEGs": len(concordant),
        "discordant_DEGs": len(discordant),
        "jaccard_index": jaccard,
        "spearman_rho": rho
    }

    summary.append(row)

    for key, value in row.items():
        print(f"{key}: {value}")

    merged.to_csv(
        OUT / f"{label}_all_genes.csv",
        index=False
    )

    shared.to_csv(
        OUT / f"{label}_shared_DEGs.csv",
        index=False
    )

    concordant.to_csv(
        OUT / f"{label}_concordant_DEGs.csv",
        index=False
    )

    discordant.to_csv(
        OUT / f"{label}_discordant_DEGs.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        merged["log2FoldChange_A"],
        merged["log2FoldChange_B"],
        s=5,
        alpha=0.15,
        color="grey",
        label="Common tested genes"
    )

    ax.scatter(
        concordant["log2FoldChange_A"],
        concordant["log2FoldChange_B"],
        s=25,
        color="royalblue",
        alpha=0.8,
        label="Concordant DEGs"
    )

    ax.scatter(
        discordant["log2FoldChange_A"],
        discordant["log2FoldChange_B"],
        s=25,
        color="firebrick",
        alpha=0.8,
        label="Discordant DEGs"
    )

    ax.axhline(0, color="black", linewidth=0.7)
    ax.axvline(0, color="black", linewidth=0.7)

    ax.set_xlabel(f"{contrasts[a]}: log2FC")
    ax.set_ylabel(f"{contrasts[b]}: log2FC")

    ax.set_title(
        f"{label}\nSpearman rho = {rho:.4f}"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        FIG / f"{label}_fold_change_correlation.png",
        dpi=300
    )

    plt.close(fig)

    if not shared.empty:
        print("\nTOP SHARED DEGs")

        print(
            shared.sort_values("padj_A")[
                [
                    "gene",
                    "log2FoldChange_A",
                    "log2FoldChange_B",
                    "padj_A",
                    "padj_B",
                    "same_direction"
                ]
            ].head(10).to_string(index=False)
        )

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT / "transcriptional_overlap_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("COMPARATIVE TRANSCRIPTIONAL RESPONSE SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nComparative analysis completed!")
