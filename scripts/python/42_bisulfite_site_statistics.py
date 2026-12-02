from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.stats.multitest import multipletests

DATA = Path("data/processed/bisulfite")
MAT = DATA / "matrices"
OUT = Path("results/differential/bisulfite/site_level")
FIG = Path("figures/bisulfite")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

EFFECT_THRESHOLD = 0.10

# --------------------------------------------------
# 1. Load clinical matrices
# --------------------------------------------------

fraction = pd.read_csv(
    MAT / "methylation_fraction_matrix.tsv.gz",
    sep="\t",
    index_col=0
)

coverage = pd.read_csv(
    MAT / "coverage_matrix.tsv.gz",
    sep="\t",
    index_col=0
)

summary = pd.read_csv(
    MAT / "site_level_summary.tsv.gz",
    sep="\t",
    index_col=0
)

metadata = pd.read_csv(
    DATA / "sample_metadata.tsv",
    sep="\t",
    dtype={"patient_id": str}
).set_index("sample_id")

patients = fraction.columns.tolist()

metadata = metadata.loc[patients]

high = metadata.index[
    metadata["NSUN2_group"] == "High"
].tolist()

low = metadata.index[
    metadata["NSUN2_group"] == "Low"
].tolist()

assert len(high) == len(low) == 4
assert fraction.index.is_unique
assert fraction.index.equals(coverage.index)
assert fraction.index.equals(summary.index)
assert fraction.columns.equals(coverage.columns)

observed = fraction.to_numpy()
observed = observed[np.isfinite(observed)]

assert ((observed >= 0) & (observed <= 1)).all()

# --------------------------------------------------
# 2. Primary complete-site cohort
# --------------------------------------------------

complete = fraction.dropna()

assert complete.shape == (602, 8)

print("Primary cohort:", complete.shape)

high_values = complete[high].to_numpy()
low_values = complete[low].to_numpy()

high_mean = high_values.mean(axis=1)
low_mean = low_values.mean(axis=1)

delta = high_mean - low_mean

# --------------------------------------------------
# 3. Vectorised exact permutation tests
# --------------------------------------------------

values = complete.to_numpy()

assignments = list(combinations(range(8), 4))

assert len(assignments) == 70

null_statistics = []

for assignment in assignments:

    mask = np.zeros(8, dtype=bool)
    mask[list(assignment)] = True

    perm_delta = (
        values[:, mask].mean(axis=1)
        - values[:, ~mask].mean(axis=1)
    )

    null_statistics.append(perm_delta)

null_statistics = np.column_stack(
    null_statistics
)

pvalues = (
    np.abs(null_statistics)
    >= np.abs(delta[:, None]) - 1e-12
).mean(axis=1)

padj = multipletests(
    pvalues,
    method="fdr_bh"
)[1]

# --------------------------------------------------
# 4. Nonparametric effect size
# --------------------------------------------------

pairwise = (
    high_values[:, :, None]
    - low_values[:, None, :]
)

cliffs_delta = (
    (pairwise > 0).sum(axis=(1, 2))
    - (pairwise < 0).sum(axis=(1, 2))
) / 16

# --------------------------------------------------
# 5. Leave-one-patient-out robustness
# --------------------------------------------------

loo_deltas = []

for excluded in patients:

    h = [p for p in high if p != excluded]
    l = [p for p in low if p != excluded]

    loo_delta = (
        complete[h].mean(axis=1)
        - complete[l].mean(axis=1)
    )

    loo_deltas.append(
        loo_delta.to_numpy()
    )

loo_deltas = np.column_stack(loo_deltas)

direction_stable = (
    np.sign(loo_deltas)
    == np.sign(delta[:, None])
).all(axis=1)

minimum_loo_effect = np.abs(
    loo_deltas
).min(axis=1)

# --------------------------------------------------
# 6. Assemble site-level results
# --------------------------------------------------

results = pd.DataFrame(
    index=complete.index
)

results.index.name = "site_id"

results["high_mean"] = high_mean
results["low_mean"] = low_mean
results["delta_methylation"] = delta
results["absolute_delta"] = np.abs(delta)

results["high_sd"] = high_values.std(
    axis=1, ddof=1
)

results["low_sd"] = low_values.std(
    axis=1, ddof=1
)

results["high_mean_coverage"] = (
    coverage.loc[complete.index, high]
    .mean(axis=1)
)

results["low_mean_coverage"] = (
    coverage.loc[complete.index, low]
    .mean(axis=1)
)

results["minimum_patient_coverage"] = (
    coverage.loc[complete.index].min(axis=1)
)

results["cliffs_delta"] = cliffs_delta
results["permutation_pvalue"] = pvalues
results["padj"] = padj

results["loo_min_delta"] = (
    loo_deltas.min(axis=1)
)

results["loo_max_delta"] = (
    loo_deltas.max(axis=1)
)

results["loo_direction_stable"] = (
    direction_stable
)

results["loo_minimum_absolute_effect"] = (
    minimum_loo_effect
)

results["FDR_significant"] = (
    results["padj"] < 0.05
)

results["large_effect"] = (
    results["absolute_delta"]
    >= EFFECT_THRESHOLD
)

results["exploratory_candidate"] = (
    results["large_effect"]
    & results["loo_direction_stable"]
    & (results["permutation_pvalue"] < 0.05)
)

results["direction"] = np.select(
    [
        results["delta_methylation"] > 0,
        results["delta_methylation"] < 0
    ],
    [
        "Higher_in_NSUN2_high",
        "Lower_in_NSUN2_high"
    ],
    default="No_difference"
)

results["candidate_class"] = np.select(
    [
        results["FDR_significant"]
        & results["large_effect"]
        & results["loo_direction_stable"],

        results["exploratory_candidate"],

        results["large_effect"]
        & results["loo_direction_stable"],

        results["large_effect"]
    ],
    [
        "FDR_supported_large_effect",
        "Nominal_p_large_effect_stable",
        "Large_effect_stable",
        "Large_effect_unstable"
    ],
    default="Small_effect"
)

results = results.sort_values(
    ["padj", "absolute_delta"],
    ascending=[True, False]
)

results.to_csv(
    OUT / "complete_site_statistics.tsv",
    sep="\t"
)

candidates = results.loc[
    results["exploratory_candidate"]
].copy()

candidates.to_csv(
    OUT / "exploratory_methylation_candidates.tsv",
    sep="\t"
)

results.loc[
    results["FDR_significant"]
].to_csv(
    OUT / "FDR_significant_sites.tsv",
    sep="\t"
)

# --------------------------------------------------
# 7. Secondary recurrent-site cohorts
# --------------------------------------------------

secondary = []

cohorts = {
    "minimum_3_per_group":
        summary["reported_at_least_3_per_group"],

    "minimum_2_per_group":
        summary["reported_at_least_2_per_group"]
}

for name, mask in cohorts.items():

    sub = fraction.loc[
        summary.index[mask]
    ]

    table = pd.DataFrame(
        index=sub.index
    )

    table.index.name = "site_id"

    table["cohort"] = name

    table["high_n"] = (
        sub[high].notna().sum(axis=1)
    )

    table["low_n"] = (
        sub[low].notna().sum(axis=1)
    )

    table["high_mean"] = (
        sub[high].mean(axis=1)
    )

    table["low_mean"] = (
        sub[low].mean(axis=1)
    )

    table["delta_methylation"] = (
        table["high_mean"]
        - table["low_mean"]
    )

    table["absolute_delta"] = (
        table["delta_methylation"].abs()
    )

    table["large_effect"] = (
        table["absolute_delta"]
        >= EFFECT_THRESHOLD
    )

    table["inference_type"] = (
        "Group_selected_descriptive"
    )

    secondary.append(table)

secondary = pd.concat(secondary)

secondary.to_csv(
    OUT / "recurrent_site_descriptive_statistics.tsv",
    sep="\t"
)

# --------------------------------------------------
# 8. Effect threshold sensitivity
# --------------------------------------------------

sensitivity = []

for threshold in [0.05, 0.10, 0.15, 0.20]:

    large = (
        results["absolute_delta"] >= threshold
    )

    stable = (
        large
        & results["loo_direction_stable"]
    )

    nominal = (
        stable
        & (results["permutation_pvalue"] < 0.05)
    )

    sensitivity.append({
        "effect_threshold": threshold,
        "large_effect_sites": int(large.sum()),
        "direction_stable_sites": int(stable.sum()),
        "nominal_p_stable_sites": int(nominal.sum()),
        "FDR_significant_large_effect_sites":
            int((large & results["FDR_significant"]).sum()),
        "higher_in_high_stable":
            int((stable & (results["delta_methylation"] > 0)).sum()),
        "lower_in_high_stable":
            int((stable & (results["delta_methylation"] < 0)).sum())
    })

sensitivity = pd.DataFrame(sensitivity)

sensitivity.to_csv(
    OUT / "effect_threshold_sensitivity.csv",
    index=False
)

# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

classification = (
    results["candidate_class"]
    .value_counts()
    .rename_axis("candidate_class")
    .reset_index(name="sites")
)

classification.to_csv(
    OUT / "candidate_class_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("COMPLETE-SITE DIFFERENTIAL METHYLATION")
print("=" * 70)

print("Sites tested:", len(results))

print(
    "Higher in NSUN2-high:",
    (results["delta_methylation"] > 0).sum()
)

print(
    "Lower in NSUN2-high:",
    (results["delta_methylation"] < 0).sum()
)

print(
    "Mean methylation difference:",
    results["delta_methylation"].mean()
)

print(
    "Nominal p < 0.05:",
    (results["permutation_pvalue"] < 0.05).sum()
)

print(
    "FDR < 0.05:",
    results["FDR_significant"].sum()
)

print(
    "Exploratory candidates:",
    len(candidates)
)

print("\nCANDIDATE CLASSES")
print(classification.to_string(index=False))

print("\nEFFECT THRESHOLD SENSITIVITY")
print(sensitivity.to_string(index=False))

print("\nTOP 15 EXPLORATORY CANDIDATES")

print(
    candidates[
        [
            "high_mean",
            "low_mean",
            "delta_methylation",
            "permutation_pvalue",
            "padj",
            "cliffs_delta",
            "loo_direction_stable"
        ]
    ].head(15).to_string()
)

# --------------------------------------------------
# 10. Visualisations
# --------------------------------------------------

sns.set_theme(style="whitegrid")

# Methylation effect distribution

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    results["delta_methylation"],
    bins=40,
    color="#50779B",
    ax=ax
)

ax.axvline(0, color="black", linestyle="--")
ax.axvline(0.10, color="red", linestyle=":")
ax.axvline(-0.10, color="red", linestyle=":")

ax.set(
    xlabel="Methylation difference (High - Low)",
    ylabel="Genomic sites",
    title="Site-level methylation effect distribution"
)

plt.tight_layout()

plt.savefig(
    FIG / "17_site_effect_distribution.png",
    dpi=300
)

plt.close()

# Group methylation comparison

fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(
    results["low_mean"],
    results["high_mean"],
    alpha=0.45,
    s=18,
    color="grey",
    label="Complete sites"
)

ax.scatter(
    candidates["low_mean"],
    candidates["high_mean"],
    s=30,
    color="#C44E52",
    label="Exploratory candidates"
)

ax.plot(
    [0, 1], [0, 1],
    color="black",
    linestyle="--"
)

ax.set(
    xlabel="NSUN2-low mean methylation",
    ylabel="NSUN2-high mean methylation",
    title="Complete-site methylation comparison",
    xlim=(0, 1),
    ylim=(0, 1)
)

ax.legend()

plt.tight_layout()

plt.savefig(
    FIG / "18_site_methylation_scatter.png",
    dpi=300
)

plt.close()

# Exact permutation significance

fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    results["delta_methylation"],
    -np.log10(results["permutation_pvalue"]),
    color="grey",
    alpha=0.5,
    s=20
)

ax.scatter(
    candidates["delta_methylation"],
    -np.log10(candidates["permutation_pvalue"]),
    color="#C44E52",
    s=30
)

ax.axhline(
    -np.log10(0.05),
    color="black",
    linestyle="--"
)

ax.axvline(0.10, color="grey", linestyle=":")
ax.axvline(-0.10, color="grey", linestyle=":")

ax.set(
    xlabel="Methylation difference (High - Low)",
    ylabel="-log10(exact permutation p-value)",
    title="Exploratory site-level methylation effects"
)

plt.tight_layout()

plt.savefig(
    FIG / "19_site_permutation_volcano.png",
    dpi=300
)

plt.close()

# Threshold sensitivity

fig, ax = plt.subplots(figsize=(8, 5))

for column, label in [
    ("large_effect_sites", "Large effect"),
    ("direction_stable_sites", "Direction stable"),
    ("nominal_p_stable_sites", "Nominal p + stable")
]:

    ax.plot(
        sensitivity["effect_threshold"] * 100,
        sensitivity[column],
        marker="o",
        label=label
    )

ax.set(
    xlabel="Minimum methylation difference (percentage points)",
    ylabel="Number of sites",
    title="Candidate threshold sensitivity"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    FIG / "20_site_threshold_sensitivity.png",
    dpi=300
)

plt.close()

# Candidate heatmap

if len(candidates) > 0:

    selected = candidates.sort_values(
        "absolute_delta",
        ascending=False
    ).head(30).index

    heatmap = complete.loc[
        selected, high + low
    ].copy()

    heatmap.columns = [
        f"{metadata.loc[p, 'patient_id']}_"
        f"{metadata.loc[p, 'NSUN2_group']}"
        for p in heatmap.columns
    ]

    fig, ax = plt.subplots(
        figsize=(10, max(5, len(selected) * 0.3))
    )

    sns.heatmap(
        heatmap,
        cmap="viridis",
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "Methylation fraction"}
    )

    ax.axvline(
        4, color="white", linewidth=3
    )

    ax.set(
        xlabel="Patient",
        ylabel="Genomic site",
        title="Top exploratory methylation candidates"
    )

    plt.tight_layout()

    plt.savefig(
        FIG / "21_candidate_methylation_heatmap.png",
        dpi=300
    )

    plt.close()

assert len(results) == 602
assert results["permutation_pvalue"].between(0, 1).all()
assert results["padj"].between(0, 1).all()

print("\nSite-level statistical analysis completed!")
