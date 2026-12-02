from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.stats.multitest import multipletests

DATA = Path("data/processed/bisulfite")
MAT = DATA / "matrices"
QC = Path("results/qc/bisulfite")
OUT = Path("results/differential/bisulfite")
FIG = Path("figures/bisulfite")

OUT.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(
    DATA / "sample_metadata.tsv",
    sep="\t",
    dtype={"patient_id": str}
).set_index("sample_id")

sites = pd.read_csv(
    DATA / "strict_qc_sites.tsv.gz",
    sep="\t"
)

original = pd.read_csv(
    DATA / "qc_annotated_sites.tsv.gz",
    sep="\t"
)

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

methylated = pd.read_csv(
    MAT / "methylated_reads_matrix.tsv.gz",
    sep="\t",
    index_col=0
)

summary = pd.read_csv(
    MAT / "site_level_summary.tsv.gz",
    sep="\t",
    index_col=0
)

patients = fraction.columns.tolist()

metadata = metadata.reindex(patients)

assert len(patients) == 8
assert fraction.shape == (24971, 8)
assert metadata["NSUN2_group"].notna().all()

high = metadata.index[
    metadata["NSUN2_group"] == "High"
].tolist()

low = metadata.index[
    metadata["NSUN2_group"] == "Low"
].tolist()

assert len(high) == len(low) == 4

# --------------------------------------------------
# 1. Exact permutation test
# --------------------------------------------------

assignments = list(combinations(range(8), 4))

assert len(assignments) == 70

def exact_permutation(values):

    values = np.asarray(values, dtype=float)

    assert len(values) == 8
    assert np.isfinite(values).all()

    mask = metadata["NSUN2_group"].eq(
        "High"
    ).to_numpy()

    observed = (
        values[mask].mean()
        - values[~mask].mean()
    )

    null = []

    for assignment in assignments:

        perm_mask = np.zeros(8, dtype=bool)
        perm_mask[list(assignment)] = True

        statistic = (
            values[perm_mask].mean()
            - values[~perm_mask].mean()
        )

        null.append(statistic)

    null = np.asarray(null)

    pvalue = np.mean(
        np.abs(null) >= abs(observed) - 1e-12
    )

    return observed, pvalue

# --------------------------------------------------
# 2. Patient-level endpoints
# --------------------------------------------------

metrics = metadata[
    ["patient_id", "NSUN2_group", "sex"]
].copy()

metrics["original_site_count"] = (
    original.groupby("sample_id").size()
)

metrics["canonical_site_count"] = (
    original.loc[original["canonical"]]
    .groupby("sample_id").size()
)

metrics["strict_site_count"] = (
    fraction.notna().sum()
)

metrics["median_coverage"] = coverage.median()

metrics["mean_methylation"] = fraction.mean()

metrics["median_methylation"] = fraction.median()

metrics["weighted_methylation"] = (
    methylated.sum() / coverage.sum()
)

# --------------------------------------------------
# 3. Recurrent-site cohorts
# --------------------------------------------------

cohorts = {
    "complete_8": summary["reported_all_8"],
    "minimum_3_per_group":
        summary["reported_at_least_3_per_group"],
    "minimum_2_per_group":
        summary["reported_at_least_2_per_group"]
}

cohort_rows = []

for name, mask in cohorts.items():

    selected = summary.index[mask]

    sub = fraction.loc[selected]
    cov = coverage.loc[selected]
    meth = methylated.loc[selected]

    print("\nCohort:", name)
    print("Unique sites:", len(selected))

    metrics[f"{name}_mean_methylation"] = sub.mean()

    metrics[f"{name}_weighted_methylation"] = (
        meth.sum() / cov.sum()
    )

    metrics[f"{name}_observed_sites"] = (
        sub.notna().sum()
    )

    for patient in patients:

        cohort_rows.append({
            "cohort": name,
            "sample_id": patient,
            "patient_id":
                metadata.loc[patient, "patient_id"],
            "NSUN2_group":
                metadata.loc[patient, "NSUN2_group"],
            "total_cohort_sites": len(selected),
            "observed_sites": sub[patient].notna().sum(),
            "mean_methylation": sub[patient].mean(),
            "weighted_methylation":
                meth[patient].sum() / cov[patient].sum()
        })

complete = fraction.loc[
    summary.index[summary["reported_all_8"]]
]

assert complete.shape == (602, 8)
assert complete.notna().all().all()

cohort_metrics = pd.DataFrame(cohort_rows)

# --------------------------------------------------
# 4. Statistical comparisons
# --------------------------------------------------

endpoints = [
    "original_site_count",
    "canonical_site_count",
    "strict_site_count",
    "median_coverage",
    "mean_methylation",
    "median_methylation",
    "weighted_methylation",
    "complete_8_mean_methylation",
    "complete_8_weighted_methylation",
    "minimum_3_per_group_mean_methylation",
    "minimum_3_per_group_weighted_methylation",
    "minimum_2_per_group_mean_methylation",
    "minimum_2_per_group_weighted_methylation"
]

results = []

for endpoint in endpoints:

    values = metrics[endpoint]

    h = values.loc[high].to_numpy()
    l = values.loc[low].to_numpy()

    delta, pvalue = exact_permutation(
        values.to_numpy()
    )

    # Cliff's delta: nonparametric effect size
    pairwise = h[:, None] - l[None, :]

    cliffs_delta = (
        np.sum(pairwise > 0)
        - np.sum(pairwise < 0)
    ) / pairwise.size

    results.append({
        "endpoint": endpoint,
        "high_n": len(h),
        "low_n": len(l),
        "high_mean": h.mean(),
        "low_mean": l.mean(),
        "high_median": np.median(h),
        "low_median": np.median(l),
        "mean_difference": delta,
        "high_low_ratio":
            h.mean() / l.mean()
            if l.mean() != 0 else np.nan,
        "cliffs_delta": cliffs_delta,
        "exact_permutation_pvalue": pvalue,
        "permutations": len(assignments),
        "inference_type":
            "Group_selected_descriptive"
            if endpoint.startswith("minimum_")
            else "Exploratory_permutation"
    })

results = pd.DataFrame(results)

# Group-selected recurrent cohorts are descriptive.
# Their selection depends on the observed group labels.

valid = results["inference_type"].eq(
    "Exploratory_permutation"
)

results.loc[~valid, "exact_permutation_pvalue"] = np.nan

results["padj"] = np.nan

results.loc[valid, "padj"] = multipletests(
    results.loc[valid, "exact_permutation_pvalue"],
    method="fdr_bh"
)[1]

# --------------------------------------------------
# 5. Patient reporting similarity
# --------------------------------------------------

jaccard = pd.read_csv(
    QC / "patient_reporting_jaccard.csv",
    index_col=0
).loc[patients, patients]

def within_group(group):

    return np.mean([
        jaccard.loc[a, b]
        for a, b in combinations(group, 2)
    ])

similarity = pd.DataFrame([
    {
        "comparison": "Within_high",
        "mean_jaccard": within_group(high)
    },
    {
        "comparison": "Within_low",
        "mean_jaccard": within_group(low)
    },
    {
        "comparison": "Between_groups",
        "mean_jaccard":
            jaccard.loc[high, low].to_numpy().mean()
    }
])

# --------------------------------------------------
# 6. Leave-one-patient-out sensitivity
# --------------------------------------------------

loo_rows = []

for endpoint in [
    "strict_site_count",
    "mean_methylation",
    "complete_8_mean_methylation"
]:

    for excluded in patients:

        h = [p for p in high if p != excluded]
        l = [p for p in low if p != excluded]

        high_mean = metrics.loc[h, endpoint].mean()
        low_mean = metrics.loc[l, endpoint].mean()

        loo_rows.append({
            "endpoint": endpoint,
            "excluded_sample": excluded,
            "excluded_patient":
                metadata.loc[excluded, "patient_id"],
            "high_n": len(h),
            "low_n": len(l),
            "high_mean": high_mean,
            "low_mean": low_mean,
            "mean_difference": high_mean - low_mean
        })

loo = pd.DataFrame(loo_rows)

# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

metrics.to_csv(
    OUT / "patient_level_metrics.csv"
)

cohort_metrics.to_csv(
    OUT / "recurrent_cohort_patient_metrics.csv",
    index=False
)

results.to_csv(
    OUT / "patient_level_statistical_tests.csv",
    index=False
)

similarity.to_csv(
    OUT / "reporting_similarity_summary.csv",
    index=False
)

loo.to_csv(
    OUT / "leave_one_patient_out.csv",
    index=False
)

# --------------------------------------------------
# 8. Figures
# --------------------------------------------------

sns.set_theme(style="whitegrid")

palette = {
    "High": "#50779B",
    "Low": "#DD8452"
}

plot_data = metrics.reset_index()

fig, axes = plt.subplots(
    1, 3, figsize=(13, 5)
)

for ax, endpoint, label in zip(
    axes,
    [
        "original_site_count",
        "canonical_site_count",
        "strict_site_count"
    ],
    [
        "Original reported sites",
        "Canonical chromosome sites",
        "Strict QC sites"
    ]
):

    sns.boxplot(
        data=plot_data,
        x="NSUN2_group",
        y=endpoint,
        order=["High", "Low"],
        color="lightgrey",
        ax=ax
    )

    sns.stripplot(
        data=plot_data,
        x="NSUN2_group",
        y=endpoint,
        hue="NSUN2_group",
        palette=palette,
        order=["High", "Low"],
        legend=False,
        size=8,
        ax=ax
    )

    ax.set(
        xlabel="NSUN2 group",
        ylabel="Reported sites",
        title=label
    )

plt.tight_layout()

plt.savefig(
    FIG / "13_site_count_robustness.png",
    dpi=300
)

plt.close()

# Complete-site methylation

fig, ax = plt.subplots(figsize=(7, 5))

sns.boxplot(
    data=plot_data,
    x="NSUN2_group",
    y="complete_8_mean_methylation",
    order=["High", "Low"],
    color="lightgrey",
    ax=ax
)

sns.stripplot(
    data=plot_data,
    x="NSUN2_group",
    y="complete_8_mean_methylation",
    hue="NSUN2_group",
    palette=palette,
    order=["High", "Low"],
    legend=False,
    size=10,
    ax=ax
)

ax.set(
    xlabel="NSUN2 expression group",
    ylabel="Mean methylation fraction",
    title="Methylation across 602 complete sites"
)

plt.tight_layout()

plt.savefig(
    FIG / "14_complete_site_methylation.png",
    dpi=300
)

plt.close()

# Recurrent cohort comparison

fig, ax = plt.subplots(figsize=(10, 5))

sns.boxplot(
    data=cohort_metrics,
    x="cohort",
    y="mean_methylation",
    hue="NSUN2_group",
    palette=palette,
    ax=ax
)

sns.stripplot(
    data=cohort_metrics,
    x="cohort",
    y="mean_methylation",
    hue="NSUN2_group",
    palette=palette,
    dodge=True,
    legend=False,
    size=6,
    ax=ax
)

ax.set(
    xlabel="Site recurrence criterion",
    ylabel="Patient mean methylation fraction",
    title="Sensitivity to site recurrence restrictions"
)

plt.tight_layout()

plt.savefig(
    FIG / "15_recurrent_cohort_comparison.png",
    dpi=300
)

plt.close()

# Leave-one-patient-out plots

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, endpoint in zip(
    axes,
    loo["endpoint"].unique()
):

    subset = loo[loo["endpoint"] == endpoint]

    ax.scatter(
        subset["mean_difference"],
        subset["excluded_patient"],
        color="#50779B"
    )

    ax.axvline(
        0, color="black", linestyle="--"
    )

    ax.set(
        xlabel="High minus low mean",
        ylabel="Excluded patient",
        title=endpoint.replace("_", " ")
    )

plt.tight_layout()

plt.savefig(
    FIG / "16_leave_one_patient_out.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. Final report
# --------------------------------------------------

print("\n" + "=" * 75)
print("PATIENT-LEVEL METRICS")
print("=" * 75)

print(metrics.to_string())

print("\n" + "=" * 75)
print("EXACT PERMUTATION TESTS")
print("=" * 75)

print(results.to_string(index=False))

print("\nREPORTING SIMILARITY")
print(similarity.to_string(index=False))

print("\nLEAVE-ONE-PATIENT-OUT SENSITIVITY")

print(
    loo.groupby("endpoint")[
        "mean_difference"
    ].agg(["min", "max"]).to_string()
)

print("\nNumber of group assignments:", len(assignments))

print("Minimum possible two-sided p-value:", 2 / 70)

print("\nPatient-level statistical analysis completed!")
