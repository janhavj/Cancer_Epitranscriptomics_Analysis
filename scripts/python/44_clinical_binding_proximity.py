from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUT = Path("results/integration/clinical_parclip/proximity")
FIG = Path("figures/clinical_parclip")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

sites = pd.read_csv(
    "results/integration/clinical_parclip/"
    "clinical_site_integration.tsv.gz",
    sep="\t"
)

peaks = pd.read_csv(
    "results/integration/parclip/shared_disruptions/"
    "K562_control_region_classification.tsv",
    sep="\t"
)

assert sites["site_id"].is_unique
assert peaks["region_id"].is_unique
assert len(sites) == 24971
assert len(peaks) == 110007
assert (sites["end"] - sites["start"] == 1).all()

categories = [
    "Conserved_in_both",
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Shared_loss"
]

thresholds = [0, 25, 50, 100, 250, 500, 1000]

# ============================================================
# 1. Find nearest same-strand binding regions
# ============================================================

def nearest_regions(query, reference):

    records = []

    for (chrom, strand), sub in query.groupby(
        ["chromosome", "strand"], observed=True
    ):

        ref = reference.loc[
            reference["chromosome"].eq(chrom)
            & reference["strand"].eq(strand)
        ].sort_values("start")

        if ref.empty:
            continue

        starts = ref["start"].to_numpy()
        ends = ref["end"].to_numpy()

        ids = ref["region_id"].to_numpy()
        cats = ref["category"].to_numpy()

        assert np.all(starts[1:] >= ends[:-1])

        for row in sub.itertuples(index=False):

            pos = int(row.start)

            idx = np.searchsorted(
                starts, pos, side="right"
            )

            candidates = [
                i for i in [idx - 1, idx]
                if 0 <= i < len(ref)
            ]

            distances = [
                max(
                    starts[i] - pos,
                    pos - (ends[i] - 1),
                    0
                )
                for i in candidates
            ]

            minimum = min(distances)

            # Preserve equally close binding regions.
            for i, distance in zip(
                candidates, distances
            ):

                if distance == minimum:

                    records.append({
                        "site_id": row.site_id,
                        "nearest_region_id": ids[i],
                        "nearest_category": cats[i],
                        "distance_nt": int(distance),
                        "nearest_start": starts[i],
                        "nearest_end": ends[i]
                    })

    return pd.DataFrame(
        records,
        columns=[
            "site_id",
            "nearest_region_id",
            "nearest_category",
            "distance_nt",
            "nearest_start",
            "nearest_end"
        ]
    )


nearest = nearest_regions(sites, peaks)

nearest.to_csv(
    OUT / "nearest_binding_regions.tsv",
    sep="\t",
    index=False
)

minimum_distances = (
    nearest.groupby("site_id")["distance_nt"]
    .min()
    .rename("nearest_distance_nt")
)

integrated = sites.merge(
    minimum_distances,
    on="site_id",
    how="left",
    validate="one_to_one"
)

# ============================================================
# 2. Validate exact overlap reproduction
# ============================================================

zero_distance = integrated[
    "nearest_distance_nt"
].eq(0)

assert zero_distance.sum() == 1995

assert (
    zero_distance
    == integrated["direct_binding_overlap"]
).all()

print("=" * 70)
print("PROXIMITY VALIDATION")
print("=" * 70)

print("Clinical sites:", len(integrated))
print("Zero-distance sites:", zero_distance.sum())
print("Direct-overlap reproduction: PASSED")

print(
    "Sites without same-strand reference:",
    integrated["nearest_distance_nt"].isna().sum()
)

# ============================================================
# 3. Category-specific nearest distances
# ============================================================

category_results = []

for category in categories:

    ref = peaks.loc[
        peaks["category"].eq(category)
    ]

    result = nearest_regions(sites, ref)

    result["reference_category"] = category

    category_results.append(result)

    distances = (
        result.groupby("site_id")["distance_nt"]
        .min()
        .rename(f"distance_{category}")
    )

    integrated = integrated.merge(
        distances,
        on="site_id",
        how="left",
        validate="one_to_one"
    )

pd.concat(
    category_results,
    ignore_index=True
).to_csv(
    OUT / "category_specific_nearest_regions.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# ============================================================
# 4. Cohort-specific proximity summaries
# ============================================================

cohorts = {
    "All_validated_sites":
        pd.Series(True, index=integrated.index),
    "Recurrent_sites":
        integrated["reported_at_least_3_per_group"],
    "Complete_sites":
        integrated["reported_all_8"],
    "Exploratory_candidates":
        integrated["exploratory_candidate"]
}

summary = []

for cohort, mask in cohorts.items():

    sub = integrated.loc[mask]

    for threshold in thresholds:

        n = int(
            sub["nearest_distance_nt"]
            .le(threshold).sum()
        )

        summary.append({
            "cohort": cohort,
            "distance_threshold_nt": threshold,
            "total_sites": len(sub),
            "sites_within_threshold": n,
            "percentage": 100 * n / len(sub)
        })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "proximity_threshold_summary.csv",
    index=False
)

# ============================================================
# 5. Category-specific proximity
# ============================================================

category_summary = []

for cohort, mask in cohorts.items():

    sub = integrated.loc[mask]

    for category in categories:

        col = f"distance_{category}"

        for threshold in thresholds:

            n = int(sub[col].le(threshold).sum())

            category_summary.append({
                "cohort": cohort,
                "binding_category": category,
                "distance_threshold_nt": threshold,
                "total_sites": len(sub),
                "sites_within_threshold": n,
                "percentage": 100 * n / len(sub)
            })

category_summary = pd.DataFrame(category_summary)

category_summary.to_csv(
    OUT / "category_proximity_summary.csv",
    index=False
)

# ============================================================
# 6. Exploratory candidate evidence
# ============================================================

candidates = integrated.loc[
    integrated["exploratory_candidate"]
].copy()

candidate_columns = [
    "site_id",
    "delta_methylation",
    "padj",
    "nearest_distance_nt"
] + [
    f"distance_{c}" for c in categories
]

candidate_table = candidates[
    candidate_columns
].sort_values("nearest_distance_nt")

candidate_table.to_csv(
    OUT / "exploratory_candidate_proximity.tsv",
    sep="\t",
    index=False
)

integrated.to_csv(
    OUT / "clinical_proximity_integration.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# ============================================================
# 7. Visualisations
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

sns.lineplot(
    data=summary,
    x="distance_threshold_nt",
    y="percentage",
    hue="cohort",
    marker="o",
    ax=ax
)

ax.set_xscale("symlog", linthresh=25)
ax.set_xticks(thresholds)
ax.set_xticklabels(thresholds)
ax.set_xlabel("Maximum distance (nt)")
ax.set_ylabel("Clinical sites within distance (%)")
ax.set_title("Clinical m5C proximity to SRSF2 binding")

fig.tight_layout()
fig.savefig(
    FIG / "04_clinical_binding_proximity.png",
    dpi=300
)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6))

sns.lineplot(
    data=category_summary.loc[
        category_summary["cohort"].eq(
            "All_validated_sites"
        )
    ],
    x="distance_threshold_nt",
    y="percentage",
    hue="binding_category",
    marker="o",
    ax=ax
)

ax.set_xscale("symlog", linthresh=25)
ax.set_xticks(thresholds)
ax.set_xticklabels(thresholds)
ax.set_xlabel("Maximum distance (nt)")
ax.set_ylabel("Clinical sites within distance (%)")
ax.set_title("Proximity by SRSF2 binding category")

fig.tight_layout()
fig.savefig(
    FIG / "05_category_binding_proximity.png",
    dpi=300
)
plt.close(fig)

heatmap = candidate_table.set_index("site_id")[
    [f"distance_{c}" for c in categories]
]

heatmap.columns = categories

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    np.log10(heatmap + 1),
    annot=heatmap,
    fmt=".0f",
    cmap="viridis_r",
    cbar_kws={
        "label": "log10(distance + 1)"
    },
    ax=ax
)

ax.set_xlabel("Binding category")
ax.set_ylabel("Clinical methylation candidate")
ax.set_title("Candidate-to-binding distance (nt)")
ax.tick_params(axis="x", rotation=25)

fig.tight_layout()
fig.savefig(
    FIG / "06_candidate_binding_distances.png",
    dpi=300
)
plt.close(fig)

# ============================================================
# 8. Report
# ============================================================

print("\nCOHORT PROXIMITY SUMMARY")
print(summary.to_string(index=False))

print("\nCATEGORY PROXIMITY AT 100 NT")
print(
    category_summary.loc[
        category_summary[
            "distance_threshold_nt"
        ].eq(100)
    ].to_string(index=False)
)

print("\nEXPLORATORY CANDIDATE DISTANCES")
print(candidate_table.to_string(index=False))

print("\nClinical binding proximity completed!")
