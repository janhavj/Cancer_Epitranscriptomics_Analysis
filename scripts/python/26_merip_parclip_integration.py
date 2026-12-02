from pathlib import Path

import numpy as np
import pandas as pd
import pyranges as pr
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()

PARCLIP = ROOT / "results/integration/parclip"
MERIP = ROOT / "results/integration/merip"

OUT = ROOT / "results/integration/merip_parclip"
FIG = ROOT / "figures/merip_parclip"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

KEY = ["chromosome", "start", "end"]

# --------------------------------------------------
# 1. Load PAR-CLIP classifications
# --------------------------------------------------

reference = pd.read_csv(
    PARCLIP / "B01_reference_classification.tsv",
    sep="\t"
)

treatment = pd.read_csv(
    PARCLIP / "B01_treatment_classification.tsv",
    sep="\t"
)

assert len(reference) == 90320
assert len(treatment) == 79447

reference["binding_group"] = reference[
    "classification"
].map({
    "Reference_only": "Control_specific",
    "Conserved": "Control_conserved"
})

treatment["binding_group"] = treatment[
    "classification"
].map({
    "Treatment_only": "KD_specific",
    "Conserved": "KD_conserved"
})

peaks = pd.concat(
    [reference, treatment],
    ignore_index=True
)

assert peaks["region_id"].is_unique
assert peaks["binding_group"].notna().all()
assert peaks["strand"].isin(["+", "-"]).all()

assert (
    peaks["end"] - peaks["start"]
    == peaks["width"]
).all()

assert (peaks["start"] >= 0).all()
assert (peaks["width"] > 0).all()

print("PAR-CLIP regions:", len(peaks))
print(peaks["binding_group"].value_counts())

# --------------------------------------------------
# 2. Load eligible MeRIP windows
# --------------------------------------------------

columns = [
    "chromosome",
    "start",
    "end",
    "width",
    "minimum_original_input",
    "M0_delta",
    "M1_delta",
    "M2_delta",
    "M2_Control_mean",
    "M2_NSUN2_KD_mean",
    "M2_consistent_loss",
    "M2_consistent_gain"
]

windows = pd.read_csv(
    MERIP / "enrichment/regional_enrichment.tsv.gz",
    sep="\t",
    usecols=columns
)

windows = windows.loc[
    windows["minimum_original_input"] >= 1
].copy()

assert len(windows) == 327453
assert not windows.duplicated(KEY).any()
assert (windows["start"] >= 0).all()

assert (
    windows["end"] - windows["start"]
    == windows["width"]
).all()

assert (windows["width"] > 0).all()

windows["window_id"] = [
    f"Window_{i:07d}"
    for i in range(1, len(windows) + 1)
]

print("\nEligible MeRIP windows:", len(windows))

# --------------------------------------------------
# 3. Load prioritised MeRIP candidates
# --------------------------------------------------

candidate_frames = []

for direction in ["loss", "gain"]:

    candidates = pd.read_csv(
        MERIP / "sensitivity"
        / f"prioritised_{direction}_candidates.tsv",
        sep="\t"
    )

    candidates["candidate_direction"] = direction

    candidates["all_methods"] = (
        candidates["confidence_tier"]
        == "Tier_1_all_methods"
    )

    candidates["stringent"] = (
        (candidates["pseudocount_support"] == 4)
        & (candidates["minimum_original_input"] >= 2)
    )

    candidates = candidates.rename(
        columns={"region_id": "candidate_id"}
    )

    candidate_frames.append(candidates)

candidates = pd.concat(
    candidate_frames,
    ignore_index=True
)

assert len(candidates) == 359
assert candidates["candidate_id"].is_unique
assert not candidates.duplicated(KEY).any()

candidate_columns = KEY + [
    "candidate_id",
    "candidate_direction",
    "confidence_tier",
    "pseudocount_support",
    "all_methods",
    "stringent"
]

windows = windows.merge(
    candidates[candidate_columns],
    on=KEY,
    how="left",
    validate="one_to_one"
)

assert windows["candidate_id"].notna().sum() == 359

windows["candidate_direction"] = (
    windows["candidate_direction"].fillna("other")
)

for col in ["all_methods", "stringent"]:
    windows[col] = windows[col].eq(True)

print("\nMeRIP candidate counts:")
print(windows["candidate_direction"].value_counts())

# --------------------------------------------------
# 4. Genomic overlap
# --------------------------------------------------

def to_ranges(df):

    return pr.PyRanges(
        df.rename(columns={
            "chromosome": "Chromosome",
            "start": "Start",
            "end": "End"
        })
    )

peak_ranges = to_ranges(
    peaks[
        KEY + [
            "region_id",
            "strand",
            "width",
            "binding_group",
            "overlap_fraction"
        ]
    ]
)

window_ranges = to_ranges(windows)

# MeRIP tracks are unstranded.
# Preserve PAR-CLIP strand as metadata.

hits = peak_ranges.join(
    window_ranges,
    strandedness=False,
    suffix="_merip"
).df

hits["overlap_nt"] = (
    np.minimum(hits["End"], hits["End_merip"])
    - np.maximum(hits["Start"], hits["Start_merip"])
)

assert (hits["overlap_nt"] > 0).all()

hits["peak_overlap_fraction"] = (
    hits["overlap_nt"] / hits["width"]
)

hits["window_overlap_fraction"] = (
    hits["overlap_nt"] / hits["width_merip"]
)

assert not hits.duplicated(
    ["region_id", "window_id"]
).any()

hits.to_csv(
    OUT / "all_interval_overlaps.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

print("\nTotal interval overlap pairs:", len(hits))
print("Unique overlapping peaks:",
      hits["region_id"].nunique())
print("Unique overlapping windows:",
      hits["window_id"].nunique())

# --------------------------------------------------
# 5. Coverage-aware binding region summary
# --------------------------------------------------

coverage = (
    hits.groupby("region_id", observed=True)
    .agg(
        eligible_overlap_nt=("overlap_nt", "sum"),
        eligible_windows=("window_id", "nunique")
    )
    .reset_index()
)

peak_summary = peaks.merge(
    coverage,
    on="region_id",
    how="left",
    validate="one_to_one"
)

for col in ["eligible_overlap_nt", "eligible_windows"]:

    peak_summary[col] = (
        peak_summary[col].fillna(0).astype(int)
    )

peak_summary["eligible_fraction"] = (
    peak_summary["eligible_overlap_nt"]
    / peak_summary["width"]
)

assert peak_summary["eligible_fraction"].between(
    0, 1
).all()

peak_summary["eligible"] = (
    peak_summary["eligible_overlap_nt"] > 0
)

peak_summary["fully_covered"] = (
    peak_summary["eligible_fraction"] == 1
)

# Length-weighted enrichment change per peak.

for method in ["M0", "M1", "M2"]:

    delta = f"{method}_delta"

    weighted = (
        hits[delta] * hits["overlap_nt"]
    ).groupby(hits["region_id"]).sum()

    denominator = hits.groupby(
        "region_id"
    )["overlap_nt"].sum()

    peak_summary[f"{method}_weighted_delta"] = (
        peak_summary["region_id"].map(
            weighted / denominator
        )
    )

# --------------------------------------------------
# 6. Candidate-specific overlaps
# --------------------------------------------------

candidate_hits = hits.loc[
    hits["candidate_direction"].isin(["loss", "gain"])
].copy()

candidate_hits.to_csv(
    OUT / "candidate_interval_overlaps.tsv",
    sep="\t",
    index=False
)

for direction in ["loss", "gain"]:

    for selection in [
        "primary",
        "all_methods",
        "stringent"
    ]:

        selected = candidate_hits.loc[
            candidate_hits["candidate_direction"]
            == direction
        ]

        if selection != "primary":
            selected = selected.loc[
                selected[selection]
            ]

        ids = set(selected["region_id"])

        peak_summary[
            f"{direction}_{selection}"
        ] = peak_summary["region_id"].isin(ids)

peak_summary.to_csv(
    OUT / "parclip_region_integration.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# --------------------------------------------------
# 7. Group-level summaries
# --------------------------------------------------

summary_rows = []
candidate_rows = []
continuous_rows = []

for group, df in peak_summary.groupby(
    "binding_group"
):

    eligible = df.loc[df["eligible"]]

    summary_rows.append({
        "binding_group": group,
        "total_regions": len(df),
        "eligible_regions": len(eligible),
        "eligible_pct": 100 * len(eligible) / len(df),
        "fully_covered_regions":
            int(df["fully_covered"].sum()),
        "median_eligible_fraction":
            eligible["eligible_fraction"].median()
    })

    for direction in ["loss", "gain"]:

        for selection in [
            "primary",
            "all_methods",
            "stringent"
        ]:

            col = f"{direction}_{selection}"

            count = int(eligible[col].sum())

            candidate_rows.append({
                "binding_group": group,
                "direction": direction,
                "selection": selection,
                "eligible_regions": len(eligible),
                "overlapping_regions": count,
                "overlap_pct":
                    100 * count / len(eligible)
                    if len(eligible) else np.nan
            })

    for coverage_label, subset in [
        ("Any_overlap", eligible),
        ("Fully_covered",
         df.loc[df["fully_covered"]])
    ]:

        for method in ["M0", "M1", "M2"]:

            values = subset[
                f"{method}_weighted_delta"
            ].dropna()

            continuous_rows.append({
                "binding_group": group,
                "coverage_selection": coverage_label,
                "method": method,
                "regions": len(values),
                "mean_delta": values.mean(),
                "median_delta": values.median(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75),
                "negative_delta_pct":
                    100 * (values < 0).mean()
            })

summary = pd.DataFrame(summary_rows)
candidate_summary = pd.DataFrame(candidate_rows)
continuous = pd.DataFrame(continuous_rows)

summary.to_csv(
    OUT / "coverage_summary.csv",
    index=False
)

candidate_summary.to_csv(
    OUT / "candidate_overlap_summary.csv",
    index=False
)

continuous.to_csv(
    OUT / "continuous_enrichment_summary.csv",
    index=False
)

# --------------------------------------------------
# 8. MeRIP-window-level summary
# --------------------------------------------------

window_summary = windows.copy()

for group in peaks["binding_group"].unique():

    group_hits = hits.loc[
        hits["binding_group"] == group
    ]

    counts = group_hits.groupby(
        "window_id"
    )["region_id"].nunique()

    window_summary[group] = (
        window_summary["window_id"]
        .map(counts)
        .fillna(0)
        .astype(int)
    )

window_summary.to_csv(
    OUT / "merip_window_integration.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

window_rows = []

for direction in ["loss", "gain", "other"]:

    df = window_summary.loc[
        window_summary["candidate_direction"]
        == direction
    ]

    for group in peaks["binding_group"].unique():

        count = int((df[group] > 0).sum())

        window_rows.append({
            "candidate_direction": direction,
            "binding_group": group,
            "windows": len(df),
            "windows_with_binding": count,
            "binding_overlap_pct":
                100 * count / len(df)
        })

window_stats = pd.DataFrame(window_rows)

window_stats.to_csv(
    OUT / "window_overlap_summary.csv",
    index=False
)

# --------------------------------------------------
# 9. Visualisations
# --------------------------------------------------

order = [
    "Control_conserved",
    "Control_specific",
    "KD_conserved",
    "KD_specific"
]

# Figure 1: Eligible background

plt.figure(figsize=(10, 5))

sns.barplot(
    data=summary,
    x="binding_group",
    y="eligible_pct",
    order=order,
    color="#4477AA"
)

plt.ylabel("Regions overlapping eligible MeRIP windows (%)")
plt.xlabel("")
plt.xticks(rotation=20)
plt.title("MeRIP coverage across SRSF2 binding groups")
plt.tight_layout()

plt.savefig(
    FIG / "01_eligible_background.png",
    dpi=300
)

plt.close()

# Figure 2: Candidate overlaps

plot_df = candidate_summary.loc[
    candidate_summary["selection"] == "primary"
]

plt.figure(figsize=(11, 6))

sns.barplot(
    data=plot_df,
    x="binding_group",
    y="overlap_pct",
    hue="direction",
    order=order
)

plt.ylabel("Eligible binding regions overlapping candidates (%)")
plt.xlabel("")
plt.xticks(rotation=20)
plt.title("MeRIP candidate overlap by binding classification")
plt.tight_layout()

plt.savefig(
    FIG / "02_candidate_overlap.png",
    dpi=300
)

plt.close()

# Figure 3: Continuous enrichment changes

plot_df = peak_summary.loc[
    peak_summary["eligible"]
].copy()

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=plot_df,
    x="binding_group",
    y="M2_weighted_delta",
    order=order,
    showfliers=False
)

plt.axhline(0, color="black", linestyle="--")
plt.ylabel("Length-weighted log2 enrichment change")
plt.xlabel("")
plt.xticks(rotation=20)
plt.title("MeRIP enrichment changes at SRSF2 binding regions")
plt.tight_layout()

plt.savefig(
    FIG / "03_continuous_enrichment.png",
    dpi=300
)

plt.close()

# Figure 4: Normalisation sensitivity

plot_df = continuous.loc[
    continuous["coverage_selection"] == "Any_overlap"
]

plt.figure(figsize=(11, 6))

sns.barplot(
    data=plot_df,
    x="binding_group",
    y="median_delta",
    hue="method",
    order=order
)

plt.axhline(0, color="black", linestyle="--")
plt.ylabel("Median weighted log2 enrichment change")
plt.xlabel("")
plt.xticks(rotation=20)
plt.title("Normalisation sensitivity of integrated enrichment")
plt.tight_layout()

plt.savefig(
    FIG / "04_normalisation_sensitivity.png",
    dpi=300
)

plt.close()

# Figure 5: Candidate robustness tiers

plot_df = candidate_summary.loc[
    candidate_summary["direction"] == "loss"
]

plt.figure(figsize=(11, 6))

sns.barplot(
    data=plot_df,
    x="binding_group",
    y="overlapping_regions",
    hue="selection",
    order=order
)

plt.ylabel("Binding regions overlapping loss candidates")
plt.xlabel("")
plt.xticks(rotation=20)
plt.title("MeRIP loss candidate robustness")
plt.tight_layout()

plt.savefig(
    FIG / "05_loss_candidate_robustness.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. Print results
# --------------------------------------------------

for title, df in [
    ("COVERAGE SUMMARY", summary),
    ("CANDIDATE OVERLAP SUMMARY", candidate_summary),
    ("CONTINUOUS ENRICHMENT SUMMARY", continuous),
    ("WINDOW OVERLAP SUMMARY", window_stats)
]:

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(df.round(5).to_string(index=False))

print("\nUnique overlapping MeRIP loss candidates:")

loss_hits = candidate_hits.loc[
    candidate_hits["candidate_direction"] == "loss"
]

print(
    loss_hits.groupby("binding_group")[
        "candidate_id"
    ].nunique()
)

print("\nStringent loss candidates overlapping binding regions:")

strict_hits = loss_hits.loc[
    loss_hits["stringent"]
]

print(
    strict_hits[[
        "candidate_id",
        "region_id",
        "binding_group",
        "Chromosome",
        "Start_merip",
        "End_merip",
        "strand",
        "M2_delta",
        "overlap_nt"
    ]].to_string(index=False)
)

print("\nMeRIP–PAR-CLIP integration completed!")

