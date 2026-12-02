from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("data/processed/bisulfite")
OUT = DATA / "matrices"
QC = Path("results/qc/bisulfite")
FIG = Path("figures/bisulfite")

OUT.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(
    DATA / "sample_metadata.tsv",
    sep="\t",
    dtype={"patient_id": str}
)

df = pd.read_csv(
    DATA / "strict_qc_sites.tsv.gz",
    sep="\t",
    dtype={"patient_id": str}
)

original = pd.read_csv(
    DATA / "qc_annotated_sites.tsv.gz",
    sep="\t",
    dtype={"patient_id": str}
)

assert len(df) == 41099
assert len(metadata) == 8

assert set(df["sample_id"]) == set(metadata["sample_id"])

metadata = metadata.sort_values(
    ["NSUN2_group", "sample_id"]
)

patients = metadata["sample_id"].tolist()

high = metadata.loc[
    metadata["NSUN2_group"] == "High",
    "sample_id"
].tolist()

low = metadata.loc[
    metadata["NSUN2_group"] == "Low",
    "sample_id"
].tolist()

assert len(high) == len(low) == 4

# Construct strand-specific genomic identifiers

def add_coordinates(frame):

    frame = frame.copy()

    frame["position"] = frame["position"].astype(int)

    frame["start"] = frame["position"] - 1
    frame["end"] = frame["position"]

    frame["site_id"] = (
        frame["chromosome"]
        + ":"
        + frame["position"].astype(str)
        + ":"
        + frame["strand"]
    )

    assert (frame["start"] >= 0).all()
    assert ((frame["end"] - frame["start"]) == 1).all()

    return frame

df = add_coordinates(df)
original = add_coordinates(original)

assert not df.duplicated(
    ["site_id", "sample_id"]
).any()

assert not original.duplicated(
    ["site_id", "sample_id"]
).any()

# Construct genomic site catalogue

catalogue = df[
    [
        "site_id",
        "chromosome",
        "position",
        "start",
        "end",
        "strand"
    ]
].drop_duplicates()

catalogue = catalogue.sort_values(
    ["chromosome", "position", "strand"]
).reset_index(drop=True)

assert catalogue["site_id"].is_unique

site_order = catalogue["site_id"].tolist()

print("Strict QC observations:", len(df))
print("Unique genomic sites:", len(catalogue))
print("Patients:", len(patients))

# Construct quantitative matrices

def build_matrix(value):

    matrix = df.pivot(
        index="site_id",
        columns="sample_id",
        values=value
    )

    return matrix.reindex(
        index=site_order,
        columns=patients
    )

fraction = build_matrix("calculated_fraction")
reported = build_matrix("reported_fraction")
coverage = build_matrix("coverage")
methylated = build_matrix("methylated_reads")

status = fraction.notna().astype(int)

# Original reporting status, before strict QC

original_status = (
    original.assign(reported_originally=1)
    .pivot(
        index="site_id",
        columns="sample_id",
        values="reported_originally"
    )
    .reindex(
        index=site_order,
        columns=patients
    )
    .fillna(0)
    .astype(int)
)

# Distinguish unreported and QC-excluded observations

observation_status = pd.DataFrame(
    "Not_reported",
    index=site_order,
    columns=patients
)

observation_status = observation_status.mask(
    original_status.eq(1),
    "QC_excluded"
)

observation_status = observation_status.mask(
    status.eq(1),
    "Retained"
)

assert int(status.sum().sum()) == len(df)

assert (status <= original_status).all().all()

assert fraction.isna().equals(coverage.isna())
assert fraction.isna().equals(methylated.isna())
assert fraction.isna().equals(reported.isna())

assert np.allclose(
    fraction.to_numpy(),
    (methylated / coverage).to_numpy(),
    equal_nan=True
)

# Save matrices

matrices = {
    "methylation_fraction_matrix.tsv.gz": fraction,
    "reported_fraction_matrix.tsv.gz": reported,
    "coverage_matrix.tsv.gz": coverage,
    "methylated_reads_matrix.tsv.gz": methylated,
    "reporting_status_matrix.tsv.gz": status,
    "original_reporting_status_matrix.tsv.gz": original_status,
    "observation_status_matrix.tsv.gz": observation_status
}

for filename, matrix in matrices.items():

    matrix.to_csv(
        OUT / filename,
        sep="\t",
        na_rep="NA",
        index_label="site_id"
    )

# Site-level reporting frequencies

summary = catalogue.set_index("site_id").copy()

summary["patients_reported"] = status.sum(axis=1)

summary["high_patients_reported"] = (
    status[high].sum(axis=1)
)

summary["low_patients_reported"] = (
    status[low].sum(axis=1)
)

summary["high_reporting_fraction"] = (
    summary["high_patients_reported"] / 4
)

summary["low_reporting_fraction"] = (
    summary["low_patients_reported"] / 4
)

summary["high_mean_methylation"] = (
    fraction[high].mean(axis=1)
)

summary["low_mean_methylation"] = (
    fraction[low].mean(axis=1)
)

summary["high_mean_coverage"] = (
    coverage[high].mean(axis=1)
)

summary["low_mean_coverage"] = (
    coverage[low].mean(axis=1)
)

summary["reporting_category"] = np.select(
    [
        (
            (summary["high_patients_reported"] > 0)
            & (summary["low_patients_reported"] > 0)
        ),
        summary["high_patients_reported"] > 0,
        summary["low_patients_reported"] > 0
    ],
    [
        "Reported_in_both_groups",
        "High_only_reported",
        "Low_only_reported"
    ],
    default="Unclassified"
)

summary["delta_methylation"] = (
    summary["high_mean_methylation"]
    - summary["low_mean_methylation"]
)

summary["reported_all_8"] = (
    summary["patients_reported"] == 8
)

summary["reported_at_least_2_per_group"] = (
    (summary["high_patients_reported"] >= 2)
    & (summary["low_patients_reported"] >= 2)
)

summary["reported_at_least_3_per_group"] = (
    (summary["high_patients_reported"] >= 3)
    & (summary["low_patients_reported"] >= 3)
)

assert (
    summary["reporting_category"] != "Unclassified"
).all()

summary.to_csv(
    OUT / "site_level_summary.tsv.gz",
    sep="\t",
    na_rep="NA"
)

# Export BED6 catalogue

bed = catalogue[
    ["chromosome", "start", "end", "site_id", "strand"]
].copy()

bed.insert(4, "score", 0)

bed.to_csv(
    OUT / "clinical_methylation_sites.bed",
    sep="\t",
    header=False,
    index=False
)

# Reporting frequency distribution

frequency = (
    summary["patients_reported"]
    .value_counts()
    .reindex(range(1, 9), fill_value=0)
    .sort_index()
    .rename_axis("patients_reported")
    .reset_index(name="sites")
)

frequency["percentage"] = (
    100 * frequency["sites"] / len(summary)
)

frequency.to_csv(
    QC / "site_reporting_frequency.csv",
    index=False
)

# Group-specific reporting summary

categories = (
    summary["reporting_category"]
    .value_counts()
    .rename_axis("reporting_category")
    .reset_index(name="sites")
)

categories["percentage"] = (
    100 * categories["sites"] / len(summary)
)

categories.to_csv(
    QC / "group_reporting_summary.csv",
    index=False
)

# Patient-level matrix validation

patient_qc = metadata.copy()

patient_qc["retained_sites"] = (
    patient_qc["sample_id"].map(status.sum())
)

patient_qc["qc_excluded_sites_in_catalogue"] = (
    patient_qc["sample_id"].map(
        observation_status.eq("QC_excluded").sum()
    )
)

patient_qc["missing_fraction_pct"] = (
    patient_qc["sample_id"].map(
        100 * fraction.isna().mean()
    )
)

patient_qc.to_csv(
    QC / "matrix_patient_summary.csv",
    index=False
)

# Pairwise reporting overlap

jaccard = pd.DataFrame(
    index=patients,
    columns=patients,
    dtype=float
)

for a in patients:
    for b in patients:

        intersection = (
            status[a].eq(1) & status[b].eq(1)
        ).sum()

        union = (
            status[a].eq(1) | status[b].eq(1)
        ).sum()

        jaccard.loc[a, b] = intersection / union

jaccard.to_csv(
    QC / "patient_reporting_jaccard.csv"
)

# Terminal summaries

print("\n" + "=" * 70)
print("MATRIX VALIDATION")
print("=" * 70)

print("Matrix dimensions:", fraction.shape)
print("Nonmissing observations:", fraction.notna().sum().sum())
print("Missing observations:", fraction.isna().sum().sum())
print("Missing percentage:",
      round(100 * fraction.isna().to_numpy().mean(), 3))

print("\nREPORTING FREQUENCY")
print(frequency.to_string(index=False))

print("\nGROUP REPORTING CATEGORIES")
print(categories.to_string(index=False))

print("\nCOMPARABLE SITE COHORTS")
print("Reported in all 8 patients:",
      summary["reported_all_8"].sum())

print("Reported in >=2 patients per group:",
      summary["reported_at_least_2_per_group"].sum())

print("Reported in >=3 patients per group:",
      summary["reported_at_least_3_per_group"].sum())

print("\nPATIENT MATRIX SUMMARY")
print(patient_qc.to_string(index=False))

print("\nPATIENT REPORTING JACCARD")
print(jaccard.round(3).to_string())

# Figures

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=frequency,
    x="patients_reported",
    y="sites",
    color="#50779B",
    ax=ax
)

ax.set(
    xlabel="Patients with retained site observation",
    ylabel="Unique genomic sites",
    title="Clinical methylation site reporting frequency"
)

plt.tight_layout()
plt.savefig(
    FIG / "09_site_reporting_frequency.png",
    dpi=300
)
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=categories,
    x="sites",
    y="reporting_category",
    hue="reporting_category",
    legend=False,
    palette={
        "High_only_reported": "#50779B",
        "Low_only_reported": "#DD8452",
        "Reported_in_both_groups": "#55A868"
    },
    ax=ax
)

ax.set(
    xlabel="Unique genomic sites",
    ylabel="",
    title="Group-specific methylation site reporting"
)

plt.tight_layout()
plt.savefig(
    FIG / "10_group_reporting_categories.png",
    dpi=300
)
plt.close()

labels = (
    metadata.set_index("sample_id")["patient_id"]
    + "_"
    + metadata.set_index("sample_id")["NSUN2_group"]
)

fig, ax = plt.subplots(figsize=(8, 7))

sns.heatmap(
    jaccard.rename(
        index=labels,
        columns=labels
    ),
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    square=True,
    ax=ax
)

ax.set_title("Patient-level methylation reporting overlap")

plt.tight_layout()
plt.savefig(
    FIG / "11_patient_reporting_jaccard.png",
    dpi=300
)
plt.close()

# Group reporting frequency heatmap

cross = pd.crosstab(
    summary["high_patients_reported"],
    summary["low_patients_reported"]
).reindex(
    index=range(5),
    columns=range(5),
    fill_value=0
)

cross.to_csv(
    QC / "group_reporting_frequency_table.csv"
)

fig, ax = plt.subplots(figsize=(7, 6))

sns.heatmap(
    cross,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    ax=ax
)

ax.set(
    xlabel="NSUN2-low patients reporting site",
    ylabel="NSUN2-high patients reporting site",
    title="Cross-group methylation site recurrence"
)

plt.tight_layout()
plt.savefig(
    FIG / "12_group_reporting_frequency.png",
    dpi=300
)
plt.close()

print("\nMatrix integrity checks: PASSED")
print("Clinical methylation matrix construction completed!")
