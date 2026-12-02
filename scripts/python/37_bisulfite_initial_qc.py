from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAW = Path("data/raw/GSE207643")
PROCESSED = Path("data/processed/bisulfite")
QC = Path("results/qc/bisulfite")
FIG = Path("figures/bisulfite")

for directory in [PROCESSED, QC, FIG]:
    directory.mkdir(parents=True, exist_ok=True)

samples = [
    ("GSM7709752", "1954", "High", "Male"),
    ("GSM7709753", "1633", "Low", "Female"),
    ("GSM7709754", "2042", "Low", "Male"),
    ("GSM7709755", "2146", "Low", "Male"),
    ("GSM7709756", "1925", "High", "Female"),
    ("GSM7709757", "1504", "High", "Male"),
    ("GSM7709758", "1745", "High", "Female"),
    ("GSM7709759", "1555", "Low", "Male"),
]

metadata = pd.DataFrame(
    samples,
    columns=[
        "sample_id",
        "patient_id",
        "NSUN2_group",
        "sex"
    ]
)

assert len(metadata) == 8
assert metadata["patient_id"].is_unique
assert metadata["sample_id"].is_unique

metadata_rows = []
qc_rows = []
all_sites = []

chrom_sizes = pd.read_csv(
    "data/reference/hg19/hg19.chrom.sizes",
    sep="\t",
    header=None,
    names=["chromosome", "length"]
).set_index("chromosome")["length"]

canonical = {
    f"chr{i}" for i in range(1, 23)
} | {"chrX", "chrY"}

required_columns = [
    "chromosom",
    "start",
    "stop",
    "strand",
    "nb_m5C",
    "coverage",
    "methylation_value",
    "methylation_status"
]

for sample in metadata.itertuples(index=False):

    files = list(
        RAW.glob(f"{sample.sample_id}_*.bed.gz")
    )

    assert len(files) == 1, sample.sample_id
    path = files[0]

    print("\n" + "=" * 70)
    print(sample.sample_id, sample.NSUN2_group)
    print("=" * 70)

    df = pd.read_csv(
        path,
        sep="\t",
        dtype={"chromosom": str}
    )

    assert set(required_columns).issubset(df.columns)

    df = df.rename(
        columns={
            "chromosom": "chromosome",
            "start": "position",
            "stop": "reported_stop",
            "nb_m5C": "methylated_reads",
            "methylation_value": "reported_fraction"
        }
    )

    df["chromosome"] = (
        "chr" + df["chromosome"]
        .str.replace(r"^chr", "", regex=True)
    )

    numeric = [
        "position",
        "reported_stop",
        "methylated_reads",
        "coverage",
        "reported_fraction"
    ]

    for col in numeric:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    missing_values = int(df.isna().sum().sum())

    df["canonical"] = df["chromosome"].isin(canonical)

    chromosome_length = df["chromosome"].map(chrom_sizes)

    invalid_coordinates = (
        (df["position"] < 1)
        | (df["position"] % 1 != 0)
        | (df["position"] != df["reported_stop"])
        | (
            chromosome_length.notna()
            & (df["position"] > chromosome_length)
        )
        | df["position"].isna()
    )

    invalid_strands = ~df["strand"].isin(["+", "-"])

    invalid_counts = (
        (df["coverage"] <= 0)
        | (df["methylated_reads"] < 0)
        | (df["methylated_reads"] > df["coverage"])
        | (df["coverage"] % 1 != 0)
        | (df["methylated_reads"] % 1 != 0)
        | df["coverage"].isna()
        | df["methylated_reads"].isna()
    )

    df["calculated_fraction"] = (
        df["methylated_reads"]
        / df["coverage"].where(df["coverage"] > 0)
    )

    df["fraction_error"] = (
        df["reported_fraction"]
        - df["calculated_fraction"]
    ).abs()

    fraction_mismatch = (
        (df["fraction_error"] > 0.00051)
        | ~df["reported_fraction"].between(0, 1)
        | df["fraction_error"].isna()
    )

    duplicate_sites = df.duplicated(
        subset=[
            "chromosome",
            "position",
            "strand"
        ],
        keep=False
    )

    below_coverage = df["coverage"] < 30
    below_methylated = df["methylated_reads"] < 5
    below_fraction = df["calculated_fraction"] < 0.10

    invalid_status = df["methylation_status"] != "M"

    qc_rows.append({
        "sample_id": sample.sample_id,
        "patient_id": sample.patient_id,
        "NSUN2_group": sample.NSUN2_group,
        "sex": sample.sex,
        "reported_sites": len(df),
        "canonical_sites": int(df["canonical"].sum()),
        "noncanonical_sites": int((~df["canonical"]).sum()),
        "chromosomes": df["chromosome"].nunique(),
        "missing_values": missing_values,
        "duplicate_site_rows": int(duplicate_sites.sum()),
        "invalid_coordinates": int(invalid_coordinates.sum()),
        "invalid_strands": int(invalid_strands.sum()),
        "invalid_counts": int(invalid_counts.sum()),
        "fraction_mismatches": int(fraction_mismatch.sum()),
        "max_fraction_error": df["fraction_error"].max(),
        "below_min_coverage": int(below_coverage.sum()),
        "below_min_methylated_reads": int(below_methylated.sum()),
        "below_min_fraction": int(below_fraction.sum()),
        "non_M_status": int(invalid_status.sum()),
        "median_coverage": df["coverage"].median(),
        "mean_coverage": df["coverage"].mean(),
        "median_methylation": df["calculated_fraction"].median(),
        "mean_methylation": df["calculated_fraction"].mean(),
        "weighted_methylation": (
            df["methylated_reads"].sum()
            / df["coverage"].sum()
        ),
        "total_site_coverage": df["coverage"].sum(),
        "total_methylated_reads": df["methylated_reads"].sum()
    })

    df["sample_id"] = sample.sample_id
    df["patient_id"] = sample.patient_id
    df["NSUN2_group"] = sample.NSUN2_group
    df["sex"] = sample.sex

    all_sites.append(df)

    metadata_rows.append({
        "sample_id": sample.sample_id,
        "patient_id": sample.patient_id,
        "NSUN2_group": sample.NSUN2_group,
        "sex": sample.sex,
        "filename": path.name
    })

    print("Reported sites:", len(df))
    print("Duplicate site rows:", duplicate_sites.sum())
    print("Invalid coordinates:", invalid_coordinates.sum())
    print("Invalid counts:", invalid_counts.sum())
    print("Fraction mismatches:", fraction_mismatch.sum())
    print("Median coverage:", df["coverage"].median())
    print(
        "Median methylation:",
        round(df["calculated_fraction"].median(), 4)
    )

metadata = pd.DataFrame(metadata_rows)
qc = pd.DataFrame(qc_rows)
sites = pd.concat(all_sites, ignore_index=True)

metadata.to_csv(
    PROCESSED / "sample_metadata.tsv",
    sep="\t",
    index=False
)

qc.to_csv(
    QC / "bisulfite_sample_qc.csv",
    index=False
)

sites.to_csv(
    PROCESSED / "all_reported_sites.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

group_summary = qc.groupby("NSUN2_group").agg(
    patients=("sample_id", "count"),
    total_reported_sites=("reported_sites", "sum"),
    mean_reported_sites=("reported_sites", "mean"),
    median_reported_sites=("reported_sites", "median"),
    min_reported_sites=("reported_sites", "min"),
    max_reported_sites=("reported_sites", "max"),
    mean_patient_median_coverage=("median_coverage", "mean"),
    mean_patient_methylation=("mean_methylation", "mean"),
    mean_patient_weighted_methylation=("weighted_methylation", "mean")
).reset_index()

group_summary.to_csv(
    QC / "bisulfite_group_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("SAMPLE QC SUMMARY")
print("=" * 70)
print(qc.to_string(index=False))

print("\n" + "=" * 70)
print("GROUP SUMMARY")
print("=" * 70)
print(group_summary.to_string(index=False))

print("\nTotal reported observations:", len(sites))

print(
    "Unique reported genomic sites:",
    sites[
        ["chromosome", "position", "strand"]
    ].drop_duplicates().shape[0]
)

sns.set_theme(style="whitegrid")

palette = {
    "High": "#50779B",
    "Low": "#DD8452"
}

order = ["High", "Low"]

qc["patient_label"] = (
    qc["patient_id"] + "_" + qc["NSUN2_group"]
)

# Figure 1: reported sites per patient

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    data=qc.sort_values(
        ["NSUN2_group", "reported_sites"],
        ascending=[True, False]
    ),
    x="patient_label",
    y="reported_sites",
    hue="NSUN2_group",
    palette=palette,
    dodge=False,
    ax=ax
)

ax.set(
    xlabel="Patient",
    ylabel="Reported m5C sites",
    title="Reported RNA methylation sites per CMML patient"
)

plt.xticks(rotation=35)
plt.tight_layout()
plt.savefig(
    FIG / "01_reported_sites_per_patient.png",
    dpi=300
)
plt.close()

# Figure 2: patient-level site counts

fig, ax = plt.subplots(figsize=(6, 5))

sns.boxplot(
    data=qc,
    x="NSUN2_group",
    y="reported_sites",
    order=order,
    color="lightgrey",
    ax=ax
)

sns.stripplot(
    data=qc,
    x="NSUN2_group",
    y="reported_sites",
    order=order,
    hue="NSUN2_group",
    palette=palette,
    size=9,
    jitter=0.12,
    legend=False,
    ax=ax
)

ax.set(
    xlabel="NSUN2 expression group",
    ylabel="Reported m5C sites",
    title="Reported methylation sites by NSUN2 group"
)

plt.tight_layout()
plt.savefig(
    FIG / "02_group_site_counts.png",
    dpi=300
)
plt.close()

# Figure 3: coverage distributions

fig, ax = plt.subplots(figsize=(11, 5))

sns.boxplot(
    data=sites,
    x="patient_id",
    y="coverage",
    hue="NSUN2_group",
    palette=palette,
    dodge=False,
    showfliers=False,
    ax=ax
)

ax.set_yscale("log")

ax.set(
    xlabel="Patient",
    ylabel="Site coverage (log scale)",
    title="Coverage of reported methylation sites"
)

plt.tight_layout()
plt.savefig(
    FIG / "03_site_coverage_distributions.png",
    dpi=300
)
plt.close()

# Figure 4: methylation fraction distributions

fig, ax = plt.subplots(figsize=(11, 5))

sns.violinplot(
    data=sites,
    x="patient_id",
    y="calculated_fraction",
    hue="NSUN2_group",
    palette=palette,
    dodge=False,
    cut=0,
    inner="quartile",
    ax=ax
)

ax.set(
    xlabel="Patient",
    ylabel="Methylation fraction",
    title="Methylation fractions at reported sites"
)

plt.tight_layout()
plt.savefig(
    FIG / "04_methylation_distributions.png",
    dpi=300
)
plt.close()

# Figure 5: patient-level methylation summaries

fig, ax = plt.subplots(figsize=(7, 5))

sns.scatterplot(
    data=qc,
    x="mean_methylation",
    y="weighted_methylation",
    hue="NSUN2_group",
    palette=palette,
    s=110,
    ax=ax
)

for row in qc.itertuples():
    ax.annotate(
        row.patient_id,
        (row.mean_methylation, row.weighted_methylation),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9
    )

ax.set(
    xlabel="Mean reported-site methylation",
    ylabel="Coverage-weighted reported-site methylation",
    title="Patient-level methylation summaries"
)

plt.tight_layout()
plt.savefig(
    FIG / "05_patient_methylation_summary.png",
    dpi=300
)
plt.close()

critical_columns = [
    "missing_values",
    "duplicate_site_rows",
    "invalid_coordinates",
    "invalid_strands",
    "invalid_counts",
    "fraction_mismatches"
]

critical_errors = int(qc[critical_columns].sum().sum())

print("\nCritical QC flags:", critical_errors)

if critical_errors == 0:
    print("Structural QC: PASSED")
else:
    print("Structural QC: REVIEW REQUIRED")

print("\nClinical RNA-BisSeq initial QC completed!")
