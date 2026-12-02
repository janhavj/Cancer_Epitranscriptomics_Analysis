from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("data/processed/bisulfite")
QC = Path("results/qc/bisulfite")
FIG = Path("figures/bisulfite")

df = pd.read_csv(
    DATA / "all_reported_sites.tsv.gz",
    sep="\t",
    dtype={"patient_id": str}
)

assert len(df) == 50626

df["signed_error"] = (
    df["reported_fraction"]
    - df["calculated_fraction"]
)

df["absolute_error"] = df["signed_error"].abs()

df["fraction_mismatch"] = (
    df["absolute_error"] > 0.00051
)

df["below_fraction_threshold"] = (
    df["calculated_fraction"] < 0.10
)

bad = df[df["fraction_mismatch"]].copy()

print("\nFRACTION DISCREPANCY SUMMARY")
print("Total observations:", len(df))
print("Discrepant observations:", len(bad))
print("Discrepancy percentage:",
      100 * len(bad) / len(df))

print("\nError severity:")
print(pd.cut(
    df["absolute_error"],
    bins=[-1, 0.00051, 0.001, 0.01, 0.05, 0.1, np.inf]
).value_counts(sort=False))

print("\nSigned error distribution:")
print(bad["signed_error"].describe())

print("\nReported > calculated:",
      (bad["signed_error"] > 0).sum())

print("Reported < calculated:",
      (bad["signed_error"] < 0).sum())

# Patient-level discrepancies

patient = df.groupby([
    "sample_id", "patient_id", "NSUN2_group"
]).agg(
    total_sites=("position", "size"),
    discrepant_sites=("fraction_mismatch", "sum"),
    maximum_error=("absolute_error", "max")
).reset_index()

patient["discrepancy_pct"] = (
    100 * patient["discrepant_sites"]
    / patient["total_sites"]
)

print("\nPATIENT-LEVEL DISCREPANCIES")
print(patient.to_string(index=False))

# Chromosome-level discrepancies

chrom = df.groupby("chromosome").agg(
    total_sites=("position", "size"),
    discrepant_sites=("fraction_mismatch", "sum"),
    maximum_error=("absolute_error", "max")
).reset_index()

chrom["discrepancy_pct"] = (
    100 * chrom["discrepant_sites"]
    / chrom["total_sites"]
)

print("\nCHROMOSOME-LEVEL DISCREPANCIES")
print(chrom.sort_values(
    "discrepant_sites", ascending=False
).to_string(index=False))

# Canonical chromosome comparison

canonical = df.groupby("canonical").agg(
    total_sites=("position", "size"),
    discrepant_sites=("fraction_mismatch", "sum"),
    below_fraction=("below_fraction_threshold", "sum")
).reset_index()

canonical["discrepancy_pct"] = (
    100 * canonical["discrepant_sites"]
    / canonical["total_sites"]
)

print("\nCANONICAL CHROMOSOME COMPARISON")
print(canonical.to_string(index=False))

# Largest discrepancies

columns = [
    "sample_id", "chromosome", "position",
    "strand", "methylated_reads", "coverage",
    "reported_fraction", "calculated_fraction",
    "absolute_error"
]

print("\nTOP 25 DISCREPANCIES")
print(bad.nlargest(
    25, "absolute_error"
)[columns].to_string(index=False))

below = df[df["below_fraction_threshold"]]

print("\nBelow 10%:", len(below))
print("Also fraction mismatches:",
      below["fraction_mismatch"].sum())

# Conservative QC cohort

df["strict_qc_pass"] = (
    ~df["fraction_mismatch"]
    & ~df["below_fraction_threshold"]
    & (df["coverage"] >= 30)
    & (df["methylated_reads"] >= 5)
    & df["canonical"]
)

strict = df[df["strict_qc_pass"]].copy()

attrition = df.groupby([
    "patient_id", "NSUN2_group"
]).agg(
    original_sites=("position", "size"),
    canonical_sites=("canonical", "sum"),
    strict_sites=("strict_qc_pass", "sum")
).reset_index()

attrition["retention_pct"] = (
    100 * attrition["strict_sites"]
    / attrition["original_sites"]
)

print("\nSTRICT QC COHORT ATTRITION")
print(attrition.to_string(index=False))

print("\nOriginal observations:", len(df))
print("Strict QC observations:", len(strict))

# Save outputs

patient.to_csv(
    QC / "fraction_discrepancies_by_patient.csv",
    index=False
)

chrom.to_csv(
    QC / "fraction_discrepancies_by_chromosome.csv",
    index=False
)

canonical.to_csv(
    QC / "canonical_discrepancy_summary.csv",
    index=False
)

attrition.to_csv(
    QC / "strict_qc_attrition.csv",
    index=False
)

bad.to_csv(
    QC / "fraction_discrepancy_records.tsv",
    sep="\t", index=False
)

below.to_csv(
    QC / "below_fraction_threshold.tsv",
    sep="\t", index=False
)

df.to_csv(
    DATA / "qc_annotated_sites.tsv.gz",
    sep="\t", index=False
)

strict.to_csv(
    DATA / "strict_qc_sites.tsv.gz",
    sep="\t", index=False
)

# Figures

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(
    df["reported_fraction"],
    df["calculated_fraction"],
    s=5, alpha=0.15,
    color="#50779B",
    label="All observations"
)

ax.scatter(
    bad["reported_fraction"],
    bad["calculated_fraction"],
    s=15, alpha=0.65,
    color="#C44E52",
    label="Discrepant observations"
)

ax.plot([0, 1], [0, 1], "k--")
ax.set(
    xlabel="Reported methylation fraction",
    ylabel="Calculated methylation fraction",
    title="Validation of RNA methylation fractions"
)
ax.legend()
plt.tight_layout()
plt.savefig(
    FIG / "06_fraction_validation.png",
    dpi=300
)
plt.close()

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    bad["absolute_error"],
    bins=np.geomspace(0.00051, 1, 45),
    color="#C44E52",
    edgecolor="white"
)

ax.set_xscale("log")
ax.set(
    xlabel="Absolute fraction discrepancy",
    ylabel="Observations",
    title="Magnitude of methylation discrepancies"
)

plt.tight_layout()
plt.savefig(
    FIG / "07_fraction_error_distribution.png",
    dpi=300
)
plt.close()

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=patient,
    x="patient_id",
    y="discrepancy_pct",
    hue="NSUN2_group",
    palette={
        "High": "#50779B",
        "Low": "#DD8452"
    },
    dodge=False,
    ax=ax
)

ax.set(
    xlabel="Patient",
    ylabel="Discrepant observations (%)",
    title="Methylation discrepancies by patient"
)

plt.tight_layout()
plt.savefig(
    FIG / "08_patient_discrepancy_rates.png",
    dpi=300
)
plt.close()

print("\nDiscrepancy investigation completed!")
