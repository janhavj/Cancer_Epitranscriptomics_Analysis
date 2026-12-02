from pathlib import Path
import gzip
import pandas as pd
from Bio import SeqIO

DATA = Path("data/processed/bisulfite")
QC = Path("results/qc/bisulfite")

reference = Path(
    "data/reference/hg19/chr22.fa.gz"
)

assert reference.exists(), "Reference FASTA not found"

with gzip.open(reference, "rt") as handle:
    record = SeqIO.read(handle, "fasta")

sequence = str(record.seq).upper()

print("Reference:", record.id)
print("Reference length:", len(sequence))

assert len(sequence) == 51304566, \
    "Unexpected hg19 chromosome 22 length"

df = pd.read_csv(
    DATA / "qc_annotated_sites.tsv.gz",
    sep="\t",
    dtype={"patient_id": str}
)

chr22 = df.loc[
    df["chromosome"] == "chr22"
].copy()

assert len(chr22) > 0

chr22["position"] = chr22["position"].astype(int)

chr22["expected_base"] = chr22["strand"].map({
    "+": "C",
    "-": "G"
})

def get_base(index):
    if 0 <= index < len(sequence):
        return sequence[index]
    return "OUT_OF_BOUNDS"

chr22["one_based_base"] = chr22["position"].map(
    lambda p: get_base(p - 1)
)

chr22["zero_based_base"] = chr22["position"].map(
    get_base
)

chr22["one_based_match"] = (
    chr22["one_based_base"]
    == chr22["expected_base"]
)

chr22["zero_based_match"] = (
    chr22["zero_based_base"]
    == chr22["expected_base"]
)

summary = []

cohorts = {
    "All_reported_observations": chr22,
    "Unique_genomic_sites": chr22.drop_duplicates(
        ["chromosome", "position", "strand"]
    ),
    "Strict_QC_observations": chr22.loc[
        chr22["strict_qc_pass"]
    ]
}

for cohort_name, cohort in cohorts.items():

    for strand in ["All", "+", "-"]:

        subset = (
            cohort if strand == "All"
            else cohort.loc[cohort["strand"] == strand]
        )

        if subset.empty:
            continue

        summary.append({
            "cohort": cohort_name,
            "strand": strand,
            "observations": len(subset),
            "one_based_matches": int(
                subset["one_based_match"].sum()
            ),
            "one_based_match_pct": (
                100 * subset["one_based_match"].mean()
            ),
            "zero_based_matches": int(
                subset["zero_based_match"].sum()
            ),
            "zero_based_match_pct": (
                100 * subset["zero_based_match"].mean()
            )
        })

summary = pd.DataFrame(summary)

print("\n" + "=" * 75)
print("COORDINATE VALIDATION")
print("=" * 75)

print(summary.to_string(index=False))

patient_summary = chr22.groupby(
    ["sample_id", "patient_id", "NSUN2_group"]
).agg(
    observations=("position", "size"),
    one_based_match_pct=("one_based_match", "mean"),
    zero_based_match_pct=("zero_based_match", "mean")
).reset_index()

for col in [
    "one_based_match_pct",
    "zero_based_match_pct"
]:
    patient_summary[col] *= 100

print("\nPATIENT-LEVEL VALIDATION")
print(patient_summary.to_string(index=False))

unique = cohorts["Unique_genomic_sites"]

one_rate = unique["one_based_match"].mean()
zero_rate = unique["zero_based_match"].mean()

print("\nCOORDINATE CONVENTION ASSESSMENT")

if one_rate >= 0.95 and one_rate - zero_rate >= 0.20:
    preferred = "One-based"
    print("Strong support for one-based coordinates")

elif zero_rate >= 0.95 and zero_rate - one_rate >= 0.20:
    preferred = "Zero-based"
    print("Strong support for zero-based coordinates")

else:
    preferred = "Unresolved"
    print("Coordinate convention requires further review")

print("Preferred convention:", preferred)

summary.to_csv(
    QC / "coordinate_validation_summary.csv",
    index=False
)

patient_summary.to_csv(
    QC / "coordinate_validation_by_patient.csv",
    index=False
)

chr22.to_csv(
    QC / "chr22_coordinate_validation.tsv",
    sep="\t",
    index=False
)

print("\nCoordinate validation completed!")
