from pathlib import Path

import pandas as pd
import pysam
from Bio.Seq import Seq

REFERENCE = Path("data/reference/hg19/hg19.fa")
RAW = Path("data/raw/GSE207643")
OUTPUT = Path("results/qc/parclip")

OUTPUT.mkdir(parents=True, exist_ok=True)

CANONICAL = {
    f"chr{i}" for i in range(1, 23)
} | {"chrX", "chrY"}

files = sorted(RAW.glob("*clusters.txt.gz"))

assert len(files) == 10, (
    f"Expected 10 PAR-CLIP files, found {len(files)}"
)

records = []

print("=" * 75)
print("PAR-CLIP REFERENCE SEQUENCE VALIDATION")
print("=" * 75)

with pysam.FastaFile(str(REFERENCE)) as fasta:

    for path in files:

        df = pd.read_csv(path)

        df = df[
            df["Chromosome"].isin(CANONICAL)
        ].copy()

        sample = df.sample(
            n=min(1000, len(df)),
            random_state=42
        )

        matches = 0
        mismatches = 0

        for row in sample.itertuples(index=False):

            # Original PAR-CLIP coordinates:
            # 1-based inclusive.
            start = int(row.ClusterStart) - 1
            end = int(row.ClusterEnd)

            sequence = fasta.fetch(
                row.Chromosome,
                start,
                end
            ).upper()

            if row.Strand == "-":
                sequence = str(
                    Seq(sequence).reverse_complement()
                )

            observed = str(
                row.ClusterSequence
            ).upper().replace("U", "T")

            if sequence == observed:
                matches += 1
            else:
                mismatches += 1

        total = len(sample)

        records.append({
            "sample_id": path.name.split("_")[0],
            "clusters_validated": total,
            "exact_matches": matches,
            "mismatches": mismatches,
            "match_percentage": 100 * matches / total
        })

report = pd.DataFrame(records)

report.to_csv(
    OUTPUT / "genome_sequence_validation.csv",
    index=False
)

print(report.to_string(index=False))

print("\nTotal clusters validated:",
      report["clusters_validated"].sum())

print("Total exact matches:",
      report["exact_matches"].sum())

print("Total mismatches:",
      report["mismatches"].sum())

overall = (
    report["exact_matches"].sum()
    / report["clusters_validated"].sum()
    * 100
)

print(f"Overall sequence agreement: {overall:.4f}%")

if report["mismatches"].sum() == 0:
    print("\nREFERENCE SEQUENCE VALIDATION PASSED!")
else:
    print("\nWARNING: Sequence mismatches require investigation.")
