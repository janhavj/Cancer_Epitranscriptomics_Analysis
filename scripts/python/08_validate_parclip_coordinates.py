from pathlib import Path
import gzip

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

reference = Path("data/reference/hg19/chr22.fa.gz")
raw_dir = Path("data/raw/GSE207643")
output_dir = Path("results/qc/parclip")
output_dir.mkdir(parents=True, exist_ok=True)

with gzip.open(reference, "rt") as handle:
    record = SeqIO.read(handle, "fasta")
    genome = str(record.seq).upper()

print("Reference chromosome:", record.id)
print("Chromosome length:", len(genome))

files = sorted(raw_dir.glob("*clusters.txt.gz"))

assert len(files) == 10, (
    f"Expected 10 PAR-CLIP files, found {len(files)}"
)

results = []

for file in files:

    df = pd.read_csv(file)

    df = df[
        df["Chromosome"].astype(str).isin(["chr22", "22"])
    ].copy()

    df = df.sample(
        n=min(2000, len(df)),
        random_state=42
    )

    scores = {
        "one_based_stranded": [],
        "zero_based_stranded": [],
        "one_based_genomic": [],
        "zero_based_genomic": []
    }

    for row in df.itertuples(index=False):

        start = int(row.ClusterStart)
        end = int(row.ClusterEnd)

        observed = str(row.ClusterSequence).upper()
        observed = observed.replace("U", "T")

        if start < 1 or end >= len(genome):
            continue

        if not set(observed).issubset(set("ACGT")):
            continue

        one_based = genome[start - 1:end]
        zero_based = genome[start:end + 1]

        if not (
            len(observed)
            == len(one_based)
            == len(zero_based)
        ):
            continue

        if row.Strand not in ["+", "-"]:
            continue

        one_stranded = one_based
        zero_stranded = zero_based

        if row.Strand == "-":
            one_stranded = str(
                Seq(one_based).reverse_complement()
            )
            zero_stranded = str(
                Seq(zero_based).reverse_complement()
            )

        candidates = {
            "one_based_stranded": one_stranded,
            "zero_based_stranded": zero_stranded,
            "one_based_genomic": one_based,
            "zero_based_genomic": zero_based
        }

        for key, predicted in candidates.items():

            identity = sum(
                a == b
                for a, b in zip(observed, predicted)
            ) / len(observed)

            scores[key].append(identity)

    print("\n" + "=" * 65)
    print(file.name)
    print("=" * 65)

    for convention, values in scores.items():

        values = np.asarray(values)

        if len(values) == 0:
            raise ValueError(
                f"No valid sequences in {file.name}"
            )

        result = {
            "sample_id": file.name.split("_")[0],
            "coordinate_convention": convention,
            "sequences_tested": len(values),
            "exact_match_pct": 100 * np.mean(values == 1),
            "mean_identity_pct": 100 * np.mean(values),
            "median_identity_pct": 100 * np.median(values)
        }

        results.append(result)

        print(
            f"{convention:25s} "
            f"Exact: {result['exact_match_pct']:6.2f}% "
            f"Identity: {result['mean_identity_pct']:6.2f}%"
        )

report = pd.DataFrame(results)

report.to_csv(
    output_dir / "coordinate_validation.csv",
    index=False
)

summary = report.groupby(
    "coordinate_convention"
)[
    ["exact_match_pct", "mean_identity_pct",
     "median_identity_pct"]
].mean()

summary = summary.sort_values(
    "mean_identity_pct",
    ascending=False
)

print("\n" + "=" * 65)
print("COORDINATE VALIDATION SUMMARY")
print("=" * 65)
print(summary.to_string())

print("\nBest-supported convention:")
print(summary.index[0])

print("\nCoordinate validation completed!")
