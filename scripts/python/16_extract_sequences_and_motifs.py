from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np
import pysam
from Bio.Seq import Seq

REFERENCE = Path("data/reference/hg19/hg19.fa")

INPUT = Path(
    "results/integration/annotation/transcript_features/"
    "K562_region_feature_classification.tsv"
)

SEQ_DIR = Path("data/processed/parclip/sequences")
OUT = Path("results/integration/motifs")
QC = Path("results/qc/motifs")

for directory in [SEQ_DIR, OUT, QC]:
    directory.mkdir(parents=True, exist_ok=True)

MOTIFS = {
    "CCNG": "CC",
    "CGNG": "CG",
    "GCNG": "GC",
    "GGNG": "GG"
}

VALID_BASES = set("ACGT")

df = pd.read_csv(INPUT, sep="\t")

assert len(df) == 110007
assert df["region_id"].is_unique
assert df["strand"].isin(["+", "-"]).all()

print("Binding regions:", len(df))
print("Extracting strand-specific sequences...")

records = []

with pysam.FastaFile(str(REFERENCE)) as fasta, \
     open(SEQ_DIR / "K562_control_regions.fa", "w") as fa:

    for row in df.itertuples(index=False):

        start = int(row.start)
        end = int(row.end)

        assert 0 <= start < end
        assert end <= fasta.get_reference_length(
            row.chromosome
        )

        sequence = fasta.fetch(
            row.chromosome,
            start,
            end
        ).upper()

        if row.strand == "-":
            sequence = str(
                Seq(sequence).reverse_complement()
            )

        length = len(sequence)

        assert length == end - start
        assert length == int(row.width)

        bases = Counter(sequence)

        valid_nt = sum(
            bases[b] for b in "ACGT"
        )

        ambiguous_nt = length - valid_nt

        gc_content = (
            (bases["G"] + bases["C"]) / valid_nt
            if valid_nt else np.nan
        )

        cytosine_content = (
            bases["C"] / valid_nt
            if valid_nt else np.nan
        )

        motif_counts = {
            motif: 0 for motif in MOTIFS
        }

        valid_windows = 0

        # Sliding windows retain overlapping motifs.
        for i in range(length - 3):

            kmer = sequence[i:i + 4]

            if not set(kmer).issubset(VALID_BASES):
                continue

            valid_windows += 1

            for motif, prefix in MOTIFS.items():

                if (
                    kmer[:2] == prefix
                    and kmer[3] == "G"
                ):
                    motif_counts[motif] += 1

        ssng_count = sum(motif_counts.values())

        record = {
            "region_id": row.region_id,
            "sequence": sequence,
            "rna_sequence": sequence.replace("T", "U"),
            "sequence_length": length,
            "valid_nt": valid_nt,
            "ambiguous_nt": ambiguous_nt,
            "ambiguous_fraction": ambiguous_nt / length,
            "gc_content": gc_content,
            "cytosine_content": cytosine_content,
            "valid_windows": valid_windows,
            "SSNG_count": ssng_count,
            "SSNG_present": int(ssng_count > 0),
            "SSNG_density": (
                100 * ssng_count / valid_windows
                if valid_windows else np.nan
            )
        }

        for motif, count in motif_counts.items():

            record[f"{motif}_count"] = count
            record[f"{motif}_present"] = int(count > 0)

            record[f"{motif}_density"] = (
                100 * count / valid_windows
                if valid_windows else np.nan
            )

        records.append(record)

        fa.write(
            f">{row.region_id}|"
            f"{row.chromosome}:{start}-{end}|"
            f"{row.strand}\n{sequence}\n"
        )

seq_df = pd.DataFrame(records)

assert len(seq_df) == len(df)
assert seq_df["region_id"].is_unique

result = df.merge(
    seq_df,
    on="region_id",
    validate="one_to_one"
)

assert len(result) == 110007

assert (
    result["SSNG_count"]
    == result[
        ["CCNG_count", "CGNG_count",
         "GCNG_count", "GGNG_count"]
    ].sum(axis=1)
).all()

assert (
    result["SSNG_count"] <= result["valid_windows"]
).all()

result.to_csv(
    OUT / "K562_region_sequence_motifs.tsv",
    sep="\t",
    index=False
)

# Retain unambiguous sequences with at least
# one valid four-nucleotide window for motif analysis.

eligible = result[
    (result["ambiguous_nt"] == 0)
    & (result["valid_windows"] > 0)
].copy()

eligible.to_csv(
    OUT / "K562_motif_analysis_eligible.tsv",
    sep="\t",
    index=False
)

qc = pd.DataFrame([{
    "total_regions": len(result),
    "sequences_extracted": len(seq_df),
    "length_mismatches": (
        result["sequence_length"] != result["width"]
    ).sum(),
    "regions_with_ambiguous_bases": (
        result["ambiguous_nt"] > 0
    ).sum(),
    "regions_shorter_than_4nt": (
        result["sequence_length"] < 4
    ).sum(),
    "regions_without_valid_windows": (
        result["valid_windows"] == 0
    ).sum(),
    "eligible_regions": len(eligible),
    "excluded_regions": len(result) - len(eligible)
}])

qc.to_csv(
    QC / "sequence_extraction_qc.csv",
    index=False
)

# Category-specific eligibility checks.

eligibility = pd.concat(
    [
        result.groupby("category").size().rename("total"),
        eligible.groupby("category").size().rename("eligible")
    ],
    axis=1
).fillna(0)

eligibility["excluded"] = (
    eligibility["total"] - eligibility["eligible"]
)

eligibility["eligible_pct"] = (
    100 * eligibility["eligible"] / eligibility["total"]
)

eligibility.to_csv(
    QC / "motif_eligibility_by_category.csv"
)

composition = eligible.groupby("category").agg(
    regions=("region_id", "size"),
    median_length=("sequence_length", "median"),
    mean_gc_content=("gc_content", "mean"),
    median_gc_content=("gc_content", "median"),
    mean_cytosine_content=("cytosine_content", "mean"),
    median_cytosine_content=("cytosine_content", "median")
)

composition.to_csv(
    OUT / "sequence_composition_summary.csv"
)

summary = []

for category, group in eligible.groupby("category"):

    for motif in ["SSNG", *MOTIFS]:

        total_hits = group[f"{motif}_count"].sum()
        positive = group[f"{motif}_present"].sum()

        summary.append({
            "category": category,
            "motif": motif,
            "regions": len(group),
            "motif_positive_regions": positive,
            "motif_positive_pct": 100 * positive / len(group),
            "total_motif_occurrences": total_hits,
            "mean_motif_count": group[f"{motif}_count"].mean(),
            "mean_region_density": group[f"{motif}_density"].mean(),
            "pooled_density_per_100_windows": (
                100 * total_hits / group["valid_windows"].sum()
            )
        })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "motif_summary_by_category.csv",
    index=False
)

print("\n" + "=" * 70)
print("SEQUENCE EXTRACTION QC")
print("=" * 70)
print(qc.to_string(index=False))

print("\nELIGIBILITY BY CATEGORY")
print(eligibility.round(4).to_string())

print("\nSEQUENCE COMPOSITION")
print(composition.round(4).to_string())

print("\nMOTIF SUMMARY")
print(summary.round(4).to_string(index=False))

print("\nSequence extraction and motif identification completed!")
