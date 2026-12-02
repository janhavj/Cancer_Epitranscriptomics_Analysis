from pathlib import Path
import pandas as pd
import numpy as np

RAW = Path("data/raw/GSE207643")
OUT = Path("results/qc/merip")
OUT.mkdir(parents=True, exist_ok=True)

samples = [
    ("GSM7709760", "NSUN2_KD", 1, "IP"),
    ("GSM7709761", "Control", 1, "IP"),
    ("GSM7709762", "NSUN2_KD", 2, "IP"),
    ("GSM7709763", "Control", 2, "IP"),
    ("GSM7709764", "NSUN2_KD", 1, "Input"),
    ("GSM7709765", "Control", 1, "Input"),
    ("GSM7709766", "NSUN2_KD", 2, "Input"),
    ("GSM7709767", "Control", 2, "Input"),
]

records = []
metadata = []

for accession, condition, replicate, fraction in samples:

    files = list(RAW.glob(f"{accession}*.bedgraph.gz"))
    assert len(files) == 1, files

    path = files[0]

    print("\nProcessing:", path.name, flush=True)

    n = 0
    missing = 0
    invalid_coordinates = 0
    invalid_coverage = 0
    zero_coverage = 0
    overlaps = 0
    unsorted = 0
    total_width = 0
    weighted_signal = 0.0
    max_coverage = 0.0

    chromosomes = set()
    last_end = {}
    last_start = {}

    for chunk in pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["chromosome", "start", "end", "coverage"],
        dtype={"chromosome": str},
        chunksize=500000
    ):

        n += len(chunk)
        missing += int(chunk.isna().sum().sum())

        for col in ["start", "end", "coverage"]:
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            )

        width = chunk["end"] - chunk["start"]

        bad_coords = (
            (chunk["start"] < 0)
            | (width <= 0)
            | ~np.isfinite(chunk["start"])
            | ~np.isfinite(chunk["end"])
            | (chunk["start"] % 1 != 0)
            | (chunk["end"] % 1 != 0)
        )

        bad_cov = (
            (chunk["coverage"] < 0)
            | ~np.isfinite(chunk["coverage"])
        )

        invalid_coordinates += int(bad_coords.sum())
        invalid_coverage += int(bad_cov.sum())

        zero_coverage += int(
            (chunk["coverage"] == 0).sum()
        )

        valid = chunk.loc[
            ~(bad_coords | bad_cov)
        ].dropna().copy()

        total_width += int(
            (valid["end"] - valid["start"]).sum()
        )

        weighted_signal += float(
            (
                (valid["end"] - valid["start"])
                * valid["coverage"]
            ).sum()
        )

        if len(valid):
            max_coverage = max(
                max_coverage,
                float(valid["coverage"].max())
            )

        for chrom, group in valid.groupby(
            "chromosome", sort=False
        ):

            chromosomes.add(chrom)

            starts = group["start"].to_numpy()
            ends = group["end"].to_numpy()

            unsorted += int(
                (starts[1:] < starts[:-1]).sum()
            )

            overlaps += int(
                (starts[1:] < ends[:-1]).sum()
            )

            if chrom in last_end:
                overlaps += int(
                    starts[0] < last_end[chrom]
                )
                unsorted += int(
                    starts[0] < last_start[chrom]
                )

            last_end[chrom] = ends[-1]
            last_start[chrom] = starts[-1]

    records.append({
        "sample_id": accession,
        "condition": condition,
        "replicate": replicate,
        "fraction": fraction,
        "intervals": n,
        "chromosomes": len(chromosomes),
        "missing_values": missing,
        "invalid_coordinates": invalid_coordinates,
        "invalid_coverage": invalid_coverage,
        "zero_coverage_intervals": zero_coverage,
        "adjacent_overlap_flags": overlaps,
        "unsorted_flags": unsorted,
        "summed_interval_width": total_width,
        "weighted_signal": weighted_signal,
        "mean_reported_coverage": (
            weighted_signal / total_width
            if total_width else np.nan
        ),
        "max_coverage": max_coverage
    })

    metadata.append({
        "sample_id": accession,
        "condition": condition,
        "replicate": replicate,
        "fraction": fraction,
        "filename": path.name
    })

    print("Intervals:", f"{n:,}")
    print("Chromosomes:", len(chromosomes))
    print("Invalid coordinates:", invalid_coordinates)
    print("Invalid coverage:", invalid_coverage)
    print("Overlap flags:", overlaps)
    print("Unsorted flags:", unsorted)

qc = pd.DataFrame(records)

qc.to_csv(
    OUT / "merip_sample_qc.csv",
    index=False
)

pd.DataFrame(metadata).to_csv(
    "data/processed/merip/sample_metadata.tsv",
    sep="\t",
    index=False
)

print("\n" + "=" * 70)
print("MERIP COVERAGE QC SUMMARY")
print("=" * 70)

print(qc.to_string(index=False))

assert len(qc) == 8

print("\nMeRIP initial QC completed!")
