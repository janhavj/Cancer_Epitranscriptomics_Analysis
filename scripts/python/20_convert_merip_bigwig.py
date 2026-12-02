from pathlib import Path
import gzip
import time

import pandas as pd
import numpy as np
import pyBigWig

RAW = Path("data/raw/GSE207643")
OUT = Path("data/processed/merip/bigwig")
QC = Path("results/qc/merip")

OUT.mkdir(parents=True, exist_ok=True)
QC.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100_000

CANONICAL = [
    f"chr{i}" for i in range(1, 23)
] + ["chrX", "chrY"]

sizes = {}

with open("data/reference/hg19/hg19.chrom.sizes") as f:
    for line in f:
        chrom, size = line.split()
        sizes[chrom] = int(size)

assert all(c in sizes for c in CANONICAL)

metadata = pd.read_csv(
    "data/processed/merip/sample_metadata.tsv",
    sep="\t"
)

reports = []

for row in metadata.itertuples(index=False):

    started = time.time()

    source = RAW / row.filename
    target = OUT / f"{row.sample_id}.bw"
    temporary = OUT / f"{row.sample_id}.tmp.bw"

    print("\n" + "=" * 70)
    print("Converting:", row.sample_id)
    print("Source:", source.name)
    print("=" * 70, flush=True)

    # Determine chromosome order in the source file.
    observed = []
    seen = set()
    previous = None

    with gzip.open(source, "rt") as handle:
        for line in handle:
            chrom = line.split("\t", 1)[0]
            chrom = (
                chrom if chrom.startswith("chr")
                else "chr" + chrom
            )

            if chrom != previous:
                if chrom in seen:
                    raise ValueError(
                        f"Repeated chromosome block: {chrom}"
                    )
                observed.append(chrom)
                seen.add(chrom)
                previous = chrom

    retained = [
        c for c in observed if c in CANONICAL
    ]

    header = [(c, sizes[c]) for c in retained]

    total = 0
    written = 0
    excluded = 0
    expected_signal = 0.0
    excluded_signal = 0.0

    chromosomes = []
    starts = []
    ends = []
    values = []

    previous_chrom = None
    previous_end = -1

    bw = pyBigWig.open(str(temporary), "w")
    bw.addHeader(header)

    try:
        with gzip.open(source, "rt") as handle:

            for line in handle:

                chrom, start, end, value = line.split()

                chrom = (
                    chrom if chrom.startswith("chr")
                    else "chr" + chrom
                )

                start = int(start)
                end = int(end)
                value = float(value)

                total += 1

                if chrom not in CANONICAL:
                    excluded += 1
                    excluded_signal += (
                        (end - start) * value
                    )
                    continue

                if not (
                    0 <= start < end <= sizes[chrom]
                ):
                    raise ValueError(
                        f"Invalid coordinates: {line}"
                    )

                if not np.isfinite(value) or value < 0:
                    raise ValueError(
                        f"Invalid coverage: {line}"
                    )

                if chrom != previous_chrom:
                    previous_end = -1
                    previous_chrom = chrom

                if start < previous_end:
                    raise ValueError(
                        f"Overlapping intervals: {line}"
                    )

                previous_end = end

                chromosomes.append(chrom)
                starts.append(start)
                ends.append(end)
                values.append(value)

                expected_signal += (
                    (end - start) * value
                )

                written += 1

                if len(starts) >= BATCH_SIZE:

                    bw.addEntries(
                        chromosomes,
                        starts,
                        ends=ends,
                        values=values
                    )

                    chromosomes.clear()
                    starts.clear()
                    ends.clear()
                    values.clear()

                if total % 5_000_000 == 0:
                    print(
                        f"Processed {total:,} intervals",
                        flush=True
                    )

        if starts:
            bw.addEntries(
                chromosomes,
                starts,
                ends=ends,
                values=values
            )

    finally:
        bw.close()

    assert total == written + excluded

    # Validate the completed BigWig.
    bw = pyBigWig.open(str(temporary))

    try:
        assert bw.isBigWig()
        assert bw.chroms() == dict(header)

        observed_signal = float(
            bw.header()["sumData"]
        )

    finally:
        bw.close()

    relative_error = abs(
        observed_signal - expected_signal
    ) / max(abs(expected_signal), 1.0)

    assert relative_error < 1e-5, (
        f"Signal preservation failed: {relative_error}"
    )

    temporary.replace(target)

    elapsed = time.time() - started

    reports.append({
        "sample_id": row.sample_id,
        "condition": row.condition,
        "replicate": row.replicate,
        "fraction": row.fraction,
        "total_intervals": total,
        "written_intervals": written,
        "excluded_intervals": excluded,
        "retained_chromosomes": len(retained),
        "expected_signal": expected_signal,
        "excluded_signal": excluded_signal,
        "bigwig_signal": observed_signal,
        "relative_signal_error": relative_error,
        "file_size_MB": (
            target.stat().st_size / 1024**2
        ),
        "runtime_seconds": elapsed,
        "status": "PASS"
    })

    pd.DataFrame(reports).to_csv(
        QC / "bigwig_conversion_qc.csv",
        index=False
    )

    print(f"Total intervals: {total:,}")
    print(f"Written intervals: {written:,}")
    print(f"Excluded intervals: {excluded:,}")
    print(f"Retained chromosomes: {len(retained)}")
    print(f"Expected signal: {expected_signal:,.2f}")
    print(f"BigWig signal: {observed_signal:,.2f}")
    print(f"Relative error: {relative_error:.8e}")
    print(f"Runtime: {elapsed:.1f} seconds")
    print("Conversion validation: PASS", flush=True)

report = pd.DataFrame(reports)

print("\n" + "=" * 70)
print("BIGWIG CONVERSION SUMMARY")
print("=" * 70)

print(report.to_string(index=False))

assert len(report) == 8
assert report["status"].eq("PASS").all()

print("\nAll eight BigWig conversions completed!")
