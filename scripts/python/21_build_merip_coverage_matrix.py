from pathlib import Path
import gzip
import time

import numpy as np
import pandas as pd
import pyBigWig

BIN_SIZE = 200
CHUNK_SIZE = 1_000_000

assert CHUNK_SIZE % BIN_SIZE == 0

BW_DIR = Path("data/processed/merip/bigwig")
OUT = Path("data/processed/merip")
QC = Path("results/qc/merip")

OUT.mkdir(parents=True, exist_ok=True)
QC.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(
    OUT / "sample_metadata.tsv",
    sep="\t"
)

samples = metadata["sample_id"].tolist()

assert len(samples) == 8
assert len(set(samples)) == 8

canonical = [
    f"chr{i}" for i in range(1, 23)
] + ["chrX", "chrY"]

sizes = {}

with open(
    "data/reference/hg19/hg19.chrom.sizes"
) as f:
    for line in f:
        chrom, size = line.split()
        sizes[chrom] = int(size)

handles = {
    sample: pyBigWig.open(
        str(BW_DIR / f"{sample}.bw")
    )
    for sample in samples
}

for sample, bw in handles.items():
    for chrom in canonical:
        assert bw.chroms(chrom) == sizes[chrom]

integrated = np.zeros(len(samples))
positive_bins = np.zeros(
    len(samples), dtype=np.int64
)

total_bins = 0
retained_bins = 0
chromosome_reports = []

target = OUT / "merip_200nt_coverage_matrix.tsv.gz"
temporary = OUT / "merip_200nt_coverage_matrix.tmp.tsv.gz"

started = time.time()

try:

    with gzip.open(temporary, "wt") as output:

        output.write(
            "\t".join(
                ["chromosome", "start", "end", "width"]
                + samples
            ) + "\n"
        )

        for chrom in canonical:

            print(
                f"\nProcessing {chrom}: "
                f"{sizes[chrom]:,} nt",
                flush=True
            )

            chrom_total = 0
            chrom_retained = 0

            for start in range(
                0, sizes[chrom], CHUNK_SIZE
            ):

                end = min(
                    start + CHUNK_SIZE,
                    sizes[chrom]
                )

                bin_starts = np.arange(
                    start, end, BIN_SIZE
                )

                bin_ends = np.minimum(
                    bin_starts + BIN_SIZE, end
                )

                widths = bin_ends - bin_starts
                n_bins = len(bin_starts)

                matrix = np.zeros(
                    (n_bins, len(samples)),
                    dtype=np.float64
                )

                for j, sample in enumerate(samples):

                    values = handles[sample].values(
                        chrom,
                        start,
                        end,
                        numpy=True
                    )

                    values = np.asarray(
                        values, dtype=np.float64
                    )

                    # Unreported positions are
                    # treated as zero coverage.
                    values = np.nan_to_num(
                        values, nan=0.0
                    )

                    assert np.isfinite(values).all()
                    assert (values >= 0).all()

                    sums = np.add.reduceat(
                        values,
                        np.arange(
                            0, len(values), BIN_SIZE
                        )
                    )

                    matrix[:, j] = sums / widths

                    integrated[j] += sums.sum()

                    positive_bins[j] += (
                        sums > 0
                    ).sum()

                # Retain bins with positive signal
                # in at least one sample.
                keep = (matrix > 0).any(axis=1)

                chrom_total += n_bins
                chrom_retained += keep.sum()

                if keep.any():

                    frame = pd.DataFrame(
                        matrix[keep],
                        columns=samples
                    )

                    frame.insert(
                        0, "width", widths[keep]
                    )
                    frame.insert(
                        0, "end", bin_ends[keep]
                    )
                    frame.insert(
                        0, "start", bin_starts[keep]
                    )
                    frame.insert(
                        0, "chromosome", chrom
                    )

                    frame.to_csv(
                        output,
                        sep="\t",
                        index=False,
                        header=False,
                        float_format="%.8f"
                    )

            total_bins += chrom_total
            retained_bins += chrom_retained

            chromosome_reports.append({
                "chromosome": chrom,
                "chromosome_length": sizes[chrom],
                "total_bins": chrom_total,
                "retained_bins": chrom_retained,
                "excluded_zero_bins":
                    chrom_total - chrom_retained,
                "retained_pct":
                    100 * chrom_retained / chrom_total
            })

            print(
                f"Total bins: {chrom_total:,}"
            )
            print(
                f"Retained bins: {chrom_retained:,}",
                flush=True
            )

    reports = []

    for j, sample in enumerate(samples):

        expected = float(
            handles[sample].header()["sumData"]
        )

        error = abs(
            integrated[j] - expected
        ) / max(expected, 1)

        reports.append({
            "sample_id": sample,
            "positive_bins": positive_bins[j],
            "expected_signal": expected,
            "reconstructed_signal": integrated[j],
            "relative_error": error,
            "status":
                "PASS" if error < 1e-6 else "FAIL"
        })

    report = pd.DataFrame(reports)

    report.to_csv(
        QC / "coverage_matrix_signal_validation.csv",
        index=False
    )

    assert report["status"].eq("PASS").all()

    temporary.replace(target)

    pd.DataFrame(chromosome_reports).to_csv(
        QC / "coverage_matrix_chromosome_qc.csv",
        index=False
    )

    expected_bins = sum(
        (sizes[c] + BIN_SIZE - 1) // BIN_SIZE
        for c in canonical
    )

    assert total_bins == expected_bins

    summary = pd.DataFrame([{
        "bin_size": BIN_SIZE,
        "chromosomes": len(canonical),
        "samples": len(samples),
        "total_genomic_bins": total_bins,
        "retained_bins": retained_bins,
        "excluded_zero_bins":
            total_bins - retained_bins,
        "retained_pct":
            100 * retained_bins / total_bins,
        "runtime_seconds": time.time() - started
    }])

    summary.to_csv(
        QC / "coverage_matrix_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("COVERAGE MATRIX SUMMARY")
    print("=" * 70)
    print(summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("SIGNAL PRESERVATION VALIDATION")
    print("=" * 70)
    print(report.to_string(index=False))

    print("\nCoverage matrix completed!")

finally:

    for bw in handles.values():
        bw.close()

