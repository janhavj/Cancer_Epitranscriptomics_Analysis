from pathlib import Path
import pandas as pd

RAW = Path("data/raw/GSE207643")
OUT = Path("data/processed/rnaseq")
QC = Path("results/qc")

OUT.mkdir(parents=True, exist_ok=True)
QC.mkdir(parents=True, exist_ok=True)

files = sorted(RAW.glob("*htseqcount.tsv.gz"))

assert len(files) == 12, "Expected 12 RNA-seq files"

counts = []
qc_records = []
htseq_stats = []

print("=" * 75)
print("RNA-SEQ COUNT MATRIX CONSTRUCTION")
print("=" * 75)

for path in files:

    sample_id = path.name.split("_")[0]

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["gene", "count"],
        dtype={"gene": str}
    )

    assert df["gene"].notna().all()
    assert df["count"].notna().all()
    assert (df["count"] >= 0).all()
    assert (df["count"] % 1 == 0).all()

    # Separate HTSeq technical summary rows
    technical = df[df["gene"].str.startswith("__")]

    for row in technical.itertuples(index=False):
        htseq_stats.append({
            "sample_id": sample_id,
            "category": row.gene,
            "count": row.count
        })

    df = df[
        ~df["gene"].str.startswith("__")
    ].copy()

    duplicates = df["gene"].duplicated().sum()

    if duplicates > 0:
        raise ValueError(
            f"{sample_id}: {duplicates} duplicate gene symbols. "
            "Inspect before aggregation."
        )

    series = df.set_index("gene")["count"]
    series = series.astype("int64")
    series.name = sample_id

    counts.append(series)

    qc_records.append({
        "sample_id": sample_id,
        "total_genes": len(series),
        "detected_genes": int((series > 0).sum()),
        "zero_count_genes": int((series == 0).sum()),
        "total_gene_counts": int(series.sum()),
        "duplicate_genes": int(duplicates)
    })

    print(
        f"{sample_id}: "
        f"{len(series):,} genes | "
        f"{series.sum():,} counts | "
        f"{duplicates} duplicates"
    )

# Ensure consistent gene identifiers across samples
reference_genes = set(counts[0].index)

for series in counts[1:]:
    assert set(series.index) == reference_genes, (
        f"Gene identifiers differ in {series.name}"
    )

matrix = pd.concat(counts, axis=1)

assert not matrix.isna().any().any()
assert matrix.shape[1] == 12
assert matrix.index.is_unique

matrix.index.name = "gene"

matrix.to_csv(
    OUT / "gene_count_matrix.tsv",
    sep="\t"
)

qc = pd.DataFrame(qc_records)

qc.to_csv(
    QC / "rnaseq_sample_qc.csv",
    index=False
)

if htseq_stats:
    pd.DataFrame(htseq_stats).to_csv(
        QC / "htseq_summary_counts.csv",
        index=False
    )

print("\n" + "=" * 75)
print("COUNT MATRIX SUMMARY")
print("=" * 75)

print("Matrix dimensions:", matrix.shape)
print("Total genes:", matrix.shape[0])
print("Total samples:", matrix.shape[1])
print("Missing values:", matrix.isna().sum().sum())
print("All-zero genes:", (matrix.sum(axis=1) == 0).sum())

print("\nSAMPLE QUALITY CONTROL")
print(qc.to_string(index=False))

print("\nCOUNT MATRIX PREVIEW")
print(matrix.head().to_string())

print("\nOutput files:")
print(OUT / "gene_count_matrix.tsv")
print(QC / "rnaseq_sample_qc.csv")

print("\nCount matrix construction completed!")
