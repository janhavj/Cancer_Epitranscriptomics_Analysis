from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW = Path("data/raw/GSE207643")
OUT = Path("results/qc/parclip")
FIG = Path("figures/parclip")
PROCESSED = Path("data/processed/parclip")

for directory in [OUT, FIG, PROCESSED]:
    directory.mkdir(parents=True, exist_ok=True)

samples = [
    ("GSM6304265", "HeLa", "Control", 1),
    ("GSM6304266", "HeLa", "Control", 2),
    ("GSM6304267", "HeLa", "NSUN2_KD", 1),
    ("GSM6304268", "HeLa", "NSUN2_KD", 2),
    ("GSM6304269", "K562", "Control", 1),
    ("GSM6304270", "K562", "Control", 2),
    ("GSM6304271", "K562", "NSUN2_KD", 1),
    ("GSM6304272", "K562", "NSUN2_KD", 2),
    ("GSM6304273", "K562", "SRSF2_P95H", 1),
    ("GSM6304274", "K562", "SRSF2_P95H", 2)
]

metadata = pd.DataFrame(
    samples,
    columns=[
        "sample_id",
        "cell_line",
        "condition",
        "replicate"
    ]
)

metadata.to_csv(
    PROCESSED / "sample_metadata.tsv",
    sep="\t",
    index=False
)

summary = []
chromosome_summary = []
distributions = {
    "ReadCount": [],
    "SequenceLength": [],
    "ConversionFraction": []
}

labels = []

for sid, cell, condition, rep in samples:

    files = list(RAW.glob(f"{sid}*clusters.txt.gz"))

    assert len(files) == 1, sid

    df = pd.read_csv(files[0])

    label = f"{cell}_{condition}_R{rep}"
    labels.append(label)

    df["SequenceLength"] = (
        df["ClusterSequence"].str.len()
    )

    span = df["ClusterEnd"] - df["ClusterStart"]

    inclusive_match = (
        df["SequenceLength"] == span + 1
    )

    half_open_match = (
        df["SequenceLength"] == span
    )

    denominator = (
        df["ConversionEventCount"] +
        df["NonConversionEventCount"]
    )

    df["ConversionFraction"] = (
        df["ConversionEventCount"] /
        denominator.replace(0, np.nan)
    )

    invalid_coordinates = (
        (df["ClusterStart"] < 0) |
        (df["ClusterEnd"] < df["ClusterStart"])
    )

    mode_outside = (
        (df["ModeLocation"] < df["ClusterStart"]) |
        (df["ModeLocation"] > df["ClusterEnd"])
    )

    total_reads = df["ReadCount"].sum()

    top_n = max(1, int(np.ceil(len(df) * 0.01)))

    top_fraction = (
        df["ReadCount"].nlargest(top_n).sum()
        / total_reads
    )

    row = {
        "sample_id": sid,
        "cell_line": cell,
        "condition": condition,
        "replicate": rep,
        "clusters": len(df),
        "missing_values": int(
            df.drop(columns="ConversionFraction")
            .isna().sum().sum()
        ),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_cluster_ids": int(
            df["ClusterID"].duplicated().sum()
        ),
        "invalid_coordinates": int(
            invalid_coordinates.sum()
        ),
        "mode_outside_cluster": int(
            mode_outside.sum()
        ),
        "invalid_strands": int(
            (~df["Strand"].isin(["+", "-"])).sum()
        ),
        "inclusive_length_match_pct": (
            inclusive_match.mean() * 100
        ),
        "half_open_length_match_pct": (
            half_open_match.mean() * 100
        ),
        "median_sequence_length": (
            df["SequenceLength"].median()
        ),
        "summed_cluster_read_counts": int(total_reads),
        "median_read_count": df["ReadCount"].median(),
        "max_read_count": df["ReadCount"].max(),
        "top_1pct_read_fraction": top_fraction,
        "median_conversion_events": (
            df["ConversionEventCount"].median()
        ),
        "median_conversion_fraction": (
            df["ConversionFraction"].median()
        ),
        "zero_conversion_denominator": int(
            (denominator == 0).sum()
        ),
        "median_mode_score": df["ModeScore"].median(),
        "positive_strand_pct": (
            (df["Strand"] == "+").mean() * 100
        )
    }

    summary.append(row)

    chrom = (
        df.groupby("Chromosome")
        .agg(
            clusters=("ClusterID", "size"),
            summed_read_counts=("ReadCount", "sum")
        )
        .reset_index()
    )

    chrom["sample_id"] = sid
    chrom["cell_line"] = cell
    chrom["condition"] = condition
    chrom["replicate"] = rep

    chromosome_summary.append(chrom)

    for column in distributions:

        values = df[column].dropna()

        if len(values) > 20000:
            values = values.sample(
                20000,
                random_state=42
            )

        distributions[column].append(
            values.to_numpy()
        )

    print(f"\n{label}")
    print(f"Clusters: {len(df):,}")
    print(
        f"Inclusive length match: "
        f"{inclusive_match.mean()*100:.4f}%"
    )
    print(
        f"Half-open length match: "
        f"{half_open_match.mean()*100:.4f}%"
    )
    print(
        f"Top 1% cluster read fraction: "
        f"{top_fraction*100:.2f}%"
    )

qc = pd.DataFrame(summary)

qc.to_csv(
    OUT / "parclip_sample_qc.csv",
    index=False
)

pd.concat(
    chromosome_summary,
    ignore_index=True
).to_csv(
    OUT / "parclip_chromosome_qc.csv",
    index=False
)

# Figure 1: cluster counts
fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(labels, qc["clusters"])
ax.set_ylabel("Number of deposited clusters")
ax.set_title("PAR-CLIP cluster counts")
plt.xticks(rotation=45, ha="right")

fig.tight_layout()
fig.savefig(
    FIG / "01_cluster_counts.png",
    dpi=300
)
plt.close(fig)

# Figures 2-4: sampled distributions
plot_settings = [
    ("ReadCount", "Read count", "02_read_counts.png"),
    (
        "SequenceLength",
        "Cluster sequence length (nt)",
        "03_cluster_lengths.png"
    ),
    (
        "ConversionFraction",
        "Conversion-event fraction",
        "04_conversion_fractions.png"
    )
]

for column, ylabel, filename in plot_settings:

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.boxplot(
        distributions[column],
        showfliers=False
    )

    ax.set_xticks(
        range(1, len(labels) + 1),
        labels,
        rotation=45,
        ha="right"
    )

    if column == "ReadCount":
        ax.set_yscale("log")

    ax.set_ylabel(ylabel)
    ax.set_title(f"PAR-CLIP: {ylabel}")

    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=300)
    plt.close(fig)

# Figure 5: read-count concentration
fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    labels,
    qc["top_1pct_read_fraction"] * 100
)

ax.set_ylabel("Summed cluster read counts (%)")
ax.set_title("Read-count concentration in top 1% of clusters")
ax.set_ylim(0, 100)

plt.xticks(rotation=45, ha="right")

fig.tight_layout()
fig.savefig(
    FIG / "05_read_count_concentration.png",
    dpi=300
)
plt.close(fig)

print("\n" + "=" * 70)
print("PAR-CLIP QUALITY CONTROL SUMMARY")
print("=" * 70)

columns = [
    "sample_id",
    "clusters",
    "invalid_coordinates",
    "mode_outside_cluster",
    "inclusive_length_match_pct",
    "half_open_length_match_pct",
    "median_sequence_length",
    "median_conversion_fraction",
    "top_1pct_read_fraction"
]

print(qc[columns].to_string(index=False))

print("\nTotal clusters:", qc["clusters"].sum())
print("\nPAR-CLIP QC completed successfully!")
