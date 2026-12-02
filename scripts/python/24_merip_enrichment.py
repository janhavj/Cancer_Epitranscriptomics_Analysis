from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("data/processed/merip")
NORM = Path("results/integration/merip/normalisation")
OUT = Path("results/integration/merip/enrichment")
FIG = Path("figures/merip/enrichment")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MATRIX = DATA / "merip_200nt_coverage_matrix.tsv.gz"

MIN_INPUT = 1.0
PSEUDOCOUNT = 0.1
MIN_CONTROL_ENRICHMENT = 1.0
MIN_CHANGE = 1.0

metadata = pd.read_csv(
    DATA / "sample_metadata.tsv",
    sep="\t"
)

factors = pd.read_csv(
    NORM / "normalisation_factors.csv"
)

methods = [
    "M0_original",
    "M1_total_signal",
    "M2_median_ratio"
]

samples = metadata["sample_id"].tolist()

lookup = {
    (r.condition, r.fraction, int(r.replicate)):
        r.sample_id
    for r in metadata.itertuples(index=False)
}

assert len(lookup) == 8

input_samples = metadata.loc[
    metadata["fraction"] == "Input",
    "sample_id"
].tolist()

factor_lookup = {
    method: factors.loc[
        factors["method"] == method
    ].set_index("sample_id")["size_factor"].to_dict()
    for method in methods
}

for method in methods:
    assert set(factor_lookup[method]) == set(samples)
    assert all(
        np.isfinite(v) and v > 0
        for v in factor_lookup[method].values()
    )

print("Samples:", len(samples))
print("Methods:", methods)
print("Input samples:", input_samples)

# --------------------------------------------------
# 1. Enrichment calculation
# --------------------------------------------------

def calculate_enrichment(frame, method, pseudocount):

    sf = factor_lookup[method]
    enrichment = {}

    for condition, replicate in product(
        ["Control", "NSUN2_KD"],
        [1, 2]
    ):

        ip_id = lookup[
            (condition, "IP", replicate)
        ]

        input_id = lookup[
            (condition, "Input", replicate)
        ]

        ip = (
            frame[ip_id].to_numpy(dtype=float)
            / sf[ip_id]
        )

        inp = (
            frame[input_id].to_numpy(dtype=float)
            / sf[input_id]
        )

        enrichment[f"{condition}_R{replicate}"] = (
            np.log2(
                (ip + pseudocount)
                / (inp + pseudocount)
            )
        )

    c1 = enrichment["Control_R1"]
    c2 = enrichment["Control_R2"]
    k1 = enrichment["NSUN2_KD_R1"]
    k2 = enrichment["NSUN2_KD_R2"]

    control_mean = (c1 + c2) / 2
    kd_mean = (k1 + k2) / 2

    delta = kd_mean - control_mean

    control_enriched = (
        np.minimum(c1, c2)
        >= MIN_CONTROL_ENRICHMENT
    )

    kd_enriched = (
        np.minimum(k1, k2)
        >= MIN_CONTROL_ENRICHMENT
    )

    consistent_loss = (
        np.maximum(k1, k2)
        < np.minimum(c1, c2)
    )

    consistent_gain = (
        np.minimum(k1, k2)
        > np.maximum(c1, c2)
    )

    loss = (
        control_enriched
        & consistent_loss
        & (delta <= -MIN_CHANGE)
    )

    gain = (
        kd_enriched
        & consistent_gain
        & (delta >= MIN_CHANGE)
    )

    assert not np.any(loss & gain)

    return {
        **enrichment,
        "Control_mean": control_mean,
        "NSUN2_KD_mean": kd_mean,
        "delta": delta,
        "control_enriched": control_enriched,
        "kd_enriched": kd_enriched,
        "consistent_loss": consistent_loss,
        "consistent_gain": consistent_gain,
        "loss": loss,
        "gain": gain
    }

# --------------------------------------------------
# 2. Process matrix in chunks
# --------------------------------------------------

records = []
total_windows = 0
eligible_windows = 0

coordinates = [
    "chromosome",
    "start",
    "end",
    "width"
]

for chunk_number, chunk in enumerate(
    pd.read_csv(
        MATRIX,
        sep="\t",
        chunksize=250000
    ),
    start=1
):

    total_windows += len(chunk)

    coverage = chunk[samples].to_numpy()

    assert np.isfinite(coverage).all()
    assert (coverage >= 0).all()

    eligible = (
        chunk[input_samples] >= MIN_INPUT
    ).all(axis=1)

    frame = chunk.loc[eligible].copy()

    eligible_windows += len(frame)

    if frame.empty:
        continue

    result = frame[coordinates].copy()

    result["minimum_original_input"] = (
        frame[input_samples].min(axis=1)
    )

    for method in methods:

        values = calculate_enrichment(
            frame,
            method,
            PSEUDOCOUNT
        )

        prefix = method.split("_")[0]

        for name, value in values.items():

            result[f"{prefix}_{name}"] = value

    result["robust_loss"] = (
        result["M0_loss"]
        & result["M1_loss"]
        & result["M2_loss"]
    )

    result["robust_gain"] = (
        result["M0_gain"]
        & result["M1_gain"]
        & result["M2_gain"]
    )

    records.append(result)

    print(
        f"Chunk {chunk_number}: "
        f"{total_windows:,} processed; "
        f"{eligible_windows:,} eligible",
        flush=True
    )

results = pd.concat(
    records,
    ignore_index=True
)

assert len(results) == eligible_windows

assert not results.duplicated(
    ["chromosome", "start", "end"]
).any()

assert not (
    results["robust_loss"]
    & results["robust_gain"]
).any()

print("\nTotal windows:", f"{total_windows:,}")
print("Eligible windows:", f"{eligible_windows:,}")

# --------------------------------------------------
# 3. Save regional enrichment
# --------------------------------------------------

results.to_csv(
    OUT / "regional_enrichment.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# --------------------------------------------------
# 4. Method-specific summary
# --------------------------------------------------

summary_records = []

for method in methods:

    prefix = method.split("_")[0]

    delta = results[f"{prefix}_delta"]

    summary_records.append({
        "method": method,
        "total_windows": total_windows,
        "eligible_windows": eligible_windows,
        "control_enriched": int(
            results[f"{prefix}_control_enriched"].sum()
        ),
        "kd_enriched": int(
            results[f"{prefix}_kd_enriched"].sum()
        ),
        "median_control_enrichment": float(
            results[f"{prefix}_Control_mean"].median()
        ),
        "median_kd_enrichment": float(
            results[f"{prefix}_NSUN2_KD_mean"].median()
        ),
        "median_delta": float(delta.median()),
        "loss_candidates": int(
            results[f"{prefix}_loss"].sum()
        ),
        "gain_candidates": int(
            results[f"{prefix}_gain"].sum()
        )
    })

summary = pd.DataFrame(summary_records)

summary.to_csv(
    OUT / "enrichment_summary.csv",
    index=False
)

# --------------------------------------------------
# 5. Robust candidates
# --------------------------------------------------

loss = results.loc[
    results["robust_loss"]
].sort_values("M2_delta")

gain = results.loc[
    results["robust_gain"]
].sort_values(
    "M2_delta",
    ascending=False
)

loss.to_csv(
    OUT / "robust_loss_candidates.tsv",
    sep="\t",
    index=False
)

gain.to_csv(
    OUT / "robust_gain_candidates.tsv",
    sep="\t",
    index=False
)

for name, frame in [
    ("robust_loss", loss),
    ("robust_gain", gain)
]:

    bed = frame[
        ["chromosome", "start", "end"]
    ].copy()

    bed["region_id"] = [
        f"{name}_{i+1:07d}"
        for i in range(len(bed))
    ]

    bed.to_csv(
        OUT / f"{name}.bed",
        sep="\t",
        index=False,
        header=False
    )

robust_summary = pd.DataFrame([{
    "total_windows": total_windows,
    "eligible_windows": eligible_windows,
    "eligible_pct":
        100 * eligible_windows / total_windows,
    "robust_loss_candidates": len(loss),
    "robust_gain_candidates": len(gain)
}])

robust_summary.to_csv(
    OUT / "robust_candidate_summary.csv",
    index=False
)

# --------------------------------------------------
# 6. Agreement between methods
# --------------------------------------------------

agreement = []

for direction in ["loss", "gain"]:

    for a, b in [
        ("M0", "M1"),
        ("M0", "M2"),
        ("M1", "M2")
    ]:

        x = results[f"{a}_{direction}"]
        y = results[f"{b}_{direction}"]

        intersection = int((x & y).sum())
        union = int((x | y).sum())

        agreement.append({
            "direction": direction,
            "method_A": a,
            "method_B": b,
            "candidates_A": int(x.sum()),
            "candidates_B": int(y.sum()),
            "shared_candidates": intersection,
            "jaccard":
                intersection / union
                if union else np.nan
        })

agreement = pd.DataFrame(agreement)

agreement.to_csv(
    OUT / "normalisation_candidate_agreement.csv",
    index=False
)

# --------------------------------------------------
# 7. Figures
# --------------------------------------------------

plot_data = results.sample(
    n=min(150000, len(results)),
    random_state=42
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5)
)

for ax, method in zip(axes, methods):

    prefix = method.split("_")[0]

    ax.hexbin(
        plot_data[f"{prefix}_Control_mean"],
        plot_data[f"{prefix}_NSUN2_KD_mean"],
        gridsize=75,
        bins="log",
        mincnt=1,
        cmap="viridis"
    )

    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])

    ax.plot(
        [lo, hi],
        [lo, hi],
        "--",
        color="black"
    )

    ax.set_xlabel("Control log2 IP/Input")
    ax.set_ylabel("NSUN2 KD log2 IP/Input")
    ax.set_title(method)

fig.tight_layout()

fig.savefig(
    FIG / "01_control_vs_kd_enrichment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Enrichment change distributions

fig, ax = plt.subplots(figsize=(10, 6))

for method in methods:

    prefix = method.split("_")[0]

    sns.histplot(
        data=plot_data,
        x=f"{prefix}_delta",
        bins=100,
        stat="density",
        element="step",
        fill=False,
        label=method,
        ax=ax
    )

ax.axvline(0, color="black", linestyle="--")
ax.axvline(-1, color="grey", linestyle=":")
ax.axvline(1, color="grey", linestyle=":")

ax.set_xlabel("KD - Control log2 enrichment")
ax.set_title("Regional enrichment changes")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "02_enrichment_change_distribution.png",
    dpi=300
)

plt.close(fig)

# Candidate counts

candidate_counts = summary[
    ["method", "loss_candidates", "gain_candidates"]
].copy()

candidate_counts = pd.concat([
    candidate_counts,
    pd.DataFrame([{
        "method": "All_methods",
        "loss_candidates": len(loss),
        "gain_candidates": len(gain)
    }])
], ignore_index=True)

long_counts = candidate_counts.melt(
    id_vars="method",
    var_name="direction",
    value_name="windows"
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=long_counts,
    x="method",
    y="windows",
    hue="direction",
    ax=ax
)

ax.set_ylabel("Candidate windows")
ax.set_xlabel("")
ax.set_title("Normalisation-robust enrichment changes")

fig.tight_layout()

fig.savefig(
    FIG / "03_candidate_counts.png",
    dpi=300
)

plt.close(fig)

# Replicate-level enrichment for robust candidates

if len(loss) > 0:

    cols = [
        "M2_Control_R1",
        "M2_Control_R2",
        "M2_NSUN2_KD_R1",
        "M2_NSUN2_KD_R2"
    ]

    selected = loss.sample(
        n=min(50000, len(loss)),
        random_state=42
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=selected[cols],
        showfliers=False,
        ax=ax
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_ylabel("Log2 IP/Input enrichment")
    ax.set_title(
        "Replicate enrichment in selected robust loss windows"
    )

    plt.xticks(rotation=20)

    fig.tight_layout()

    fig.savefig(
        FIG / "04_robust_loss_replicates.png",
        dpi=300
    )

    plt.close(fig)

# --------------------------------------------------
# 8. Final report
# --------------------------------------------------

print("\n" + "=" * 75)
print("MERIP ENRICHMENT SUMMARY")
print("=" * 75)

print(summary.round(5).to_string(index=False))

print("\nROBUST CANDIDATES")
print(robust_summary.round(5).to_string(index=False))

print("\nNORMALISATION AGREEMENT")
print(agreement.round(5).to_string(index=False))

print("\nTOP 10 ROBUST LOSS WINDOWS")

print(
    loss[
        coordinates + [
            "M2_Control_mean",
            "M2_NSUN2_KD_mean",
            "M0_delta",
            "M1_delta",
            "M2_delta"
        ]
    ].head(10).round(5).to_string(index=False)
)

print("\nMeRIP enrichment analysis completed!")
