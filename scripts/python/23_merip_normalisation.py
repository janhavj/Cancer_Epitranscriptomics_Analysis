from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import spearmanr
from sklearn.decomposition import PCA

DATA = Path("data/processed/merip")
QC = Path("results/qc/merip")
OUT = Path("results/integration/merip/normalisation")
FIG = Path("figures/merip/normalisation")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(
    DATA / "sample_metadata.tsv",
    sep="\t"
)

samples = metadata["sample_id"].tolist()

labels = {
    r.sample_id:
        f"{r.condition}_{r.fraction}_R{r.replicate}"
    for r in metadata.itertuples(index=False)
}

summary = pd.read_csv(
    QC / "coverage_matrix_summary.csv"
)

n = int(summary.loc[0, "retained_bins"])

X = np.empty(
    (n, len(samples)),
    dtype=np.float32
)

offset = 0

for chunk in pd.read_csv(
    DATA / "merip_200nt_coverage_matrix.tsv.gz",
    sep="\t",
    usecols=samples,
    dtype=np.float32,
    chunksize=250000
):

    values = chunk[samples].to_numpy()

    X[offset:offset + len(values)] = values

    offset += len(values)

assert offset == n
assert np.isfinite(X).all()
assert (X >= 0).all()

print("Loaded windows:", f"{n:,}")
print("Samples:", len(samples))

# --------------------------------------------------
# 1. Original integrated coverage
# --------------------------------------------------

signal_qc = pd.read_csv(
    QC / "coverage_matrix_signal_validation.csv"
).set_index("sample_id")

signals = signal_qc.loc[
    samples, "expected_signal"
].to_numpy(dtype=float)

# Scaling factors are divisors.

factors = {
    "M0_original": np.ones(len(samples)),
    "M1_total_signal": np.ones(len(samples)),
    "M2_median_ratio": np.ones(len(samples))
}

reference_records = []

# --------------------------------------------------
# 2. Fraction-specific normalisation
# --------------------------------------------------

MIN_REFERENCE_COVERAGE = 1.0

for fraction in ["IP", "Input"]:

    fraction_samples = metadata.loc[
        metadata["fraction"] == fraction,
        "sample_id"
    ].tolist()

    idx = [
        samples.index(s)
        for s in fraction_samples
    ]

    assert len(idx) == 4

    # M1: total integrated signal scaling.
    # Preserve the geometric mean signal
    # within each experimental fraction.

    target_signal = np.exp(
        np.mean(np.log(signals[idx]))
    )

    factors["M1_total_signal"][idx] = (
        signals[idx] / target_signal
    )

    # M2: median ratio scaling using windows
    # with sufficient coverage in all four
    # samples of the same fraction.

    block = X[:, idx]

    eligible = (
        block >= MIN_REFERENCE_COVERAGE
    ).all(axis=1)

    reference = block[eligible].astype(
        np.float64
    )

    assert len(reference) > 1000

    geometric_mean = np.exp(
        np.mean(np.log(reference), axis=1)
    )

    ratios = (
        reference / geometric_mean[:, None]
    )

    size_factors = np.median(
        ratios, axis=0
    )

    size_factors /= np.exp(
        np.mean(np.log(size_factors))
    )

    factors["M2_median_ratio"][idx] = (
        size_factors
    )

    reference_records.append({
        "fraction": fraction,
        "minimum_reference_coverage":
            MIN_REFERENCE_COVERAGE,
        "reference_windows": int(eligible.sum()),
        "reference_pct":
            100 * eligible.mean()
    })

    print("\nFraction:", fraction)

    print(
        "Median-ratio reference windows:",
        f"{eligible.sum():,}"
    )

    del block, reference, ratios

# --------------------------------------------------
# 3. Save normalisation factors
# --------------------------------------------------

factor_records = []

for method, sf in factors.items():

    assert np.isfinite(sf).all()
    assert (sf > 0).all()

    for j, sample in enumerate(samples):

        factor_records.append({
            "method": method,
            "sample_id": sample,
            "label": labels[sample],
            "size_factor": sf[j],
            "original_signal": signals[j],
            "scaled_signal":
                signals[j] / sf[j]
        })

factor_df = pd.DataFrame(factor_records)

factor_df.to_csv(
    OUT / "normalisation_factors.csv",
    index=False
)

pd.DataFrame(reference_records).to_csv(
    OUT / "median_ratio_reference_windows.csv",
    index=False
)

# --------------------------------------------------
# 4. Fixed PCA feature selection
# --------------------------------------------------

# Select the same windows for all methods
# to make comparisons more interpretable.

variances = np.var(
    np.log1p(X),
    axis=1
)

n_top = min(50000, len(variances))

top = np.argpartition(
    variances, -n_top
)[-n_top:]

# --------------------------------------------------
# 5. Compare replicate agreement
# --------------------------------------------------

records = []
pca_records = []
pca_variance = []

rng = np.random.default_rng(42)

fig_pca, axes_pca = plt.subplots(
    1, 3,
    figsize=(19, 6)
)

fig_ma, axes_ma = plt.subplots(
    1, 3,
    figsize=(19, 5)
)

for method_index, (method, sf) in enumerate(
    factors.items()
):

    print("\nEvaluating:", method, flush=True)

    for (condition, fraction), group in (
        metadata.groupby(["condition", "fraction"])
    ):

        group = group.sort_values("replicate")

        s1, s2 = group["sample_id"].tolist()

        i = samples.index(s1)
        j = samples.index(s2)

        a = X[:, i] / sf[i]
        b = X[:, j] / sf[j]

        shared = (a > 0) & (b > 0)
        union = (a > 0) | (b > 0)

        log_ratio = np.log2(
            b[shared] / a[shared]
        )

        log_a = np.log1p(a)
        log_b = np.log1p(b)

        pearson_log = np.corrcoef(
            log_a, log_b
        )[0, 1]

        median_ratio = np.median(log_ratio)

        records.append({
            "method": method,
            "condition": condition,
            "fraction": fraction,
            "replicate_1": s1,
            "replicate_2": s2,
            "pearson_log": pearson_log,
            "jaccard":
                shared.sum() / union.sum(),
            "median_log2_ratio": median_ratio,
            "median_fold_ratio":
                2 ** median_ratio,
            "median_absolute_log2_ratio":
                np.median(np.abs(log_ratio)),
            "log2_ratio_IQR":
                np.quantile(log_ratio, 0.75)
                - np.quantile(log_ratio, 0.25),
            "log_coverage_RMSE":
                np.sqrt(
                    np.mean(
                        (log_a[union] -
                         log_b[union]) ** 2
                    )
                )
        })

    # PCA on identical genomic windows.

    transformed = np.log1p(
        X[top, :] / sf[None, :]
    )

    pca = PCA(n_components=3)

    coordinates = pca.fit_transform(
        transformed.T
    )

    pca_df = metadata.copy()

    pca_df["method"] = method

    for k in range(3):

        pca_df[f"PC{k+1}"] = coordinates[:, k]

        pca_variance.append({
            "method": method,
            "component": f"PC{k+1}",
            "explained_variance_pct":
                100 * pca.explained_variance_ratio_[k]
        })

    pca_records.append(pca_df)

    ax = axes_pca[method_index]

    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="condition",
        style="fraction",
        s=100,
        ax=ax,
        legend=(method_index == 0)
    )

    for r in pca_df.itertuples(index=False):

        ax.annotate(
            f"{r.fraction}_R{r.replicate}",
            (r.PC1, r.PC2),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title(method)

    ax.set_xlabel(
        f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)"
    )

    ax.set_ylabel(
        f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)"
    )

    # Control input MA plot.
    # Only jointly positive windows.

    i = samples.index("GSM7709765")
    j = samples.index("GSM7709767")

    shared_idx = np.flatnonzero(
        (X[:, i] > 0) & (X[:, j] > 0)
    )

    # Use identical sampled windows
    # across normalisation methods.

    ma_rng = np.random.default_rng(42)

    selected = ma_rng.choice(
        shared_idx,
        size=min(200000, len(shared_idx)),
        replace=False
    )

    a = X[selected, i] / sf[i]
    b = X[selected, j] / sf[j]

    log_a = np.log2(a)
    log_b = np.log2(b)

    A = (log_a + log_b) / 2
    M = log_b - log_a

    ax = axes_ma[method_index]

    ax.hexbin(
        A,
        M,
        gridsize=70,
        bins="log",
        mincnt=1,
        cmap="viridis"
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.axhline(
        np.median(M),
        color="red",
        label=f"Median = {np.median(M):.3f}"
    )

    ax.set_title(method)
    ax.set_xlabel("Mean log2 coverage")
    ax.set_ylabel("log2(R2 / R1)")
    ax.legend()

# --------------------------------------------------
# 6. Save PCA and MA results
# --------------------------------------------------

fig_pca.suptitle(
    "MeRIP PCA: normalisation sensitivity"
)

fig_pca.tight_layout()

fig_pca.savefig(
    FIG / "01_pca_normalisation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig_pca)

fig_ma.suptitle(
    "Control input replicates: MA comparison"
)

fig_ma.tight_layout()

fig_ma.savefig(
    FIG / "02_control_input_MA_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig_ma)

comparison = pd.DataFrame(records)

comparison.to_csv(
    OUT / "normalisation_replicate_comparison.csv",
    index=False
)

pd.concat(
    pca_records,
    ignore_index=True
).to_csv(
    OUT / "normalised_pca_coordinates.csv",
    index=False
)

pd.DataFrame(pca_variance).to_csv(
    OUT / "normalised_pca_variance.csv",
    index=False
)

# --------------------------------------------------
# 7. Scaling factor comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

sns.barplot(
    data=factor_df,
    x="label",
    y="size_factor",
    hue="method",
    ax=ax
)

ax.axhline(
    1,
    color="black",
    linestyle="--"
)

ax.set_ylabel("Normalisation divisor")
ax.set_xlabel("")
ax.set_title("MeRIP normalisation factors")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    FIG / "03_normalisation_factors.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. Replicate ratio comparison
# --------------------------------------------------

comparison["group"] = (
    comparison["condition"] + "_" +
    comparison["fraction"]
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=comparison,
    x="group",
    y="median_log2_ratio",
    hue="method",
    ax=ax
)

ax.axhline(
    0,
    color="black",
    linestyle="--"
)

ax.set_ylabel("Median log2(R2 / R1)")
ax.set_xlabel("")
ax.set_title("Replicate coverage bias after scaling")

plt.tight_layout()

plt.savefig(
    FIG / "04_replicate_ratio_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. Replicate RMSE comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=comparison,
    x="group",
    y="log_coverage_RMSE",
    hue="method",
    ax=ax
)

ax.set_ylabel("Log coverage RMSE")
ax.set_xlabel("")
ax.set_title("Replicate disagreement after scaling")

plt.tight_layout()

plt.savefig(
    FIG / "05_replicate_RMSE_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 10. Final report
# --------------------------------------------------

print("\n" + "=" * 75)
print("NORMALISATION FACTORS")
print("=" * 75)

print(
    factor_df.pivot(
        index="label",
        columns="method",
        values="size_factor"
    ).round(5).to_string()
)

print("\nMEDIAN-RATIO REFERENCE WINDOWS")

print(
    pd.DataFrame(reference_records)
    .round(4)
    .to_string(index=False)
)

print("\nREPLICATE COMPARISON")

print(
    comparison[
        [
            "method",
            "condition",
            "fraction",
            "pearson_log",
            "median_log2_ratio",
            "median_fold_ratio",
            "median_absolute_log2_ratio",
            "log2_ratio_IQR",
            "log_coverage_RMSE"
        ]
    ].round(5).to_string(index=False)
)

print("\nCONTROL INPUT SPECIFIC COMPARISON")

print(
    comparison[
        (comparison["condition"] == "Control") &
        (comparison["fraction"] == "Input")
    ].round(5).to_string(index=False)
)

print("\nNormalisation sensitivity analysis completed!")
