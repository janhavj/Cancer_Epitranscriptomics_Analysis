from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import rankdata
from sklearn.decomposition import PCA

DATA = Path("data/processed/merip")
OUT = Path("results/qc/merip")
FIG = Path("figures/merip")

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
    OUT / "coverage_matrix_summary.csv"
)

n_expected = int(summary.loc[0, "retained_bins"])

print("Expected windows:", f"{n_expected:,}")

# Preallocate a compact coverage array.

X = np.empty(
    (n_expected, len(samples)),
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

    assert np.isfinite(values).all()
    assert (values >= 0).all()
    assert (values > 0).any(axis=1).all()

    X[offset:offset + len(values)] = values

    offset += len(values)

assert offset == n_expected

print("Loaded windows:", f"{offset:,}")
print("Array size MB:", round(X.nbytes / 1024**2, 2))

# --------------------------------------------------
# 1. Coverage distribution statistics
# --------------------------------------------------

records = []

for j, sample in enumerate(samples):

    values = X[:, j]
    positive = values[values > 0]

    records.append({
        "sample_id": sample,
        "label": labels[sample],
        "total_windows": len(values),
        "positive_windows": len(positive),
        "positive_pct": 100 * len(positive) / len(values),
        "mean_coverage": np.mean(values, dtype=np.float64),
        "median_positive_coverage": np.median(positive),
        "positive_q25": np.quantile(positive, 0.25),
        "positive_q75": np.quantile(positive, 0.75),
        "positive_q95": np.quantile(positive, 0.95),
        "positive_q99": np.quantile(positive, 0.99),
        "max_coverage": values.max()
    })

coverage_summary = pd.DataFrame(records)

coverage_summary.to_csv(
    OUT / "regional_coverage_summary.csv",
    index=False
)

# --------------------------------------------------
# 2. Pearson and Spearman correlations
# --------------------------------------------------

print("\nCalculating correlations...", flush=True)

logX = np.log1p(X)

pearson_raw = np.corrcoef(X, rowvar=False)
pearson_log = np.corrcoef(logX, rowvar=False)

ranks = np.empty_like(X)

for j in range(len(samples)):
    ranks[:, j] = rankdata(X[:, j])

spearman = np.corrcoef(ranks, rowvar=False)

del ranks

matrices = {
    "pearson_raw": pearson_raw,
    "pearson_log": pearson_log,
    "spearman": spearman
}

for name, matrix in matrices.items():

    pd.DataFrame(
        matrix,
        index=samples,
        columns=samples
    ).to_csv(
        OUT / f"{name}_correlation.csv"
    )

# --------------------------------------------------
# 3. Pairwise coverage overlap
# --------------------------------------------------

records = []

for i, j in combinations(range(len(samples)), 2):

    a = X[:, i] > 0
    b = X[:, j] > 0

    shared = int((a & b).sum())
    union = int((a | b).sum())

    records.append({
        "sample_a": samples[i],
        "sample_b": samples[j],
        "label_a": labels[samples[i]],
        "label_b": labels[samples[j]],
        "positive_a": int(a.sum()),
        "positive_b": int(b.sum()),
        "shared_positive": shared,
        "union_positive": union,
        "a_only": int((a & ~b).sum()),
        "b_only": int((b & ~a).sum()),
        "jaccard": shared / union,
        "pearson_raw": pearson_raw[i, j],
        "pearson_log": pearson_log[i, j],
        "spearman": spearman[i, j]
    })

pairwise = pd.DataFrame(records)

pairwise.to_csv(
    OUT / "pairwise_coverage_similarity.csv",
    index=False
)

# --------------------------------------------------
# 4. Biological replicate comparisons
# --------------------------------------------------

replicate_records = []

for (condition, fraction), group in metadata.groupby(
    ["condition", "fraction"]
):

    group = group.sort_values("replicate")

    assert len(group) == 2

    s1, s2 = group["sample_id"].tolist()

    i = samples.index(s1)
    j = samples.index(s2)

    a = X[:, i]
    b = X[:, j]

    shared = (a > 0) & (b > 0)
    union = (a > 0) | (b > 0)

    ratios = b[shared] / a[shared]
    log_ratios = np.log2(ratios)

    replicate_records.append({
        "condition": condition,
        "fraction": fraction,
        "replicate_1": s1,
        "replicate_2": s2,
        "positive_r1": int((a > 0).sum()),
        "positive_r2": int((b > 0).sum()),
        "shared_positive": int(shared.sum()),
        "jaccard": shared.sum() / union.sum(),
        "pearson_raw": pearson_raw[i, j],
        "pearson_log": pearson_log[i, j],
        "spearman": spearman[i, j],
        "median_r2_r1_ratio": np.median(ratios),
        "median_log2_ratio": np.median(log_ratios),
        "log2_ratio_q25": np.quantile(log_ratios, 0.25),
        "log2_ratio_q75": np.quantile(log_ratios, 0.75),
        "log2_ratio_IQR": (
            np.quantile(log_ratios, 0.75)
            - np.quantile(log_ratios, 0.25)
        )
    })

replicates = pd.DataFrame(replicate_records)

replicates.to_csv(
    OUT / "merip_replicate_correlations.csv",
    index=False
)

# --------------------------------------------------
# 5. PCA: top 50,000 variable windows
# --------------------------------------------------

print("\nPerforming PCA...", flush=True)

variances = np.var(logX, axis=1)

n_top = min(50000, len(variances))

top = np.argpartition(
    variances, -n_top
)[-n_top:]

pca = PCA(n_components=3)

coordinates = pca.fit_transform(
    logX[top, :].T
)

pca_df = metadata.copy()

for k in range(3):
    pca_df[f"PC{k+1}"] = coordinates[:, k]

pca_df.to_csv(
    OUT / "merip_pca_coordinates.csv",
    index=False
)

pd.DataFrame({
    "component": ["PC1", "PC2", "PC3"],
    "explained_variance_pct":
        pca.explained_variance_ratio_ * 100
}).to_csv(
    OUT / "merip_pca_variance.csv",
    index=False
)

# --------------------------------------------------
# 6. Correlation heatmaps
# --------------------------------------------------

display_labels = [labels[s] for s in samples]

for name in ["pearson_log", "spearman"]:

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        matrices[name],
        xticklabels=display_labels,
        yticklabels=display_labels,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True
    )

    plt.title(
        f"MeRIP {name.replace('_', ' ')} correlation"
    )

    plt.tight_layout()

    plt.savefig(
        FIG / f"01_{name}_correlation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 7. PCA plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="condition",
    style="fraction",
    s=160,
    ax=ax
)

for r in pca_df.itertuples(index=False):

    ax.annotate(
        f"{r.fraction}_R{r.replicate}",
        (r.PC1, r.PC2),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)"
)

ax.set_ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)"
)

ax.set_title("MeRIP coverage PCA")

plt.tight_layout()

plt.savefig(
    FIG / "02_merip_pca.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. Positive coverage distributions
# --------------------------------------------------

rng = np.random.default_rng(42)

distributions = []

for j, sample in enumerate(samples):

    positive = X[:, j]
    positive = positive[positive > 0]

    selected = rng.choice(
        positive,
        size=min(100000, len(positive)),
        replace=False
    )

    distributions.append(np.log1p(selected))

fig, ax = plt.subplots(figsize=(12, 6))

ax.boxplot(
    distributions,
    showfliers=False
)

ax.set_xticks(
    range(1, len(samples) + 1),
    display_labels,
    rotation=45,
    ha="right"
)

ax.set_ylabel("log(1 + positive coverage)")
ax.set_title("MeRIP positive coverage distributions")

plt.tight_layout()

plt.savefig(
    FIG / "03_positive_coverage_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. Replicate scatterplots
# --------------------------------------------------

for r in replicates.itertuples(index=False):

    i = samples.index(r.replicate_1)
    j = samples.index(r.replicate_2)

    union = np.flatnonzero(
        (X[:, i] > 0) | (X[:, j] > 0)
    )

    selected = rng.choice(
        union,
        size=min(200000, len(union)),
        replace=False
    )

    a = np.log1p(X[selected, i])
    b = np.log1p(X[selected, j])

    fig, ax = plt.subplots(figsize=(7, 6))

    hb = ax.hexbin(
        a,
        b,
        gridsize=80,
        bins="log",
        mincnt=1,
        cmap="viridis"
    )

    limit = max(a.max(), b.max())

    ax.plot(
        [0, limit],
        [0, limit],
        "--",
        color="black"
    )

    ax.set_xlabel("Replicate 1: log(1 + coverage)")
    ax.set_ylabel("Replicate 2: log(1 + coverage)")

    ax.set_title(
        f"{r.condition} {r.fraction}\n"
        f"Spearman = {r.spearman:.3f}"
    )

    fig.colorbar(hb, ax=ax, label="Bin density")

    plt.tight_layout()

    plt.savefig(
        FIG / (
            f"04_{r.condition}_{r.fraction}"
            "_replicate_scatter.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 10. Control input regional ratio distribution
# --------------------------------------------------

i = samples.index("GSM7709765")
j = samples.index("GSM7709767")

shared = (X[:, i] > 0) & (X[:, j] > 0)

ratios = np.log2(
    X[shared, j] / X[shared, i]
)

fig, ax = plt.subplots(figsize=(9, 6))

ax.hist(
    ratios,
    bins=150,
    density=True
)

ax.axvline(
    0,
    color="black",
    linestyle="--",
    label="Equal coverage"
)

ax.axvline(
    1,
    color="orange",
    linestyle="--",
    label="Twofold coverage"
)

ax.axvline(
    np.median(ratios),
    color="red",
    label=f"Median = {np.median(ratios):.3f}"
)

ax.set_xlabel("log2(Control Input R2 / R1)")
ax.set_ylabel("Density")

ax.set_title(
    "Regional coverage imbalance in control inputs"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    FIG / "05_control_input_regional_ratios.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# Final report
# --------------------------------------------------

print("\n" + "=" * 75)
print("REGIONAL COVERAGE SUMMARY")
print("=" * 75)

print(
    coverage_summary.round(4).to_string(index=False)
)

print("\nBIOLOGICAL REPLICATE COMPARISONS")

print(
    replicates.round(4).to_string(index=False)
)

print("\nPCA EXPLAINED VARIANCE")

for k, value in enumerate(
    pca.explained_variance_ratio_
):
    print(f"PC{k+1}: {100*value:.4f}%")

print("\nCONTROL INPUT R2/R1 DIAGNOSTICS")

print("Shared positive windows:", int(shared.sum()))
print("Median log2 ratio:", np.median(ratios))
print("Median fold ratio:", 2**np.median(ratios))

print("\nMeRIP replicate QC completed!")
