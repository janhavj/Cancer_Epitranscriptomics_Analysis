from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

from statsmodels.stats.multitest import multipletests

OUT = Path("results/integration/motifs")
FIG = Path("figures/motifs")

df = pd.read_csv(
    OUT / "K562_motif_analysis_eligible.tsv",
    sep="\t"
)

assignments = pd.read_csv(
    "results/integration/annotation/"
    "K562_region_gene_assignments.tsv",
    sep="\t",
    usecols=["region_id", "gene_id"]
).drop_duplicates()

assert df["region_id"].is_unique

# Retain regions assigned to exactly one gene.

gene_counts = assignments.groupby(
    "region_id"
)["gene_id"].nunique()

unique_ids = gene_counts[
    gene_counts == 1
].index

unique_assignments = assignments[
    assignments["region_id"].isin(unique_ids)
].copy()

assert unique_assignments["region_id"].is_unique

model_df = df.merge(
    unique_assignments,
    on="region_id",
    how="inner",
    validate="one_to_one"
)

model_df["log_length"] = np.log(
    model_df["sequence_length"]
)

# Scale motif densities so coefficients represent
# one additional motif per 100 valid windows.

model_df["GGNG_density"] = (
    model_df["GGNG_density"].astype(float)
)

model_df["CCNG_density"] = (
    model_df["CCNG_density"].astype(float)
)

required = [
    "GGNG_density",
    "CCNG_density",
    "log_length",
    "gc_content",
    "cytosine_content",
    "primary_feature",
    "gene_id"
]

assert model_df[required].notna().all().all()

eligibility = pd.concat(
    [
        df.groupby("category").size().rename("eligible"),
        model_df.groupby("category").size().rename("modelled")
    ],
    axis=1
).fillna(0)

eligibility["excluded"] = (
    eligibility["eligible"] - eligibility["modelled"]
)

eligibility["retained_pct"] = (
    100 * eligibility["modelled"]
    / eligibility["eligible"]
)

eligibility.to_csv(
    OUT / "adjusted_model_eligibility.csv"
)

print("=" * 75)
print("MODEL DATASET QC")
print("=" * 75)

print("Original motif-eligible regions:", len(df))
print("Uniquely assigned regions:", len(model_df))
print("Unique genes:", model_df["gene_id"].nunique())
print(eligibility.round(3).to_string())

FORMULAS = {
    "M1_unadjusted":
        "loss ~ GGNG_density",

    "M2_sequence_adjusted":
        "loss ~ GGNG_density + CCNG_density"
        " + bs(log_length, df=4)"
        " + bs(gc_content, df=4)"
        " + bs(cytosine_content, df=4)",

    "M3_feature_adjusted":
        "loss ~ GGNG_density + CCNG_density"
        " + bs(log_length, df=4)"
        " + bs(gc_content, df=4)"
        " + bs(cytosine_content, df=4)"
        " + C(primary_feature, Treatment(reference='CDS'))"
}

CONTRASTS = [
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Shared_loss"
]

records = []
diagnostics = []

for contrast in CONTRASTS:

    subset = model_df[
        model_df["category"].isin([
            "Conserved_in_both",
            contrast
        ])
    ].copy()

    subset["loss"] = (
        subset["category"] == contrast
    ).astype(int)

    print("\n" + "=" * 75)
    print("CONTRAST:", contrast)
    print("Regions:", len(subset))
    print("Loss regions:", subset["loss"].sum())
    print("Genes:", subset["gene_id"].nunique())

    for model_name, formula in FORMULAS.items():

        print("Fitting:", model_name)

        fit = smf.glm(
            formula=formula,
            data=subset,
            family=sm.families.Binomial()
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": subset["gene_id"]
            },
            maxiter=100
        )

        assert fit.converged
        assert int(fit.nobs) == len(subset)

        ci = fit.conf_int()

        diagnostics.append({
            "contrast": contrast,
            "model": model_name,
            "regions": int(fit.nobs),
            "loss_regions": int(subset["loss"].sum()),
            "unique_genes": subset["gene_id"].nunique(),
            "converged": fit.converged,
            "aic": fit.aic,
            "log_likelihood": fit.llf,
            "deviance": fit.deviance,
            "parameters": len(fit.params)
        })

        for term in fit.params.index:

            records.append({
                "contrast": contrast,
                "model": model_name,
                "term": term,
                "coefficient": fit.params[term],
                "standard_error": fit.bse[term],
                "odds_ratio": np.exp(fit.params[term]),
                "ci_lower": np.exp(ci.loc[term, 0]),
                "ci_upper": np.exp(ci.loc[term, 1]),
                "pvalue": fit.pvalues[term]
            })

results = pd.DataFrame(records)

results.to_csv(
    OUT / "adjusted_motif_model_coefficients.csv",
    index=False
)

diagnostics = pd.DataFrame(diagnostics)

diagnostics.to_csv(
    OUT / "adjusted_motif_model_diagnostics.csv",
    index=False
)

# Primary hypothesis family:
# GGNG and CCNG coefficients from the three
# fully adjusted contrasts.

primary = results[
    (results["model"] == "M3_feature_adjusted")
    & results["term"].isin([
        "GGNG_density",
        "CCNG_density"
    ])
].copy()

assert len(primary) == 6
assert np.isfinite(primary["pvalue"]).all()

primary["padj"] = multipletests(
    primary["pvalue"],
    method="fdr_bh"
)[1]

primary.to_csv(
    OUT / "primary_adjusted_motif_results.csv",
    index=False
)

ggng = results[
    results["term"] == "GGNG_density"
].copy()

ggng.to_csv(
    OUT / "GGNG_nested_model_comparison.csv",
    index=False
)

# Extract adjusted intronic association.

intronic = results[
    (results["model"] == "M3_feature_adjusted")
    & results["term"].str.endswith(
        "[T.Intronic_candidate]"
    )
].copy()

assert len(intronic) == 3

intronic["padj"] = multipletests(
    intronic["pvalue"],
    method="fdr_bh"
)[1]

intronic.to_csv(
    OUT / "adjusted_intronic_associations.csv",
    index=False
)

# Forest plot: fully adjusted motif associations.

plot_df = primary.reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 6))

y = np.arange(len(plot_df))

ax.errorbar(
    plot_df["odds_ratio"],
    y,
    xerr=[
        plot_df["odds_ratio"] - plot_df["ci_lower"],
        plot_df["ci_upper"] - plot_df["odds_ratio"]
    ],
    fmt="o",
    capsize=4
)

ax.axvline(
    1,
    color="black",
    linestyle="--"
)

ax.set_yticks(y)

ax.set_yticklabels([
    f"{r.contrast} | {r.term}"
    for r in plot_df.itertuples()
])

ax.set_xscale("log")
ax.invert_yaxis()

ax.set_xlabel(
    "Adjusted odds ratio (95% gene-clustered CI)"
)

ax.set_title(
    "Adjusted SRSF2 motif associations with binding loss"
)

plt.tight_layout()

plt.savefig(
    FIG / "08_adjusted_motif_forest_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Compare GGNG effect across nested models.

fig, ax = plt.subplots(figsize=(10, 6))

for contrast in CONTRASTS:

    group = ggng[
        ggng["contrast"] == contrast
    ].set_index("model").loc[list(FORMULAS)]

    ax.plot(
        ["Unadjusted", "Sequence adjusted", "Feature adjusted"],
        group["odds_ratio"],
        marker="o",
        label=contrast
    )

ax.axhline(
    1,
    color="black",
    linestyle="--"
)

ax.set_ylabel("GGNG odds ratio")
ax.set_title("GGNG association across nested models")
ax.legend()

plt.tight_layout()

plt.savefig(
    FIG / "09_GGNG_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n" + "=" * 75)
print("PRIMARY ADJUSTED MOTIF RESULTS")
print("=" * 75)

columns = [
    "contrast",
    "term",
    "odds_ratio",
    "ci_lower",
    "ci_upper",
    "pvalue",
    "padj"
]

print(
    primary[columns].round(6).to_string(index=False)
)

print("\nGGNG NESTED MODEL COMPARISON")

print(
    ggng[
        ["contrast", "model", "odds_ratio",
         "ci_lower", "ci_upper", "pvalue"]
    ].round(6).to_string(index=False)
)

print("\nADJUSTED INTRONIC ASSOCIATIONS")

print(
    intronic[columns].round(6).to_string(index=False)
)

print("\nMODEL DIAGNOSTICS")
print(diagnostics.round(4).to_string(index=False))

print("\nAdjusted motif modelling completed!")
