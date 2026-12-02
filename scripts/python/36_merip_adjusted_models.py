from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

from statsmodels.stats.multitest import multipletests

BASE = Path(
    "results/integration/merip_parclip/modelling"
)

FIG = Path(
    "figures/merip_parclip/modelling"
)

FIG.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load modelling dataset
# --------------------------------------------------

df = pd.read_csv(
    BASE / "complete_case_model_dataset.tsv.gz",
    sep="\t"
)

assert len(df) == 31263
assert df["region_id"].is_unique
assert set(df["binding_loss"].unique()) == {0, 1}

print("Total regions:", len(df))
print("Unique genes:", df["gene_id"].nunique())
print("Genomic blocks:", df["genomic_block"].nunique())

# --------------------------------------------------
# 2. Define models
# --------------------------------------------------

methods = ["M0", "M1", "M2"]

technical = (
    "log2_width + "
    "log2_input_coverage + "
    "eligible_fraction"
)

biological = (
    technical
    + " + log2_baseline_expression"
    + " + C(transcript_feature, Treatment(reference='CDS'))"
)

models = {
    "Model_1_unadjusted": "",
    "Model_2_technical": technical,
    "Model_3_biological": biological
}

results = []
coefficients = []
diagnostics = []

# --------------------------------------------------
# 3. Model fitting function
# --------------------------------------------------

def fit_model(
    data,
    method,
    model_name,
    adjustment,
    cluster_variable,
    analysis
):

    predictor = f"{method}_weighted_delta"

    formula = f"binding_loss ~ {predictor}"

    if adjustment:
        formula += " + " + adjustment

    print(
        f"\nFitting {analysis}: "
        f"{method} | {model_name}"
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        fit = smf.glm(
            formula=formula,
            data=data,
            family=sm.families.Binomial()
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": data[cluster_variable]
            },
            maxiter=200
        )

    ci = fit.conf_int()

    beta = fit.params[predictor]

    result = {
        "analysis": analysis,
        "method": method,
        "model": model_name,
        "cluster_variable": cluster_variable,
        "regions": int(fit.nobs),
        "clusters": data[cluster_variable].nunique(),
        "binding_loss_regions": int(
            data["binding_loss"].sum()
        ),
        "beta": beta,
        "standard_error": fit.bse[predictor],
        "odds_ratio": np.exp(beta),
        "ci_lower": np.exp(ci.loc[predictor, 0]),
        "ci_upper": np.exp(ci.loc[predictor, 1]),
        "pvalue": fit.pvalues[predictor],
        "AIC": fit.aic,
        "log_likelihood": fit.llf,
        "converged": fit.converged
    }

    results.append(result)

    for term in fit.params.index:

        coefficients.append({
            "analysis": analysis,
            "method": method,
            "model": model_name,
            "term": term,
            "beta": fit.params[term],
            "standard_error": fit.bse[term],
            "odds_ratio": np.exp(fit.params[term]),
            "ci_lower": np.exp(ci.loc[term, 0]),
            "ci_upper": np.exp(ci.loc[term, 1]),
            "pvalue": fit.pvalues[term]
        })

    diagnostics.append({
        "analysis": analysis,
        "method": method,
        "model": model_name,
        "converged": fit.converged,
        "design_rank": np.linalg.matrix_rank(
            fit.model.exog
        ),
        "design_columns": fit.model.exog.shape[1],
        "warnings": " | ".join(
            str(w.message) for w in caught
        )
    })

    print("Converged:", fit.converged)
    print("OR:", round(result["odds_ratio"], 5))
    print(
        "95% CI:",
        round(result["ci_lower"], 5),
        round(result["ci_upper"], 5)
    )
    print("P-value:", result["pvalue"])

# --------------------------------------------------
# 4. Primary analysis: nine models
# --------------------------------------------------

for method in methods:

    for model_name, adjustment in models.items():

        fit_model(
            data=df,
            method=method,
            model_name=model_name,
            adjustment=adjustment,
            cluster_variable="gene_id",
            analysis="Primary_gene_clustered"
        )

# --------------------------------------------------
# 5. Genomic block sensitivity
# --------------------------------------------------

for method in methods:

    fit_model(
        data=df,
        method=method,
        model_name="Model_3_biological",
        adjustment=biological,
        cluster_variable="genomic_block",
        analysis="Sensitivity_block_clustered"
    )

# --------------------------------------------------
# 6. Fully covered region sensitivity
# --------------------------------------------------

full = df[
    df["eligible_overlap_nt"] == df["width"]
].copy()

assert np.allclose(
    full["eligible_fraction"], 1.0
)

print("\nFully covered regions:", len(full))

# Coverage fraction is constant in this subset,
# so remove it from the model.

full_adjustment = (
    "log2_width + "
    "log2_input_coverage + "
    "log2_baseline_expression + "
    "C(transcript_feature, Treatment(reference='CDS'))"
)

for method in methods:

    fit_model(
        data=full,
        method=method,
        model_name="Model_3_biological",
        adjustment=full_adjustment,
        cluster_variable="gene_id",
        analysis="Sensitivity_fully_covered"
    )

# --------------------------------------------------
# 7. Multiple testing correction
# --------------------------------------------------

summary = pd.DataFrame(results)

summary["padj"] = np.nan

# Correct within each analysis family.
for analysis, indices in summary.groupby(
    "analysis"
).groups.items():

    p = summary.loc[indices, "pvalue"]

    assert np.isfinite(p).all()

    summary.loc[indices, "padj"] = multipletests(
        p,
        method="fdr_bh"
    )[1]

summary["significant_FDR"] = (
    summary["padj"] < 0.05
)

coef = pd.DataFrame(coefficients)
diag = pd.DataFrame(diagnostics)

summary.to_csv(
    BASE / "adjusted_model_summary.csv",
    index=False
)

coef.to_csv(
    BASE / "all_model_coefficients.csv",
    index=False
)

diag.to_csv(
    BASE / "model_diagnostics.csv",
    index=False
)

assert len(summary) == 15

# --------------------------------------------------
# 8. Primary forest plot
# --------------------------------------------------

primary = summary[
    summary["analysis"] == "Primary_gene_clustered"
].copy()

fig, ax = plt.subplots(figsize=(10, 7))

colors = {
    "M0": "#4C72B0",
    "M1": "#DD8452",
    "M2": "#55A868"
}

labels = []

for i, (_, row) in enumerate(primary.iterrows()):

    ax.errorbar(
        row["odds_ratio"],
        i,
        xerr=[[
            row["odds_ratio"] - row["ci_lower"]
        ], [
            row["ci_upper"] - row["odds_ratio"]
        ]],
        fmt="o",
        color=colors[row["method"]],
        capsize=4
    )

    labels.append(
        f"{row['method']} | {row['model']}"
    )

ax.axvline(1, color="black", linestyle="--")
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Odds ratio (95% clustered CI)")
ax.set_title(
    "MeRIP enrichment change and SRSF2 binding loss"
)
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIG / "01_adjusted_model_forest.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. Adjustment sensitivity plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for method in methods:

    subset = primary[
        primary["method"] == method
    ]

    ax.plot(
        [1, 2, 3],
        subset["odds_ratio"],
        marker="o",
        linewidth=2,
        color=colors[method],
        label=method
    )

    ax.fill_between(
        [1, 2, 3],
        subset["ci_lower"].to_numpy(),
        subset["ci_upper"].to_numpy(),
        color=colors[method],
        alpha=0.15
    )

ax.axhline(1, color="black", linestyle="--")

ax.set_xticks(
    [1, 2, 3],
    ["Unadjusted", "Technical", "Biological"]
)

ax.set_ylabel("Odds ratio")
ax.set_title("Association across adjustment levels")
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIG / "02_adjustment_sensitivity.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. Sensitivity analysis forest plot
# --------------------------------------------------

sensitivity = summary[
    summary["model"] == "Model_3_biological"
].copy()

fig, ax = plt.subplots(figsize=(11, 7))

labels = []

for i, (_, row) in enumerate(
    sensitivity.iterrows()
):

    ax.errorbar(
        row["odds_ratio"],
        i,
        xerr=[[
            row["odds_ratio"] - row["ci_lower"]
        ], [
            row["ci_upper"] - row["odds_ratio"]
        ]],
        fmt="o",
        color=colors[row["method"]],
        capsize=4
    )

    labels.append(
        f"{row['method']} | {row['analysis']}"
    )

ax.axvline(1, color="black", linestyle="--")
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Odds ratio (95% clustered CI)")
ax.set_title("Robustness of fully adjusted associations")
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIG / "03_model_robustness_forest.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 11. Final reporting
# --------------------------------------------------

print("\n" + "=" * 80)
print("PRIMARY MODEL RESULTS")
print("=" * 80)

columns = [
    "method",
    "model",
    "regions",
    "odds_ratio",
    "ci_lower",
    "ci_upper",
    "pvalue",
    "padj",
    "AIC",
    "converged"
]

print(primary[columns].to_string(index=False))

print("\n" + "=" * 80)
print("FULLY ADJUSTED SENSITIVITY RESULTS")
print("=" * 80)

print(
    sensitivity[[
        "analysis",
        "method",
        "regions",
        "clusters",
        "odds_ratio",
        "ci_lower",
        "ci_upper",
        "padj"
    ]].to_string(index=False)
)

print("\n" + "=" * 80)
print("MODEL DIAGNOSTICS")
print("=" * 80)

print(diag.to_string(index=False))

print("\nConverged models:",
      int(summary["converged"].sum()),
      "/", len(summary))

print(
    "Full-rank models:",
    int((
        diag["design_rank"]
        == diag["design_columns"]
    ).sum()),
    "/", len(diag)
)

print("\nAdjusted modelling completed!")
