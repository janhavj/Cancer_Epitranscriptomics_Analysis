from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

BASE = Path("results/integration/parclip")
OUT = BASE / "shared_disruptions"
FIG = Path("figures/parclip")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

nsun2 = pd.read_csv(
    BASE / "B02_reference_classification.tsv",
    sep="\t"
)

p95h = pd.read_csv(
    BASE / "B03_reference_classification.tsv",
    sep="\t"
)

assert nsun2.region_id.is_unique
assert p95h.region_id.is_unique

assert set(nsun2.region_id) == set(p95h.region_id)

coords = [
    "region_id", "chromosome",
    "start", "end", "strand", "width"
]

merged = nsun2[
    coords + ["overlap_fraction"]
].merge(
    p95h[coords + ["overlap_fraction"]],
    on=coords,
    suffixes=("_NSUN2", "_P95H"),
    validate="one_to_one"
)

assert len(merged) == 110007

merged["NSUN2_loss"] = (
    merged.overlap_fraction_NSUN2 == 0
)

merged["P95H_loss"] = (
    merged.overlap_fraction_P95H == 0
)

a = merged.NSUN2_loss
b = merged.P95H_loss

merged["category"] = np.select(
    [
        a & b,
        a & ~b,
        ~a & b
    ],
    [
        "Shared_loss",
        "NSUN2_specific_loss",
        "P95H_specific_loss"
    ],
    default="Conserved_in_both"
)

categories = [
    "Shared_loss",
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Conserved_in_both"
]

counts = (
    merged.category.value_counts()
    .reindex(categories, fill_value=0)
)

summary = counts.rename_axis(
    "category"
).reset_index(name="regions")

summary["percentage"] = (
    100 * summary.regions / len(merged)
)

shared = int((a & b).sum())
nsun2_only = int((a & ~b).sum())
p95h_only = int((~a & b).sum())
conserved = int((~a & ~b).sum())

assert shared + nsun2_only == 35281
assert shared + p95h_only == 40566

assert (
    shared + nsun2_only +
    p95h_only + conserved
) == len(merged)

expected = a.sum() * b.sum() / len(merged)

odds_ratio, pvalue = fisher_exact(
    [
        [shared, nsun2_only],
        [p95h_only, conserved]
    ],
    alternative="greater"
)

metrics = {
    "total_control_regions": len(merged),
    "NSUN2_candidate_losses": int(a.sum()),
    "P95H_candidate_losses": int(b.sum()),
    "shared_losses": shared,
    "NSUN2_specific_losses": nsun2_only,
    "P95H_specific_losses": p95h_only,
    "conserved_in_both": conserved,
    "expected_shared_under_independence": expected,
    "observed_expected_ratio": shared / expected,
    "loss_jaccard": shared / int((a | b).sum()),
    "shared_pct_of_NSUN2_losses":
        100 * shared / a.sum(),
    "shared_pct_of_P95H_losses":
        100 * shared / b.sum(),
    "fisher_odds_ratio": odds_ratio,
    "fisher_nominal_pvalue": pvalue
}

merged.to_csv(
    OUT / "K562_control_region_classification.tsv",
    sep="\t",
    index=False
)

summary.to_csv(
    OUT / "shared_disruption_summary.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    OUT / "shared_loss_statistics.csv",
    index=False
)

# Export each binding category.
for category in categories:

    sub = merged[
        merged.category == category
    ].copy()

    sub.to_csv(
        OUT / f"{category}.tsv",
        sep="\t",
        index=False
    )

    bed = sub[
        ["chromosome", "start", "end", "region_id"]
    ].copy()

    bed["score"] = 0
    bed["strand"] = sub.strand

    bed.to_csv(
        OUT / f"{category}.bed",
        sep="\t",
        header=False,
        index=False
    )

# Sensitivity analysis using directional coverage.
sensitivity = []

for threshold in [0.25, 0.50, 0.75, 1.00]:

    aa = merged.overlap_fraction_NSUN2 < threshold
    bb = merged.overlap_fraction_P95H < threshold

    sensitivity.append({
        "minimum_required_coverage": threshold,
        "NSUN2_below_threshold": int(aa.sum()),
        "P95H_below_threshold": int(bb.sum()),
        "shared_below_threshold": int((aa & bb).sum()),
        "both_above_or_equal_threshold":
            int((~aa & ~bb).sum()),
        "jaccard_below_threshold":
            (aa & bb).sum() / (aa | bb).sum()
    })

sensitivity = pd.DataFrame(sensitivity)

sensitivity.to_csv(
    OUT / "shared_disruption_sensitivity.csv",
    index=False
)

# Figure 1: classification.
fig, ax = plt.subplots(figsize=(11, 6))

labels = [
    "Shared loss",
    "NSUN2-specific loss",
    "P95H-specific loss",
    "Conserved in both"
]

bars = ax.bar(
    labels,
    summary.regions,
    color=[
        "#C65D5D",
        "#5285BD",
        "#9473BF",
        "#26966C"
    ]
)

ax.bar_label(
    bars,
    labels=[f"{n:,}" for n in summary.regions],
    padding=4
)

ax.set_ylim(0, summary.regions.max() * 1.2)
ax.set_ylabel("K562 control regions")
ax.set_title("Shared and perturbation-specific SRSF2 binding losses")

plt.xticks(rotation=20, ha="right")

fig.tight_layout()
fig.savefig(
    FIG / "12_shared_binding_disruptions.png",
    dpi=300
)
plt.close(fig)

# Figure 2: observed versus expected overlap.
fig, ax = plt.subplots(figsize=(7, 6))

bars = ax.bar(
    ["Expected under independence", "Observed"],
    [expected, shared],
    color=["#A0A0A0", "#C65D5D"]
)

ax.bar_label(
    bars,
    labels=[f"{expected:,.0f}", f"{shared:,}"],
    padding=4
)

ax.set_ylim(0, max(expected, shared) * 1.2)
ax.set_ylabel("Shared candidate loss regions")
ax.set_title("Observed versus independence-model overlap")

fig.tight_layout()
fig.savefig(
    FIG / "13_observed_expected_shared_losses.png",
    dpi=300
)
plt.close(fig)

print("\n" + "=" * 70)
print("SHARED BINDING DISRUPTION SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nSHARED LOSS STATISTICS")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nTHRESHOLD SENSITIVITY")
print(sensitivity.to_string(index=False))

print("\nShared binding disruption analysis completed!")
