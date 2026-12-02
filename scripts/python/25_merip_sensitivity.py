from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("data/processed/merip")
NORM = Path("results/integration/merip/normalisation")
OUT = Path("results/integration/merip/sensitivity")
FIG = Path("figures/merip/sensitivity")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MATRIX = DATA / "merip_200nt_coverage_matrix.tsv.gz"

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

lookup = {
    (r.condition, r.fraction, int(r.replicate)):
        r.sample_id
    for r in metadata.itertuples(index=False)
}

factor_lookup = {
    method: factors.loc[
        factors["method"] == method
    ].set_index("sample_id")["size_factor"].to_dict()
    for method in methods
}

input_samples = metadata.loc[
    metadata["fraction"] == "Input",
    "sample_id"
].tolist()

samples = metadata["sample_id"].tolist()

assert len(lookup) == 8

# --------------------------------------------------
# 1. Define baseline and sensitivity scenarios
# --------------------------------------------------

baseline = {
    "min_input": 1.0,
    "pseudocount": 0.1,
    "min_enrichment": 1.0,
    "min_change": 1.0
}

scenarios = [{
    "scenario": "baseline",
    "parameter": "baseline",
    "value": np.nan,
    **baseline
}]

parameter_grid = {
    "min_input": [0.5, 1, 2, 5],
    "pseudocount": [0.01, 0.1, 0.5, 1],
    "min_enrichment": [0.5, 1, 1.5],
    "min_change": [0.5, 1, 1.5, 2]
}

for parameter, values in parameter_grid.items():

    for value in values:

        if value == baseline[parameter]:
            continue

        config = baseline.copy()
        config[parameter] = value

        scenarios.append({
            "scenario": f"{parameter}_{value}",
            "parameter": parameter,
            "value": value,
            **config
        })

print("Sensitivity scenarios:", len(scenarios))

# --------------------------------------------------
# 2. Load potentially eligible windows
# --------------------------------------------------

records = []
total_windows = 0

coordinates = [
    "chromosome", "start", "end", "width"
]

for chunk in pd.read_csv(
    MATRIX,
    sep="\t",
    chunksize=250000
):

    total_windows += len(chunk)

    keep = (
        chunk[input_samples] >= 0.5
    ).all(axis=1)

    records.append(
        chunk.loc[
            keep,
            coordinates + samples
        ].copy()
    )

frame = pd.concat(
    records,
    ignore_index=True
)

assert not frame.duplicated(
    ["chromosome", "start", "end"]
).any()

coverage = frame[samples].to_numpy(dtype=float)

assert np.isfinite(coverage).all()
assert (coverage >= 0).all()

print("Total windows:", total_windows)
print("Potentially eligible:", len(frame))

minimum_input = frame[input_samples].min(
    axis=1
).to_numpy()

# --------------------------------------------------
# 3. Calculate enrichment
# --------------------------------------------------

def calculate(method, pseudocount):

    sf = factor_lookup[method]

    values = {}

    for condition in ["Control", "NSUN2_KD"]:

        for replicate in [1, 2]:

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

            values[(condition, replicate)] = np.log2(
                (ip + pseudocount)
                / (inp + pseudocount)
            )

    c1 = values[("Control", 1)]
    c2 = values[("Control", 2)]
    k1 = values[("NSUN2_KD", 1)]
    k2 = values[("NSUN2_KD", 2)]

    return {
        "control_min": np.minimum(c1, c2),
        "control_max": np.maximum(c1, c2),
        "kd_min": np.minimum(k1, k2),
        "kd_max": np.maximum(k1, k2),
        "delta": (k1 + k2 - c1 - c2) / 2
    }

# Cache enrichment calculations
# for each method and pseudocount.

cache = {}

for pseudocount in parameter_grid["pseudocount"]:

    for method in methods:

        cache[(method, pseudocount)] = calculate(
            method,
            pseudocount
        )

# --------------------------------------------------
# 4. Evaluate scenarios
# --------------------------------------------------

summary_records = []
candidate_sets = {}

for scenario in scenarios:

    name = scenario["scenario"]

    eligible = (
        minimum_input >= scenario["min_input"]
    )

    losses = {}
    gains = {}

    for method in methods:

        x = cache[
            (method, scenario["pseudocount"])
        ]

        loss = (
            eligible
            & (
                x["control_min"]
                >= scenario["min_enrichment"]
            )
            & (
                x["kd_max"]
                < x["control_min"]
            )
            & (
                x["delta"]
                <= -scenario["min_change"]
            )
        )

        gain = (
            eligible
            & (
                x["kd_min"]
                >= scenario["min_enrichment"]
            )
            & (
                x["kd_min"]
                > x["control_max"]
            )
            & (
                x["delta"]
                >= scenario["min_change"]
            )
        )

        prefix = method.split("_")[0]

        losses[prefix] = loss
        gains[prefix] = gain

        assert not np.any(loss & gain)

    tier1_loss = (
        losses["M0"]
        & losses["M1"]
        & losses["M2"]
    )

    tier1_gain = (
        gains["M0"]
        & gains["M1"]
        & gains["M2"]
    )

    tier2_loss = (
        losses["M1"]
        & losses["M2"]
    )

    tier2_gain = (
        gains["M1"]
        & gains["M2"]
    )

    candidate_sets[name] = {
        "tier1_loss": tier1_loss,
        "tier1_gain": tier1_gain,
        "tier2_loss": tier2_loss,
        "tier2_gain": tier2_gain
    }

    summary_records.append({
        **scenario,
        "eligible_windows": int(eligible.sum()),
        "M0_loss": int(losses["M0"].sum()),
        "M1_loss": int(losses["M1"].sum()),
        "M2_loss": int(losses["M2"].sum()),
        "M0_gain": int(gains["M0"].sum()),
        "M1_gain": int(gains["M1"].sum()),
        "M2_gain": int(gains["M2"].sum()),
        "tier1_loss": int(tier1_loss.sum()),
        "tier1_gain": int(tier1_gain.sum()),
        "tier2_loss": int(tier2_loss.sum()),
        "tier2_gain": int(tier2_gain.sum())
    })

    print(
        f"{name}: "
        f"Tier 1 loss={tier1_loss.sum():,}; "
        f"Tier 2 loss={tier2_loss.sum():,}"
    )

summary = pd.DataFrame(summary_records)

# --------------------------------------------------
# 5. Validate against Step 31
# --------------------------------------------------

base = summary.loc[
    summary["scenario"] == "baseline"
].iloc[0]

expected = {
    "eligible_windows": 327453,
    "M0_loss": 29,
    "M1_loss": 220,
    "M2_loss": 200,
    "M0_gain": 1726,
    "M1_gain": 174,
    "M2_gain": 230,
    "tier1_loss": 13,
    "tier1_gain": 170,
    "tier2_loss": 189,
    "tier2_gain": 170
}

for key, value in expected.items():

    assert int(base[key]) == value, (
        key, base[key], value
    )

print("\nBaseline reproduction: PASSED")

summary.to_csv(
    OUT / "threshold_sensitivity_summary.csv",
    index=False
)

# --------------------------------------------------
# 6. Candidate stability relative to baseline
# --------------------------------------------------

stability = []

for scenario in scenarios:

    name = scenario["scenario"]

    for candidate_type, mask in (
        candidate_sets[name].items()
    ):

        baseline_mask = candidate_sets[
            "baseline"
        ][candidate_type]

        shared = int(
            (mask & baseline_mask).sum()
        )

        union = int(
            (mask | baseline_mask).sum()
        )

        baseline_n = int(baseline_mask.sum())

        stability.append({
            "scenario": name,
            "parameter": scenario["parameter"],
            "value": scenario["value"],
            "candidate_type": candidate_type,
            "baseline_candidates": baseline_n,
            "scenario_candidates": int(mask.sum()),
            "shared_candidates": shared,
            "baseline_retention_pct":
                100 * shared / baseline_n
                if baseline_n else np.nan,
            "jaccard":
                shared / union
                if union else np.nan
        })

stability = pd.DataFrame(stability)

stability.to_csv(
    OUT / "candidate_stability.csv",
    index=False
)

# --------------------------------------------------
# 7. Export baseline candidate confidence tiers
# --------------------------------------------------

for direction in ["loss", "gain"]:

    tier1 = candidate_sets["baseline"][
        f"tier1_{direction}"
    ]

    tier2 = candidate_sets["baseline"][
        f"tier2_{direction}"
    ]

    assert np.all(~tier1 | tier2)

    selected = frame.loc[
        tier2,
        coordinates
    ].copy()

    selected["confidence_tier"] = np.where(
        tier1[tier2],
        "Tier_1_all_methods",
        "Tier_2_adjusted_methods"
    )

    for method in methods:

        prefix = method.split("_")[0]

        selected[f"{prefix}_delta"] = cache[
            (method, 0.1)
        ]["delta"][tier2]

    selected["minimum_original_input"] = (
        minimum_input[tier2]
    )

    # Stability across pseudocount choices only.

    pseudocount_scenarios = [
        s["scenario"]
        for s in scenarios
        if s["parameter"] in [
            "baseline", "pseudocount"
        ]
    ]

    support = np.zeros(len(frame), dtype=int)

    for name in pseudocount_scenarios:

        support += candidate_sets[name][
            f"tier2_{direction}"
        ].astype(int)

    selected["pseudocount_support"] = (
        support[tier2]
    )

    selected["pseudocount_scenarios"] = len(
        pseudocount_scenarios
    )

    selected = selected.sort_values(
        "M2_delta",
        ascending=(direction == "loss")
    )

    selected["region_id"] = [
        f"MeRIP_{direction}_{i+1:05d}"
        for i in range(len(selected))
    ]

    selected.to_csv(
        OUT / f"prioritised_{direction}_candidates.tsv",
        sep="\t",
        index=False
    )

    selected[
        ["chromosome", "start", "end", "region_id"]
    ].to_csv(
        OUT / f"prioritised_{direction}_candidates.bed",
        sep="\t",
        index=False,
        header=False
    )

# --------------------------------------------------
# 8. Sensitivity figures
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for ax, parameter in zip(
    axes.flat,
    parameter_grid
):

    subset = summary.loc[
        summary["parameter"] == parameter
    ].copy()

    baseline_row = summary.loc[
        summary["scenario"] == "baseline"
    ].copy()

    baseline_row["value"] = baseline[parameter]

    subset = pd.concat(
        [subset, baseline_row],
        ignore_index=True
    ).sort_values("value")

    for column, label in [
        ("tier1_loss", "Tier 1 loss"),
        ("tier2_loss", "Tier 2 loss"),
        ("tier1_gain", "Tier 1 gain"),
        ("tier2_gain", "Tier 2 gain")
    ]:

        ax.plot(
            subset["value"],
            subset[column],
            marker="o",
            label=label
        )

    ax.axvline(
        baseline[parameter],
        color="grey",
        linestyle="--"
    )

    if parameter == "pseudocount":
        ax.set_xscale("log")

    ax.set_xlabel(parameter)
    ax.set_ylabel("Candidate windows")
    ax.set_title(parameter.replace("_", " ").title())
    ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    FIG / "01_threshold_sensitivity.png",
    dpi=300
)

plt.close(fig)

heatmap = stability.pivot(
    index="scenario",
    columns="candidate_type",
    values="baseline_retention_pct"
)

fig, ax = plt.subplots(figsize=(9, 9))

sns.heatmap(
    heatmap,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    ax=ax
)

ax.set_title("Baseline candidate retention (%)")

fig.tight_layout()

fig.savefig(
    FIG / "02_candidate_retention.png",
    dpi=300
)

plt.close(fig)

# --------------------------------------------------
# 9. Final report
# --------------------------------------------------

print("\n" + "=" * 75)
print("THRESHOLD SENSITIVITY SUMMARY")
print("=" * 75)

print(
    summary.round(4).to_string(index=False)
)

print("\nCANDIDATE STABILITY")

print(
    stability.round(4).to_string(index=False)
)

for direction in ["loss", "gain"]:

    candidates = pd.read_csv(
        OUT / f"prioritised_{direction}_candidates.tsv",
        sep="\t"
    )

    print(f"\n{direction.upper()} CONFIDENCE TIERS")

    print(
        candidates["confidence_tier"].value_counts()
    )

    print("\nPseudocount support")

    print(
        candidates["pseudocount_support"]
        .value_counts()
        .sort_index()
    )

print("\nSensitivity analysis completed!")
