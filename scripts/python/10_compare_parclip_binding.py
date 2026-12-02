from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("results/peaks/parclip")
OUT = Path("results/integration/parclip")
FIG = Path("figures/parclip")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

comparisons = [
    ("B01", "HeLa_Control", "HeLa_NSUN2_KD"),
    ("B02", "K562_Control", "K562_NSUN2_KD"),
    ("B03", "K562_Control", "K562_SRSF2_P95H"),
    ("B04", "K562_NSUN2_KD", "K562_SRSF2_P95H")
]

columns = [
    "chromosome", "start", "end",
    "region_id", "score", "strand"
]


def load_bed(group):

    df = pd.read_csv(
        BASE / f"{group}_consensus.bed",
        sep="\t",
        header=None,
        names=columns
    )

    df["width"] = df.end - df.start

    return df


def compare_intervals(a, b):

    overlap_a = np.zeros(len(a), dtype=np.int64)
    overlap_b = np.zeros(len(b), dtype=np.int64)

    shared = []

    groups_a = a.groupby(
        ["chromosome", "strand"]
    ).groups

    groups_b = b.groupby(
        ["chromosome", "strand"]
    ).groups

    for key in groups_a.keys() & groups_b.keys():

        aa = a.loc[groups_a[key]].sort_values("start")
        bb = b.loc[groups_b[key]].sort_values("start")

        rows_a = list(aa.itertuples())
        rows_b = list(bb.itertuples())

        i, j = 0, 0

        while i < len(rows_a) and j < len(rows_b):

            x = rows_a[i]
            y = rows_b[j]

            start = max(x.start, y.start)
            end = min(x.end, y.end)

            if start < end:

                length = end - start

                overlap_a[x.Index] += length
                overlap_b[y.Index] += length

                shared.append({
                    "chromosome": key[0],
                    "start": start,
                    "end": end,
                    "strand": key[1],
                    "reference_region": x.region_id,
                    "treatment_region": y.region_id,
                    "overlap_nt": length
                })

            if x.end < y.end:
                i += 1
            elif x.end > y.end:
                j += 1
            else:
                i += 1
                j += 1

    return overlap_a, overlap_b, pd.DataFrame(
        shared,
        columns=[
            "chromosome", "start", "end",
            "strand", "reference_region",
            "treatment_region", "overlap_nt"
        ]
    )


summary = []
sensitivity = []

for cid, reference, treatment in comparisons:

    print("\n" + "=" * 70)
    print(cid, reference, "vs", treatment)
    print("=" * 70)

    a = load_bed(reference)
    b = load_bed(treatment)

    overlap_a, overlap_b, shared = compare_intervals(a, b)

    a["overlap_nt"] = overlap_a
    b["overlap_nt"] = overlap_b

    a["overlap_fraction"] = a.overlap_nt / a.width
    b["overlap_fraction"] = b.overlap_nt / b.width

    assert (a.overlap_fraction <= 1).all()
    assert (b.overlap_fraction <= 1).all()

    a["classification"] = np.where(
        a.overlap_nt > 0,
        "Conserved",
        "Reference_only"
    )

    b["classification"] = np.where(
        b.overlap_nt > 0,
        "Conserved",
        "Treatment_only"
    )

    lost = a[a.overlap_nt == 0].copy()
    gained = b[b.overlap_nt == 0].copy()

    conserved_a = a[a.overlap_nt > 0].copy()
    conserved_b = b[b.overlap_nt > 0].copy()

    shared_nt = int(shared.overlap_nt.sum())

    assert shared_nt == int(overlap_a.sum())
    assert shared_nt == int(overlap_b.sum())

    union_nt = int(
        a.width.sum() + b.width.sum() - shared_nt
    )

    result = {
        "comparison": cid,
        "reference": reference,
        "treatment": treatment,
        "reference_regions": len(a),
        "treatment_regions": len(b),
        "conserved_reference": len(conserved_a),
        "conserved_treatment": len(conserved_b),
        "reference_only": len(lost),
        "treatment_only": len(gained),
        "reference_conserved_pct":
            100 * len(conserved_a) / len(a),
        "treatment_conserved_pct":
            100 * len(conserved_b) / len(b),
        "reference_total_nt": int(a.width.sum()),
        "treatment_total_nt": int(b.width.sum()),
        "shared_nt": shared_nt,
        "union_nt": union_nt,
        "nucleotide_jaccard": shared_nt / union_nt
    }

    assert len(conserved_a) + len(lost) == len(a)
    assert len(conserved_b) + len(gained) == len(b)

    summary.append(result)

    for name, df in [
        ("reference_classification", a),
        ("treatment_classification", b),
        ("reference_only", lost),
        ("treatment_only", gained),
        ("conserved_reference", conserved_a),
        ("conserved_treatment", conserved_b),
        ("shared_intervals", shared)
    ]:

        df.to_csv(
            OUT / f"{cid}_{name}.tsv",
            sep="\t",
            index=False
        )

    # Sensitivity to minimum covered fraction.
    for threshold in [0.25, 0.50, 0.75, 1.00]:

        sensitivity.append({
            "comparison": cid,
            "minimum_covered_fraction": threshold,
            "reference_supported": int(
                (a.overlap_fraction >= threshold).sum()
            ),
            "treatment_supported": int(
                (b.overlap_fraction >= threshold).sum()
            ),
            "reference_supported_pct": 100 * (
                a.overlap_fraction >= threshold
            ).mean(),
            "treatment_supported_pct": 100 * (
                b.overlap_fraction >= threshold
            ).mean()
        })

    for key, value in result.items():
        print(f"{key}: {value}")

report = pd.DataFrame(summary)
sensitivity_df = pd.DataFrame(sensitivity)

report.to_csv(
    OUT / "binding_comparison_summary.csv",
    index=False
)

sensitivity_df.to_csv(
    OUT / "overlap_threshold_sensitivity.csv",
    index=False
)

# Figure 1: condition-specific regions
fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(report))
w = 0.35

ax.bar(
    x - w/2,
    report.reference_only,
    width=w,
    label="Reference only",
    color="#C65D5D"
)

ax.bar(
    x + w/2,
    report.treatment_only,
    width=w,
    label="Treatment only",
    color="#9473BF"
)

ax.set_xticks(x, report.comparison)
ax.set_ylabel("Consensus regions")
ax.set_title("Condition-specific SRSF2 binding regions")
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "08_condition_specific_binding.png",
    dpi=300
)
plt.close(fig)

# Figure 2: conserved proportions
fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - w/2,
    report.reference_conserved_pct,
    width=w,
    label="Reference",
    color="#5285BD"
)

ax.bar(
    x + w/2,
    report.treatment_conserved_pct,
    width=w,
    label="Treatment",
    color="#26966C"
)

ax.set_xticks(x, report.comparison)
ax.set_ylim(0, 100)
ax.set_ylabel("Regions with overlap (%)")
ax.set_title("Conservation of SRSF2 binding regions")
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "09_binding_conservation.png",
    dpi=300
)
plt.close(fig)

# Figure 3: nucleotide-level Jaccard similarity
fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    report.comparison,
    report.nucleotide_jaccard,
    color="#5285BD"
)

ax.bar_label(bars, fmt="%.3f")
ax.set_ylim(0, 1.1)
ax.set_ylabel("Nucleotide Jaccard index")
ax.set_title("SRSF2 binding landscape similarity")

fig.tight_layout()
fig.savefig(
    FIG / "10_binding_jaccard.png",
    dpi=300
)
plt.close(fig)

# Figure 4: overlap threshold sensitivity
fig, ax = plt.subplots(figsize=(10, 6))

for cid, sub in sensitivity_df.groupby("comparison"):

    ax.plot(
        sub.minimum_covered_fraction * 100,
        sub.reference_supported_pct,
        marker="o",
        label=cid
    )

ax.set_xlabel("Minimum reference region coverage (%)")
ax.set_ylabel("Supported reference regions (%)")
ax.set_ylim(0, 100)
ax.set_title("Sensitivity to overlap thresholds")
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "11_overlap_sensitivity.png",
    dpi=300
)
plt.close(fig)

print("\n" + "=" * 70)
print("BINDING COMPARISON SUMMARY")
print("=" * 70)

print(report.to_string(index=False))

print("\nOVERLAP THRESHOLD SENSITIVITY")
print(sensitivity_df.to_string(index=False))

print("\nComparative PAR-CLIP analysis completed!")
