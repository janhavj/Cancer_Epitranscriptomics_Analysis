from pathlib import Path

import pandas as pd
import numpy as np
import pyranges as pr
import matplotlib.pyplot as plt
import seaborn as sns

OUT = Path("results/integration/clinical_parclip")
FIG = Path("figures/clinical_parclip")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ============================================================
# 1. Load clinical methylation sites
# ============================================================

sites = pd.read_csv(
    "data/processed/bisulfite/matrices/"
    "site_level_summary.tsv.gz",
    sep="\t"
)

qc = pd.read_csv(
    "results/qc/bisulfite/"
    "genomewide_coordinate_validation.tsv",
    sep="\t"
)

sites = sites.merge(
    qc[["site_id", "reference_match"]],
    on="site_id",
    how="left",
    validate="one_to_one"
)

assert sites["reference_match"].eq(True).all()
assert sites["site_id"].is_unique
assert (sites["end"] - sites["start"] == 1).all()

stats = pd.read_csv(
    "results/differential/bisulfite/site_level/"
    "complete_site_statistics.tsv",
    sep="\t"
)

stat_columns = [
    "site_id",
    "permutation_pvalue",
    "padj",
    "cliffs_delta",
    "loo_direction_stable",
    "exploratory_candidate",
    "candidate_class"
]

sites = sites.merge(
    stats[stat_columns],
    on="site_id",
    how="left",
    validate="one_to_one"
)

sites["exploratory_candidate"] = (
    sites["exploratory_candidate"].eq(True)
)

# ============================================================
# 2. Load K562 PAR-CLIP binding regions
# ============================================================

peaks = pd.read_csv(
    "results/integration/parclip/shared_disruptions/"
    "K562_control_region_classification.tsv",
    sep="\t"
)

assert peaks["region_id"].is_unique
assert (peaks["end"] > peaks["start"]).all()

categories = [
    "Conserved_in_both",
    "NSUN2_specific_loss",
    "P95H_specific_loss",
    "Shared_loss"
]

assert set(peaks["category"]) == set(categories)

print("=" * 70)
print("INPUT DATA")
print("=" * 70)

print("Clinical sites:", len(sites))
print("K562 binding regions:", len(peaks))
print("Complete clinical sites:", sites["reported_all_8"].sum())
print("Exploratory candidates:", sites["exploratory_candidate"].sum())

# ============================================================
# 3. Prepare genomic intervals
# ============================================================

rename = {
    "chromosome": "Chromosome",
    "start": "Start",
    "end": "End",
    "strand": "Strand"
}

site_df = sites.rename(columns=rename).copy()
peak_df = peaks.rename(columns=rename).copy()

for df in [site_df, peak_df]:

    assert df["Strand"].isin(["+", "-"]).all()

    df["Strand"] = pd.Categorical(
        df["Strand"].astype(str),
        categories=["+", "-"]
    )

    df["Start"] = df["Start"].astype(int)
    df["End"] = df["End"].astype(int)

site_gr = pr.PyRanges(site_df)
peak_gr = pr.PyRanges(peak_df)

assert site_gr.stranded
assert peak_gr.stranded

# ============================================================
# 4. Exact same-strand intersection
# ============================================================

hits = site_gr.join(
    peak_gr,
    strandedness="same",
    suffix="_peak"
).df

if not hits.empty:

    hits["overlap_nt"] = (
        np.minimum(hits["End"], hits["End_peak"])
        - np.maximum(hits["Start"], hits["Start_peak"])
    )

    assert hits["overlap_nt"].eq(1).all()

    assert (
        hits["Strand"].astype(str)
        == hits["Strand_peak"].astype(str)
    ).all()

    assert not hits.duplicated(
        ["site_id", "region_id"]
    ).any()

    # Consensus control intervals do not overlap
    # within the same chromosome and strand.

    assert hits["site_id"].is_unique

hits.to_csv(
    OUT / "direct_site_binding_overlaps.tsv",
    sep="\t",
    index=False
)

print("\nDIRECT OVERLAP")
print("Site-region pairs:", len(hits))
print("Unique overlapping sites:", hits["site_id"].nunique())
print("Unique overlapping binding regions:",
      hits["region_id"].nunique())

# ============================================================
# 5. Annotate overlapping binding regions
# ============================================================

features = pd.read_csv(
    "results/integration/annotation/transcript_features/"
    "K562_region_feature_classification.tsv",
    sep="\t"
)

hits = hits.merge(
    features[[
        "region_id",
        "primary_feature",
        "annotation_status"
    ]],
    on="region_id",
    how="left",
    validate="many_to_one"
)

assignments = pd.read_csv(
    "results/integration/annotation/"
    "K562_region_gene_assignments.tsv",
    sep="\t"
)

gene_cols = [
    "region_id",
    "gene_id",
    "gene_name",
    "gene_biotype"
]

annotated_hits = hits.merge(
    assignments[gene_cols].drop_duplicates(),
    on="region_id",
    how="left"
)

annotated_hits.to_csv(
    OUT / "annotated_direct_overlaps.tsv",
    sep="\t",
    index=False
)

# ============================================================
# 6. Build complete clinical integration table
# ============================================================

binding_cols = [
    "site_id",
    "region_id",
    "category",
    "width",
    "primary_feature",
    "annotation_status"
]

integrated = sites.merge(
    hits[binding_cols],
    on="site_id",
    how="left",
    validate="one_to_one"
)

integrated["direct_binding_overlap"] = (
    integrated["region_id"].notna()
)

integrated["binding_category"] = (
    integrated["category"].fillna("No_direct_overlap")
)

integrated.to_csv(
    OUT / "clinical_site_integration.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# ============================================================
# 7. Cohort-specific overlap summaries
# ============================================================

cohorts = {
    "All_validated_sites": pd.Series(
        True, index=integrated.index
    ),
    "At_least_3_per_group":
        integrated["reported_at_least_3_per_group"],
    "Complete_sites":
        integrated["reported_all_8"],
    "Exploratory_candidates":
        integrated["exploratory_candidate"]
}

summary = []
distribution = []

for cohort, mask in cohorts.items():

    sub = integrated.loc[mask].copy()
    total = len(sub)

    overlapping = int(
        sub["direct_binding_overlap"].sum()
    )

    summary.append({
        "cohort": cohort,
        "total_sites": total,
        "overlapping_sites": overlapping,
        "nonoverlapping_sites": total - overlapping,
        "overlap_pct":
            100 * overlapping / total if total else np.nan
    })

    for category in categories + ["No_direct_overlap"]:

        n = int(
            sub["binding_category"].eq(category).sum()
        )

        distribution.append({
            "cohort": cohort,
            "binding_category": category,
            "sites": n,
            "pct_of_all_sites":
                100 * n / total if total else np.nan,
            "pct_of_overlapping_sites":
                100 * n / overlapping
                if overlapping and category != "No_direct_overlap"
                else np.nan
        })

summary = pd.DataFrame(summary)
distribution = pd.DataFrame(distribution)

summary.to_csv(
    OUT / "clinical_overlap_summary.csv",
    index=False
)

distribution.to_csv(
    OUT / "binding_category_distribution.csv",
    index=False
)

# ============================================================
# 8. Binding-category occupancy
# ============================================================

occupancy = []

for category in categories:

    p = peaks.loc[peaks["category"].eq(category)]
    h = hits.loc[hits["category"].eq(category)]

    total_nt = p["width"].sum()

    occupancy.append({
        "binding_category": category,
        "total_regions": len(p),
        "total_binding_nt": total_nt,
        "regions_with_clinical_sites":
            h["region_id"].nunique(),
        "clinical_sites": h["site_id"].nunique(),
        "occupied_region_pct":
            100 * h["region_id"].nunique() / len(p),
        "clinical_sites_per_kb":
            1000 * h["site_id"].nunique() / total_nt
    })

occupancy = pd.DataFrame(occupancy)

occupancy.to_csv(
    OUT / "binding_category_occupancy.csv",
    index=False
)

# ============================================================
# 9. Exploratory clinical candidates
# ============================================================

candidates = integrated.loc[
    integrated["exploratory_candidate"]
].copy()

candidates = candidates.merge(
    assignments[gene_cols].drop_duplicates(),
    on="region_id",
    how="left"
)

candidates.to_csv(
    OUT / "exploratory_candidate_binding_evidence.tsv",
    sep="\t",
    index=False
)

# ============================================================
# 10. Visualisations
# ============================================================

labels = {
    "All_validated_sites": "All validated",
    "At_least_3_per_group": "Recurrent",
    "Complete_sites": "Complete",
    "Exploratory_candidates": "Exploratory"
}

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    summary["cohort"].map(labels),
    summary["overlap_pct"],
    color="#527C9E"
)

for i, row in summary.iterrows():

    ax.text(
        i,
        row["overlap_pct"],
        f'{row["overlapping_sites"]}/{row["total_sites"]}',
        ha="center",
        va="bottom"
    )

ax.set_ylabel("Sites overlapping SRSF2 binding (%)")
ax.set_title("Clinical m5C–SRSF2 direct overlap")
ax.margins(y=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "01_clinical_direct_overlap.png",
    dpi=300
)
plt.close(fig)

# Binding category distribution

plot_df = distribution.pivot(
    index="cohort",
    columns="binding_category",
    values="pct_of_all_sites"
).reindex(list(cohorts))

plot_df = plot_df[
    categories + ["No_direct_overlap"]
]

plot_df.index = plot_df.index.map(labels)

ax = plot_df.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6),
    color=[
        "#4C956C",
        "#E6AB55",
        "#8B79BA",
        "#C44E52",
        "#D3D3D3"
    ]
)

ax.set_ylabel("Clinical sites (%)")
ax.set_xlabel("")
ax.set_title("Clinical sites across SRSF2 binding categories")
ax.tick_params(axis="x", rotation=0)

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()
plt.savefig(
    FIG / "02_clinical_binding_categories.png",
    dpi=300
)
plt.close()

# Length-normalised occupancy

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(
    occupancy["binding_category"],
    occupancy["clinical_sites_per_kb"],
    color="#527C9E"
)

ax.set_xlabel("Overlapping clinical sites per kb")
ax.set_title("Length-normalised clinical site occupancy")

fig.tight_layout()
fig.savefig(
    FIG / "03_binding_category_occupancy.png",
    dpi=300
)
plt.close(fig)

# ============================================================
# 11. Report results
# ============================================================

print("\nCLINICAL COHORT OVERLAP")
print(summary.to_string(index=False))

print("\nBINDING CATEGORY DISTRIBUTION")
print(distribution.to_string(index=False))

print("\nBINDING CATEGORY OCCUPANCY")
print(occupancy.to_string(index=False))

print("\nEXPLORATORY CANDIDATE EVIDENCE")

print(
    candidates[[
        "site_id",
        "delta_methylation",
        "binding_category",
        "region_id",
        "gene_name"
    ]].to_string(index=False)
)

print("\nClinical PAR-CLIP integration completed!")
