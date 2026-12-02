from pathlib import Path
import pandas as pd

base = Path("results/peaks/parclip")
summary = pd.read_csv(base / "consensus_summary.csv")

canonical = {f"chr{i}" for i in range(1, 23)}
canonical.update(["chrX", "chrY"])

results = []

for row in summary.itertuples(index=False):

    path = base / f"{row.group}_consensus.bed"

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=[
            "chromosome", "start", "end",
            "region_id", "score", "strand"
        ]
    )

    width = df["end"] - df["start"]

    checks = {
        "region_count_match":
            len(df) == row.consensus_regions,

        "total_width_match":
            width.sum() == row.total_consensus_nt,

        "median_width_match":
            width.median() == row.median_consensus_width,

        "valid_coordinates":
            bool(((df.start >= 0) & (width > 0)).all()),

        "canonical_chromosomes":
            bool(df.chromosome.isin(canonical).all()),

        "valid_strands":
            bool(df.strand.isin(["+", "-"]).all()),

        "unique_region_ids":
            bool(df.region_id.is_unique),

        "no_duplicate_intervals":
            not df.duplicated(
                ["chromosome", "start", "end", "strand"]
            ).any()
    }

    ordered = df.sort_values(
        ["chromosome", "strand", "start", "end"]
    )

    previous_end = ordered.groupby(
        ["chromosome", "strand"]
    )["end"].transform(
        lambda x: x.cummax().shift()
    )

    checks["no_same_strand_overlaps"] = not (
        ordered.start < previous_end
    ).any()

    print("\n" + "=" * 65)
    print(row.group)
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{name:30s}: {'PASS' if passed else 'FAIL'}")

    results.append({
        "group": row.group,
        "regions": len(df),
        **checks,
        "all_checks_passed": all(checks.values())
    })

report = pd.DataFrame(results)

out = Path("results/qc/parclip")
out.mkdir(parents=True, exist_ok=True)

report.to_csv(
    out / "consensus_validation.csv",
    index=False
)

print("\nCONSENSUS VALIDATION SUMMARY")
print(report[[
    "group", "regions", "all_checks_passed"
]].to_string(index=False))

print("\nTotal regions:", report.regions.sum())

if not report.all_checks_passed.all():
    raise SystemExit("Validation failed.")

print("\nAll structural validation checks passed!")
