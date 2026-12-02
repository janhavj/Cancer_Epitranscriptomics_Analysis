from pathlib import Path
import pandas as pd

RAW = Path("data/raw/GSE207643")
BASE = Path("results/peaks/parclip")
OUT = Path("results/qc/parclip")

OUT.mkdir(parents=True, exist_ok=True)

canonical = {f"chr{i}" for i in range(1, 23)}
canonical.update(["chrX", "chrY"])

groups = {
    "HeLa_Control": ("GSM6304265", "GSM6304266"),
    "HeLa_NSUN2_KD": ("GSM6304267", "GSM6304268"),
    "K562_Control": ("GSM6304269", "GSM6304270"),
    "K562_NSUN2_KD": ("GSM6304271", "GSM6304272"),
    "K562_SRSF2_P95H": ("GSM6304273", "GSM6304274")
}


def merge_intervals(intervals):

    merged = []

    for start, end in sorted(intervals):

        if not merged or start > merged[-1][1]:
            merged.append([start, end])

        else:
            merged[-1][1] = max(
                merged[-1][1], end
            )

    return merged


def load_clusters(sample_id):

    files = list(
        RAW.glob(f"{sample_id}*clusters.txt.gz")
    )

    assert len(files) == 1, sample_id

    df = pd.read_csv(
        files[0],
        usecols=[
            "Chromosome",
            "ClusterStart",
            "ClusterEnd",
            "Strand"
        ]
    )

    df = df[
        df["Chromosome"].isin(canonical)
    ].copy()

    assert (df.ClusterStart >= 1).all()
    assert (df.ClusterEnd >= df.ClusterStart).all()
    assert df.Strand.isin(["+", "-"]).all()

    # Convert 1-based inclusive to BED coordinates.
    df["start"] = df["ClusterStart"] - 1
    df["end"] = df["ClusterEnd"]

    result = {}

    for key, sub in df.groupby(
        ["Chromosome", "Strand"]
    ):

        intervals = list(
            zip(sub.start, sub.end)
        )

        result[key] = merge_intervals(intervals)

    return result


def intersect_intervals(a, b):

    i, j = 0, 0
    intersections = []

    while i < len(a) and j < len(b):

        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])

        if start < end:
            intersections.append((start, end))

        if a[i][1] < b[j][1]:
            i += 1

        elif a[i][1] > b[j][1]:
            j += 1

        else:
            i += 1
            j += 1

    return merge_intervals(intersections)


results = []

for group, ids in groups.items():

    print("\n" + "=" * 65)
    print(group)
    print("=" * 65)

    r1 = load_clusters(ids[0])
    r2 = load_clusters(ids[1])

    python_regions = set()

    for chrom, strand in r1.keys() & r2.keys():

        key = (chrom, strand)

        intervals = intersect_intervals(
            r1[key],
            r2[key]
        )

        for start, end in intervals:

            python_regions.add(
                (chrom, start, end, strand)
            )

    bed = pd.read_csv(
        BASE / f"{group}_consensus.bed",
        sep="\t",
        header=None,
        names=[
            "chromosome", "start", "end",
            "region_id", "score", "strand"
        ]
    )

    r_regions = set(
        bed[
            ["chromosome", "start", "end", "strand"]
        ].itertuples(index=False, name=None)
    )

    common = python_regions & r_regions
    python_only = python_regions - r_regions
    r_only = r_regions - python_regions

    union = python_regions | r_regions

    jaccard = (
        len(common) / len(union)
        if union else 1.0
    )

    result = {
        "group": group,
        "R_regions": len(r_regions),
        "Python_regions": len(python_regions),
        "exact_matches": len(common),
        "Python_only": len(python_only),
        "R_only": len(r_only),
        "jaccard_index": jaccard,
        "exact_agreement": python_regions == r_regions
    }

    results.append(result)

    for key, value in result.items():
        print(f"{key}: {value}")

    for label, regions in [
        ("Python_only", python_only),
        ("R_only", r_only)
    ]:

        if regions:

            pd.DataFrame(
                sorted(regions),
                columns=[
                    "chromosome",
                    "start",
                    "end",
                    "strand"
                ]
            ).to_csv(
                OUT / f"{group}_{label}.tsv",
                sep="\t",
                index=False
            )

report = pd.DataFrame(results)

report.to_csv(
    OUT / "independent_consensus_validation.csv",
    index=False
)

print("\n" + "=" * 65)
print("INDEPENDENT CONSENSUS VALIDATION")
print("=" * 65)

print(report.to_string(index=False))

print("\nTotal R regions:", report.R_regions.sum())
print("Total Python regions:", report.Python_regions.sum())
print("Total exact matches:", report.exact_matches.sum())

if not report.exact_agreement.all():
    raise SystemExit("Consensus discrepancies detected.")

print("\nAll five consensus sets independently reproduced!")
