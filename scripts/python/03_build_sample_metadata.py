from pathlib import Path
import pandas as pd
import re

RAW = Path("data/raw/GSE207643")
OUT = Path("data/processed/rnaseq")

condition_map = {
    "siCtrl": "Control",
    "Ctrl": "Control",
    "siNSUN2": "NSUN2_KD",
    "shNSUN2": "NSUN2_KD",
    "siSRSF2": "SRSF2_KD",
    "SRSF2P95H": "SRSF2_P95H"
}

records = []

for path in sorted(RAW.glob("*htseqcount.tsv.gz")):

    match = re.fullmatch(
        r"(GSM\d+)_RNAseq_(HeLa|K562)_(.+)_rep(\d+)_htseqcount.tsv.gz",
        path.name
    )

    assert match, f"Unexpected filename: {path.name}"

    sample_id, cell_line, treatment, replicate = match.groups()

    records.append({
        "sample_id": sample_id,
        "cell_line": cell_line,
        "original_treatment": treatment,
        "condition": condition_map[treatment],
        "replicate": int(replicate),
        "group": f"{cell_line}_{condition_map[treatment]}"
    })

metadata = pd.DataFrame(records)

matrix = pd.read_csv(
    OUT / "gene_count_matrix.tsv",
    sep="\t",
    index_col=0
)

assert len(metadata) == 12
assert metadata["sample_id"].is_unique

metadata = (
    metadata.set_index("sample_id")
    .loc[matrix.columns]
    .reset_index()
    .rename(columns={"index": "sample_id"})
)

assert metadata["sample_id"].tolist() == matrix.columns.tolist()

group_sizes = metadata.groupby(
    ["cell_line", "condition"]
).size()

assert len(group_sizes) == 6
assert (group_sizes == 2).all()

metadata.to_csv(
    OUT / "sample_metadata.tsv",
    sep="\t",
    index=False
)

print("=" * 75)
print("RNA-SEQ SAMPLE ANNOTATION")
print("=" * 75)

print(metadata.to_string(index=False))

print("\nEXPERIMENTAL GROUPS")
print(group_sizes.to_string())

print("\nTotal samples:", len(metadata))
print("Experimental groups:", len(group_sizes))
print("Replicates per group: 2")
print("Count matrix alignment: PASSED")

print("\nSample metadata saved successfully!")
