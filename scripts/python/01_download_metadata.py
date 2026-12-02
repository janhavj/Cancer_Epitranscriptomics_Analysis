from pathlib import Path
import GEOparse
import pandas as pd

ACCESSION = "GSE207643"

ROOT = Path(__file__).resolve().parents[2]
METADATA_DIR = ROOT / "data" / "metadata"
METADATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("GEO METADATA RETRIEVAL")
print("=" * 70)

# Download GEO series metadata
gse = GEOparse.get_GEO(
    geo=ACCESSION,
    destdir=str(METADATA_DIR),
    silent=True
)

print("\nDataset:", ACCESSION)
print("Title:", gse.metadata.get("title", ["NA"])[0])
print("Total samples:", len(gse.gsms))

# Extract sample-level metadata
records = []

for gsm_id, gsm in gse.gsms.items():

    meta = gsm.metadata

    record = {
        "sample_id": gsm_id,
        "title": "; ".join(meta.get("title", [])),
        "source": "; ".join(meta.get("source_name_ch1", [])),
        "organism": "; ".join(meta.get("organism_ch1", [])),
        "characteristics": "; ".join(
            meta.get("characteristics_ch1", [])
        ),
        "library_strategy": "; ".join(
            meta.get("library_strategy", [])
        ),
        "library_source": "; ".join(
            meta.get("library_source", [])
        ),
        "library_selection": "; ".join(
            meta.get("library_selection", [])
        ),
        "platform": "; ".join(meta.get("platform_id", [])),
        "supplementary_files": "; ".join(
            meta.get("supplementary_file", [])
        )
    }

    records.append(record)

samples = pd.DataFrame(records)

output = METADATA_DIR / f"{ACCESSION}_samples.csv"
samples.to_csv(output, index=False)

print("\n" + "=" * 70)
print("SAMPLE OVERVIEW")
print("=" * 70)

print(
    samples[
        ["sample_id", "title", "library_strategy"]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("LIBRARY STRATEGY DISTRIBUTION")
print("=" * 70)

print(samples["library_strategy"].value_counts())

# Extract series-level supplementary files
supplementary = gse.metadata.get("supplementary_file", [])

pd.DataFrame({
    "file_url": supplementary
}).to_csv(
    METADATA_DIR / f"{ACCESSION}_supplementary_files.csv",
    index=False
)

print("\n" + "=" * 70)
print("SUPPLEMENTARY FILES")
print("=" * 70)

for url in supplementary:
    print(url)

print("\nMetadata saved to:", output)
print("Metadata retrieval completed successfully!")
