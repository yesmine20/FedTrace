"""Fetch the pinned CC0 dataset version used by the RF workflow."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "external" / "Rheumatic and Autoimmune Disease Dataset.xlsx"
FILE_ID = 10900078
EXPECTED_MD5 = "f1b31ff6a3f256cee9d0d9cdf8461af3"
MANIFEST = {
    "title": "Rheumatic and autoimmune diseases dataset",
    "citation": "Abd, D. H.; Mahdi, M. F.; Jahani, A. (2025). Data in Brief, 60, 111623.",
    "dataset_doi": "10.7910/DVN/VM4OR3",
    "article_doi": "10.1016/j.dib.2025.111623",
    "dataverse_version": 3,
    "dataverse_file_id": FILE_ID,
    "filename": TARGET.name,
    "license": "CC0-1.0",
    "md5": EXPECTED_MD5,
    "collection_sources_documented_by_article": [
        "Saint Raphael Hospital", "Al Hawraa Clinical", "Al-Sibtain Medical", "Taqadum"
    ],
    "source_column_in_file": False,
    "federated_client_policy": "three deterministic simulated clients; no source attribution",
}


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        actual = hashlib.md5(TARGET.read_bytes()).hexdigest()
        if actual == EXPECTED_MD5:
            print(f"Dataset déjà présent et vérifié : {TARGET}")
            return
        raise FileExistsError(f"Le fichier existe avec un hash inattendu; aucun écrasement : {TARGET}")
    url = f"https://dataverse.harvard.edu/api/access/datafile/{FILE_ID}?gbrecs=true"
    with urlopen(url, timeout=60) as response:
        content = response.read()
    actual = hashlib.md5(content).hexdigest()
    if actual != EXPECTED_MD5:
        raise ValueError(f"Checksum MD5 invalide : {actual}")
    TARGET.write_bytes(content)
    (TARGET.parent / "dataset_manifest.json").write_text(
        json.dumps(MANIFEST, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Dataset téléchargé et vérifié : {TARGET}")


if __name__ == "__main__":
    main()
