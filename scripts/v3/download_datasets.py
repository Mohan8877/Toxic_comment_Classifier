"""Reproducible dataset acquisition script for CLASSiFY v3.0.

Downloads open-licensed multilingual and Indian-language comment toxicity datasets
into data/v3/raw/ (never touching data/processed/) and writes data/v3/raw/manifest.json
with exact SHA-256 checksums, licenses, file sizes, and row counts.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "v3" / "raw"

SOURCES = [
    {
        "name": "textdetox_multilingual",
        "repo_id": "textdetox/multilingual_toxicity_dataset",
        "url": "https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset",
        "license": "openrail++",
        "extensions": (".parquet",),
    },
    {
        "name": "offenseval_dravidian",
        "repo_id": "community-datasets/offenseval_dravidian",
        "url": "https://huggingface.co/datasets/community-datasets/offenseval_dravidian",
        "license": "cc-by-4.0",
        "extensions": (".parquet",),
    },
    {
        "name": "telugu_hatespeech",
        "repo_id": "mounikaiiith/Telugu-Hatespeech",
        "url": "https://huggingface.co/datasets/mounikaiiith/Telugu-Hatespeech",
        "license": "cc-by-4.0",
        "extensions": (".parquet", ".csv", ".tsv", ".json"),
    },
    {
        "name": "bengali_hatespeech",
        "repo_id": "Yanjo/bengali-hate-speech-dataset",
        "url": "https://huggingface.co/datasets/Yanjo/bengali-hate-speech-dataset",
        "license": "apache-2.0",
        "extensions": (".parquet", ".csv", ".tsv"),
    },
    {
        "name": "urdu_hatespeech",
        "repo_id": "Adnan855570/Urdu_Hate_Speech",
        "url": "https://huggingface.co/datasets/Adnan855570/Urdu_Hate_Speech",
        "license": "mit",
        "extensions": (".parquet", ".csv", ".tsv"),
    },
    {
        "name": "roman_urdu_hatespeech",
        "repo_id": "community-datasets/roman_urdu_hate_speech",
        "url": "https://huggingface.co/datasets/community-datasets/roman_urdu_hate_speech",
        "license": "mit",
        "extensions": (".parquet", ".csv"),
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_rows(path: Path) -> tuple[int, list[str]]:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif path.suffix == ".json":
        df = pd.read_json(path)
    else:
        return 0, []
    return len(df), list(df.columns)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    manifest: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": [],
    }

    for src in SOURCES:
        src_dir = RAW_DIR / src["name"]
        src_dir.mkdir(parents=True, exist_ok=True)
        files_meta = []
        try:
            repo_files = api.list_repo_files(src["repo_id"], repo_type="dataset")
            target_files = [f for f in repo_files if f.endswith(src["extensions"])]
            for rel_f in target_files:
                dest = src_dir / rel_f
                if not (dest.exists() and dest.stat().st_size > 0):
                    cached_path = Path(
                        hf_hub_download(repo_id=src["repo_id"], filename=rel_f, repo_type="dataset")
                    )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cached_path, dest)
                rows, cols = _count_rows(dest)
                files_meta.append(
                    {
                        "relative_path": str(dest.relative_to(ROOT)),
                        "size_bytes": dest.stat().st_size,
                        "sha256": _sha256(dest),
                        "rows": rows,
                        "columns": cols,
                    }
                )
        except Exception as exc:
            manifest["sources"].append(
                {
                    "name": src["name"],
                    "repo_id": src["repo_id"],
                    "url": src["url"],
                    "license": src["license"],
                    "status": f"error: {type(exc).__name__}: {exc}",
                    "files": files_meta,
                }
            )
            continue

        manifest["sources"].append(
            {
                "name": src["name"],
                "repo_id": src["repo_id"],
                "url": src["url"],
                "license": src["license"],
                "status": "downloaded",
                "total_rows": sum(f["rows"] for f in files_meta),
                "files": files_meta,
            }
        )

    manifest_path = RAW_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for s in manifest["sources"]:
        print(f"{s['name']:28s} status={s['status']} rows={s.get('total_rows', 0)} files={len(s['files'])}")


if __name__ == "__main__":
    main()
