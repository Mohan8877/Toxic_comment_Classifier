"""Build a self-contained Kaggle upload package for CLASSiFY v3.0 training."""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "v3" / "processed"
PACKAGE_DIR = ROOT / "data" / "v3" / "kaggle_upload_package"

FORBIDDEN_NAMES = {"test.parquet", ".env", ".git", "exp_v1_tuned", "exp_v1_tuned.tar.gz"}

REQUIREMENTS_KAGGLE = """\
transformers==4.47.1
pyarrow>=14.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
safetensors>=0.4.0
sentencepiece>=0.1.99
numpy>=1.24.0
"""

DATASET_LICENSES_MD = """\
# CLASSiFY v3.0 Multilingual Dataset Provenance & Licenses

This Kaggle training package contains **only** the `train.parquet` and `validation.parquet` splits
for CLASSiFY v3.0 multilingual toxicity classification. The held-out `test.parquet` split is excluded.

## Included Sources

1. **Jigsaw Toxic Comment Classification** (`jigsaw_toxic_comment`)
   - Labels: Direct 6-label multi-label annotations (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`).
   - License: CC0 / Kaggle Jigsaw competition dataset terms (non-commercial research / competition evaluation).

2. **TextDetox Multilingual** (`textdetox_multilingual`)
   - Labels: `toxic` (`mask_toxic=1`), remaining 5 labels masked (`0`).
   - License: Open research dataset (check upstream TextDetox / CLEF-2024 license terms).

3. **Dravidian OffensEval** (`offenseval_dravidian`: Tamil, Malayalam, Kannada)
   - Labels: `0` (`Not_offensive`) -> `toxic=0`; `1..4` (`Offensive_*`) -> `toxic=1`; `5` (`not-*`) excluded. Remaining 5 labels masked (`0`).
   - License: CC BY 4.0 / DravidianLangTech research terms.

4. **Telugu Hate Speech** (`telugu_hatespeech`)
   - Labels: Proxy `toxic` label (`mask_toxic=1`); remaining 5 labels (including `identity_hate`) masked (`0`).
   - License: Academic / open research release.

5. **Bengali Hate Speech** (`bengali_hatespeech`)
   - Labels: Proxy `toxic` label (`mask_toxic=1`); remaining 5 labels (including `identity_hate`) masked (`0`).
   - License: Academic / open research release.

6. **Roman Urdu Hate Speech** (`roman_urdu_hatespeech`, `Coarse_Grained` subset only)
   - Labels: `0` (`Abusive/Offensive`) -> `toxic=1`; `1` (`Normal`) -> `toxic=0`. `Fine_Grained` excluded to avoid duplicate tweets. Remaining 5 labels masked (`0`).
   - License: Academic / open research release.
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_package() -> Path:
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy train, validation, and split_manifest.json (NEVER test.parquet)
    for filename in ("train.parquet", "validation.parquet", "split_manifest.json"):
        src = PROCESSED_DIR / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing processed file: {src}")
        shutil.copy2(src, PACKAGE_DIR / filename)

    # 2. Copy src/v3/ (excluding __pycache__ / .pyc)
    src_pkg_dir = PACKAGE_DIR / "src"
    src_pkg_dir.mkdir(parents=True, exist_ok=True)
    (src_pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(
        ROOT / "src" / "v3",
        src_pkg_dir / "v3",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    # 3. Copy configs/v3/
    cfg_pkg_dir = PACKAGE_DIR / "configs"
    cfg_pkg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "configs" / "v3", cfg_pkg_dir / "v3")

    # 4. Write requirements-v3-kaggle.txt and DATASET_LICENSES.md
    (PACKAGE_DIR / "requirements-v3-kaggle.txt").write_text(REQUIREMENTS_KAGGLE, encoding="utf-8")
    (PACKAGE_DIR / "DATASET_LICENSES.md").write_text(DATASET_LICENSES_MD, encoding="utf-8")

    # 5. Safety check: ensure no forbidden files exist anywhere in PACKAGE_DIR
    for item in PACKAGE_DIR.rglob("*"):
        if item.name in FORBIDDEN_NAMES:
            raise RuntimeError(f"Forbidden artifact found in Kaggle package: {item}")

    # 6. Write SHA256SUMS.txt
    checksum_lines = []
    for file_path in sorted(PACKAGE_DIR.rglob("*")):
        if file_path.is_file() and file_path.name != "SHA256SUMS.txt":
            rel = file_path.relative_to(PACKAGE_DIR).as_posix()
            checksum_lines.append(f"{sha256_file(file_path)}  {rel}")
    (PACKAGE_DIR / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in PACKAGE_DIR.rglob("*") if p.is_file())
    print(f"Built Kaggle package at: {PACKAGE_DIR}")
    print(f"Total files: {len(checksum_lines) + 1}, Total size: {total_bytes / (1024 * 1024):.2f} MB")
    return PACKAGE_DIR


if __name__ == "__main__":
    pkg = build_package()
    # Simulated Kaggle import verification
    sys.path.insert(0, str(pkg))
    from src.v3.config import LABELS  # noqa: E402
    from src.v3.training import compute_pos_weights  # noqa: E402
    from src.v3.evaluate import evaluate_multilabel_predictions  # noqa: E402

    assert len(LABELS) == 6
    assert callable(compute_pos_weights)
    assert callable(evaluate_multilabel_predictions)
    print("Simulated Kaggle import verification passed.")
