"""Build private Kaggle GPU held-out evaluation package (without duplicating 1.1 GB model weights)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORR_DIR = ROOT / "data" / "v3" / "processed_v2_corrected"
EVAL_PKG_DIR = ROOT / "data" / "v3" / "kaggle_eval_package"
MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
POLICY_IDS_PATH = ROOT / "reports" / "v3" / "exp_v3_baseline" / "policy_selection_sample_ids.json"

REQUIREMENTS_EVAL = """\
transformers==4.47.1
pyarrow>=14.0.0
scikit-learn>=1.3.0
safetensors>=0.4.0
numpy>=1.24.0
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_eval_package() -> Path:
    if EVAL_PKG_DIR.exists():
        shutil.rmtree(EVAL_PKG_DIR)
    EVAL_PKG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy corrected test.parquet and split_manifest.json (NEVER train.parquet or model weights)
    for fname in ("test.parquet", "split_manifest.json"):
        src = CORR_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing corrected file: {src}")
        shutil.copy2(src, EVAL_PKG_DIR / fname)

    # 2. Copy policy_selection_sample_ids.json to exclude those 1,200 rows from untouched final test
    if POLICY_IDS_PATH.exists():
        shutil.copy2(POLICY_IDS_PATH, EVAL_PKG_DIR / "policy_selection_sample_ids.json")

    # 3. Copy src/v3/ and configs/v3/
    src_pkg = EVAL_PKG_DIR / "src"
    src_pkg.mkdir(parents=True, exist_ok=True)
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(ROOT / "src" / "v3", src_pkg / "v3", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    cfg_pkg = EVAL_PKG_DIR / "configs"
    cfg_pkg.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "configs" / "v3", cfg_pkg / "v3")

    # 4. Write model checksum reference (so Kaggle verifies attached model without duplicating 1.1 GB)
    model_refs = {}
    for fname in ("model.safetensors", "config.json", "calibrated_thresholds.json", "tokenizer.json"):
        p = MODEL_DIR / fname
        if p.is_file():
            model_refs[fname] = {"size_bytes": p.stat().st_size, "sha256": _sha256(p)}
    (EVAL_PKG_DIR / "model_checksum_reference.json").write_text(json.dumps(model_refs, indent=2), encoding="utf-8")
    (EVAL_PKG_DIR / "requirements-v3-eval.txt").write_text(REQUIREMENTS_EVAL, encoding="utf-8")

    # 5. SHA256SUMS.txt
    lines = []
    for p in sorted(EVAL_PKG_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{_sha256(p)}  {p.relative_to(EVAL_PKG_DIR).as_posix()}")
    (EVAL_PKG_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in EVAL_PKG_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Built Kaggle evaluation package at {EVAL_PKG_DIR} ({len(lines) + 1} files, {total_mb:.2f} MB)")
    return EVAL_PKG_DIR


if __name__ == "__main__":
    build_eval_package()
