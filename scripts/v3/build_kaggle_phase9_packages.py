"""Build Phase 9 Kaggle upload packages under data/v3/kaggle_phase9/."""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORR_DIR = ROOT / "data" / "v3" / "processed_v2_corrected"
ORIG_MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
OPT_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "optimized"
POLICY_IDS_PATH = ROOT / "reports" / "v3" / "exp_v3_baseline" / "policy_selection_sample_ids.json"
LICENSES_PATH = ROOT / "data" / "v3" / "kaggle_upload_package" / "DATASET_LICENSES.md"
OUT_ROOT = ROOT / "data" / "v3" / "kaggle_phase9"

REQUIREMENTS_TXT = """\
transformers==4.47.1
onnxruntime>=1.18.0
onnx>=1.16.0
pyarrow>=14.0.0
scikit-learn>=1.3.0
safetensors>=0.4.0
numpy>=1.24.0
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _zip_dir(src_dir: Path, zip_path: Path) -> None:
    checksums = []
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            checksums.append(f"{_sha256(p)}  {p.relative_to(src_dir).as_posix()}")
    (src_dir / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(src_dir))


def build_all() -> dict[str, dict]:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    staging = OUT_ROOT / "_staging"
    summary: dict[str, dict] = {}

    # Package A: Evaluation data and code
    pkg_a = staging / "eval"
    pkg_a.mkdir(parents=True, exist_ok=True)
    for fname in ("validation.parquet", "test.parquet", "split_manifest.json"):
        shutil.copy2(CORR_DIR / fname, pkg_a / fname)
    shutil.copy2(POLICY_IDS_PATH, pkg_a / "policy_selection_sample_ids.json")
    if LICENSES_PATH.exists():
        shutil.copy2(LICENSES_PATH, pkg_a / "DATASET_LICENSES.md")
    (pkg_a / "requirements-v3-phase9.txt").write_text(REQUIREMENTS_TXT, encoding="utf-8")
    (pkg_a / "src").mkdir(parents=True, exist_ok=True)
    (pkg_a / "src" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(ROOT / "src" / "v3", pkg_a / "src" / "v3", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (pkg_a / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "configs" / "v3", pkg_a / "configs" / "v3")

    zip_a = OUT_ROOT / "classify_v3_phase9_evaluation.zip"
    _zip_dir(pkg_a, zip_a)
    summary["package_a_evaluation"] = {"path": str(zip_a), "size_mb": round(zip_a.stat().st_size / (1024**2), 2), "sha256": _sha256(zip_a)}

    # Package B: ONNX INT8
    pkg_b = staging / "onnx_int8"
    pkg_b.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OPT_DIR / "xlmr_int8.onnx", pkg_b / "xlmr_int8.onnx")
    for fname in ("tokenizer.json", "tokenizer_config.json", "config.json", "calibrated_thresholds.json", "training_metadata.json"):
        shutil.copy2(ORIG_MODEL_DIR / fname, pkg_b / fname)
    zip_b = OUT_ROOT / "classify_v3_onnx_int8.zip"
    _zip_dir(pkg_b, zip_b)
    summary["package_b_onnx_int8"] = {"path": str(zip_b), "size_mb": round(zip_b.stat().st_size / (1024**2), 2), "sha256": _sha256(zip_b)}

    # Package C: ONNX FP32
    pkg_c = staging / "onnx_fp32"
    pkg_c.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OPT_DIR / "xlmr_fp32.onnx", pkg_c / "xlmr_fp32.onnx")
    for fname in ("tokenizer.json", "tokenizer_config.json", "config.json", "calibrated_thresholds.json", "training_metadata.json"):
        shutil.copy2(ORIG_MODEL_DIR / fname, pkg_c / fname)
    zip_c = OUT_ROOT / "classify_v3_onnx_fp32.zip"
    _zip_dir(pkg_c, zip_c)
    summary["package_c_onnx_fp32"] = {"path": str(zip_c), "size_mb": round(zip_c.stat().st_size / (1024**2), 2), "sha256": _sha256(zip_c)}

    shutil.rmtree(staging)
    manifest_path = OUT_ROOT / "packages_manifest.json"
    import json
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_all()
