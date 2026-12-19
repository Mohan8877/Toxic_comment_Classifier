"""Exploratory Data Analysis (EDA) runner for CLASSiFY v3.0 datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS, V3_DATA_DIR
from src.v3.dataset import compute_dataset_stats, harmonize_dataframe


def main() -> None:
    report_path = ROOT / "reports" / "v3" / "eda_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    candidates = [
        ROOT / "data" / "processed" / "train.csv",
        ROOT / "data" / "processed" / "val.csv",
        V3_DATA_DIR / "processed" / "train.csv",
    ]
    summaries: dict[str, dict] = {}
    for csv_path in candidates:
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, nrows=20000)
        text_col = "comment_text" if "comment_text" in df.columns else "text"
        harm = harmonize_dataframe(df, text_col=text_col, source_name=csv_path.stem)
        stats = compute_dataset_stats(harm)
        char_lengths = harm["text"].str.len()
        summaries[str(csv_path.relative_to(ROOT))] = {
            "sampled_rows": len(df),
            "unique_harmonized_rows": stats.unique_rows,
            "toxic_rate": stats.toxic_rate,
            "languages": stats.languages,
            "label_counts": stats.label_counts,
            "char_length_p50": int(char_lengths.median()) if len(char_lengths) else 0,
            "char_length_p95": int(char_lengths.quantile(0.95)) if len(char_lengths) else 0,
        }

    payload = {
        "labels": LABELS,
        "datasets_inspected": summaries,
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
