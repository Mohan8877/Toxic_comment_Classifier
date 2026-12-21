"""Build unified masked CLASSiFY v3.0 corpus, leakage-resistant splits, Parquet files, and full reconciliation/EDA reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS
from src.v3.dataset import (
    MASK_COLUMNS,
    detect_script_and_codemix,
    near_duplicate_key,
    normalize_multilingual_text,
    stable_sample_id,
    stratified_multilingual_split,
)

RAW_V3 = ROOT / "data" / "v3" / "raw"
PROC_V3 = ROOT / "data" / "v3" / "processed"
REPORTS_V3 = ROOT / "reports" / "v3"


def _finalize_frame(
    texts: list[str],
    languages: list[str],
    source_dataset: str,
    original_labels: list[str],
    label_matrix: np.ndarray,
    mask_matrix: np.ndarray,
    provenance: str,
    fixed_split: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    df = pd.DataFrame()
    df["text"] = [normalize_multilingual_text(t) for t in texts]
    df["language"] = [str(l).strip().lower() for l in languages]
    df["source_dataset"] = source_dataset
    df["provenance"] = provenance
    df["original_label"] = [str(x) for x in original_labels]
    for i, lbl in enumerate(LABELS):
        df[lbl] = label_matrix[:, i].astype(np.int8)
        df[f"mask_{lbl}"] = mask_matrix[:, i].astype(np.int8)
    if fixed_split is not None:
        df["_fixed_split"] = fixed_split

    empty_removed = int((df["text"].str.len() == 0).sum())
    df = df[df["text"].str.len() > 0].copy()
    sm = [detect_script_and_codemix(t) for t in df["text"]]
    df["script"] = [s for s, _ in sm]
    df["is_code_mixed"] = [m for _, m in sm]
    df["near_dup_group"] = [near_duplicate_key(t) for t in df["text"]]
    df["sample_id"] = [
        stable_sample_id(source_dataset, lang, txt)
        for lang, txt in zip(df["language"], df["text"])
    ]
    return df.reset_index(drop=True), empty_removed


def load_jigsaw_processed(recon: dict) -> pd.DataFrame:
    parts = []
    raw_total = 0
    empty_total = 0
    for split_name, fname in [("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")]:
        p = ROOT / "data" / "processed" / fname
        if not p.exists():
            continue
        raw = pd.read_csv(p)
        raw_total += len(raw)
        lbls = raw[LABELS].to_numpy(dtype=np.int8)
        masks = np.ones_like(lbls, dtype=np.int8)
        df, emp = _finalize_frame(
            raw["comment_text"].astype(str).tolist(),
            ["en"] * len(raw),
            "jigsaw_toxic_comment",
            ["multilabel_6"] * len(raw),
            lbls,
            masks,
            f"data/processed/{fname}",
            fixed_split=[split_name] * len(raw),
        )
        empty_total += emp
        parts.append(df)
    recon["jigsaw_toxic_comment"] = {"raw_rows": raw_total, "excluded_non_target_lang": 0, "excluded_duplicate_config": 0, "excluded_empty": empty_total}
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_textdetox(recon: dict) -> pd.DataFrame:
    base = RAW_V3 / "textdetox_multilingual" / "data"
    parts = []
    raw_total = 0
    empty_total = 0
    for pq_path in sorted(base.glob("*.parquet")):
        lang = pq_path.stem.split("-")[0].lower()
        raw = pd.read_parquet(pq_path)
        n = len(raw)
        raw_total += n
        lbls = np.zeros((n, len(LABELS)), dtype=np.int8)
        masks = np.zeros((n, len(LABELS)), dtype=np.int8)
        tox = pd.to_numeric(raw["toxic"], errors="coerce").fillna(0).clip(0, 1).astype(np.int8).to_numpy()
        lbls[:, 0] = tox
        masks[:, 0] = 1
        df, emp = _finalize_frame(
            raw["text"].astype(str).tolist(),
            [lang] * n,
            "textdetox_multilingual",
            [f"toxic={v}" for v in tox.tolist()],
            lbls,
            masks,
            f"textdetox/multilingual_toxicity_dataset/{pq_path.name}",
        )
        empty_total += emp
        parts.append(df)
    recon["textdetox_multilingual"] = {"raw_rows": raw_total, "excluded_non_target_lang": 0, "excluded_duplicate_config": 0, "excluded_empty": empty_total}
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_offenseval_dravidian(recon: dict) -> pd.DataFrame:
    base = RAW_V3 / "offenseval_dravidian"
    lang_map = {"tamil": "ta", "malayalam": "ml", "kannada": "kn"}
    parts = []
    raw_total = 0
    not_lang_total = 0
    empty_total = 0
    for folder, lang_code in lang_map.items():
        for split_name, fname in [("train", "train-00000-of-00001.parquet"), ("validation", "validation-00000-of-00001.parquet")]:
            p = base / folder / fname
            if not p.exists():
                continue
            raw = pd.read_parquet(p)
            raw_total += len(raw)
            not_lang = int((raw["label"] == 5).sum())
            not_lang_total += not_lang
            raw = raw[raw["label"].isin([0, 1, 2, 3, 4])].reset_index(drop=True)
            n = len(raw)
            lbls = np.zeros((n, len(LABELS)), dtype=np.int8)
            masks = np.zeros((n, len(LABELS)), dtype=np.int8)
            orig = raw["label"].to_numpy()
            for i, code in enumerate(orig):
                masks[i, 0] = 1
                if code == 0:
                    lbls[i, 0] = 0
                elif code == 1:
                    lbls[i, 0] = 1
                elif code in {2, 4}:
                    lbls[i, 0] = 1
                    lbls[i, 4] = 1
                    masks[i, 4] = 1
                elif code == 3:
                    lbls[i, 0] = 1
                    lbls[i, 4] = 1
                    lbls[i, 5] = 1
                    masks[i, 4] = 1
                    masks[i, 5] = 1
            df, emp = _finalize_frame(
                raw["text"].astype(str).tolist(),
                [lang_code] * n,
                "offenseval_dravidian",
                [f"dravidian_label={int(v)}" for v in orig.tolist()],
                lbls,
                masks,
                f"community-datasets/offenseval_dravidian/{folder}/{fname}",
                fixed_split=[split_name] * n,
            )
            empty_total += emp
            parts.append(df)
    recon["offenseval_dravidian"] = {"raw_rows": raw_total, "excluded_non_target_lang": not_lang_total, "excluded_duplicate_config": 0, "excluded_empty": empty_total}
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_telugu_hatespeech(recon: dict) -> pd.DataFrame:
    base = RAW_V3 / "telugu_hatespeech"
    parts = []
    raw_total = 0
    empty_total = 0
    split_files = [
        ("train", "Hatespeech_train.csv"),
        ("validation", "Hatespeech_valid .csv"),
        ("validation", "Hatespeech_valid%20.csv"),
        ("test", "Hatespeech_test.csv"),
    ]
    seen_files = set()
    for split_name, fname in split_files:
        p = base / fname
        if not p.exists() or p.name in seen_files:
            continue
        seen_files.add(p.name)
        raw = pd.read_csv(p)
        raw_total += len(raw)
        tcol = "Sentence" if "Sentence" in raw.columns else "text"
        lcol = "Hate-Speech" if "Hate-Speech" in raw.columns else "label"
        vals = raw[lcol].astype(str).str.strip().str.lower()
        is_hate = (vals == "yes").astype(np.int8).to_numpy()
        n = len(raw)
        lbls = np.zeros((n, len(LABELS)), dtype=np.int8)
        masks = np.zeros((n, len(LABELS)), dtype=np.int8)
        # Map Hate-Speech yes/no as proxy for toxic ONLY; keep identity_hate and other 4 labels masked (0)
        lbls[:, 0] = is_hate
        masks[:, 0] = 1
        df, emp = _finalize_frame(
            raw[tcol].astype(str).tolist(),
            ["te"] * n,
            "telugu_hatespeech",
            [f"Hate-Speech={v}" for v in vals.tolist()],
            lbls,
            masks,
            f"mounikaiiith/Telugu-Hatespeech/{p.name}",
            fixed_split=[split_name] * n,
        )
        empty_total += emp
        parts.append(df)
    recon["telugu_hatespeech"] = {"raw_rows": raw_total, "excluded_non_target_lang": 0, "excluded_duplicate_config": 0, "excluded_empty": empty_total}
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_bengali_hatespeech(recon: dict) -> pd.DataFrame:
    p = RAW_V3 / "bengali_hatespeech" / "Bengali hate speech.csv"
    if not p.exists():
        recon["bengali_hatespeech"] = {"raw_rows": 0, "excluded_non_target_lang": 0, "excluded_duplicate_config": 0, "excluded_empty": 0}
        return pd.DataFrame()
    raw = pd.read_csv(p)
    hate = pd.to_numeric(raw["hate"], errors="coerce").fillna(0).clip(0, 1).astype(np.int8).to_numpy()
    n = len(raw)
    lbls = np.zeros((n, len(LABELS)), dtype=np.int8)
    masks = np.zeros((n, len(LABELS)), dtype=np.int8)
    # Map hate 0/1 as proxy for toxic ONLY; keep identity_hate and other 4 labels masked (0)
    lbls[:, 0] = hate
    masks[:, 0] = 1
    df, emp = _finalize_frame(
        raw["sentence"].astype(str).tolist(),
        ["bn"] * n,
        "bengali_hatespeech",
        [f"hate={int(v)}" for v in hate.tolist()],
        lbls,
        masks,
        "Yanjo/bengali-hate-speech-dataset/Bengali hate speech.csv",
    )
    recon["bengali_hatespeech"] = {"raw_rows": n, "excluded_non_target_lang": 0, "excluded_duplicate_config": 0, "excluded_empty": emp}
    return df


def map_roman_urdu_labels(series: pd.Series) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Map Roman Urdu Coarse_Grained labels: 0->toxic=1, 1->toxic=0, NaN/invalid->masked unknown."""
    numeric = pd.to_numeric(series, errors="coerce")
    n = len(series)
    tox = np.zeros(n, dtype=np.int8)
    mask_tox = np.zeros(n, dtype=np.int8)
    orig_labels: list[str] = []
    for i, val in enumerate(numeric.tolist()):
        if pd.isna(val) or val not in (0, 1, 0.0, 1.0):
            orig_labels.append("coarse_label=UNKNOWN")
        elif int(val) == 0:
            tox[i] = 1
            mask_tox[i] = 1
            orig_labels.append("coarse_label=0 (Abusive/Offensive)")
        else:
            tox[i] = 0
            mask_tox[i] = 1
            orig_labels.append("coarse_label=1 (Normal)")
    return tox, mask_tox, orig_labels


def load_roman_urdu(recon: dict) -> pd.DataFrame:
    coarse_dir = RAW_V3 / "roman_urdu_hatespeech" / "Coarse_Grained"
    fine_dir = RAW_V3 / "roman_urdu_hatespeech" / "Fine_Grained"
    fine_rows = sum(len(pd.read_parquet(p)) for p in sorted(fine_dir.glob("*.parquet"))) if fine_dir.exists() else 0

    parts = []
    raw_coarse = 0
    empty_total = 0
    for split_name, fname in [
        ("train", "train-00000-of-00001.parquet"),
        ("validation", "validation-00000-of-00001.parquet"),
        ("test", "test-00000-of-00001.parquet"),
    ]:
        p = coarse_dir / fname
        if not p.exists():
            continue
        raw = pd.read_parquet(p)
        n = len(raw)
        raw_coarse += n
        tox, mask_tox, orig_labels = map_roman_urdu_labels(raw["label"])
        lbls = np.zeros((n, len(LABELS)), dtype=np.int8)
        masks = np.zeros((n, len(LABELS)), dtype=np.int8)
        lbls[:, 0] = tox
        masks[:, 0] = mask_tox
        df, emp = _finalize_frame(
            raw["tweet"].astype(str).tolist(),
            ["ur-roman"] * n,
            "roman_urdu_hatespeech",
            orig_labels,
            lbls,
            masks,
            f"community-datasets/roman_urdu_hate_speech/Coarse_Grained/{p.name}",
            fixed_split=[split_name] * n,
        )
        empty_total += emp
        parts.append(df)
    recon["roman_urdu_hatespeech"] = {
        "raw_rows": raw_coarse + fine_rows,
        "excluded_non_target_lang": 0,
        "excluded_duplicate_config": fine_rows,  # Fine_Grained duplicates Coarse_Grained tweets
        "excluded_empty": empty_total,
    }
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main(output_dir: Path | None = None) -> None:
    out_dir = output_dir or PROC_V3
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_V3.mkdir(parents=True, exist_ok=True)

    recon: dict[str, dict] = {}
    sources = [
        load_jigsaw_processed(recon),
        load_textdetox(recon),
        load_offenseval_dravidian(recon),
        load_telugu_hatespeech(recon),
        load_bengali_hatespeech(recon),
        load_roman_urdu(recon),
    ]
    raw_all = pd.concat([s for s in sources if not s.empty], ignore_index=True)
    total_raw_manifest = sum(v["raw_rows"] for v in recon.values())

    # Detect exact duplicates and label conflicts across (language, text)
    raw_all["_sig"] = raw_all[LABELS].astype(str).agg("_".join, axis=1)
    conflict_groups = raw_all.groupby(["language", "text"])["_sig"].nunique()
    conflicting_keys = set(conflict_groups[conflict_groups > 1].index.tolist())
    conflict_rows = int(raw_all.set_index(["language", "text"]).index.isin(conflicting_keys).sum())

    if conflicting_keys:
        keep_mask = ~raw_all.set_index(["language", "text"]).index.isin(conflicting_keys)
        cleaned = raw_all[keep_mask].copy()
    else:
        cleaned = raw_all.copy()

    # Sort so official 'test' -> 'validation' -> 'train' wins on duplicate (language, text)
    split_priority = {"test": 0, "validation": 1, "train": 2}
    cleaned["_prio"] = cleaned["_fixed_split"].map(split_priority).fillna(3)
    cleaned = cleaned.sort_values("_prio").drop(columns=["_prio"])
    exact_dups_removed = int(cleaned.duplicated(subset=["language", "text"]).sum())
    cleaned = cleaned.drop_duplicates(subset=["language", "text"]).drop(columns=["_sig"]).reset_index(drop=True)

    fixed_mask = cleaned["_fixed_split"].notna() if "_fixed_split" in cleaned.columns else pd.Series(False, index=cleaned.index)
    fixed_df = cleaned[fixed_mask].copy()
    unsplit_df = cleaned[~fixed_mask].drop(columns=["_fixed_split"], errors="ignore").copy()

    f_test = fixed_df[fixed_df["_fixed_split"] == "test"].drop(columns=["_fixed_split"])
    f_val = fixed_df[fixed_df["_fixed_split"] == "validation"].drop(columns=["_fixed_split"])
    f_train = fixed_df[fixed_df["_fixed_split"] == "train"].drop(columns=["_fixed_split"])

    # Enforce strict official test -> validation -> train precedence for near_dup_group
    te_g_fixed = set(f_test["near_dup_group"])
    val_coll = int(f_val["near_dup_group"].isin(te_g_fixed).sum())
    f_val = f_val[~f_val["near_dup_group"].isin(te_g_fixed)].reset_index(drop=True)

    va_g_fixed = set(f_val["near_dup_group"])
    tr_coll = int(f_train["near_dup_group"].isin(te_g_fixed | va_g_fixed).sum())
    f_train = f_train[~f_train["near_dup_group"].isin(te_g_fixed | va_g_fixed)].reset_index(drop=True)

    fixed_groups = set(f_train["near_dup_group"]) | set(f_val["near_dup_group"]) | set(f_test["near_dup_group"])
    unsplit_coll = int(unsplit_df["near_dup_group"].isin(fixed_groups).sum())
    unsplit_df = unsplit_df[~unsplit_df["near_dup_group"].isin(fixed_groups)].reset_index(drop=True)

    u_train, u_val, u_test = stratified_multilingual_split(unsplit_df, val_ratio=0.1, test_ratio=0.1, seed=42)

    train_df = pd.concat([f_train, u_train], ignore_index=True)
    val_df = pd.concat([f_val, u_val], ignore_index=True)
    test_df = pd.concat([f_test, u_test], ignore_index=True)

    tr_g, va_g, te_g = set(train_df["near_dup_group"]), set(val_df["near_dup_group"]), set(test_df["near_dup_group"])
    assert tr_g.isdisjoint(va_g), "Leakage train/val"
    assert tr_g.isdisjoint(te_g), "Leakage train/test"
    assert va_g.isdisjoint(te_g), "Leakage val/test"

    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "validation.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    all_clean = pd.concat(
        [train_df.assign(split="train"), val_df.assign(split="validation"), test_df.assign(split="test")],
        ignore_index=True,
    )

    cross_split_near_dups_removed = val_coll + tr_coll + unsplit_coll
    reconciliation = {
        "raw_total_manifest": total_raw_manifest,
        "by_source": recon,
        "excluded_non_target_lang": sum(v["excluded_non_target_lang"] for v in recon.values()),
        "excluded_duplicate_config": sum(v["excluded_duplicate_config"] for v in recon.values()),
        "excluded_empty": sum(v["excluded_empty"] for v in recon.values()),
        "excluded_conflicting_labels": conflict_rows,
        "excluded_exact_duplicates": exact_dups_removed,
        "excluded_cross_split_near_dups": cross_split_near_dups_removed,
        "final_cleaned_total": len(all_clean),
        "balance_check_ok": (
            total_raw_manifest
            - sum(v["excluded_non_target_lang"] for v in recon.values())
            - sum(v["excluded_duplicate_config"] for v in recon.values())
            - sum(v["excluded_empty"] for v in recon.values())
            - conflict_rows
            - exact_dups_removed
            - cross_split_near_dups_removed
            == len(all_clean)
        ),
    }

    ds_summary = (
        all_clean.groupby("source_dataset")
        .agg(rows=("sample_id", "count"), languages=("language", "nunique"), toxic_known=("mask_toxic", "sum"), toxic_positive=("toxic", "sum"))
        .reset_index()
    )
    ds_summary.to_csv(REPORTS_V3 / "dataset_summary.csv", index=False)

    lang_rows = []
    for lang, grp in all_clean.groupby("language"):
        lang_rows.append(
            {
                "language": lang,
                "total": len(grp),
                "train": int((grp["split"] == "train").sum()),
                "validation": int((grp["split"] == "validation").sum()),
                "test": int((grp["split"] == "test").sum()),
                "toxic_positive": int(grp["toxic"].sum()),
                "toxic_negative": int(grp["mask_toxic"].sum() - grp["toxic"].sum()),
                "toxic_known": int(grp["mask_toxic"].sum()),
                "code_mixed": int(grp["is_code_mixed"].sum()),
            }
        )
    pd.DataFrame(lang_rows).sort_values("total", ascending=False).to_csv(REPORTS_V3 / "language_coverage.csv", index=False)

    lbl_rows = []
    for lbl in LABELS:
        known = int(all_clean[f"mask_{lbl}"].sum())
        pos = int(all_clean[lbl].sum())
        neg = known - pos
        lbl_rows.append(
            {
                "label": lbl,
                "known_count": known,
                "unknown_count": int(len(all_clean) - known),
                "positive_count": pos,
                "negative_count": neg,
                "imbalance_neg_per_pos": round(neg / pos, 2) if pos > 0 else None,
            }
        )
    pd.DataFrame(lbl_rows).to_csv(REPORTS_V3 / "label_coverage.csv", index=False)

    char_lens = all_clean["text"].str.len()
    eda_json = {
        "reconciliation": reconciliation,
        "splits": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "leakage_verified_zero_overlap": True,
        "scripts": {str(k): int(v) for k, v in all_clean["script"].value_counts().to_dict().items()},
        "code_mixed_total": int(all_clean["is_code_mixed"].sum()),
        "char_length_percentiles": {
            "p50": int(char_lens.median()),
            "p90": int(char_lens.quantile(0.90)),
            "p95": int(char_lens.quantile(0.95)),
            "p99": int(char_lens.quantile(0.99)),
        },
        "datasets": ds_summary.to_dict(orient="records"),
        "languages": lang_rows,
        "labels": lbl_rows,
    }
    (REPORTS_V3 / "multilingual_eda.json").write_text(json.dumps(eda_json, indent=2), encoding="utf-8")
    (out_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "train_parquet": "data/v3/processed/train.parquet",
                "validation_parquet": "data/v3/processed/validation.parquet",
                "test_parquet": "data/v3/processed/test.parquet",
                "sizes": eda_json["splits"],
                "leakage_verified_zero_overlap": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md = [
        "# CLASSiFY v3.0 Multilingual Data Quality & Reconciliation Report",
        "",
        f"- **Raw Manifest Total**: {total_raw_manifest:,}",
        f"- **Excluded (`Fine_Grained` duplicate config in Roman Urdu)**: {reconciliation['excluded_duplicate_config']:,}",
        f"- **Excluded (`not-in-language` in OffensEval Dravidian)**: {reconciliation['excluded_non_target_lang']:,}",
        f"- **Excluded (Empty after cleaning)**: {reconciliation['excluded_empty']:,}",
        f"- **Excluded (Conflicting labels)**: {conflict_rows:,}",
        f"- **Excluded (Exact duplicates)**: {exact_dups_removed:,}",
        f"- **Excluded (Cross-split near-duplicate collisions)**: {cross_split_near_dups_removed:,}",
        f"- **Final Cleaned Total**: {len(all_clean):,} (Balance exact: `{reconciliation['balance_check_ok']}`)",
        f"- **Splits**: train={len(train_df):,}, validation={len(val_df):,}, test={len(test_df):,}",
    ]
    (REPORTS_V3 / "data_quality_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"reconciliation": reconciliation, "splits": eda_json["splits"]}, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    main(output_dir=args.output_dir)
