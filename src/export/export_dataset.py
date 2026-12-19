from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Data"
DB_PATH = DATA_ROOT / "warehouse" / "sign_warehouse.sqlite3"
EXPORTS_ROOT = DATA_ROOT / "exports"

RELEASE_VERSION = "v1.0.0"
MIN_UNIQUE_SAMPLES = 1000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def map_target_split(source_split_hint: str, sample_id: str) -> str:
    hint = (source_split_hint or "").lower()
    if hint in ("train", "val", "test"):
        return hint
    # Deterministic fallback for sources without split hints (e.g., MNIST)
    bucket = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Warehouse DB not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    rows = cur.execute(
        """
        SELECT
            f.sample_id,
            ds.source_name,
            f.modality,
            g.canonical_label,
            f.source_split_hint,
            f.content_hash,
            l.file_ref,
            l.label_ref
        FROM fact_sign_samples f
        JOIN dim_data_source ds ON ds.source_key = f.source_key
        JOIN dim_sign_gloss g ON g.gloss_key = f.gloss_key
        LEFT JOIN lineage_sample_sources l ON l.sample_id = f.sample_id
        WHERE f.is_duplicate = 0
        ORDER BY f.sample_id
        """
    ).fetchall()

    dup_excluded = cur.execute(
        "SELECT COUNT(*) FROM fact_sign_samples WHERE is_duplicate = 1"
    ).fetchone()[0]
    conn.close()

    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    null_labels = 0
    for r in rows:
        label = (r["canonical_label"] or "").strip()
        if not label:
            null_labels += 1
            continue
        split = map_target_split(r["source_split_hint"], r["sample_id"])
        splits[split].append(
            {
                "sample_id": r["sample_id"],
                "source_name": r["source_name"],
                "modality": r["modality"],
                "canonical_label": label,
                "split": split,
                "content_hash": r["content_hash"],
                "file_ref": r["file_ref"] or "",
                "label_ref": r["label_ref"] or "",
            }
        )

    total_exported = sum(len(v) for v in splits.values())
    gates = {
        "no_null_labels": null_labels == 0,
        "min_unique_samples": total_exported >= MIN_UNIQUE_SAMPLES,
        "non_empty_train": len(splits["train"]) > 0,
        "non_empty_val": len(splits["val"]) > 0,
        "non_empty_test": len(splits["test"]) > 0,
    }
    passed = all(gates.values())

    out_dir = EXPORTS_ROOT / RELEASE_VERSION
    out_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "source_name",
        "modality",
        "canonical_label",
        "split",
        "content_hash",
        "file_ref",
        "label_ref",
    ]
    checksums: dict[str, str] = {}
    for split_name, records in splits.items():
        csv_path = out_dir / f"{split_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        checksums[f"{split_name}.csv"] = sha256_file(csv_path)

    manifest = {
        "release_version": RELEASE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "warehouse_db": str(DB_PATH),
        "duplicates_excluded": dup_excluded,
        "null_labels_skipped": null_labels,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "total_exported": total_exported,
        "quality_gates": gates,
        "gates_passed": passed,
        "file_sha256": checksums,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    card = (
        f"# Sign-Language Dataset Release {RELEASE_VERSION}\n\n"
        f"- Created (UTC): {manifest['created_at_utc']}\n"
        f"- Total unique samples exported: {total_exported}\n"
        f"- Duplicates excluded (retained in warehouse): {dup_excluded}\n"
        f"- Splits: train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}\n"
        f"- Quality gates passed: {passed}\n"
    )
    (out_dir / "dataset_card.md").write_text(card, encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"Exported to: {out_dir}")


if __name__ == "__main__":
    main()