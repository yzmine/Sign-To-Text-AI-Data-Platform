from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Data"
RAW_ROOT = DATA_ROOT / "raw"
QUARANTINE_ROOT = DATA_ROOT / "quarantine"


def resolve_mnist_dir(raw_root: Path) -> Path:
    for name in ("mnist", "sign_language_mnist"):
        candidate = raw_root / name
        if candidate.exists():
            return candidate
    return raw_root / "mnist"


MNIST_DIR = resolve_mnist_dir(RAW_ROOT)
ARSL_AUGMENTED_DIR = (
    RAW_ROOT / "arls" / "content" / "drive" / "MyDrive" / "augmented"
)
ARSL_SPLITS = ("train", "valid", "val", "test")
ARSL_LABEL_DIR_CANDIDATES = ("labels", "lable")
ARSL_IMAGE_DIR_NAME = "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}


@dataclass
class QuarantineRecord:
    source_name: str
    split_hint: str
    record_ref: str
    reason: str
    detail: str


def is_junk_file(path: Path) -> bool:
    return path.name.lower() in JUNK_NAMES or path.name.startswith("._")


def resolve_arsl_split_dirs(
    augmented_root: Path, split_candidates: tuple[str, ...]
) -> list[tuple[str, Path, Path]]:
    resolved: list[tuple[str, Path, Path]] = []
    seen_canonical: set[str] = set()
    for split in split_candidates:
        canonical = "val" if split in ("val", "valid") else split
        if canonical in seen_canonical:
            continue
        split_dir = augmented_root / split
        if not split_dir.exists():
            continue
        images_dir = split_dir / ARSL_IMAGE_DIR_NAME
        labels_dir = next(
            (
                split_dir / name
                for name in ARSL_LABEL_DIR_CANDIDATES
                if (split_dir / name).exists()
            ),
            split_dir / ARSL_LABEL_DIR_CANDIDATES[0],
        )
        seen_canonical.add(canonical)
        resolved.append((canonical, images_dir, labels_dir))
    return resolved


def validate_mnist(root: Path) -> tuple[int, list[QuarantineRecord]]:
    if not root.exists():
        return 0, []

    valid_rows = 0
    quarantined: list[QuarantineRecord] = []

    csv_files = sorted(
        p for p in root.rglob("*.csv") if p.is_file() and not is_junk_file(p)
    )
    for csv_path in csv_files:
        split_hint = (
            "train"
            if "train" in csv_path.stem.lower()
            else "test"
            if "test" in csv_path.stem.lower()
            else "unknown"
        )
        if csv_path.stat().st_size == 0:
            quarantined.append(
                QuarantineRecord(
                    source_name="sign_language_mnist",
                    split_hint=split_hint,
                    record_ref=csv_path.relative_to(RAW_ROOT).as_posix(),
                    reason="empty_file",
                    detail="CSV file has 0 bytes",
                )
            )
            continue

        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header or header[0].strip().lower() != "label":
                quarantined.append(
                    QuarantineRecord(
                        source_name="sign_language_mnist",
                        split_hint=split_hint,
                        record_ref=csv_path.relative_to(RAW_ROOT).as_posix(),
                        reason="bad_header",
                        detail=f"Expected leading 'label' column, got {header[:3] if header else None}",
                    )
                )
                continue

            expected_cols = len(header)
            for row_idx, row in enumerate(reader, start=2):
                if not row:
                    continue
                if len(row) != expected_cols:
                    quarantined.append(
                        QuarantineRecord(
                            source_name="sign_language_mnist",
                            split_hint=split_hint,
                            record_ref=f"{csv_path.name}:row_{row_idx}",
                            reason="column_mismatch",
                            detail=f"Expected {expected_cols} cols, got {len(row)}",
                        )
                    )
                    continue
                try:
                    label_val = int(row[0])
                except ValueError:
                    quarantined.append(
                        QuarantineRecord(
                            source_name="sign_language_mnist",
                            split_hint=split_hint,
                            record_ref=f"{csv_path.name}:row_{row_idx}",
                            reason="invalid_label",
                            detail=f"Non-integer label: {row[0]!r}",
                        )
                    )
                    continue

                if not (0 <= label_val <= 25):
                    quarantined.append(
                        QuarantineRecord(
                            source_name="sign_language_mnist",
                            split_hint=split_hint,
                            record_ref=f"{csv_path.name}:row_{row_idx}",
                            reason="label_out_of_range",
                            detail=f"Label {label_val} outside 0..25",
                        )
                    )
                    continue

                valid_rows += 1

    return valid_rows, quarantined


def collect_stems(folder: Path, extensions: set[str] | None) -> dict[str, Path]:
    if not folder.exists():
        return {}
    mapping: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or is_junk_file(path):
            continue
        if extensions is not None and path.suffix.lower() not in extensions:
            continue
        mapping[path.stem] = path
    return mapping


def validate_arsl(augmented_root: Path) -> tuple[int, list[QuarantineRecord]]:
    if not augmented_root.exists():
        return 0, []

    valid_pairs = 0
    quarantined: list[QuarantineRecord] = []

    for canonical_split, images_dir, labels_dir in resolve_arsl_split_dirs(
        augmented_root, ARSL_SPLITS
    ):
        images = collect_stems(images_dir, IMAGE_EXTENSIONS)
        labels = collect_stems(labels_dir, None)

        for stem, img_path in images.items():
            rel = img_path.relative_to(RAW_ROOT).as_posix()
            if img_path.stat().st_size == 0:
                quarantined.append(
                    QuarantineRecord(
                        source_name="arsl",
                        split_hint=canonical_split,
                        record_ref=rel,
                        reason="empty_image",
                        detail="Image file has 0 bytes",
                    )
                )
                continue

            lbl_path = labels.get(stem)
            if lbl_path is None:
                quarantined.append(
                    QuarantineRecord(
                        source_name="arsl",
                        split_hint=canonical_split,
                        record_ref=rel,
                        reason="missing_label_file",
                        detail=f"No matching file in {labels_dir.name} for stem {stem!r}",
                    )
                )
                continue

            if lbl_path.stat().st_size == 0:
                quarantined.append(
                    QuarantineRecord(
                        source_name="arsl",
                        split_hint=canonical_split,
                        record_ref=rel,
                        reason="empty_label_file",
                        detail=f"Label file {lbl_path.name} has 0 bytes",
                    )
                )
                continue

            valid_pairs += 1

        for stem, lbl_path in labels.items():
            if stem not in images:
                quarantined.append(
                    QuarantineRecord(
                        source_name="arsl",
                        split_hint=canonical_split,
                        record_ref=lbl_path.relative_to(RAW_ROOT).as_posix(),
                        reason="orphan_label_file",
                        detail=f"No matching image for label stem {stem!r}",
                    )
                )

    return valid_pairs, quarantined


def main() -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = QUARANTINE_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    mnist_valid, mnist_q = validate_mnist(MNIST_DIR)
    arsl_valid, arsl_q = validate_arsl(ARSL_AUGMENTED_DIR)
    all_q = mnist_q + arsl_q

    report_path = out_dir / "validation_report.json"
    report_path.write_text(
        json.dumps(
            {
                "validation_run_id": run_id,
                "mnist_valid_rows": mnist_valid,
                "mnist_quarantined_count": len(mnist_q),
                "arsl_valid_pairs": arsl_valid,
                "arsl_quarantined_count": len(arsl_q),
                "quarantined": [asdict(r) for r in all_q],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    q_csv_path = out_dir / "quarantine_records.csv"
    with q_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source_name", "split_hint", "record_ref", "reason", "detail"],
        )
        writer.writeheader()
        for rec in all_q:
            writer.writerow(asdict(rec))

    print(f"Validation Run ID: {run_id}")
    print(f"MNIST -> valid rows: {mnist_valid}, quarantined: {len(mnist_q)}")
    print(f"ArSL  -> valid pairs: {arsl_valid}, quarantined: {len(arsl_q)}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()