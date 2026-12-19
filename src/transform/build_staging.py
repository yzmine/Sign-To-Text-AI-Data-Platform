from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Data"
RAW_ROOT = DATA_ROOT / "raw"
STAGING_ROOT = DATA_ROOT / "staging"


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

MNIST_ID_TO_LETTER = {
    0: "a", 1: "b", 2: "c", 3: "d", 4: "e", 5: "f", 6: "g", 7: "h", 8: "i",
    9: "j", 10: "k", 11: "l", 12: "m", 13: "n", 14: "o", 15: "p", 16: "q",
    17: "r", 18: "s", 19: "t", 20: "u", 21: "v", 22: "w", 23: "x", 24: "y",
    25: "z",
}


@dataclass
class StagedSample:
    sample_id: str
    source_name: str
    source_split_hint: str
    modality: str
    raw_label: str
    canonical_label: str
    content_hash: str
    is_duplicate: bool
    file_ref: str
    label_ref: str


def is_junk_file(path: Path) -> bool:
    return path.name.lower() in JUNK_NAMES or path.name.startswith("._")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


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


def stage_mnist(root: Path, seen_hashes: set[str]) -> list[StagedSample]:
    if not root.exists():
        return []
    staged: list[StagedSample] = []
    csv_files = sorted(
        p for p in root.rglob("*.csv") if p.is_file() and not is_junk_file(p)
    )
    for csv_path in csv_files:
        stem_lower = csv_path.stem.lower()
        split_hint = (
            "train" if "train" in stem_lower else "test" if "test" in stem_lower else "unknown"
        )
        rel_csv = csv_path.relative_to(RAW_ROOT).as_posix()

        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header or header[0].strip().lower() != "label":
                continue
            expected_cols = len(header)

            for row_idx, row in enumerate(reader, start=2):
                if not row or len(row) != expected_cols:
                    continue
                try:
                    label_id = int(row[0])
                except ValueError:
                    continue
                if not (0 <= label_id <= 25):
                    continue

                payload = ",".join(row[1:]).encode("utf-8")
                content_hash = sha256_bytes(payload)
                is_dup = content_hash in seen_hashes
                seen_hashes.add(content_hash)

                letter = MNIST_ID_TO_LETTER.get(label_id, str(label_id))
                sample_id = hashlib.sha256(
                    f"mnist|{rel_csv}|{row_idx}|{content_hash}".encode("utf-8")
                ).hexdigest()[:16]

                staged.append(
                    StagedSample(
                        sample_id=f"mnist_{sample_id}",
                        source_name="sign_language_mnist",
                        source_split_hint=split_hint,
                        modality="pixels_28x28_csv",
                        raw_label=str(label_id),
                        canonical_label=f"asl_{letter}",
                        content_hash=content_hash,
                        is_duplicate=is_dup,
                        file_ref=f"{rel_csv}#row={row_idx}",
                        label_ref=f"{rel_csv}#col=label",
                    )
                )
    return staged


def parse_arsl_label(label_path: Path) -> str:
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return "unknown"
    # If YOLO-style format ("class_id x y w h"), take the class token first.
    first_token = text.splitlines()[0].strip().split()[0]
    return first_token.lower()


def stage_arsl(augmented_root: Path, seen_hashes: set[str]) -> list[StagedSample]:
    if not augmented_root.exists():
        return []
    staged: list[StagedSample] = []

    for canonical_split, images_dir, labels_dir in resolve_arsl_split_dirs(
        augmented_root, ARSL_SPLITS
    ):
        images = collect_stems(images_dir, IMAGE_EXTENSIONS)
        labels = collect_stems(labels_dir, None)

        for stem, img_path in images.items():
            lbl_path = labels.get(stem)
            if lbl_path is None:
                continue
            if img_path.stat().st_size == 0 or lbl_path.stat().st_size == 0:
                continue

            content_hash = sha256_file(img_path)
            is_dup = content_hash in seen_hashes
            seen_hashes.add(content_hash)

            raw_label = parse_arsl_label(lbl_path)
            sample_id = hashlib.sha256(
                f"arsl|{canonical_split}|{stem}".encode("utf-8")
            ).hexdigest()[:16]

            staged.append(
                StagedSample(
                    sample_id=f"arsl_{sample_id}",
                    source_name="arsl",
                    source_split_hint=canonical_split,
                    modality="image",
                    raw_label=raw_label,
                    canonical_label=f"arsl_{raw_label}",
                    content_hash=content_hash,
                    is_duplicate=is_dup,
                    file_ref=img_path.relative_to(RAW_ROOT).as_posix(),
                    label_ref=lbl_path.relative_to(RAW_ROOT).as_posix(),
                )
            )
    return staged


def main() -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = STAGING_ROOT / "conformed" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    mnist_rows = stage_mnist(MNIST_DIR, seen_hashes)
    arsl_rows = stage_arsl(ARSL_AUGMENTED_DIR, seen_hashes)
    all_rows = mnist_rows + arsl_rows

    csv_path = out_dir / "samples_staged.csv"
    fieldnames = list(StagedSample.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(asdict(row))

    dup_count = sum(1 for r in all_rows if r.is_duplicate)
    summary = {
        "etl_run_id": run_id,
        "total_staged_rows": len(all_rows),
        "mnist_rows": len(mnist_rows),
        "arsl_rows": len(arsl_rows),
        "exact_duplicates_flagged": dup_count,
        "unique_samples": len(all_rows) - dup_count,
    }
    summary_path = out_dir / "etl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"ETL Run ID: {run_id}")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()