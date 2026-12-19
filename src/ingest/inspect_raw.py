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


@dataclass
class RawFileRecord:
    source_name: str
    split_hint: str
    role: str
    relative_path: str
    extension: str
    size_bytes: int
    sha256: str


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


def inventory_mnist(root: Path) -> list[RawFileRecord]:
    if not root.exists():
        return []
    records: list[RawFileRecord] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(RAW_ROOT).as_posix()
        role = "tabular" if path.suffix.lower() == ".csv" else "other"
        records.append(
            RawFileRecord(
                source_name="sign_language_mnist",
                split_hint="unknown",
                role=role,
                relative_path=rel,
                extension=path.suffix.lower(),
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
        )
    return records


def inventory_arsl(augmented_root: Path) -> list[RawFileRecord]:
    if not augmented_root.exists():
        return []
    records: list[RawFileRecord] = []
    for canonical_split, images_dir, labels_dir in resolve_arsl_split_dirs(
        augmented_root, ARSL_SPLITS
    ):
        for role, folder in (("image", images_dir), ("label", labels_dir)):
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(RAW_ROOT).as_posix()
                records.append(
                    RawFileRecord(
                        source_name="arsl",
                        split_hint=canonical_split,
                        role=role,
                        relative_path=rel,
                        extension=path.suffix.lower(),
                        size_bytes=path.stat().st_size,
                        sha256=sha256_file(path),
                    )
                )
    return records


def main() -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = STAGING_ROOT / "inventory" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records = inventory_mnist(MNIST_DIR) + inventory_arsl(ARSL_AUGMENTED_DIR)

    json_path = out_dir / "raw_inventory.json"
    json_path.write_text(
        json.dumps(
            {
                "ingest_run_id": run_id,
                "file_count": len(records),
                "total_bytes": sum(r.size_bytes for r in records),
                "files": [asdict(r) for r in records],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_path = out_dir / "raw_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_name",
                "split_hint",
                "role",
                "relative_path",
                "extension",
                "size_bytes",
                "sha256",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))

    by_source_role: dict[tuple[str, str, str], int] = {}
    for r in records:
        key = (r.source_name, r.split_hint, r.role)
        by_source_role[key] = by_source_role.get(key, 0) + 1

    print(f"Run ID: {run_id}")
    print(f"Total files inventoried: {len(records)}")
    for (source, split, role), count in sorted(by_source_role.items()):
        print(f"  {source} | {split} | {role}: {count}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()