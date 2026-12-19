from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Data"
STAGING_CONFORMED_ROOT = DATA_ROOT / "staging" / "conformed"
WAREHOUSE_DIR = DATA_ROOT / "warehouse"
DB_PATH = WAREHOUSE_DIR / "sign_warehouse.sqlite3"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dim_data_source (
    source_key      INTEGER PRIMARY KEY AUTOINCREMENT,
    source_name     TEXT NOT NULL UNIQUE,
    modality        TEXT NOT NULL,
    license_note    TEXT NOT NULL DEFAULT 'public_dataset'
);

CREATE TABLE IF NOT EXISTS dim_pipeline_run (
    run_key         INTEGER PRIMARY KEY AUTOINCREMENT,
    etl_run_id      TEXT NOT NULL UNIQUE,
    stage_name      TEXT NOT NULL,
    created_at_utc  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_sign_gloss (
    gloss_key       INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_label TEXT NOT NULL UNIQUE,
    source_name     TEXT NOT NULL,
    raw_label       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_split (
    split_key       INTEGER PRIMARY KEY AUTOINCREMENT,
    split_name      TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS fact_sign_samples (
    sample_id           TEXT PRIMARY KEY,
    source_key          INTEGER NOT NULL REFERENCES dim_data_source(source_key),
    run_key             INTEGER NOT NULL REFERENCES dim_pipeline_run(run_key),
    gloss_key           INTEGER NOT NULL REFERENCES dim_sign_gloss(gloss_key),
    split_key           INTEGER NOT NULL REFERENCES dim_split(split_key),
    source_split_hint   TEXT NOT NULL,
    content_hash        TEXT NOT NULL,
    is_duplicate        INTEGER NOT NULL,
    modality            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lineage_sample_sources (
    lineage_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id       TEXT NOT NULL REFERENCES fact_sign_samples(sample_id),
    etl_run_id      TEXT NOT NULL,
    file_ref        TEXT NOT NULL,
    label_ref       TEXT NOT NULL,
    UNIQUE(sample_id, etl_run_id)
);

CREATE INDEX IF NOT EXISTS idx_fact_content_hash ON fact_sign_samples(content_hash);
CREATE INDEX IF NOT EXISTS idx_fact_dup ON fact_sign_samples(is_duplicate);
CREATE INDEX IF NOT EXISTS idx_lineage_sample ON lineage_sample_sources(sample_id);

CREATE VIEW IF NOT EXISTS mart_dataset_stats AS
SELECT
    ds.source_name,
    f.modality,
    g.canonical_label,
    sp.split_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN f.is_duplicate = 0 THEN 1 ELSE 0 END) AS unique_rows,
    SUM(CASE WHEN f.is_duplicate = 1 THEN 1 ELSE 0 END) AS duplicate_rows
FROM fact_sign_samples f
JOIN dim_data_source ds ON ds.source_key = f.source_key
JOIN dim_sign_gloss g ON g.gloss_key = f.gloss_key
JOIN dim_split sp ON sp.split_key = f.split_key
GROUP BY ds.source_name, f.modality, g.canonical_label, sp.split_name;
"""


def latest_staging_run(conformed_root: Path) -> tuple[str, Path]:
    runs = sorted(p for p in conformed_root.iterdir() if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"No staging runs found in {conformed_root}")
    latest = runs[-1]
    csv_path = latest / "samples_staged.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    return latest.name, csv_path


def get_or_create_id(
    cur: sqlite3.Cursor,
    select_sql: str,
    insert_sql: str,
    select_params: tuple,
    insert_params: tuple,
) -> int:
    row = cur.execute(select_sql, select_params).fetchone()
    if row is not None:
        return int(row[0])
    cur.execute(insert_sql, insert_params)
    return int(cur.lastrowid)


def main() -> None:
    etl_run_id, staged_csv = latest_staging_run(STAGING_CONFORMED_ROOT)
    summary_path = staged_csv.parent / "etl_summary.json"
    created_at = ""
    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        created_at = str(summary_data.get("etl_run_id", etl_run_id))

    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA_SQL)

    run_key = get_or_create_id(
        cur,
        "SELECT run_key FROM dim_pipeline_run WHERE etl_run_id = ?",
        "INSERT INTO dim_pipeline_run (etl_run_id, stage_name, created_at_utc) VALUES (?, ?, ?)",
        (etl_run_id,),
        (etl_run_id, "build_staging", created_at or etl_run_id),
    )

    source_cache: dict[tuple[str, str], int] = {}
    gloss_cache: dict[str, int] = {}
    split_cache: dict[str, int] = {}

    loaded = 0
    with staged_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            source_name = row["source_name"]
            modality = row["modality"]
            canonical_label = row["canonical_label"]
            raw_label = row["raw_label"]
            split_hint = row["source_split_hint"] or "unknown"

            src_key = source_cache.get((source_name, modality))
            if src_key is None:
                src_key = get_or_create_id(
                    cur,
                    "SELECT source_key FROM dim_data_source WHERE source_name = ?",
                    "INSERT INTO dim_data_source (source_name, modality) VALUES (?, ?)",
                    (source_name,),
                    (source_name, modality),
                )
                source_cache[(source_name, modality)] = src_key

            gloss_key = gloss_cache.get(canonical_label)
            if gloss_key is None:
                gloss_key = get_or_create_id(
                    cur,
                    "SELECT gloss_key FROM dim_sign_gloss WHERE canonical_label = ?",
                    "INSERT INTO dim_sign_gloss (canonical_label, source_name, raw_label) VALUES (?, ?, ?)",
                    (canonical_label,),
                    (canonical_label, source_name, raw_label),
                )
                gloss_cache[canonical_label] = gloss_key

            split_key = split_cache.get(split_hint)
            if split_key is None:
                split_key = get_or_create_id(
                    cur,
                    "SELECT split_key FROM dim_split WHERE split_name = ?",
                    "INSERT INTO dim_split (split_name) VALUES (?)",
                    (split_hint,),
                    (split_hint,),
                )
                split_cache[split_hint] = split_key

            is_dup = 1 if row["is_duplicate"].lower() in ("true", "1", "yes") else 0

            cur.execute(
                """
                INSERT OR REPLACE INTO fact_sign_samples (
                    sample_id, source_key, run_key, gloss_key, split_key,
                    source_split_hint, content_hash, is_duplicate, modality
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["sample_id"],
                    src_key,
                    run_key,
                    gloss_key,
                    split_key,
                    split_hint,
                    row["content_hash"],
                    is_dup,
                    modality,
                ),
            )

            cur.execute(
                """
                INSERT OR IGNORE INTO lineage_sample_sources (
                    sample_id, etl_run_id, file_ref, label_ref
                ) VALUES (?, ?, ?, ?)
                """,
                (row["sample_id"], etl_run_id, row["file_ref"], row["label_ref"]),
            )
            loaded += 1

    conn.commit()

    totals = cur.execute(
        """
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN is_duplicate = 0 THEN 1 ELSE 0 END) AS unique_rows,
            SUM(CASE WHEN is_duplicate = 1 THEN 1 ELSE 0 END) AS duplicate_rows
        FROM fact_sign_samples
        """
    ).fetchone()

    by_source = cur.execute(
        """
        SELECT source_name, SUM(total_rows), SUM(unique_rows), SUM(duplicate_rows)
        FROM mart_dataset_stats
        GROUP BY source_name
        ORDER BY source_name
        """
    ).fetchall()

    conn.close()

    print(f"Loaded staging run: {etl_run_id} ({loaded} rows processed)")
    print(f"Warehouse DB: {DB_PATH}")
    print(f"Totals -> total: {totals[0]}, unique: {totals[1]}, duplicates: {totals[2]}")
    for name, tot, uniq, dup in by_source:
        print(f"  {name}: total={tot}, unique={uniq}, duplicates={dup}")


if __name__ == "__main__":
    main()