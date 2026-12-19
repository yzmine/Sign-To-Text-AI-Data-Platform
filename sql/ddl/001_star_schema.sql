-- Stage 4: Star Schema, Lineage, and Dataset Statistics

CREATE TABLE IF NOT EXISTS dim_data_source (
    source_key      SERIAL PRIMARY KEY,
    source_name     TEXT NOT NULL UNIQUE,
    modality        TEXT NOT NULL,
    license_note    TEXT NOT NULL DEFAULT 'public_dataset'
);

CREATE TABLE IF NOT EXISTS dim_pipeline_run (
    run_key         SERIAL PRIMARY KEY,
    etl_run_id      TEXT NOT NULL UNIQUE,
    stage_name      TEXT NOT NULL,
    created_at_utc  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_sign_gloss (
    gloss_key       SERIAL PRIMARY KEY,
    canonical_label TEXT NOT NULL UNIQUE,
    source_name     TEXT NOT NULL,
    raw_label       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_split (
    split_key       SERIAL PRIMARY KEY,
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
    is_duplicate        BOOLEAN NOT NULL,
    modality            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lineage_sample_sources (
    lineage_id      SERIAL PRIMARY KEY,
    sample_id       TEXT NOT NULL REFERENCES fact_sign_samples(sample_id),
    etl_run_id      TEXT NOT NULL,
    file_ref        TEXT NOT NULL,
    label_ref       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fact_content_hash ON fact_sign_samples(content_hash);
CREATE INDEX IF NOT EXISTS idx_fact_dup ON fact_sign_samples(is_duplicate);
CREATE INDEX IF NOT EXISTS idx_lineage_sample ON lineage_sample_sources(sample_id);

CREATE VIEW mart_dataset_stats AS
SELECT
    ds.source_name,
    f.modality,
    g.canonical_label,
    sp.split_name,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN f.is_duplicate THEN 0 ELSE 1 END) AS unique_rows,
    SUM(CASE WHEN f.is_duplicate THEN 1 ELSE 0 END) AS duplicate_rows
FROM fact_sign_samples f
JOIN dim_data_source ds ON ds.source_key = f.source_key
JOIN dim_sign_gloss g ON g.gloss_key = f.gloss_key
JOIN dim_split sp ON sp.split_key = f.split_key
GROUP BY ds.source_name, f.modality, g.canonical_label, sp.split_name;