# Sign-Language AI Data Engineering Platform

An end-to-end Data Engineering project that integrates multiple sign-language datasets into a structured, traceable data platform and produces quality-checked dataset releases for downstream machine learning workflows.

The project demonstrates a complete data lifecycle: raw data inspection, source validation, quarantine management, ETL transformations, duplicate detection, dimensional data warehousing, data lineage, and versioned dataset exports.


## Overview

Sign-language datasets are often distributed across different formats, directory structures, annotation conventions, and data splits. Combining these sources for machine learning requires more than simply placing the files in one directory.

This project addresses that challenge by building a data engineering pipeline around two public sign-language datasets:

- **Sign Language MNIST:** A tabular representation of 28×28 grayscale hand-sign images, where each row contains a numeric label and pixel values.
- **ArSL:** An Arabic Sign Language image dataset containing image files and corresponding annotation files.

The platform processes these sources through a series of ingestion, validation, transformation, and warehousing stages. It preserves source information and sample-level lineage while producing structured metadata exports that can be used by downstream machine learning pipelines.

Rather than training a model itself, the platform focuses on preparing, organizing, validating, and managing the data that machine learning systems depend on.

## Project Objectives

The main objectives are:

1. **Multi-source integration:** Process datasets with different storage formats, annotation structures, and metadata conventions.
2. **Data validation:** Identify malformed files, invalid records, missing annotations, and inconsistent source structures.
3. **Data standardization:** Transform source-specific labels and metadata into a consistent staging representation while retaining original values.
4. **Duplicate detection:** Identify repeated samples using SHA-256 content hashes.
5. **Data warehousing:** Store structured sample metadata using a dimensional star-schema design.
6. **Data lineage:** Maintain references to original data files, annotations, and ETL runs.
7. **AI dataset preparation:** Generate reproducible train, validation, and test metadata exports with quality checks and checksums.

## Architecture

The pipeline follows a layered architecture, separating raw data, validation, transformation, warehousing, and downstream exports.

```mermaid
flowchart TD
    A["Sign Language MNIST"] --> C["Raw Data Layer"]
    B["ArSL Dataset"] --> C

    C --> D["Raw Data Inspection"]
    D --> E["Source Validation"]

    E --> F["Validation Reports"]
    E --> G["Quarantine Records"]

    C --> H["ETL Transformation"]
    H --> I["Data Standardization"]
    I --> J["Hash-Based Deduplication"]
    J --> K["Conformed Staging Data"]

    K --> L["SQLite Data Warehouse"]
    L --> M["Star Schema"]
    M --> N["Dataset Statistics and Lineage"]

    L --> O["Dataset Export"]
    O --> P["Quality Gates"]
    P --> Q["Versioned CSV Manifests"]
    Q --> R["Manifest and Dataset Card"]
```

### Pipeline Layers

| Layer | Responsibility |
|---|---|
| Raw | Stores the original source datasets without modifying them. |
| Inspection | Discovers files and records source metadata and checksums. |
| Validation | Checks structural integrity and identifies invalid records. |
| Quarantine | Stores validation reports and references to problematic records. |
| Staging | Standardizes records, generates sample identifiers, and detects duplicates. |
| Warehouse | Stores structured metadata, dimensions, facts, and lineage. |
| Export | Produces versioned dataset manifests and quality reports. |

## Data Sources
- Source A: Sign Language MNIST (Kaggle / Hugging Face)
- Source B: ArSL dataset (Kaggle)

### Source Integration Strategy

The two sources are not treated as interchangeable image collections. Their original formats, labels, and modality information are retained.

Instead, the pipeline creates a shared metadata structure containing:
- Source identity.
- Data modality.
- Original label.
- Canonical label.
- Dataset split.
- Content hash.
- File and annotation references.

This allows the sources to be managed through a common warehouse without assuming that identically named labels necessarily have identical meanings.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Ingestion, validation, ETL, and export logic |
| SQL | Relational schema and analytical queries |
| SQLite | Local analytical data warehouse |
| CSV | Staging data and dataset metadata exports |
| JSON | Run summaries, validation reports, and release manifests |
| SHA-256 | File integrity and duplicate detection |
| Git / GitHub | Version control and project documentation |

The implementation primarily uses Python's standard library for file processing, hashing, CSV/JSON handling, timestamps, and SQLite database operations.

## Pipeline Walkthrough

### 1. Raw Data Inspection

**Module:** `src/ingest/inspect_raw.py`

The inspection stage discovers the available source files and generates an inventory before processing begins.

It records information such as:
- Source dataset.
- Dataset split.
- File role.
- File extension.
- File size.
- SHA-256 checksum.
- Ingestion run identifier.

The inventory is exported in CSV and JSON formats.

This provides an initial overview of the available data and establishes file-level metadata for subsequent stages.

### 2. Source Validation and Quarantine

**Module:** `src/ingest/validate_sources.py`

The validation stage checks whether the raw datasets follow the expected structural conventions.

**Sign Language MNIST validation includes:**
- Checking for empty CSV files.
- Verifying the expected leading `label` column.
- Checking row-column consistency.
- Validating that labels are integers.
- Ensuring labels fall within the supported range of 0–25.

**ArSL validation includes:**
- Discovering supported image formats.
- Matching image files with annotation files using filename stems.
- Detecting empty image files.
- Detecting missing annotation files.
- Detecting empty annotation files.
- Identifying annotation files without corresponding images.

Invalid records are not silently discarded from the validation results. They are recorded with a reason and a reference to the affected file or record.

**Generated outputs:**
- `validation_report.json`
- `quarantine_records.csv`

Each validation run receives a UTC timestamp-based identifier.

### 3. ETL and Data Standardization

**Module:** `src/transform/build_staging.py`

The transformation stage converts the two source formats into a common structured representation.

Each staged sample includes:

| Field | Description |
|---|---|
| `sample_id` | Generated identifier for the sample |
| `source_name` | Originating dataset |
| `source_split_hint` | Original dataset split |
| `modality` | Representation of the sample |
| `raw_label` | Original source label |
| `canonical_label` | Standardized source-specific label |
| `content_hash` | SHA-256 content fingerprint |
| `is_duplicate` | Duplicate indicator |
| `file_ref` | Reference to the original sample |
| `label_ref` | Reference to its source annotation |

**Label standardization**

MNIST numeric labels are mapped to alphabetic characters, while ArSL annotation labels are extracted from their corresponding files.

The pipeline applies source-specific prefixes to avoid treating labels from different datasets as equivalent without an explicit mapping.

**Sample identification**

Stable identifiers are generated using SHA-256-based logic and source-specific information.

**Duplicate detection**

The pipeline calculates content hashes and maintains a set of hashes encountered during the run.

When a previously encountered hash appears again, the corresponding record is marked as a duplicate.

Duplicate records remain in the staging dataset with an `is_duplicate` flag. This preserves information about the source data while allowing downstream processes to exclude repeated samples.

**Generated outputs:**
- `samples_staged.csv`
- `etl_summary.json`

The summary records total staged rows, counts by source, detected duplicates, and the number of unique samples.

### 4. Data Warehouse Loading

**Module:** `src/warehouse/load_warehouse.py`

The warehouse stage loads the conformed staging records into a local SQLite database.

The database uses a dimensional model to organize sample metadata and support analytical queries.

The loader:
1. Identifies the latest staging run.
2. Creates the warehouse schema if necessary.
3. Resolves or creates dimension records.
4. Inserts sample records into the fact table.
5. Records source references and ETL lineage.
6. Commits the transaction.
7. Generates summary statistics by source.

The loader uses lookup-and-create logic to reuse existing dimension records rather than unnecessarily duplicating them.

The resulting database is stored at:

`Data/warehouse/sign_warehouse.sqlite3`

## Data Warehouse Design

The warehouse follows a star-schema structure with one central fact table and four dimensions.

### Schema Overview

```mermaid
erDiagram
    dim_data_source ||--o{ fact_sign_samples : identifies
    dim_pipeline_run ||--o{ fact_sign_samples : loads
    dim_sign_gloss ||--o{ fact_sign_samples : labels
    dim_split ||--o{ fact_sign_samples : partitions
    fact_sign_samples ||--o{ lineage_sample_sources : traces

    dim_data_source {
        int source_key PK
        text source_name
        text modality
        text license_note
    }

    dim_pipeline_run {
        int run_key PK
        text etl_run_id
        text stage_name
        text created_at_utc
    }

    dim_sign_gloss {
        int gloss_key PK
        text canonical_label
        text source_name
        text raw_label
    }

    dim_split {
        int split_key PK
        text split_name
    }

    fact_sign_samples {
        text sample_id PK
        int source_key FK
        int run_key FK
        int gloss_key FK
        int split_key FK
        text source_split_hint
        text content_hash
        boolean is_duplicate
        text modality
    }

    lineage_sample_sources {
        int lineage_id PK
        text sample_id FK
        text etl_run_id
        text file_ref
        text label_ref
    }
```

### Dimension Tables

**`dim_data_source`**

Stores the identity of each dataset source and its associated modality.

**`dim_pipeline_run`**

Tracks ETL execution runs, their identifiers, stage names, and timestamps.

**`dim_sign_gloss`**

Stores canonical labels alongside their original source and raw label values.

**`dim_split`**

Stores the dataset split classifications.

### Fact Table

**`fact_sign_samples`**

The central fact table stores one record per sample and connects it to its corresponding dimensions.

It includes:
- Sample identifier.
- Source, run, label, and split keys.
- Original split information.
- Content hash.
- Duplicate status.
- Data modality.

### Lineage Table

**`lineage_sample_sources`**

Maintains references to the original sample and annotation locations, together with the ETL run that processed them.

This makes it possible to trace a warehouse record back to its source files.

### Analytical View

**`mart_dataset_stats`**

A database view aggregates sample counts by:
- Data source.
- Modality.
- Canonical label.
- Dataset split.

It reports:
- Total rows.
- Unique rows.
- Duplicate rows.

This provides a convenient analytical layer for inspecting dataset composition without repeatedly writing the underlying joins.

## Data Quality and Reliability

Data quality is addressed at multiple stages of the pipeline.

| Quality concern | Implemented approach |
|---|---|
| Empty source files | Detected during validation |
| Malformed MNIST records | Header, column-count, and label checks |
| Invalid labels | Numeric and range validation |
| Missing ArSL annotations | Image-to-label matching |
| Orphan annotations | Detection of labels without matching images |
| Duplicate samples | SHA-256 content hashing |
| Missing canonical labels | Checked before export |
| Empty dataset splits | Export quality gates |
| Insufficient dataset size | Minimum unique-sample threshold |
| File integrity | SHA-256 export checksums |

### Quarantine Management

Instead of mixing problematic records with validated data, the validation stage generates dedicated quarantine reports.

These reports include the source, split, record reference, validation failure reason, and additional details.

This improves traceability and makes data-quality issues easier to investigate.

### Duplicate Handling

Duplicate samples are flagged rather than immediately deleted.

This preserves the original dataset inventory and allows downstream exports to exclude duplicates while keeping their metadata available in the warehouse.

## AI-Ready Dataset Export

**Module:** `src/export/export_dataset.py`

The export stage creates a versioned metadata release from the warehouse.

The current release version is:

`v1.0.0`

The exporter retrieves non-duplicate samples and their associated metadata from the warehouse.

It then:
1. Excludes records marked as duplicates.
2. Checks for missing canonical labels.
3. Assigns records to train, validation, and test splits.
4. Checks that all required splits contain samples.
5. Enforces a minimum threshold of 1,000 unique exported samples.
6. Generates CSV manifests.
7. Calculates SHA-256 checksums.
8. Produces a JSON release manifest and a dataset card.

### Dataset Splitting

Existing supported split hints (`train`, `val`, and `test`) are retained.

For records without a recognized split hint, the exporter uses a deterministic SHA-256-based assignment derived from the sample ID:

| Split | Hash bucket range | Approximate proportion |
|---|---:|---:|
| Train | 0–79 | 80% |
| Validation | 80–89 | 10% |
| Test | 90–99 | 10% |

Because the fallback uses a hash of the sample ID, the same sample receives the same split when exported again.

### Exported Files

The release directory contains:

```text
Data/
└── exports/
    └── v1.0.0/
        ├── train.csv
        ├── val.csv
        ├── test.csv
        ├── manifest.json
        └── dataset_card.md
```

Each CSV contains metadata fields such as:

- `sample_id`
- `source_name`
- `modality`
- `canonical_label`
- `split`
- `content_hash`
- `file_ref`
- `label_ref`

The CSV files act as metadata manifests. The original image or pixel data remains in the raw source directories and is referenced through the exported records.

### Quality Gates

The exporter evaluates the following conditions:

| Quality gate | Requirement |
|---|---|
| No null labels | All exported records must have canonical labels |
| Minimum unique samples | At least 1,000 records |
| Non-empty training split | At least one training sample |
| Non-empty validation split | At least one validation sample |
| Non-empty test split | At least one test sample |

The release manifest records the result of each gate, split counts, total exported records, excluded duplicates, skipped null labels, and file checksums.

A release is marked as passing only when all quality gates are satisfied.

## Project Structure

The main project components are organized by pipeline responsibility.

```text
Sign-To-Text-AI-Data-Platform/
│
├── Data/
│   ├── raw/
│   │   ├── mnist/
│   │   └── arsl/
│   │
│   ├── quarantine/
│   ├── staging/
│   │   └── conformed/
│   ├── warehouse/
│   └── exports/
│
├── src/
│   ├── ingest/
│   │   ├── inspect_raw.py
│   │   └── validate_sources.py
│   │
│   ├── transform/
│   │   └── build_staging.py
│   │
│   ├── warehouse/
│   │   └── load_warehouse.py
│   │
│   └── export/
│       └── export_dataset.py
│
├── sql/
│   └── ddl/
│       └── 001_star_schema.sql
│
├── README.md
└── requirements.txt
```

## Project Scope

This project focuses on the data engineering infrastructure supporting sign-language AI applications.

It does not train or evaluate a sign-language recognition model. Instead, it builds the data processing and management foundation needed to make datasets more organized, traceable, and suitable for downstream model development.

The resulting platform demonstrates how data engineering principles can support the development of more reliable AI systems.
