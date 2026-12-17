import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

TARGET = "failed"

SAFE_FEATURES = [
    "tenant_id", "file_type", "size_mb", "protocol", "source",
    "region", "job_start_ts", "hour_of_day", "day_of_week",
    "concurrent_jobs", "queue_depth", "dest_latency_ms",
    "chunk_size_mb", "quota_warning"
]

LEAKAGE = {
    "actual_duration_s": "Actual duration is only known after the transfer completes.",
    "retry_count": "Retry count is generated during transfer execution.",
    "partial_bytes_transferred": "Transferred bytes are only observed during or after execution.",
    "error_code": "Error codes are generated when a transfer encounters an error."
}

IDENTIFIERS = {
    "job_id": "Unique identifier, not a predictive feature."
}


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = set(SAFE_FEATURES + list(LEAKAGE) + list(IDENTIFIERS) + [TARGET])
    missing_columns = sorted(required - set(df.columns))

    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    df["job_start_ts"] = pd.to_datetime(
        df["job_start_ts"], errors="coerce", utc=True
    )

    rows, columns = df.shape
    failure_rate = float(df[TARGET].mean())
    target_counts = df[TARGET].value_counts().sort_index()

    missing_values = df.isnull().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    duplicate_job_ids = int(df["job_id"].duplicated().sum())

    tenant_count = int(df["tenant_id"].nunique())
    date_min = df["job_start_ts"].min()
    date_max = df["job_start_ts"].max()

    safe_missing = sorted(set(SAFE_FEATURES) - set(df.columns))
    assert not safe_missing

    report = {
        "dataset": str(DATA_PATH),
        "rows": int(rows),
        "columns": int(columns),
        "failure_rate": failure_rate,
        "target_distribution": {
            str(k): int(v) for k, v in target_counts.items()
        },
        "duplicate_rows": duplicate_rows,
        "duplicate_job_ids": duplicate_job_ids,
        "unique_tenants": tenant_count,
        "date_range": {
            "start": str(date_min),
            "end": str(date_max)
        },
        "missing_values": {
            str(k): int(v) for k, v in missing_values.items()
        },
        "safe_features": SAFE_FEATURES,
        "excluded_leakage": LEAKAGE,
        "excluded_identifiers": IDENTIFIERS
    }

    json_path = REPORT_DIR / "data_audit.json"
    md_path = REPORT_DIR / "data_audit.md"

    json_path.write_text(
        json.dumps(report, indent=4), encoding="utf-8"
    )

    md = [
        "# IMDX Dataset Audit",
        "",
        "## Dataset overview",
        f"- Rows: {rows:,}",
        f"- Columns: {columns}",
        f"- Failure rate: {failure_rate:.4%}",
        f"- Successful jobs: {int(target_counts.get(0, 0)):,}",
        f"- Failed jobs: {int(target_counts.get(1, 0)):,}",
        f"- Unique tenants: {tenant_count}",
        f"- Duplicate rows: {duplicate_rows}",
        f"- Duplicate job IDs: {duplicate_job_ids}",
        f"- Date range: {date_min} to {date_max}",
        "",
        "## Missing values",
        "| Column | Missing values |",
        "|---|---:|"
    ]

    for col, count in missing_values.items():
        md.append(f"| {col} | {count} |")

    md += [
        "",
        "## Safe prediction-time features",
        "The following features are known when a job starts:",
        ""
    ]

    md += [f"- `{col}`" for col in SAFE_FEATURES]

    md += [
        "",
        "## Excluded leakage columns",
        "| Column | Reason |",
        "|---|---|"
    ]

    for col, reason in LEAKAGE.items():
        md.append(f"| `{col}` | {reason} |")

    md += [
        "",
        "## Excluded identifiers",
        "| Column | Reason |",
        "|---|---|"
    ]

    for col, reason in IDENTIFIERS.items():
        md.append(f"| `{col}` | {reason} |")

    md += [
        "",
        "## Initial observations",
        "- No resampling has been performed.",
        "- The target is retained at its original class distribution.",
        "- Leakage columns are excluded from prediction-time features.",
        "- Temporal and tenant-based validation will be evaluated separately.",
        "",
        "## Important limitation",
        "This audit describes the supplied training dataset. It does not "
        "establish future model performance or prove that the data is "
        "representative of future transfers."
    ]

    md_path.write_text("\n".join(md), encoding="utf-8")

    print("\n========== IMDX DATA AUDIT ==========")
    print(f"Rows:               {rows:,}")
    print(f"Columns:            {columns}")
    print(f"Failure rate:       {failure_rate:.4%}")
    print(f"Unique tenants:     {tenant_count}")
    print(f"Duplicate rows:     {duplicate_rows}")
    print(f"Duplicate job IDs:  {duplicate_job_ids}")
    print(f"Date range:         {date_min} to {date_max}")
    print(f"\nSafe features:      {len(SAFE_FEATURES)}")
    print(f"Leakage exclusions: {len(LEAKAGE)}")
    print(f"\nReports generated:")
    print(f"  {md_path}")
    print(f"  {json_path}")
    print("=====================================\n")


if __name__ == "__main__":
    main()
