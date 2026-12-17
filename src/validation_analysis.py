from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

TARGET = "failed"
TIME_COLUMN = "job_start_ts"
GROUP_COLUMN = "tenant_id"
RANDOM_STATE = 42

SAFE_FEATURES = [
    "tenant_id", "file_type", "size_mb", "protocol", "source",
    "region", "job_start_ts", "hour_of_day", "day_of_week",
    "concurrent_jobs", "queue_depth", "dest_latency_ms",
    "chunk_size_mb", "quota_warning"
]


def describe_split(name, df, train_idx, test_idx):
    train = df.iloc[train_idx]
    test = df.iloc[test_idx]

    train_tenants = set(train[GROUP_COLUMN])
    test_tenants = set(test[GROUP_COLUMN])

    return {
        "strategy": name,
        "train_rows": len(train),
        "validation_rows": len(test),
        "train_failure_rate": round(float(train[TARGET].mean()), 5),
        "validation_failure_rate": round(float(test[TARGET].mean()), 5),
        "train_tenants": len(train_tenants),
        "validation_tenants": len(test_tenants),
        "overlapping_tenants": len(train_tenants & test_tenants),
        "train_start": str(train[TIME_COLUMN].min()),
        "train_end": str(train[TIME_COLUMN].max()),
        "validation_start": str(test[TIME_COLUMN].min()),
        "validation_end": str(test[TIME_COLUMN].max()),
    }


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("Loading IMDX dataset...")
    df = pd.read_csv(DATA_PATH)

    missing = set(SAFE_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN], errors="coerce", utc=True
    )

    if df[TIME_COLUMN].isna().any():
        raise ValueError("Invalid timestamps found.")

    if df[TARGET].isna().any():
        raise ValueError("Missing target values found.")

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes 0 and 1.")

    y = df[TARGET]
    indices = np.arange(len(df))

    # 1. Random stratified split
    random_train, random_test = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 2. Chronological split: January-May vs June
    june_start = pd.Timestamp("2026-06-01", tz="UTC")

    time_train = indices[df[TIME_COLUMN] < june_start]
    time_test = indices[df[TIME_COLUMN] >= june_start]

    if len(time_train) == 0 or len(time_test) == 0:
        raise ValueError("Time split produced an empty partition.")

    # 3. Tenant-grouped split: unseen tenants in validation
    group_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    tenant_train, tenant_test = next(
        group_splitter.split(indices, y, groups=df[GROUP_COLUMN])
    )

    splits = {
        "random": (random_train, random_test),
        "time": (time_train, time_test),
        "tenant": (tenant_train, tenant_test),
    }

    # Verify tenant isolation
    train_tenants = set(df.iloc[tenant_train][GROUP_COLUMN])
    test_tenants = set(df.iloc[tenant_test][GROUP_COLUMN])

    if train_tenants & test_tenants:
        raise AssertionError("Tenant leakage detected.")

    # Verify chronological isolation
    if df.iloc[time_train][TIME_COLUMN].max() >= df.iloc[time_test][TIME_COLUMN].min():
        raise AssertionError("Chronological leakage detected.")

    # Save reusable split indices
    np.savez_compressed(
        MODEL_DIR / "validation_indices.npz",
        random_train=random_train,
        random_test=random_test,
        time_train=time_train,
        time_test=time_test,
        tenant_train=tenant_train,
        tenant_test=tenant_test,
    )

    # Generate comparison report
    results = [
        describe_split(name, df, train_idx, test_idx)
        for name, (train_idx, test_idx) in splits.items()
    ]

    report = pd.DataFrame(results)
    report.to_csv(REPORT_DIR / "validation_splits.csv", index=False)

    print("\n========== VALIDATION ANALYSIS ==========")
    print(report.to_string(index=False))

    print("\nValidation indices saved:")
    print(MODEL_DIR / "validation_indices.npz")

    print("\nReport saved:")
    print(REPORT_DIR / "validation_splits.csv")

    print("\nAll validation split checks passed.")


if __name__ == "__main__":
    main()
