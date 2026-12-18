# IMDX Dataset Audit

## Dataset overview
- Rows: 40,000
- Columns: 20
- Failure rate: 20.4475%
- Successful jobs: 31,821
- Failed jobs: 8,179
- Unique tenants: 60
- Duplicate rows: 0
- Duplicate job IDs: 0
- Date range: 2026-01-01 00:01:00+00:00 to 2026-06-30 23:54:00+00:00

## Missing values
| Column | Missing values |
|---|---:|
| job_id | 0 |
| tenant_id | 0 |
| file_type | 0 |
| size_mb | 0 |
| protocol | 0 |
| source | 0 |
| region | 0 |
| job_start_ts | 0 |
| hour_of_day | 0 |
| day_of_week | 0 |
| concurrent_jobs | 0 |
| queue_depth | 0 |
| dest_latency_ms | 0 |
| chunk_size_mb | 0 |
| quota_warning | 0 |
| actual_duration_s | 0 |
| retry_count | 0 |
| partial_bytes_transferred | 0 |
| error_code | 31821 |
| failed | 0 |

## Safe prediction-time features
The following features are known when a job starts:

- `tenant_id`
- `file_type`
- `size_mb`
- `protocol`
- `source`
- `region`
- `job_start_ts`
- `hour_of_day`
- `day_of_week`
- `concurrent_jobs`
- `queue_depth`
- `dest_latency_ms`
- `chunk_size_mb`
- `quota_warning`

## Excluded leakage columns
| Column | Reason |
|---|---|
| `actual_duration_s` | Actual duration is only known after the transfer completes. |
| `retry_count` | Retry count is generated during transfer execution. |
| `partial_bytes_transferred` | Transferred bytes are only observed during or after execution. |
| `error_code` | Error codes are generated when a transfer encounters an error. |

## Excluded identifiers
| Column | Reason |
|---|---|
| `job_id` | Unique identifier, not a predictive feature. |

## Initial observations
- No resampling has been performed.
- The target is retained at its original class distribution.
- Leakage columns are excluded from prediction-time features.
- Temporal and tenant-based validation will be evaluated separately.

## Important limitation
This audit describes the supplied training dataset. It does not establish future model performance or prove that the data is representative of future transfers.