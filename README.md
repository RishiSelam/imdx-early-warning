# IMDX Early Warning System

An ML-based early-warning system for predicting file-transfer failures using operational metadata and cost-sensitive decision-making.

## Project Overview

This project develops an XGBoost classification pipeline to predict whether an IMDX file-transfer job will fail.

The dataset contains 40,000 file-transfer jobs recorded between January and June 2026. Each observation represents one transfer job.

The primary objective is to identify potential failures before they occur while balancing missed failures, false alarms, and human-review costs.

## Dataset

- Total observations: 40,000
- Training observations: 33,257
- Validation observations: 6,743
- Target variable: `failed`
  - `0`: Successful transfer
  - `1`: Failed transfer
- Failure rate: Approximately 20%

### Prediction Features

The model uses 12 prediction-time features:

| Feature | Description |
|---|---|
| size_mb | File size |
| hour_of_day | Hour of transfer |
| day_of_week | Day of transfer |
| concurrent_jobs | Concurrent transfer jobs |
| queue_depth | Transfer queue depth |
| dest_latency_ms | Destination latency |
| chunk_size_mb | Transfer chunk size |
| quota_warning | Quota warning indicator |
| file_type | File format |
| protocol | Transfer protocol |
| source | Transfer source |
| region | Geographic region |

Leakage-prone fields and post-transfer information are excluded from prediction features.

See `data/data_dictionary.md` for the complete dataset documentation.

## Technology Stack

- Python
- Pandas and NumPy
- XGBoost
- Scikit-learn
- Matplotlib
- Joblib

## Project Structure

```text
Track3_AI_ML/
│
├── data/
│   ├── train.csv
│   └── data_dictionary.md
│
├── models/
│   ├── xgboost_pipeline.joblib
│   └── validation_indices.npz
│
├── reports/
│   ├── data_audit.json
│   ├── data_audit.md
│   ├── feature_importance.csv
│   ├── model_metrics.json
│   ├── reliability_plot.png
│   ├── threshold_sweep.csv
│   ├── validation_predictions.csv
│   └── validation_splits.csv
│
├── src/
│   ├── data_audit.py
│   ├── validation_analysis.py
│   └── train_model.py
│
├── api/
├── tests/
├── data_dictionary.md
├── Track3_AI_ML.pdf
└── README.md
```

## Methodology

### 1. Data Auditing

The dataset is inspected for:
- Missing values
- Duplicate records
- Target distribution
- Feature integrity
- Potential data leakage
- Tenant distribution

### 2. Validation Strategy

A chronological validation strategy is used to evaluate performance on later observations.

This better reflects the intended early-warning use case than randomly mixing historical and future observations.

### 3. Model Training

An XGBoost classifier is trained using a preprocessing pipeline.

The pipeline handles numerical and categorical features and is serialized using Joblib.

### 4. Model Evaluation

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Brier score
- Confusion matrix
- Feature importance
- Probability reliability analysis
- Decision-threshold analysis

### 5. Cost-Sensitive Decisions

The assignment specifies the following operational cost matrix:

| Outcome | Cost |
|---|---:|
| Missed failure | 20 |
| False alarm | 2 |
| Human review | 4 |

The decision system compares the expected costs of predicting success, predicting failure, or requesting human review. Under the current cost matrix, human review is never selected because its fixed cost (4) exceeds the maximum expected false-alarm cost (2).

A separate threshold sweep evaluates the trade-off between binary classification performance and operational cost.

## Model Performance

The following results were obtained using chronological validation.

| Metric | Result |
|---|---:|
| Accuracy | 80.10% |
| Precision | 44.44% |
| Recall | 1.50% |
| F1-score | 2.89% |
| ROC-AUC | 0.6114 |
| PR-AUC | 0.2758 |
| Brier Score | 0.1556 |

### Confusion Matrix

| | Predicted Success | Predicted Failure |
|---|---:|---:|
| Actual Success | 5,381 | 25 |
| Actual Failure | 1,317 | 20 |

### Threshold Analysis

The threshold sweep identifies different operating points:

| Objective | Threshold | Result |
|---|---:|---:|
| Lowest binary operational cost | 0.05 | 10,810 |
| Highest recall | 0.05 | 100% |
| Best F1-score | 0.16 | 0.3602 |

At threshold 0.05:
- Failure recall reaches 100%.
- 1,337 actual failures are detected.
- 5,405 false positives are generated.
- No actual failures are missed.

This demonstrates the trade-off between failure detection and alert volume.

**Note:** Binary threshold-sweep costs and three-way decision costs are calculated using different decision rules and should not be directly compared.

### Current Limitations

- The default binary classification operating point has very low recall.
- Lower thresholds substantially increase false-positive alerts.
- The model requires further calibration and threshold validation.
- The current project does not include an implemented prediction API or production deployment.
- The reported validation results should not be interpreted as guaranteed future performance.

## Installation

Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd Track3_AI_ML
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib joblib
```

## Running the Pipeline

Run the scripts from the project root in the following order:

```bash
python src/data_audit.py
python src/validation_analysis.py
python src/train_model.py
```

The validation analysis generates the chronological split artifacts consumed by model training. The dataset must be supplied locally as `data/train.csv`; it is excluded from Git.

Generated model artifacts and evaluation reports are saved in the `models/` and `reports/` directories.

## Future Improvements

- Improve failure detection recall.
- Investigate probability calibration.
- Optimize decision thresholds using operational costs.
- Evaluate performance across tenants and time periods.
- Add automated tests and prediction API support.
- Explore monitoring and model-drift detection.

## Project Status

The data auditing, chronological validation, XGBoost training, and evaluation pipeline have been implemented.

Model improvement and deployment remain future development areas.
