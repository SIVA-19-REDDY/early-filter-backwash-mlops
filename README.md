# Early Filter Backwash Requirement Prediction — End-to-End MLOps (SET 12)

**Author:** Siva Poli Reddy  
**Course:** MLOps | **College:** Vignan's Foundation for Science, Technology and Research  

An end-to-end, leakage-free MLOps system that predicts whether a water treatment plant filter requires early backwashing (`1 = Early Backwash Required`, `0 = Continue Operation`) prior to its next scheduled maintenance interval.

---

## Project Directory Structure

```text
early-filter-backwash-mlops/
├── data/
│   ├── raw/
│   │   ├── V1.csv
│   │   ├── V2.csv
│   │   └── generation_metadata.json
│   ├── processed/
│   │   ├── v1_train.csv, v1_val.csv, v1_test.csv
│   │   ├── v2_train.csv, v2_val.csv, v2_test.csv
│   │   ├── pooled_train.csv, pooled_val.csv, pooled_test.csv
│   │   └── split_summary.json
│   └── unseen_sample.csv
├── feature_store/
│   ├── features_v1.csv
│   ├── features_v2.csv
│   └── feature_registry.json
├── src/
│   ├── generate_data.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── pipeline.py
├── models/
│   ├── best_model.pkl
│   ├── baseline_model.pkl
│   └── model_metadata.json
├── api/
│   └── main.py
├── scripts/
│   ├── test_api_requests.py
│   └── generate_report.py
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── reports/
│   ├── model_comparison.csv
│   ├── test_results.csv
│   ├── mlflow_runs_evidence.csv
│   ├── mlflow_registry_evidence.json
│   ├── api_test_evidence.json
│   ├── sample_predictions.csv
│   ├── architecture.png
│   ├── confusion_matrices/
│   ├── figures/
│   └── final_report.pdf
├── mlruns/
├── .github/workflows/
│   └── mlops-ci.yml
├── api_tests.http
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Key Verified Results

- **Selected Model (by Validation Macro F1):** `GradientBoostingClassifier` (`combined` 14-feature set, `n_estimators=150`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.9`)
  - **Pooled Validation:** Macro F1 = `0.7919`, Precision = `0.7916`, Recall = `0.7923`, Accuracy = `0.7958`
  - **MLflow Registry:** `EarlyBackwashClassifier` Version `1` (`Experiment: Early_Filter_Backwash_Prediction`, 30 tracked runs)
- **Locked Test Set Evaluation:**

| Test Set | Samples | Model | Macro F1 | Precision | Recall | Accuracy |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **V1_Test** | 160 | LogisticRegression Baseline (original) | 0.7448 | 0.7438 | 0.7459 | 0.7688 |
| **V1_Test** | 160 | **Frozen GradientBoosting (combined)** | **0.7506** | **0.7506** | **0.7506** | **0.7750** |
| **V2_Test** | 80 | LogisticRegression Baseline (original) | 0.6814 | 0.6927 | 0.6767 | 0.7125 |
| **V2_Test** | 80 | Frozen GradientBoosting (combined) | 0.6703 | 0.6781 | 0.6667 | 0.7000 |
| **Pooled_Test** | 240 | LogisticRegression Baseline (original) | 0.7475 | 0.7467 | 0.7492 | 0.7500 |
| **Pooled_Test** | 240 | Frozen GradientBoosting (combined) | 0.7470 | 0.7463 | 0.7481 | 0.7500 |

---

## Windows PowerShell Execution Commands

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Datasets (`V1.csv` & `V2.csv`)
```powershell
.\.venv\Scripts\python.exe src/generate_data.py
```

### 3. Run End-to-End Prefect MLOps Pipeline
Automates dataset validation, stratified 60/20/20 splitting (`random_state=21`), feature store creation, MLflow training/tuning, model freezing, and locked test evaluation:
```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

*(Alternatively, run training and evaluation individually:)*
```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
```

### 4. Launch MLflow Tracking & Model Registry UI
```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```
Open `http://127.0.0.1:5000` in your browser to inspect `Early_Filter_Backwash_Prediction` and `EarlyBackwashClassifier`.

### 5. Start FastAPI Server (Uvicorn) & Test Without Swagger UI
Terminal 1 — Start Uvicorn:
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 — Test `/health` and `/predict` (two valid requests + one invalid request) using Python `requests`:
```powershell
.\.venv\Scripts\python.exe scripts/test_api_requests.py http://127.0.0.1:8000
```
*(Or open `api_tests.http` in VS Code with the REST Client extension.)*

### 6. Batch Prediction CLI (`predict.py`)
```powershell
.\.venv\Scripts\python.exe predict.py --input data/unseen_sample.csv --output reports/sample_predictions.csv
```

### 7. Run Automated Unit & API Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### 8. Regenerate Architecture Diagram, Charts & Academic PDF Report
```powershell
.\.venv\Scripts\python.exe scripts/generate_report.py
```

---

## GitHub Repository Submission Commands

```powershell
git init
git branch -M main
git add .
git status
git commit -m "Complete End-to-End MLOps Project - SET 12 Early Filter Backwash Prediction"
git remote add origin https://github.com/SIVA-19-REDDY/early-filter-backwash-mlops.git
git push -u origin main
```
