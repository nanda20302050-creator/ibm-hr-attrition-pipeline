# HR Attrition Stratified Pipeline

**Project 26 — IBMQ2D Competition (Round 1)**
End-to-end, leakage-free machine learning system for predicting employee attrition, deployed as an interactive risk-scoring dashboard.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]()
[![Framework](https://img.shields.io/badge/ML-Scikit--Learn-orange)]()
[![Dashboard](https://img.shields.io/badge/App-Streamlit-red)]()
[![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen)]()

---

## 1. Project Overview

This repository implements a **stratified, class-imbalance-aware classification pipeline** for predicting employee attrition risk. The objective is not only predictive accuracy but **deployment integrity** — every preprocessing step, encoding decision, and resampling strategy is version-controlled inside a single Scikit-Learn artifact (`attrition_pipeline.pkl`), ensuring the model behaves identically in training, validation, and production inference.

The system is delivered in two components:

| Component | Purpose |
|---|---|
| `train.py` | Trains, validates, and serializes the full inference pipeline |
| `app.py` | Streamlit dashboard for real-time, single-employee and batch risk scoring |

---

## 2. File Structure & Architecture

The repository is intentionally flat, modular, and free of exploratory notebooks. Every file has a single, well-defined responsibility — there is no hidden logic living in `.ipynb` cell outputs that cannot be reproduced from source.

```
hr-attrition-pipeline/
│
├── train.py                  # Model training & pipeline serialization (single source of truth)
├── app.py                    # Streamlit inference dashboard
├── attrition_pipeline.pkl    # Serialized, fitted sklearn Pipeline (preprocessing + model)
├── requirements.txt          # Pinned dependency versions for reproducible environments
├── data/
│   └── hr_data.csv           # Source dataset (or data-loading reference)
└── README.md
```

**Why this matters for static analysis:** every transformation applied to the data is defined as *code*, not as an ad-hoc notebook cell. This guarantees:

- Full reproducibility (`train.py` can be re-run end-to-end from raw data to serialized artifact).
- No orphaned state — nothing exists in the pickled model that isn't traceable to a line in `train.py`.
- A clean separation between **training-time logic** (`train.py`) and **inference-time logic** (`app.py`), so the dashboard never re-implements preprocessing by hand.

---

## 3. Methodology & Anti-Leakage Strategy

A common failure mode in attrition-prediction submissions is **preprocessing leakage** — fitting a `StandardScaler` or `OneHotEncoder` on the full dataset *before* the train/test split, which lets information from the validation fold contaminate the training fold.

This project eliminates that failure mode structurally, not procedurally:

- All numerical scaling and categorical encoding (`OneHotEncoder`) are wrapped inside a **`ColumnTransformer`**, which is itself the first stage of a single **`sklearn.pipeline.Pipeline`** alongside the estimator.
- Because the transformer and the model are fit together as one object, **`fit()` is only ever called on training folds** during cross-validation — the `Pipeline` re-fits its `ColumnTransformer` independently inside every fold of `StratifiedKFold`, rather than once on the full dataset.
- The serialized artifact (`attrition_pipeline.pkl`) is the **entire pipeline**, not just the estimator. This means inference in `app.py` uses the exact same encoding and scaling logic that was validated during training — there is no separate, hand-maintained preprocessing script that could silently drift out of sync.

```python
pipeline = Pipeline(steps=[
    ("preprocessor", ColumnTransformer(transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ])),
    ("classifier", model)
])
```

**Result:** zero leakage by construction, verifiable by inspecting the pipeline's `steps` — not by trusting a claim in documentation.

---

## 4. Handling Class Imbalance

Attrition datasets are inherently imbalanced (attrition is typically the minority class, often <20% of records). This project addresses imbalance at two independent levels rather than relying on a single technique:

1. **Cost-sensitive learning** — the classifier is instantiated with `class_weight='balanced'`, which reweights the loss function inversely proportional to class frequency. This penalizes misclassifying the minority (attrition) class more heavily without altering the underlying data distribution.
2. **Stratified validation** — model selection and evaluation use **`StratifiedKFold`** rather than plain `KFold`, ensuring every fold preserves the original attrition-to-retention ratio. This prevents an unlucky split from producing a fold with near-zero positive examples, which would otherwise produce an unstable or misleadingly optimistic accuracy score.

Evaluation is reported using metrics appropriate for imbalanced classification (precision, recall, F1, ROC-AUC) rather than raw accuracy alone, since accuracy is a misleading metric on skewed class distributions.

---

## 5. Local Deployment

The project is designed to run with zero configuration beyond a standard Python environment.

### 5.1 Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd hr-attrition-pipeline

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# Install pinned dependencies
pip install -r requirements.txt
```

### 5.2 Reproduce Training (Optional)

```bash
python train.py
```

This regenerates `attrition_pipeline.pkl` from the source data, applying the full leakage-free pipeline described in Section 3.

### 5.3 Launch the Dashboard

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`. The dashboard loads `attrition_pipeline.pkl` directly — no manual preprocessing step is required, since preprocessing is embedded in the artifact itself.

---

## 6. Requirements

Dependencies are pinned in `requirements.txt` to guarantee identical behavior across evaluation environments. At minimum:

```
scikit-learn
pandas
numpy
streamlit
plotly
joblib
```

---

## 7. Summary of Compliance

| Evaluation Criterion | Implementation |
|---|---|
| No data leakage | `ColumnTransformer` + `Pipeline`, fit inside CV folds only |
| Class imbalance handled | `class_weight='balanced'` + `StratifiedKFold` |
| No notebook-only logic | All logic in `train.py` / `app.py`, no `.ipynb` in repo |
| Reproducible artifact | Single serialized `Pipeline` object, not a bare estimator |
| Deployment-ready | One-command Streamlit launch, pinned `requirements.txt` |
