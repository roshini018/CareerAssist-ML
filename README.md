# CareerAssist ML — Placement readiness and salary prediction

A Flask/scikit-learn application for exploring predicted placement outcomes from student academic, experience, and skill profiles. It is an upgraded version of the original Placement-Prediction project.

## What is new?

- Reproducible training and hyperparameter search for Logistic Regression, Decision Tree, Random Forest and Histogram Gradient Boosting.
- Grouped, stratified cross-validation and independent held-out evaluation.
- A fitted scikit-learn pipeline that keeps preprocessing and the classifier together.
- Real permutation feature importance (not hardcoded values) and local one-feature-at-a-time sensitivity explanations.
- What-if scenarios, model-informed possible improvements, input validation and warnings outside the observed training range.
- Account-specific assessment history and model-version tracking.
- Responsive web UI, password hashing, CSRF protection and a fresh SQLite database.

## Run locally

Python 3.12 is the tested environment. Use a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5002, create an account and run an assessment. No retraining is needed for the included model artifact.

Optional: reproduce the classification experiment and replace the fitted pipeline/report.

```bash
python train.py
python -m pytest -q
```

For an HTTPS production deployment, configure a persistent random `SECRET_KEY` via the environment and set `HTTPS_ONLY=1`; then use `gunicorn 'app:create_app()'`. The local demo uses a random secret per process if none is supplied and does not enable debug mode. Public production deployment would still need rate limiting, HTTPS termination, a database backup policy and monitoring.

## ML methodology

The supplied dataset has 10,000 labelled records and ten input features. It contains a StudentID column, which is excluded from prediction. Yes/No values are encoded to 1/0; exact duplicate labelled rows are removed, leaving 9,928 records. Remaining identical feature profiles with conflicting labels are grouped so all copies are assigned to the same split or fold. The initial held-out set is one fold of a stratified five-fold group split (19.99% of cleaned records).

Four candidates are compared using five-fold stratified group cross-validation within the training set. Hyperparameters and the model family are selected by mean validation ROC-AUC; the selected pipeline is then evaluated once on the untouched holdout. A majority-class dummy predictor is reported for comparison. Scaling is included inside the Logistic Regression pipeline, fitted only on each training fold. All splits use fixed random seeds.

### Reproducible results

Selected model: **Logistic Regression**.

| Metric | Independent held-out test |
|---|---:|
| Accuracy | 78.39% |
| Precision | 73.24% |
| Recall | 75.64% |
| F1 | 0.7442 |
| ROC-AUC | 0.8651 |
| Brier score (lower is better) | 0.1470 |
| Train / holdout records | 7,943 / 1,985 |

The original project reported 80.85% accuracy. It did not include its classification training notebook, so these figures should not be compared as an improvement in accuracy under identical experimental conditions. The upgrade improves validation rigor, reproducibility, explainability and product functionality, rather than guaranteeing a higher accuracy number.

Read `models/evaluation.json` for the exact split sizes, candidate CV metrics, held-out confusion matrix, majority baseline, feature importance, and observed training ranges.

### Explainability

Global importance is calculated as the mean drop in held-out ROC-AUC after shuffling each feature, repeated eight times. Local effects use the difference between the current predicted probability and the score obtained after replacing one feature with its training median while holding other inputs fixed. They are sensitivity comparisons, not additive SHAP values or causal effects.

What-if analysis recomputes predictions for an alternate profile without saving it. Suggested changes simulate individual actionable features only within their observed training ranges, ordered by positive modeled probability difference. Such differences do not establish that a real-world intervention will improve placement.

### Salary model

The supplied original linear regression and StandardScaler Pickle objects were converted into `models/legacy_salary.json`, retaining coefficients, intercept, means, standard deviations and the exact ordered features. The conversion was numerically checked against the supplied artifacts. The app evaluates the same standardized linear formula without arbitrary salary clipping. It does not deserialize the old Pickle files.

The original salary training dataset and notebook were not supplied. Consequently, the salary model is not retrained or independently evaluated, and no R², RMSE, MAE or uncertainty interval is claimed. The amount is labelled a legacy INR/year estimate using the original app's unit convention; training target semantics and applicability are unverified.

## Project layout

```text
CareerAssist-ML/
  app.py                   Flask routes, authentication and persistence
  schema.py                Shared feature schema and input validation
  predictor.py             Inference, explanations and scenario suggestions
  train.py                 Reproducible classification training
  data/placementdata.csv   Original placement dataset
  models/
    placement_pipeline.joblib
    evaluation.json
    legacy_salary.json
  templates/               HTML / Jinja templates
  static/css/style.css     Responsive interface
  tests/                   Inference, validation, auth and workflow tests
  requirements.txt
```

The new SQLite database is created in `instance/` at runtime. The original database (which could contain user information) is intentionally not included. Don't expose the model artifact or database as uploads, and load only trusted joblib files.

## Limitations and responsible use

The source and representativeness of the supplied dataset have not been independently verified. There are narrow observed feature ranges, so the UI warns about out-of-distribution profiles. The model's output is an estimate based on historical labels and is not a calibrated guarantee of placement or a hiring decision. No sensitive attributes are available for a subgroup fairness audit. This application should be used for learning and exploratory self-assessment, not automatic selection or exclusion of students.

## Test status

The supplied application test suite passed all 11 tests in the development environment, including form rendering, authentication, request validation, history isolation, scenario comparison and the inference/evaluation contract. Full browser visual verification could not be completed because the local Chromium executable was unavailable.
