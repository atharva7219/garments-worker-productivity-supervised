# Garment AI — Employee Productivity Prediction

A supervised machine-learning project that explores garment production workforce data and predicts `actual_productivity` using regression algorithms. The repository includes the supplied original notebook, the dataset, a reproducible improved analysis notebook, a detailed EDA/modeling report, and a Streamlit dashboard.

## Project highlights

- End-to-end exploratory data analysis (EDA)
- Data-quality checks and missing-value analysis
- Feature engineering from the production date and missing WIP indicator
- Five regression algorithms benchmarked on a held-out test set
- MAE, MSE, RMSE and R² evaluation
- Actual-versus-predicted visualisation and Random Forest feature importance
- Streamlit interface for EDA, model comparison and interactive productivity estimates

## Repository structure

```text
garment-ai-supervised/
├── app/
│   └── app.py
├── data/
│   └── garments_worker_productivity.csv
├── notebooks/
│   ├── 01_original_supervised_worker_prediction.ipynb
│   └── 02_reproducible_eda_and_modeling.ipynb
├── reports/
│   ├── EDA_AND_MODELING_REPORT.md
│   └── model_metrics_reference.csv
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

The included CSV contains **1,197 records and 15 columns**. The prediction target is `actual_productivity`. Input variables describe the production date, quarter, department, day, team, targeted productivity, standard minute value (SMV), work in progress (WIP), overtime, incentive, idle time, idle workers, style changes and number of workers.

### Observed data-quality findings

- `wip` has **506 missing values** (about 42.27% of all rows); the other columns have no missing values in the supplied CSV.
- There are **0 duplicate rows** in the supplied file.
- The department field contains whitespace variants (`finishing` and `finishing `). The reproducible workflow trims surrounding whitespace before modelling.
- The target `actual_productivity` has a mean of approximately **0.7351**, median **0.7733**, and ranges from approximately **0.2337** to **1.1204**.

See [`reports/EDA_AND_MODELING_REPORT.md`](reports/EDA_AND_MODELING_REPORT.md) for the detailed EDA observations and reference metrics.

## Methodology

### 1. Feature engineering

The workflow follows the intent of the supplied notebook:

1. Trim whitespace from `department` values.
2. Create `wip_missing` to indicate whether the original `wip` value was missing.
3. Parse `date`, extract the `month`, and remove the original date column.
4. Predict `actual_productivity` using the remaining fields.
5. Treat `team` as a categorical feature, as in the supplied notebook.

### 2. Preprocessing

A scikit-learn `ColumnTransformer` and `Pipeline` apply preprocessing consistently:

- Numeric columns: median imputation and standard scaling.
- Categorical columns: most-frequent imputation and one-hot encoding.
- Unknown categories at prediction time are ignored by the encoder.
- Preprocessing is fitted on training data only, reducing data leakage compared with imputing the full dataset before the train/test split.

### 3. Models

| Algorithm | Configuration |
|---|---|
| Linear Regression | Default estimator |
| Decision Tree Regressor | `random_state=42` |
| Random Forest Regressor | 100 trees, `random_state=42` |
| K-Nearest Neighbours | 5 neighbours |
| Gradient Boosting Regressor | 100 estimators, learning rate 0.1, `random_state=42` |

### 4. Evaluation

The reference experiment uses an 80/20 train/test split with `random_state=42`.

- **MAE:** average absolute prediction error; lower is better.
- **MSE:** average squared prediction error; lower is better.
- **RMSE:** square root of MSE; lower is better.
- **R²:** proportion of target variance explained on the test set; higher is generally better.

Reference metrics are stored in [`reports/model_metrics_reference.csv`](reports/model_metrics_reference.csv). They are results from this repository's reproducible pipeline, not guaranteed scores for other data or settings. In the reference run, Random Forest achieved the lowest RMSE (approximately 0.11075) among the five models.

## Run the Streamlit application

### 1. Download or clone this repository

```bash
git clone <your-github-repository-url>
cd garment-ai-supervised
```

If you downloaded the ZIP, extract it and open the `garment-ai-supervised` folder in VS Code.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the dashboard

Run from the repository root:

```bash
python -m streamlit run app/app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

The dashboard loads the included dataset automatically. You can optionally upload another CSV or Excel file with the same target column, `actual_productivity`.

## Explore the notebooks

- `01_original_supervised_worker_prediction.ipynb` is the original notebook supplied for this project and is preserved unchanged.
- `02_reproducible_eda_and_modeling.ipynb` is a cleaned, reproducible workflow with EDA, feature engineering, train/test split, preprocessing pipeline, model comparison, and interpretation plots.

Open the repository in VS Code or Jupyter and run the second notebook from top to bottom. Its relative data path expects the notebook to remain inside the `notebooks/` folder.

## Streamlit dashboard pages

1. **EDA & insights:** target distribution, department productivity, numeric correlations, day-level productivity and descriptive statistics.
2. **Model lab:** select models, configure test size and random seed, train, compare metrics and inspect actual-versus-predicted values.
3. **Predict productivity:** enter a new production record and obtain a model estimate after training.
4. **Data quality:** inspect missingness, data types, unique values and department labels.

## Important limitations

- This is a learning and portfolio project based on historical observational data. Model predictions are estimates, not guaranteed production outcomes.
- Correlation and feature importance do not establish causation.
- Results can vary with the train/test split, model settings, and changes to the data.
- The app trains models in the active Streamlit session; it does not persist trained model files between sessions.

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Plotly · Scikit-learn · Streamlit · Jupyter Notebook

## GitHub upload

From the repository root:

```bash
git init
git add .
git commit -m "Add garment productivity prediction project"
git branch -M main
git remote add origin <your-github-repository-url>
git push -u origin main
```

Replace the placeholder URL with your own GitHub repository URL.

---

**Project:** Garment Employee Productivity Prediction  
**Type:** Supervised Learning — Regression
