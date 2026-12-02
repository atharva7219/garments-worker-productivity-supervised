# Exploratory Data Analysis — Garment Employee Productivity

## Dataset overview

- Observations: **1,197**
- Columns: **15** (14 input columns and 1 target column)
- Duplicate rows: **0**
- Target: `actual_productivity` (regression)
- Date range after parsing: **2015-01-01** to **2015-03-11**

## Data quality findings

| Column | Missing values | Missing percentage |
|---|---:|---:|
| `wip` | 506 | 42.27% |

Only `wip` contains missing values in this file. The missing values are retained as an additional binary feature, `wip_missing`, and the numeric `wip` field is median-imputed inside the model pipeline. This lets the model distinguish an originally missing WIP observation from a genuine median-valued observation while preventing imputer fitting on the held-out test set.

## Categorical observations

The original `department` values include whitespace variants. The notebook's cleaning step trims these values, consolidating the `finishing` categories. `team` is numeric in storage but is treated as categorical, consistent with the supplied notebook.

### Department record counts after trimming

- `sweing`: 691
- `finishing`: 506

## Target distribution

- Mean: **0.7351**
- Median: **0.7733**
- Standard deviation: **0.1745**
- Minimum: **0.2337**
- Maximum: **1.1204**

## Correlation with actual productivity

- `targeted_productivity`: **0.422**
- `no_of_style_change`: **-0.207**
- `idle_men`: **-0.182**
- `team`: **-0.149**
- `wip`: **0.131**
- `smv`: **-0.122**
- `idle_time`: **-0.081**
- `incentive`: **0.077**
- `no_of_workers`: **-0.058**
- `over_time`: **-0.054**


Correlation is a pairwise linear measure and should not be interpreted as causation or as a complete feature-importance ranking.

## Modelling methodology

- Target: `actual_productivity`
- Feature engineering: trim department whitespace; parse `date`; extract `month`; drop original `date`; create `wip_missing`
- Train/test split: 80% / 20%, `random_state=42`
- Numeric preprocessing: median imputation followed by standard scaling
- Categorical preprocessing: most-frequent imputation followed by one-hot encoding with unknown categories ignored
- `team` is explicitly handled as categorical
- Models: Linear Regression, Decision Tree Regressor, Random Forest Regressor (100 trees), K-Nearest Neighbours Regressor (5 neighbours), Gradient Boosting Regressor (100 estimators, learning rate 0.1)
- Metrics: MAE, MSE, RMSE, and R²

Imputation and encoding are fitted using training data only through a scikit-learn Pipeline/ColumnTransformer. This is a more robust implementation of the workflow in the original notebook; the original notebook is preserved unchanged in `notebooks/01_original_supervised_worker_prediction.ipynb`.

## Reproducible model results

The following metrics were computed from the included CSV using the methodology above. They are not hard-coded into the Streamlit app; the app trains models when requested.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Random Forest | 0.06932 | 0.01227 | 0.11075 | 0.53807 |
| Gradient Boosting | 0.07892 | 0.01472 | 0.12131 | 0.44579 |
| KNN | 0.08808 | 0.01688 | 0.12993 | 0.36422 |
| Decision Tree | 0.08691 | 0.02085 | 0.14441 | 0.21462 |
| Linear Regression | 0.11115 | 0.02231 | 0.14935 | 0.15994 |

Metrics may vary if you change the random split, data, or preprocessing. The best model in this run is the model with the lowest RMSE.
