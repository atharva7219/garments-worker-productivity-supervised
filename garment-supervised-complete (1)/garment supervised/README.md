# Garment Employee Productivity Prediction using Supervised Machine Learning

A machine learning project that analyzes garment manufacturing data and predicts employee productivity using supervised regression algorithms. The project includes Exploratory Data Analysis (EDA), data preprocessing, model training, performance evaluation, feature importance analysis, and an interactive Streamlit dashboard.

## Project Overview

Employee productivity plays an important role in garment manufacturing. Understanding the factors that influence productivity can help organizations improve workforce planning, production efficiency, and resource allocation.

This project uses historical garment employee productivity data to analyze production-related factors and predict actual employee productivity using multiple supervised machine learning algorithms.

**Objective:** Predict `actual_productivity` based on workforce, production, incentive, and operational features.

## Dataset Information

The project uses the Garment Worker Productivity dataset.

| Dataset property | Details |
|---|---|
| Total records | 1,197 |
| Total columns | 15 |
| Prediction target | `actual_productivity` |
| Problem type | Supervised Learning |
| ML task | Regression |
| Missing values | 506 in `wip` |
| Duplicate records | 0 |

### Dataset Features

| Feature | Description |
|---|---|
| `date` | Date of production |
| `quarter` | Production quarter |
| `department` | Department of the garment factory |
| `day` | Day of the week |
| `team` | Team number |
| `targeted_productivity` | Target productivity |
| `smv` | Standard Minute Value |
| `wip` | Work in Progress |
| `over_time` | Overtime worked |
| `incentive` | Financial incentive |
| `idle_time` | Time when production was interrupted |
| `idle_men` | Number of idle workers |
| `no_of_style_change` | Number of style changes |
| `no_of_workers` | Number of workers |
| `actual_productivity` | Actual productivity (target variable) |

## Project Workflow

The project follows these major stages:

1. Data loading and inspection
2. Exploratory Data Analysis
3. Data cleaning and preprocessing
4. Feature engineering
5. Train-test splitting
6. Model training
7. Model evaluation and comparison
8. Feature importance analysis
9. Interactive Streamlit dashboard

## 1. Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset, identify patterns, and examine relationships between production variables.

### EDA activities

- Dataset shape and structure analysis
- First five records inspection
- Data types and statistical summary
- Missing-value analysis
- Duplicate record detection
- Department-wise missing WIP analysis
- Actual productivity distribution
- Numerical feature correlation heatmap
- Categorical feature distribution
- Productivity comparison by department

### Important observations

- The dataset contains 1,197 records and 15 original columns.
- The `wip` feature contains 506 missing values.
- No duplicate records were identified.
- The dataset contains two department categories after removing extra spaces: `sweing` and `finishing`.
- Actual productivity was analyzed using distribution plots and department-wise comparisons.

## 2. Data Cleaning and Preprocessing

The following preprocessing operations were performed:

### Missing Value Handling

- Created a new feature named `wip_missing` to identify records where WIP was missing.
- Replaced missing WIP values with the median of the WIP column.

### Date Feature Engineering

- Converted the `date` column into datetime format.
- Extracted the month into a new feature named `month`.
- Removed the original date column.

### Categorical Encoding

The following categorical features were encoded using One-Hot Encoding:

- `quarter`
- `department`
- `day`
- `team`

### Numerical Scaling

Numerical features were standardized using `StandardScaler`.

### Train-Test Split

The dataset was divided into:

- Training data: 80% (957 records)
- Testing data: 20% (240 records)
- Random state: 42

The preprocessing transformer was fitted on the training features and then applied to the test features.

## 3. Supervised Machine Learning Algorithms

Five regression algorithms were implemented and compared.

| Algorithm | Description |
|---|---|
| Linear Regression | Predicts productivity using a linear relationship between input features and target |
| Decision Tree Regressor | Predicts productivity using decision-based splits |
| Random Forest Regressor | Combines multiple decision trees to improve prediction performance |
| K-Nearest Neighbors (KNN) | Predicts productivity using nearby training observations |
| Gradient Boosting Regressor | Builds sequential trees to reduce prediction errors |

### Model Configuration

- Random Forest: 100 estimators
- KNN: 5 neighbors
- Gradient Boosting: 100 estimators
- Gradient Boosting learning rate: 0.1
- Random state: 42 where configured

## 4. Model Evaluation

The models were evaluated using the following regression metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the target's original scale.
- **R² Score:** Measures the proportion of target variance explained by the model.

### Model Performance Comparison

Results from the original notebook:

| Algorithm | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 0.111146 | 0.022306 | 0.149351 | 0.159943 |
| Decision Tree | 0.085725 | 0.020108 | 0.141804 | 0.242691 |
| Random Forest | **0.069164** | **0.012060** | **0.109820** | **0.545791** |
| KNN | 0.088179 | 0.016848 | 0.129798 | 0.365498 |
| Gradient Boosting | 0.079025 | 0.014754 | 0.121467 | 0.444337 |

### Best Performing Model

**Random Forest Regressor** achieved the best performance in the original notebook experiment.

- MAE: 0.069164
- RMSE: 0.109820
- R² Score: 0.545791

The model achieved an R² score of approximately 54.58% on the held-out test set.

## 5. Feature Importance Analysis

Feature importance was extracted from the trained Random Forest model to understand which variables contributed most to its predictions.

The top features in the original experiment included:

1. `targeted_productivity`
2. `smv`
3. `incentive`
4. `no_of_workers`
5. `over_time`
6. `wip`

A feature importance visualization was also created to compare the contribution of individual features.

## 6. Streamlit Dashboard

An interactive Streamlit dashboard is included to make the machine learning workflow easier to explore.

### Dashboard Features

- Upload CSV and Excel datasets
- Preview uploaded data
- Dataset overview and summary statistics
- Missing-value analysis
- Correlation heatmap
- Train and compare regression models
- Evaluate model performance
- Actual vs. predicted visualization
- Interactive productivity prediction using a trained model

The dashboard provides a user-friendly interface for exploring data and experimenting with supervised regression models.

## Project Structure

```text
Garment-Employee-Productivity-Prediction/
│
├── data/
│   └── garments_worker_productivity.csv
│
├── notebooks/
│   └── supervised_worker_prediction.ipynb
│
├── app/
│   └── app.py
│
├── reports/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and preprocessing |
| Streamlit | Interactive web application |
| Plotly | Interactive charts |
| Jupyter Notebook | Model development and experimentation |
| Git and GitHub | Version control and project hosting |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/atharva7219/garments-worker-productivity-supervised.git
```

### 2. Navigate to the Project Directory

```bash
cd garments-worker-productivity-supervised
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook inside the `notebooks` directory and execute the cells in sequence.

Make sure the dataset path in the notebook matches your local dataset location.

## Run the Streamlit Application

If your Streamlit file is located inside the `app` folder:

```bash
python -m streamlit run app/app.py
```

If `app.py` is in the project root, use:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

Upload the garment productivity CSV file through the dashboard to begin.

## Key Learnings

Through this project, I gained practical experience in:

- Exploratory Data Analysis
- Handling missing values
- Feature engineering
- Categorical encoding
- Numerical feature scaling
- Train-test splitting
- Supervised machine learning
- Regression algorithms
- Model evaluation and comparison
- Feature importance interpretation
- Building an interactive ML dashboard using Streamlit

## Future Improvements

- Hyperparameter tuning using GridSearchCV and RandomizedSearchCV
- Cross-validation for more reliable model evaluation
- Improved feature engineering
- Experimenting with additional regression algorithms
- Model serialization using Joblib
- Deployment of the Streamlit application
- Monitoring model performance on new production data



---

*This project was developed as a practical implementation of supervised machine learning, regression analysis, and interactive data applications.*
