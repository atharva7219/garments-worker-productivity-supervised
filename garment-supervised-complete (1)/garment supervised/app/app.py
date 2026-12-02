from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = ROOT / "data" / "garments_worker_productivity.csv"
TARGET = "actual_productivity"
MODEL_NAMES = ["Linear Regression", "Decision Tree", "Random Forest", "KNN", "Gradient Boosting"]

st.set_page_config(page_title="Garment AI | Productivity Intelligence", page_icon="🧵", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:radial-gradient(circle at 85% 0%,#173b46 0,#0b1720 38%,#08121a 100%);color:#edf5f4;}
section[data-testid="stSidebar"] {background:#0d2029;border-right:1px solid #25414a;}
h1,h2,h3 {font-family:'Manrope',sans-serif;color:#f3f7f4;}
.hero {padding:28px 30px;border:1px solid #31535a;border-radius:20px;background:linear-gradient(120deg,rgba(24,65,72,.95),rgba(13,31,41,.96));margin-bottom:22px;}
.eyebrow {color:#8ed6c3;text-transform:uppercase;letter-spacing:2px;font-size:12px;font-weight:700;}
.hero h1 {font-size:36px;margin:8px 0 4px;}
.hero p {color:#b9ceca;margin:0;}
.metric {background:#102630;border:1px solid #294751;border-radius:15px;padding:17px 19px;}
.metric small {color:#9bb7b3;text-transform:uppercase;letter-spacing:1px;}
.metric strong {display:block;color:#f1f7f3;font-size:26px;margin-top:5px;}
.panel {background:#0e222c;border:1px solid #29434c;border-radius:16px;padding:18px;}
div[data-testid="stMetric"] {background:#102630;border:1px solid #294751;padding:14px;border-radius:13px;}
.stButton>button {background:#5bc6a7;color:#08211f;border:0;border-radius:10px;font-weight:700;}
</style>
<div class="hero"><div class="eyebrow">Machine learning • supervised regression</div>
<h1>GARMENT AI <span style="color:#75d5b9">/</span> Productivity Intelligence</h1>
<p>Explore garment workforce data, compare regression models, and estimate production-line productivity.</p></div>
""", unsafe_allow_html=True)


def load_uploaded(file):
    raw = file.getvalue()
    if file.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(raw))


def load_default():
    return pd.read_csv(DATA_PATH)


def prepare_features(frame):
    """Mirror the notebook's feature engineering, with imputation fitted inside the model pipeline."""
    data = frame.copy()
    data.columns = [str(c).strip() for c in data.columns]
    if "department" in data:
        data["department"] = data["department"].astype("string").str.strip()
    if "date" in data:
        parsed = pd.to_datetime(data["date"], errors="coerce")
        data["month"] = parsed.dt.month
        data = data.drop(columns="date")
    if "wip" in data:
        data["wip_missing"] = data["wip"].isna().astype(int)
    return data


def make_one_hot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_pipeline(model, x):
    categorical = x.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    # The source notebook explicitly treats team as categorical, despite it being numeric.
    if "team" in x.columns and "team" not in categorical:
        categorical.append("team")
    numerical = [c for c in x.columns if c not in categorical]
    transformers = []
    if numerical:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numerical))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_one_hot())]), categorical))
    return Pipeline([("preprocess", ColumnTransformer(transformers, remainder="drop")), ("model", model)])


def model_catalog(seed):
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=seed),
    }


def score_model(y_true, pred):
    return {"MAE": mean_absolute_error(y_true, pred), "MSE": mean_squared_error(y_true, pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, pred)), "R²": r2_score(y_true, pred)}

with st.sidebar:
    st.markdown("## 🧵 Project controls")
    st.caption("The supplied garment dataset is loaded by default.")
    uploaded = st.file_uploader("Optionally upload another CSV / Excel file", type=["csv", "xlsx", "xls"])
    st.divider()
    st.markdown("**Prediction target**")
    st.code(TARGET)
    st.caption("The dashboard uses the same target as your notebook.")

try:
    raw_df = load_uploaded(uploaded) if uploaded else load_default()
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

raw_df.columns = [str(c).strip() for c in raw_df.columns]
if TARGET not in raw_df.columns:
    st.error(f"Dataset must contain the target column `{TARGET}`.")
    st.stop()
if raw_df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

df = prepare_features(raw_df)
# Exclude target and any rows without a valid target value.
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET]).reset_index(drop=True)

st.markdown("## Dataset overview")
metrics = [("RECORDS", f"{len(df):,}"), ("INPUT FEATURES", f"{df.shape[1]-1}"),
           ("MISSING CELLS", f"{int(df.isna().sum().sum()):,}"), ("DUPLICATE ROWS", f"{int(raw_df.duplicated().sum()):,}")]
cols = st.columns(4)
for col, (label, value) in zip(cols, metrics):
    with col:
        st.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong></div>', unsafe_allow_html=True)

with st.expander("View dataset preview", expanded=False):
    st.dataframe(raw_df.head(20), use_container_width=True)
    st.download_button("Download current dataset", raw_df.to_csv(index=False).encode("utf-8"), "garment_productivity_data.csv", "text/csv")

tab_eda, tab_models, tab_predict, tab_quality = st.tabs(["📊 EDA & insights", "🧠 Model lab", "🎯 Predict productivity", "🔎 Data quality"])

with tab_eda:
    left, right = st.columns(2)
    with left:
        st.markdown("### Actual productivity distribution")
        fig = px.histogram(df, x=TARGET, nbins=30, marginal="box", template="plotly_dark", color_discrete_sequence=["#66cdb0"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("### Average productivity by department")
        if "department" in df:
            dep = df.groupby("department", dropna=False)[TARGET].mean().reset_index().sort_values(TARGET, ascending=False)
            fig = px.bar(dep, x="department", y=TARGET, text_auto=".3f", template="plotly_dark", color_discrete_sequence=["#66cdb0"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("### Numeric feature correlation")
        corr = df.select_dtypes(include=np.number).corr(numeric_only=True)
        if corr.shape[1] > 1:
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="Teal", template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("### Productivity by day")
        if "day" in df:
            day = df.groupby("day", dropna=False)[TARGET].mean().reset_index()
            fig = px.bar(day, x="day", y=TARGET, template="plotly_dark", color_discrete_sequence=["#e5b96e"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Descriptive statistics")
    st.dataframe(raw_df.describe(include="all").transpose(), use_container_width=True)

with tab_quality:
    quality = pd.DataFrame({"Column": raw_df.columns, "Data type": raw_df.dtypes.astype(str).values,
        "Missing": raw_df.isna().sum().values, "Missing %": (raw_df.isna().mean().values * 100).round(2),
        "Unique values": raw_df.nunique(dropna=True).values})
    st.dataframe(quality, use_container_width=True)
    st.markdown("### Missing-value profile")
    missing = quality[quality["Missing"] > 0].sort_values("Missing", ascending=False)
    if missing.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(missing, use_container_width=True)
        fig = px.bar(missing, x="Column", y="Missing", text="Missing", template="plotly_dark", color_discrete_sequence=["#e5b96e"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Department values before trimming")
    if "department" in raw_df:
        st.dataframe(raw_df["department"].value_counts(dropna=False).rename_axis("department").reset_index(name="records"), use_container_width=True)
    st.caption("The notebook's preprocessing trims department whitespace, creates wip_missing, extracts month from date, and imputes WIP. In this app, imputers are fitted on training data to avoid fitting preprocessing on the test set.")

with tab_models:
    st.markdown("### Train and compare the five notebook algorithms")
    c1, c2 = st.columns(2)
    with c1:
        test_fraction = st.slider("Test data (%)", 10, 40, 20, 5) / 100
    with c2:
        seed = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)
    selected = st.multiselect("Models to train", MODEL_NAMES, default=MODEL_NAMES)
    st.caption("One shared train/test split is used. Imputation, scaling and one-hot encoding are fitted only on the training data.")
    if st.button("Train models", type="primary", use_container_width=False):
        if not selected:
            st.warning("Select at least one model.")
        else:
            X = df.drop(columns=[TARGET])
            y = df[TARGET]
            if len(X) < 10:
                st.error("At least 10 valid records are needed.")
            else:
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_fraction, random_state=int(seed))
                fitted, rows, predictions = {}, [], {}
                progress = st.progress(0)
                catalog = model_catalog(int(seed))
                for i, name in enumerate(selected):
                    pipe = build_pipeline(catalog[name], X_train)
                    pipe.fit(X_train, y_train)
                    pred = pipe.predict(X_test)
                    rows.append({"Model": name, **score_model(y_test, pred)})
                    fitted[name] = pipe
                    predictions[name] = pred
                    progress.progress((i + 1) / len(selected))
                scores = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
                best_name = scores.iloc[0]["Model"]
                st.session_state["garment_results"] = {"scores": scores, "models": fitted, "predictions": predictions,
                    "actual": y_test, "best": best_name, "features": list(X.columns), "target": TARGET,
                    "source": uploaded.name if uploaded else "bundled dataset"}
    result = st.session_state.get("garment_results")
    if result and result["target"] == TARGET and result["source"] == (uploaded.name if uploaded else "bundled dataset"):
        scores = result["scores"]
        st.markdown("### Model leaderboard")
        st.dataframe(scores.style.format({"MAE": "{:.5f}", "MSE": "{:.5f}", "RMSE": "{:.5f}", "R²": "{:.5f}"}), use_container_width=True)
        st.caption("Lower MAE, MSE and RMSE are better. Higher R² is better. Metrics are calculated on held-out test records.")
        st.success(f"Best model by RMSE: {result['best']}")
        fig = px.bar(scores.sort_values("RMSE"), x="Model", y="RMSE", color="Model", template="plotly_dark", title="Test-set RMSE comparison")
        fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        actual = np.asarray(result["actual"])
        predicted = np.asarray(result["predictions"][result["best"]])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual, y=predicted, mode="markers", name="Predictions", marker=dict(color="#69d1b4", size=8, opacity=.7)))
        lo, hi = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal", line=dict(color="#f0c674", dash="dash")))
        fig.update_layout(title="Actual vs predicted — best model", xaxis_title="Actual productivity", yaxis_title="Predicted productivity", template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download model metrics CSV", scores.to_csv(index=False).encode("utf-8"), "garment_model_comparison.csv", "text/csv")

with tab_predict:
    result = st.session_state.get("garment_results")
    if not result or result["source"] != (uploaded.name if uploaded else "bundled dataset"):
        st.info("Train one or more models in the Model lab first. The trained model will then be available here.")
    else:
        model_choice = st.selectbox("Select trained model", list(result["models"].keys()), index=list(result["models"].keys()).index(result["best"]))
        st.markdown("Enter a new production record. Date is entered as a month because the notebook extracts month from date.")
        input_row = {}
        input_cols = st.columns(2)
        feature_df = df.drop(columns=[TARGET])
        for idx, feature in enumerate(feature_df.columns):
            series = feature_df[feature]
            with input_cols[idx % 2]:
                if feature == "month":
                    input_row[feature] = st.selectbox("month", list(range(1, 13)), index=0)
                elif feature == "wip_missing":
                    input_row[feature] = st.selectbox("wip_missing", [0, 1], index=0)
                elif feature == "team":
                    vals = sorted(pd.to_numeric(series, errors="coerce").dropna().unique().tolist())
                    input_row[feature] = st.selectbox(feature, vals) if vals else 0
                elif pd.api.types.is_numeric_dtype(series):
                    numeric = pd.to_numeric(series, errors="coerce")
                    median = float(numeric.median()) if numeric.notna().any() else 0.0
                    input_row[feature] = st.number_input(feature, value=median, key=f"input_{feature}")
                else:
                    vals = series.dropna().astype(str).unique().tolist()
                    input_row[feature] = st.selectbox(feature, vals, key=f"input_{feature}") if vals else ""
        if st.button("Estimate productivity", type="primary"):
            sample = pd.DataFrame([input_row], columns=result["features"])
            estimate = float(result["models"][model_choice].predict(sample)[0])
            st.metric("Estimated actual productivity", f"{estimate:.4f}")
            st.caption("This is a statistical estimate from the selected model, not a guaranteed production outcome.")

st.markdown("---")
st.caption("GARMENT AI · Garment employee productivity prediction · Streamlit + scikit-learn")
