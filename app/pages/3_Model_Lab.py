import json

import streamlit as st

from src.data.duckdb_manager import DuckDBManager

st.set_page_config(page_title="Model Lab", page_icon="🔬", layout="wide")

@st.cache_resource
def get_db():
    return DuckDBManager(read_only=True)

db = get_db()
st.title("🔬 Model Lab")

st.markdown("Inspect metadata and hyperparameters of the deployed LightGBM forecasting model.")

meta_df = db.execute_query("SELECT * FROM model_metadata ORDER BY train_date DESC LIMIT 5")

if meta_df.empty:
    st.warning("No model metadata found. Please run the training pipeline.")
    st.stop()

latest = meta_df.iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Model Version", latest['model_version'])
col2.metric("Test MAE", f"{latest['test_mae']:.3f}")
col3.metric("Test RMSE", f"{latest['test_rmse']:.3f}")
col4.metric("Test R²", f"{latest['test_r2']:.3f}")

st.divider()

st.subheader("Hyperparameters")
st.json(json.loads(latest['hyperparameters']))

st.subheader("Features List")
st.json(json.loads(latest['feature_list']))

