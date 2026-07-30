import streamlit as st

st.set_page_config(page_title="About GeoSentinel", page_icon="ℹ️", layout="wide")

st.title("ℹ️ About GeoSentinel")

st.markdown("""
### The System
GeoSentinel is a portfolio project designed to monitor and forecast global geopolitical instability.

### Data Methodology
1. **UCDP GED**: The backbone of historical conflict tracking. Used for state and non-state conflict fatality mapping.
2. **GDELT 2.0**: Supplementary live event stream to capture very recent protests, diplomatic events, and raw event volume.
3. **World Bank**: Contextual normalizers (Population, GDP).

### Target Variable (No Leakage)
GeoSentinel defines an analytical index called **GeoRisk Index (0-100)** representing the observed instability in month `t`.
The Machine Learning task is to forecast the GeoRisk Index for month `t+1` using strictly lagged features and rolling averages from `t` and before.

### Architecture
- **Storage**: Embedded DuckDB analytical database.
- **Modeling**: LightGBM wrapped with Optuna and tracked by MLflow. Explanations via SHAP TreeExplainer.
- **Serving**: FastAPI backend for programmatic access.
- **UI**: Streamlit analytics terminal.

**Developed by Jules.**
""")
