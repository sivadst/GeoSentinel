from datetime import datetime

import pandas as pd
import streamlit as st

# Streamlit config MUST be the first command
st.set_page_config(
    page_title="GeoSentinel | Global Risk",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.data.duckdb_manager import DuckDBManager
from src.utils.country_codes import ISO3_TO_NAME


# We access data locally for resilience in demo mode
@st.cache_resource
def get_db():
    return DuckDBManager(read_only=True)

db = get_db()

@st.cache_data(ttl=3600)
def load_countries_data():
    df = db.get_risk_scores()
    if df.empty:
        df = db.get_features()
        if df.empty:
            return pd.DataFrame()
        # Mock risk level if we only have features
        df['risk_score'] = df['georisk_index']
        df['risk_level'] = pd.cut(df['risk_score'], bins=[-1, 25, 50, 75, 100], labels=["Low", "Medium", "High", "Critical"])

    latest = df.sort_values('year_month').groupby('country_iso3').tail(1)
    latest['country_name'] = latest['country_iso3'].map(ISO3_TO_NAME)
    return latest

st.title("🌍 GeoSentinel: Global Geopolitical Risk Monitor")
st.markdown("""
Welcome to **GeoSentinel**. This system monitors global geopolitical risk by ingesting real-world conflict and event data,
engineering temporal features, and predicting next-period instability using gradient-boosted models.
""")

df = load_countries_data()

if df.empty:
    st.warning("No data found in the database. Please run the ingestion and modeling pipeline.")
    st.stop()

# KPIs
col1, col2, col3, col4 = st.columns(4)
total_countries = len(df)
critical = len(df[df['risk_level'] == 'Critical'])
high = len(df[df['risk_level'] == 'High'])

col1.metric("Countries Monitored", total_countries)
col2.metric("Critical Risk", critical)
col3.metric("High Risk", high)
col4.metric("Last Data Refresh", datetime.now().strftime("%Y-%m-%d"))

st.divider()

# Map
st.subheader("Global Risk Forecast")
import plotly.express as px

fig = px.choropleth(
    df,
    locations="country_iso3",
    color="risk_score",
    hover_name="country_name",
    hover_data=["risk_level"],
    color_continuous_scale="Reds",
    range_color=[0, 100],
    projection="natural earth",
    title="Next Month GeoRisk Forecast"
)
fig.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
st.plotly_chart(fig, use_container_width=True)

st.subheader("Top Risk Movers")
st.dataframe(
    df[['country_name', 'risk_score', 'risk_level', 'year_month']].sort_values('risk_score', ascending=False).head(10),
    use_container_width=True,
    hide_index=True
)

st.sidebar.markdown("""
### Data Provenance
- **Sources**: UCDP GED, GDELT 2.0, World Bank
- **Model**: LightGBM
- **Status**: MIXED (Live + Cached)
""")
