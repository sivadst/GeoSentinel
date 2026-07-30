import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.duckdb_manager import DuckDBManager
from src.models.explain import Explainer
from src.utils.country_codes import ISO3_TO_NAME

st.set_page_config(page_title="Country Drilldown", page_icon="🔎", layout="wide")

@st.cache_resource
def get_db():
    return DuckDBManager(read_only=True)

@st.cache_resource
def get_explainer():
    try:
        return Explainer()
    except Exception:
        return None

db = get_db()
explainer = get_explainer()

st.title("🔎 Country Drilldown")

countries = list(ISO3_TO_NAME.items())
countries.sort(key=lambda x: x[1])

selected_iso3 = st.selectbox("Select Country", options=[c[0] for c in countries], format_func=lambda x: ISO3_TO_NAME[x])

@st.cache_data
def load_country_data(iso3):
    scores = db.get_risk_scores()
    feats = db.get_features()
    c_scores = scores[scores['country_iso3'] == iso3].sort_values('year_month') if not scores.empty else pd.DataFrame()
    c_feats = feats[feats['country_iso3'] == iso3].sort_values('year_month') if not feats.empty else pd.DataFrame()
    return c_scores, c_feats

scores_df, feats_df = load_country_data(selected_iso3)

if feats_df.empty:
    st.warning("No data available for this country.")
    st.stop()

latest_feat = feats_df.iloc[-1]
latest_score = scores_df.iloc[-1] if not scores_df.empty else None

col1, col2, col3, col4 = st.columns(4)
col1.metric("Current GeoRisk Index", f"{latest_feat['georisk_index']:.1f}")

if latest_score is not None:
    col2.metric("Next-Month Forecast", f"{latest_score['risk_score']:.1f}",
                delta=f"{latest_score['risk_score'] - latest_feat['georisk_index']:.1f}", delta_color="inverse")
    col3.metric("Forecast Risk Level", latest_score['risk_level'])
else:
    col2.metric("Next-Month Forecast", "N/A")

col4.metric("Last Month Events", int(latest_feat['event_count']))

st.divider()

# Charts
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("Risk Trajectory")
    if not scores_df.empty:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=feats_df['year_month'], y=feats_df['georisk_index'], name="Actual GeoRisk", line={'color': 'gray'}))
        fig1.add_trace(go.Scatter(x=scores_df['year_month'], y=scores_df['risk_score'], name="Forecasted Risk", line={'color': 'red', 'dash': 'dot'}))
        fig1.update_layout(height=300, yaxis_range=[0, 100])
        st.plotly_chart(fig1, use_container_width=True)
    else:
        fig1 = px.line(feats_df, x="year_month", y="georisk_index", title="GeoRisk Index Trajectory", range_y=[0,100])
        st.plotly_chart(fig1, use_container_width=True)

with col_chart2:
    st.subheader("Conflict & Protest Activity")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=feats_df['year_month'], y=feats_df['conflict_event_count'], name="Conflict"))
    fig2.add_trace(go.Bar(x=feats_df['year_month'], y=feats_df['protest_event_count'], name="Protest"))
    fig2.update_layout(barmode='stack', height=300)
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Forecast Explainability (SHAP)")
if explainer and latest_score is not None:
    explanation = explainer.explain_prediction(latest_feat)
    exp_df = pd.DataFrame(explanation)
    fig3 = px.bar(exp_df, x="shap", y="feature", orientation='h', color="shap",
                  color_continuous_scale=px.colors.diverging.RdBu_r,
                  title="Top Drivers for Next-Month Forecast")
    fig3.update_layout(height=300, yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Explainer not available or no forecast generated.")
