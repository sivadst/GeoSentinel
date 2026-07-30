import plotly.express as px
import streamlit as st

from src.data.duckdb_manager import DuckDBManager

st.set_page_config(page_title="Event Explorer", page_icon="📡", layout="wide")

@st.cache_resource
def get_db():
    return DuckDBManager(read_only=True)

db = get_db()
st.title("📡 Event Explorer")

st.markdown("Explore recent underlying events ingested from UCDP and GDELT.")

@st.cache_data(ttl=3600)
def load_events():
    # Only load recent for the explorer to avoid memory issues
    events = db.get_events(limit=5000)
    return events

events_df = load_events()
if events_df.empty:
    st.warning("No events found in the database.")
    st.stop()

# Filters
col1, col2 = st.columns(2)
with col1:
    source_filter = st.multiselect("Source", options=events_df['source'].unique(), default=events_df['source'].unique())
with col2:
    country_filter = st.multiselect("Country", options=events_df['country_name'].dropna().unique(), default=events_df['country_name'].dropna().unique()[:5])

filtered = events_df[
    (events_df['source'].isin(source_filter)) &
    (events_df['country_name'].isin(country_filter))
]

st.dataframe(filtered[['event_date', 'country_name', 'source', 'event_type', 'event_subtype', 'fatalities', 'mentions']], use_container_width=True)

if not filtered.empty:
    st.subheader("Event Map")
    fig = px.scatter_geo(
        filtered.dropna(subset=['latitude', 'longitude']),
        lat='latitude',
        lon='longitude',
        color='event_type',
        hover_name='country_name',
        size='mentions',
        projection="natural earth"
    )
    st.plotly_chart(fig, use_container_width=True)
