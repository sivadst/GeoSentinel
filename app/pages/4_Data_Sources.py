import streamlit as st

from src.data.duckdb_manager import DuckDBManager

st.set_page_config(page_title="Data Sources", page_icon="📊", layout="wide")

@st.cache_resource
def get_db():
    return DuckDBManager(read_only=True)

db = get_db()
st.title("📊 Data Sources Health")

events = db.get_events()

st.subheader("Ingestion Status")
if not events.empty:
    summary = events.groupby('source').size().reset_index(name='records')
    st.dataframe(summary, use_container_width=True)
else:
    st.warning("No events found.")

st.subheader("World Bank Context")
wb = db.get_worldbank()
if not wb.empty:
    st.metric("Total Context Records", len(wb))
    st.dataframe(wb.head(100), use_container_width=True)
else:
    st.warning("No World Bank data found.")
