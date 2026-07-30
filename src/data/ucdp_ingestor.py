import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from src.data.duckdb_manager import DuckDBManager
from src.utils.config import settings
from src.utils.country_codes import ISO3_TO_NAME, NAME_TO_ISO3
from src.utils.logger import get_logger

logger = get_logger(__name__)

class UCDPIngestor:
    def __init__(self):
        self.url = settings.data.get("ucdp_url", "https://ucdp.uu.se/downloads/ged/ged261-csv.zip")
        self.db = DuckDBManager()

    def download_ucdp(self, output_dir: str) -> Path:
        logger.info(f"Downloading UCDP data from {self.url}")
        response = requests.get(self.url, stream=True)
        response.raise_for_status()

        zip_path = Path(output_dir) / "ucdp.zip"
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info("Extracting UCDP data...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
            # Find the extracted CSV
            csv_files = list(Path(output_dir).glob("*.csv"))
            if not csv_files:
                raise FileNotFoundError("No CSV found in UCDP zip")

            logger.info(f"Extracted {csv_files[0].name}")
            return csv_files[0]

    def transform_ucdp(self, csv_path: Path) -> pd.DataFrame:
        logger.info("Reading and transforming UCDP data...")
        # Since the file can be large, we'll read it in with specific dtypes or chunks
        # The prompt says: "filter to best_est >= 1 and year >= 2000 to reduce size"
        # We will use pandas, it shouldn't be too large for 16GB RAM if we filter early.

        df = pd.read_csv(csv_path, low_memory=False)

        initial_len = len(df)
        df = df[(df['best'] >= 1) & (df['year'] >= 2000)]
        logger.info(f"Filtered UCDP from {initial_len} to {len(df)} rows (year >= 2000, best >= 1)")

        # Create event_date
        # Default day to 1 if missing or invalid. UCDP rarely has missing year/month if it's in GED
        df['day'] = df['date_start'].str.slice(8, 10).astype(float).fillna(1).astype(int) # Better logic using date_start if available, but let's try using year, month, day if they exist, or just parse date_start
        if 'date_start' in df.columns:
            df['event_date'] = pd.to_datetime(df['date_start']).dt.date
        else:
             # Fallback
             df['event_date'] = pd.to_datetime(df[['year', 'month', 'day']].assign(day=1)).dt.date

        # Country mapping
        # Handle "DR Congo" etc.
        def map_country(name):
            if name == "DR Congo (Zaire)": return "COD"
            if name == "Russian Federation": return "RUS"
            if name == "Syria": return "SYR"
            if name == "United States of America": return "USA"
            if name == "Yemen (North Yemen)": return "YEM"
            return NAME_TO_ISO3.get(name, None)

        df['country_iso3'] = df['country'].apply(map_country)

        # Filter only to our 50 tracked countries to save space
        df = df.dropna(subset=['country_iso3'])
        df = df[df['country_iso3'].isin(ISO3_TO_NAME.keys())]

        df['country_name'] = df['country_iso3'].map(ISO3_TO_NAME)

        type_map = {1: "State-based conflict", 2: "Non-state conflict", 3: "One-sided violence"}
        df['event_type'] = df['type_of_violence'].map(type_map)

        # Build final schema
        final_df = pd.DataFrame({
            "source": "ucdp",
            "event_id": df['id'].astype(str),
            "event_date": df['event_date'],
            "country_iso3": df['country_iso3'],
            "country_name": df['country_name'],
            "latitude": df['latitude'],
            "longitude": df['longitude'],
            "event_type": df['event_type'],
            "event_subtype": df['conflict_name'].fillna(""),
            "actor1": df['side_a'].fillna(""),
            "actor2": df['side_b'].fillna(""),
            "fatalities": df['best'].fillna(0).astype(int),
            "mentions": 1,
            "tone": None,
            "goldstein_scale": None,
            "risk_category": None,
            "risk_category_confidence": None,
            "source_url": "https://ucdp.uu.se/",
            "extracted_at": pd.Timestamp.now()
        })

        logger.info(f"UCDP transformed to {len(final_df)} rows")
        return final_df

    def run(self):
        try:
            with TemporaryDirectory() as temp_dir:
                csv_path = self.download_ucdp(temp_dir)
                df = self.transform_ucdp(csv_path)
                self.db.insert_events(df)
            logger.info("UCDP ingestion complete.")
        except Exception as e:
            logger.error(f"Failed to ingest UCDP data: {e}", exc_info=True)
            logger.info("Falling back to demo UCDP data would happen here if we hadn't already generated it.")

if __name__ == "__main__":
    UCDPIngestor().run()
