import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from src.data.duckdb_manager import DuckDBManager
from src.utils.config import settings
from src.utils.country_codes import ISO3_TO_NAME
from src.utils.logger import get_logger

logger = get_logger(__name__)

class GDELTIngestor:
    def __init__(self):
        self.base_url = settings.data.get("gdelt_base_url", "http://data.gdeltproject.org/events/")
        self.db = DuckDBManager()

    def download_gdelt_day(self, date_str: str, output_dir: str) -> Path | None:
        url = f"{self.base_url}{date_str}.export.CSV.zip"
        zip_path = Path(output_dir) / f"{date_str}.zip"

        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                with open(zip_path, 'wb') as f:
                    f.write(response.content)

                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(output_dir)

                csv_file = Path(output_dir) / f"{date_str}.export.CSV"
                if csv_file.exists():
                    return csv_file
            else:
                logger.warning(f"GDELT returned {response.status_code} for {url}")
        except Exception as e:
            logger.warning(f"Error downloading GDELT for {date_str}: {e}")
        return None

    def transform_gdelt(self, csv_path: Path) -> pd.DataFrame:
        # GDELT v2 format, we only need subset
        # Sometimes GDELT headers are missing, we define them. For GDELT 2.0 (events), the standard 58 columns apply, but the prompt says 2.0 and gives an older url `http://data.gdeltproject.org/events/`.
        # V1 URL gives V1 files which have 58 columns and no headers.

        col_names = [
            "GLOBALEVENTID", "SQLDATE", "MonthYear", "Year", "FractionDate", "Actor1Code", "Actor1Name", "Actor1CountryCode",
            "Actor1KnownGroupCode", "Actor1EthnicCode", "Actor1Religion1Code", "Actor1Religion2Code", "Actor1Type1Code",
            "Actor1Type2Code", "Actor1Type3Code", "Actor2Code", "Actor2Name", "Actor2CountryCode", "Actor2KnownGroupCode",
            "Actor2EthnicCode", "Actor2Religion1Code", "Actor2Religion2Code", "Actor2Type1Code", "Actor2Type2Code",
            "Actor2Type3Code", "IsRootEvent", "EventCode", "EventBaseCode", "EventRootCode", "QuadClass", "GoldsteinScale",
            "NumMentions", "NumSources", "NumArticles", "AvgTone", "Actor1Geo_Type", "Actor1Geo_FullName", "Actor1Geo_CountryCode",
            "Actor1Geo_ADM1Code", "Actor1Geo_Lat", "Actor1Geo_Long", "Actor1Geo_FeatureID", "Actor2Geo_Type", "Actor2Geo_FullName",
            "Actor2Geo_CountryCode", "Actor2Geo_ADM1Code", "Actor2Geo_Lat", "Actor2Geo_Long", "Actor2Geo_FeatureID", "ActionGeo_Type",
            "ActionGeo_FullName", "ActionGeo_CountryCode", "ActionGeo_ADM1Code", "ActionGeo_Lat", "ActionGeo_Long", "ActionGeo_FeatureID",
            "DATEADDED", "SOURCEURL"
        ]

        try:
            df = pd.read_csv(csv_path, sep='\t', header=None, names=col_names, dtype=str, on_bad_lines='skip')
        except Exception as e:
            logger.warning(f"Error reading {csv_path}: {e}")
            return pd.DataFrame()

        # Filter
        df = df[df['ActionGeo_CountryCode'].notna()]

        # Convert numeric types safely
        df['NumMentions'] = pd.to_numeric(df['NumMentions'], errors='coerce').fillna(0)
        df['AvgTone'] = pd.to_numeric(df['AvgTone'], errors='coerce')
        df['GoldsteinScale'] = pd.to_numeric(df['GoldsteinScale'], errors='coerce')
        df['ActionGeo_Lat'] = pd.to_numeric(df['ActionGeo_Lat'], errors='coerce')
        df['ActionGeo_Long'] = pd.to_numeric(df['ActionGeo_Long'], errors='coerce')

        df = df[df['NumMentions'] >= 2]

        # FIPS to ISO3 mapping approximation for ActionGeo_CountryCode (GDELT uses FIPS 10-4)
        # We will use a simplified one for tracked countries
        fips_to_iso3 = {
            "US": "USA", "CH": "CHN", "RS": "RUS", "UP": "UKR",
            "SY": "SYR", "YM": "YEM", "SU": "SDN", "ET": "ETH",
            "AF": "AFG", "IZ": "IRQ", "IS": "ISR", "WE": "PSE",
            "IN": "IND", "PK": "PAK", "BR": "BRA", "MX": "MEX",
            "UK": "GBR", "FR": "FRA", "GM": "DEU", "JA": "JPN",
            "KS": "KOR", "AS": "AUS", "CA": "CAN", "SF": "ZAF",
            "EG": "EGY", "TU": "TUR", "IR": "IRN", "SA": "SAU",
            "VE": "VEN", "CO": "COL", "BM": "MMR", "TH": "THA",
            "RP": "PHL", "ID": "IDN", "NI": "NGA", "CG": "COD",
            "KE": "KEN", "SO": "SOM", "LY": "LBY", "ML": "MLI",
            "UV": "BFA", "MZ": "MOZ", "OD": "SSD", "CD": "TCD",
            "LE": "LBN", "JO": "JOR", "KU": "KWT", "AE": "ARE",
            "QA": "QAT", "SN": "SGP", "NZ": "NZL", "SZ": "CHE",
            "SW": "SWE", "NO": "NOR", "FI": "FIN"
        }

        df['country_iso3'] = df['ActionGeo_CountryCode'].map(fips_to_iso3)
        df = df.dropna(subset=['country_iso3'])

        if df.empty:
            return pd.DataFrame()

        df['country_name'] = df['country_iso3'].map(ISO3_TO_NAME)

        try:
             df['event_date'] = pd.to_datetime(df['SQLDATE'], format='%Y%m%d').dt.date
        except Exception:
             # If SQLDATE is malformed, we fallback to today
             df['event_date'] = datetime.today().date()

        quad_map = {"1": "Verbal cooperation", "2": "Material cooperation", "3": "Verbal conflict", "4": "Material conflict"}
        df['event_type'] = df['QuadClass'].map(quad_map)

        final_df = pd.DataFrame({
            "source": "gdelt",
            "event_id": df['GLOBALEVENTID'].astype(str),
            "event_date": df['event_date'],
            "country_iso3": df['country_iso3'],
            "country_name": df['country_name'],
            "latitude": df['ActionGeo_Lat'],
            "longitude": df['ActionGeo_Long'],
            "event_type": df['event_type'],
            "event_subtype": df['EventBaseCode'].fillna(""),
            "actor1": df['Actor1Code'].fillna(""),
            "actor2": df['Actor2Code'].fillna(""),
            "fatalities": 0,
            "mentions": df['NumMentions'].astype(int),
            "tone": df['AvgTone'],
            "goldstein_scale": df['GoldsteinScale'],
            "risk_category": None,
            "risk_category_confidence": None,
            "source_url": df['SOURCEURL'].fillna(""),
            "extracted_at": pd.Timestamp.now()
        })

        return final_df

    def run(self, lookback_days: int | None = None):
        if not lookback_days:
            lookback_days = settings.data.get("lookback_days", 30)

        logger.info(f"Ingesting GDELT data for the last {lookback_days} days.")

        end_date = datetime.utcnow()
        with TemporaryDirectory() as temp_dir:
            for i in range(lookback_days):
                d = end_date - timedelta(days=i)
                date_str = d.strftime("%Y%m%d")

                csv_path = self.download_gdelt_day(date_str, temp_dir)
                if csv_path:
                    df = self.transform_gdelt(csv_path)
                    if not df.empty:
                        self.db.insert_events(df)
                        logger.info(f"Ingested {len(df)} GDELT records for {date_str}")
                else:
                    logger.debug(f"Skipping {date_str}, download failed or missing.")

        logger.info("GDELT ingestion complete.")

if __name__ == "__main__":
    GDELTIngestor().run(lookback_days=7) # Run a small subset for test
