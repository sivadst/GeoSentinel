import pandas as pd
import requests

from src.data.duckdb_manager import DuckDBManager
from src.utils.country_codes import ISO3_TO_NAME
from src.utils.logger import get_logger

logger = get_logger(__name__)

class WorldBankIngestor:
    def __init__(self):
        self.api_url = "https://api.worldbank.org/v2"
        self.db = DuckDBManager()

    def fetch_indicator(self, iso3: str, indicator: str) -> list[dict]:
        url = f"{self.api_url}/country/{iso3}/indicator/{indicator}?format=json&per_page=500"
        try:
            res = requests.get(url, timeout=10)
            if res.status_code == 200:
                data = res.json()
                if len(data) == 2 and isinstance(data[1], list):
                    return data[1]
        except Exception as e:
            logger.warning(f"Error fetching WB data for {iso3} - {indicator}: {e}")
        return []

    def run(self):
        logger.info("Ingesting World Bank data...")
        indicators = {
            "SP.POP.TOTL": "Population, total",
            "NY.GDP.MKTP.CD": "GDP (current US$)"
        }

        all_data = []
        for iso3 in ISO3_TO_NAME:
            for code, name in indicators.items():
                items = self.fetch_indicator(iso3, code)
                for item in items:
                    if item.get("value") is not None:
                        all_data.append({
                            "country_iso3": iso3,
                            "indicator_code": code,
                            "indicator_name": name,
                            "year": int(item.get("date")),
                            "value": float(item.get("value"))
                        })

        if all_data:
            df = pd.DataFrame(all_data)
            self.db.insert_worldbank(df)
            logger.info(f"Ingested {len(df)} World Bank records.")
        else:
            logger.warning("No World Bank data fetched. Relies on demo fallback.")

if __name__ == "__main__":
    WorldBankIngestor().run()
