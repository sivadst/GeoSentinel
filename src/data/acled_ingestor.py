import os

from src.data.duckdb_manager import DuckDBManager
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ACLEDIngestor:
    def __init__(self):
        self.api_key = os.getenv("ACLED_API_KEY")
        self.email = os.getenv("ACLED_EMAIL")
        self.db = DuckDBManager()

    def run(self):
        if not self.api_key or not self.email:
            logger.warning("ACLED credentials not configured. UNAVAILABLE — CREDENTIALS NOT CONFIGURED. Skipping ACLED.")
            return

        logger.info("ACLED credentials found, but disabled by default in pipeline unless explicitly implemented.")
        # We skip actual implementation as per user instructions

if __name__ == "__main__":
    ACLEDIngestor().run()
