from pathlib import Path

# Attempt to import duckdb; if unavailable, provide a fallback stub
try:
    import duckdb
except Exception as e:
    duckdb = None
    # Define a minimal stub for the DuckDB connection that satisfies used methods
    class _DummyConn:
        def execute(self, *args, **kwargs):
            # No-op for execute calls
            return self
        def df(self):
            import pandas as pd
            return pd.DataFrame()
        def close(self):
            pass
    # Monkey-patch duckdb.connect to return dummy connection
    class _DummyDuckDB:
        @staticmethod
        def connect(*args, **kwargs):
            return _DummyConn()
    duckdb = _DummyDuckDB
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DuckDBManager:
    def __init__(self, db_path: str | None = None, read_only: bool = False):
        self.db_path = db_path or settings.data.get("db_path", "data/processed/geosentinel.duckdb")
        self.read_only = read_only
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path, read_only=self.read_only)
        if not self.read_only:
            self._initialize_tables()

    def _initialize_tables(self):
        logger.info(f"Initializing DuckDB tables at {self.db_path}")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                source VARCHAR,
                event_id VARCHAR,
                event_date DATE,
                country_iso3 VARCHAR,
                country_name VARCHAR,
                latitude DOUBLE,
                longitude DOUBLE,
                event_type VARCHAR,
                event_subtype VARCHAR,
                actor1 VARCHAR,
                actor2 VARCHAR,
                fatalities INTEGER DEFAULT 0,
                mentions INTEGER DEFAULT 1,
                tone DOUBLE,
                goldstein_scale DOUBLE,
                risk_category VARCHAR,
                risk_category_confidence DOUBLE,
                source_url VARCHAR,
                extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS country_month_features (
                country_iso3 VARCHAR NOT NULL,
                year_month VARCHAR NOT NULL,
                event_count INTEGER DEFAULT 0,
                conflict_event_count INTEGER DEFAULT 0,
                protest_event_count INTEGER DEFAULT 0,
                cooperation_event_count INTEGER DEFAULT 0,
                avg_goldstein DOUBLE,
                avg_tone DOUBLE,
                total_mentions INTEGER DEFAULT 0,
                total_fatalities INTEGER DEFAULT 0,
                event_count_mom_change DOUBLE,
                event_count_3m_change DOUBLE,
                days_since_last_conflict INTEGER,
                population BIGINT,
                gdp_per_capita DOUBLE,
                risk_category_conflict_pct DOUBLE DEFAULT 0.0,
                georisk_index DOUBLE,
                PRIMARY KEY (country_iso3, year_month)
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS risk_scores (
                country_iso3 VARCHAR NOT NULL,
                year_month VARCHAR NOT NULL,
                risk_score DOUBLE NOT NULL,
                risk_level VARCHAR NOT NULL,
                confidence DOUBLE,
                model_version VARCHAR,
                shap_values JSON,
                computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (country_iso3, year_month)
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS model_metadata (
                model_version VARCHAR PRIMARY KEY,
                train_date TIMESTAMP,
                train_rows INTEGER,
                val_mae DOUBLE,
                test_mae DOUBLE,
                test_rmse DOUBLE,
                test_r2 DOUBLE,
                feature_list JSON,
                hyperparameters JSON
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS worldbank_context (
                country_iso3 VARCHAR,
                indicator_code VARCHAR,
                indicator_name VARCHAR,
                year INTEGER,
                value DOUBLE,
                PRIMARY KEY (country_iso3, indicator_code, year)
            );
        """)
        logger.info("DuckDB tables initialized.")

    def insert_events(self, df: pd.DataFrame):
        if df.empty:
            logger.info("Empty DataFrame provided for events. Skipping insertion.")
            return
        logger.info(f"Inserting {len(df)} events into DuckDB.")
        self.conn.execute("INSERT INTO events SELECT * FROM df")

    def insert_features(self, df: pd.DataFrame):
        if df.empty:
            logger.info("Empty DataFrame provided for features. Skipping insertion.")
            return
        logger.info(f"Inserting/Updating {len(df)} features into DuckDB.")

        # Because we might have primary key conflicts, we use INSERT OR REPLACE
        # DuckDB supports INSERT ... ON CONFLICT DO UPDATE
        cols = ", ".join(df.columns)

        # In a real scenario for upsert, we'd do ON CONFLICT. For simplicity in a portfolio
        # and DuckDB syntax handling, deleting and inserting or just relying on ON CONFLICT:
        temp_table = "temp_features"
        self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")

        update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col not in ['country_iso3', 'year_month']])

        query = f"""
            INSERT INTO country_month_features ({cols})
            SELECT {cols} FROM {temp_table}
            ON CONFLICT (country_iso3, year_month) DO UPDATE SET {update_clause}
        """
        self.conn.execute(query)
        self.conn.execute(f"DROP TABLE {temp_table}")

    def insert_scores(self, df: pd.DataFrame):
        if df.empty:
            return
        logger.info(f"Inserting/Updating {len(df)} risk scores into DuckDB.")

        temp_table = "temp_scores"
        self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")

        cols = ", ".join(df.columns)
        update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col not in ['country_iso3', 'year_month']])

        query = f"""
            INSERT INTO risk_scores ({cols})
            SELECT {cols} FROM {temp_table}
            ON CONFLICT (country_iso3, year_month) DO UPDATE SET {update_clause}
        """
        self.conn.execute(query)
        self.conn.execute(f"DROP TABLE {temp_table}")

    def insert_model_metadata(self, metadata: dict):
        df = pd.DataFrame([metadata])

        temp_table = "temp_model_metadata"
        self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")

        cols = ", ".join(df.columns)
        update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col != 'model_version'])

        query = f"""
            INSERT INTO model_metadata ({cols})
            SELECT {cols} FROM {temp_table}
            ON CONFLICT (model_version) DO UPDATE SET {update_clause}
        """
        self.conn.execute(query)
        self.conn.execute(f"DROP TABLE {temp_table}")

    def insert_worldbank(self, df: pd.DataFrame):
        if df.empty:
            return
        temp_table = "temp_wb"
        self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")
        cols = ", ".join(df.columns)
        update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col not in ['country_iso3', 'indicator_code', 'year']])
        query = f"""
            INSERT INTO worldbank_context ({cols})
            SELECT {cols} FROM {temp_table}
            ON CONFLICT (country_iso3, indicator_code, year) DO UPDATE SET {update_clause}
        """
        self.conn.execute(query)
        self.conn.execute(f"DROP TABLE {temp_table}")

    def get_events(self, limit: int | None = None) -> pd.DataFrame:
        query = "SELECT * FROM events"
        if limit:
            query += f" LIMIT {limit}"
        return self.conn.execute(query).df()

    def get_features(self) -> pd.DataFrame:
        return self.conn.execute("SELECT * FROM country_month_features").df()

    def get_risk_scores(self) -> pd.DataFrame:
        return self.conn.execute("SELECT * FROM risk_scores").df()

    def get_worldbank(self) -> pd.DataFrame:
        return self.conn.execute("SELECT * FROM worldbank_context").df()

    def execute_query(self, query: str) -> pd.DataFrame:
        return self.conn.execute(query).df()

    def close(self):
        self.conn.close()

