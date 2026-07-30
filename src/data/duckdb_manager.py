import sqlite3
from pathlib import Path
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Try loading DuckDB; if blocked by OS policy / unavailable, use standard library sqlite3
try:
    import duckdb
    DUCKDB_AVAILABLE = True
except (ImportError, OSError) as e:
    duckdb = None
    DUCKDB_AVAILABLE = False
    logger.warning(f"DuckDB unavailable/blocked ({e}). Using standard library sqlite3 backend.")

class DuckDBManager:
    def __init__(self, db_path: str | None = None, read_only: bool = False):
        self.raw_path = db_path or settings.data.get("db_path", "data/processed/geosentinel.duckdb")
        self.read_only = read_only
        self.use_duckdb = DUCKDB_AVAILABLE

        Path(self.raw_path).parent.mkdir(parents=True, exist_ok=True)

        if self.use_duckdb:
            try:
                self.conn = duckdb.connect(self.raw_path, read_only=self.read_only)
                if not self.read_only:
                    self._initialize_tables_duckdb()
            except Exception as e:
                logger.warning(f"DuckDB connection failed ({e}). Falling back to SQLite.")
                self.use_duckdb = False

        if not self.use_duckdb:
            sqlite_path = Path(self.raw_path).with_suffix(".sqlite").as_posix()
            self.sqlite_path = sqlite_path
            self.conn = sqlite3.connect(self.sqlite_path)
            if not self.read_only:
                self._initialize_tables_sqlite()

    def _initialize_tables_duckdb(self):
        logger.info(f"Initializing DuckDB tables at {self.raw_path}")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                source VARCHAR, event_id VARCHAR, event_date DATE,
                country_iso3 VARCHAR, country_name VARCHAR,
                latitude DOUBLE, longitude DOUBLE, event_type VARCHAR,
                event_subtype VARCHAR, actor1 VARCHAR, actor2 VARCHAR,
                fatalities INTEGER DEFAULT 0, mentions INTEGER DEFAULT 1,
                tone DOUBLE, goldstein_scale DOUBLE, risk_category VARCHAR,
                risk_category_confidence DOUBLE, source_url VARCHAR,
                extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS country_month_features (
                country_iso3 VARCHAR NOT NULL, year_month VARCHAR NOT NULL,
                event_count INTEGER DEFAULT 0, conflict_event_count INTEGER DEFAULT 0,
                protest_event_count INTEGER DEFAULT 0, cooperation_event_count INTEGER DEFAULT 0,
                avg_goldstein DOUBLE, avg_tone DOUBLE, total_mentions INTEGER DEFAULT 0,
                total_fatalities INTEGER DEFAULT 0, event_count_mom_change DOUBLE,
                event_count_3m_change DOUBLE, days_since_last_conflict INTEGER,
                population BIGINT, gdp_per_capita DOUBLE,
                risk_category_conflict_pct DOUBLE DEFAULT 0.0, georisk_index DOUBLE,
                PRIMARY KEY (country_iso3, year_month)
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS risk_scores (
                country_iso3 VARCHAR NOT NULL, year_month VARCHAR NOT NULL,
                risk_score DOUBLE NOT NULL, risk_level VARCHAR NOT NULL,
                confidence DOUBLE, model_version VARCHAR, shap_values JSON,
                computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (country_iso3, year_month)
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS model_metadata (
                model_version VARCHAR PRIMARY KEY, train_date TIMESTAMP,
                train_rows INTEGER, val_mae DOUBLE, test_mae DOUBLE,
                test_rmse DOUBLE, test_r2 DOUBLE, feature_list JSON, hyperparameters JSON
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS worldbank_context (
                country_iso3 VARCHAR, indicator_code VARCHAR, indicator_name VARCHAR,
                year INTEGER, value DOUBLE, PRIMARY KEY (country_iso3, indicator_code, year)
            );
        """)

    def _initialize_tables_sqlite(self):
        logger.info(f"Initializing SQLite tables at {self.sqlite_path}")
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS events (
                source TEXT, event_id TEXT, event_date TEXT,
                country_iso3 TEXT, country_name TEXT,
                latitude REAL, longitude REAL, event_type TEXT,
                event_subtype TEXT, actor1 TEXT, actor2 TEXT,
                fatalities INTEGER DEFAULT 0, mentions INTEGER DEFAULT 1,
                tone REAL, goldstein_scale REAL, risk_category TEXT,
                risk_category_confidence REAL, source_url TEXT,
                extracted_at TEXT
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS country_month_features (
                country_iso3 TEXT NOT NULL, year_month TEXT NOT NULL,
                event_count INTEGER DEFAULT 0, conflict_event_count INTEGER DEFAULT 0,
                protest_event_count INTEGER DEFAULT 0, cooperation_event_count INTEGER DEFAULT 0,
                avg_goldstein REAL, avg_tone REAL, total_mentions INTEGER DEFAULT 0,
                total_fatalities INTEGER DEFAULT 0, event_count_mom_change REAL,
                event_count_3m_change REAL, days_since_last_conflict INTEGER,
                population INTEGER, gdp_per_capita REAL,
                risk_category_conflict_pct REAL DEFAULT 0.0, georisk_index REAL,
                PRIMARY KEY (country_iso3, year_month)
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS risk_scores (
                country_iso3 TEXT NOT NULL, year_month TEXT NOT NULL,
                risk_score REAL NOT NULL, risk_level TEXT NOT NULL,
                confidence REAL, model_version TEXT, shap_values TEXT,
                computed_at TEXT, PRIMARY KEY (country_iso3, year_month)
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_metadata (
                model_version TEXT PRIMARY KEY, train_date TEXT,
                train_rows INTEGER, val_mae REAL, test_mae REAL,
                test_rmse REAL, test_r2 REAL, feature_list TEXT, hyperparameters TEXT
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS worldbank_context (
                country_iso3 TEXT, indicator_code TEXT, indicator_name TEXT,
                year INTEGER, value REAL, PRIMARY KEY (country_iso3, indicator_code, year)
            );
        """)
        self.conn.commit()

    def insert_events(self, df: pd.DataFrame):
        if df.empty:
            return
        if self.use_duckdb:
            self.conn.execute("INSERT INTO events SELECT * FROM df")
        else:
            df.to_sql("events", self.conn, if_exists="append", index=False)

    def insert_features(self, df: pd.DataFrame):
        if df.empty:
            return
        if self.use_duckdb:
            temp_table = "temp_features"
            self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")
            cols = ", ".join(df.columns)
            update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col not in ['country_iso3', 'year_month']])
            query = f"INSERT INTO country_month_features ({cols}) SELECT {cols} FROM {temp_table} ON CONFLICT (country_iso3, year_month) DO UPDATE SET {update_clause}"
            self.conn.execute(query)
            self.conn.execute(f"DROP TABLE {temp_table}")
        else:
            df.to_sql("country_month_features", self.conn, if_exists="replace", index=False)

    def insert_scores(self, df: pd.DataFrame):
        if df.empty:
            return
        if self.use_duckdb:
            temp_table = "temp_scores"
            self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")
            cols = ", ".join(df.columns)
            update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col not in ['country_iso3', 'year_month']])
            query = f"INSERT INTO risk_scores ({cols}) SELECT {cols} FROM {temp_table} ON CONFLICT (country_iso3, year_month) DO UPDATE SET {update_clause}"
            self.conn.execute(query)
            self.conn.execute(f"DROP TABLE {temp_table}")
        else:
            df.to_sql("risk_scores", self.conn, if_exists="replace", index=False)

    def insert_model_metadata(self, metadata: dict):
        df = pd.DataFrame([metadata])
        if self.use_duckdb:
            temp_table = "temp_model_metadata"
            self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")
            cols = ", ".join(df.columns)
            update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col != 'model_version'])
            query = f"INSERT INTO model_metadata ({cols}) SELECT {cols} FROM {temp_table} ON CONFLICT (model_version) DO UPDATE SET {update_clause}"
            self.conn.execute(query)
            self.conn.execute(f"DROP TABLE {temp_table}")
        else:
            df.to_sql("model_metadata", self.conn, if_exists="append", index=False)

    def insert_worldbank(self, df: pd.DataFrame):
        if df.empty:
            return
        if self.use_duckdb:
            temp_table = "temp_wb"
            self.conn.execute(f"CREATE TEMP TABLE {temp_table} AS SELECT * FROM df")
            cols = ", ".join(df.columns)
            update_clause = ", ".join([f"{col} = EXCLUDED.{col}" for col in df.columns if col not in ['country_iso3', 'indicator_code', 'year']])
            query = f"INSERT INTO worldbank_context ({cols}) SELECT {cols} FROM {temp_table} ON CONFLICT (country_iso3, indicator_code, year) DO UPDATE SET {update_clause}"
            self.conn.execute(query)
            self.conn.execute(f"DROP TABLE {temp_table}")
        else:
            df.to_sql("worldbank_context", self.conn, if_exists="replace", index=False)

    def get_events(self, limit: int | None = None) -> pd.DataFrame:
        query = "SELECT * FROM events"
        if limit:
            query += f" LIMIT {limit}"
        if self.use_duckdb:
            return self.conn.execute(query).df()
        else:
            return pd.read_sql_query(query, self.conn)

    def get_features(self) -> pd.DataFrame:
        query = "SELECT * FROM country_month_features"
        if self.use_duckdb:
            return self.conn.execute(query).df()
        else:
            try:
                return pd.read_sql_query(query, self.conn)
            except Exception:
                return pd.DataFrame()

    def get_risk_scores(self) -> pd.DataFrame:
        query = "SELECT * FROM risk_scores"
        if self.use_duckdb:
            return self.conn.execute(query).df()
        else:
            try:
                return pd.read_sql_query(query, self.conn)
            except Exception:
                return pd.DataFrame()

    def get_worldbank(self) -> pd.DataFrame:
        query = "SELECT * FROM worldbank_context"
        if self.use_duckdb:
            return self.conn.execute(query).df()
        else:
            try:
                return pd.read_sql_query(query, self.conn)
            except Exception:
                return pd.DataFrame()

    def execute_query(self, query: str) -> pd.DataFrame:
        if self.use_duckdb:
            return self.conn.execute(query).df()
        else:
            return pd.read_sql_query(query, self.conn)

    def close(self):
        self.conn.close()
