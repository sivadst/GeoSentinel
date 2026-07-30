import numpy as np
import pandas as pd

from src.data.duckdb_manager import DuckDBManager
from src.utils.logger import get_logger

logger = get_logger(__name__)

def compute_georisk_index(row: pd.Series) -> float:
    """
    Deterministic analytical index based on observed events.
    Returns 0-100 score answering: 'How unstable does this country-month appear?'
    """
    fatality_score = min(row.get('total_fatalities', 0) / 10, 40)
    conflict_score = min(row.get('conflict_event_count', 0) / 5, 30)

    avg_goldstein = row.get('avg_goldstein', np.nan)
    avg_tone = row.get('avg_tone', np.nan)

    instability_score = max(0, -avg_goldstein) / 10 * 20 if pd.notna(avg_goldstein) else 0
    tone_score = max(0, -avg_tone) / 10 * 10 if pd.notna(avg_tone) else 0

    return float(min(100.0, fatality_score + conflict_score + instability_score + tone_score))

class FeatureBuilder:
    def __init__(self):
        self.db = DuckDBManager()

    def run(self):
        logger.info("Building features from DuckDB events...")
        # We need to compute features grouping by country_iso3 and year_month

        events = self.db.get_events()
        if events.empty:
            logger.warning("No events found in DuckDB. Cannot build features.")
            return

        events['event_date'] = pd.to_datetime(events['event_date'])
        events['year_month'] = events['event_date'].dt.to_period('M').astype(str)

        # Basic aggregations
        def agg_func(g):
            conflict_types = ["Material conflict", "State-based conflict", "Non-state conflict", "One-sided violence"]
            conflict_count = g['event_type'].isin(conflict_types).sum()

            protest_mask = (g['event_subtype'].str.contains("Protest", case=False, na=False) |
                            g['event_type'].str.contains("Protest", case=False, na=False) |
                            (g['risk_category'] == "Civil Protest"))
            protest_count = protest_mask.sum()

            coop_mask = g['event_type'].str.contains("cooperation", case=False, na=False)
            coop_count = coop_mask.sum()

            total_events = len(g)
            risk_cat_conflict_pct = (g['risk_category'] == "Armed Conflict").sum() / total_events if total_events > 0 else 0.0

            return pd.Series({
                'event_count': total_events,
                'conflict_event_count': conflict_count,
                'protest_event_count': protest_count,
                'cooperation_event_count': coop_count,
                'avg_goldstein': g['goldstein_scale'].mean(),
                'avg_tone': g['tone'].mean(),
                'total_mentions': g['mentions'].sum(),
                'total_fatalities': g['fatalities'].sum(),
                'risk_category_conflict_pct': risk_cat_conflict_pct
            })

        logger.info("Aggregating country-month data...")
        df = events.groupby(['country_iso3', 'year_month']).apply(agg_func, include_groups=False).reset_index()

        # We need to sort to compute temporal/lag features safely
        df['year_month_dt'] = pd.to_datetime(df['year_month'])
        df = df.sort_values(['country_iso3', 'year_month_dt'])

        logger.info("Computing temporal lag features...")

        # Calculate lags and rolling features per country
        def temporal_features(g):
            g = g.set_index('year_month_dt').asfreq('MS') # Ensure contiguous months

            # Fill missing months with 0s for counts, forward fill others?
            # It's better to just fill count metrics with 0.
            fill_cols = ['event_count', 'conflict_event_count', 'protest_event_count',
                         'cooperation_event_count', 'total_mentions', 'total_fatalities']
            g[fill_cols] = g[fill_cols].fillna(0)

            # Recompute georisk index for missing/filled rows
            g['georisk_index'] = g.apply(compute_georisk_index, axis=1)

            # MoM and 3M change
            g['lag1_event_count'] = g['event_count'].shift(1)
            g['event_count_mom_change'] = (g['event_count'] - g['lag1_event_count']) / (g['lag1_event_count'] + 1)

            rolling3_event = g['event_count'].rolling(window=3, min_periods=1).mean().shift(1)
            g['event_count_3m_change'] = (g['event_count'] - rolling3_event) / (rolling3_event + 1)

            # Days since last conflict (approximated as months since last conflict * 30 for simplicity, or we can look at actual dates)
            # A more precise way is month since last conflict > 0
            g['has_conflict'] = g['conflict_event_count'] > 0
            # group by consecutive no-conflict periods
            g['conflict_block'] = g['has_conflict'].cumsum()
            g['months_since_last_conflict'] = g.groupby('conflict_block').cumcount()
            # If the block is 0, it means no conflict ever observed yet
            g.loc[g['conflict_block'] == 0, 'months_since_last_conflict'] = np.nan
            g['days_since_last_conflict'] = g['months_since_last_conflict'] * 30.4 # approx

            # Lags for prediction (ONLY USING DATA AT OR BEFORE MONTH t)
            # The target will be georisk_index at t+1 (shifted -1)
            g['next_month_risk_index'] = g['georisk_index'].shift(-1)

            # Lag variables strictly at month t
            g['risk_index_lag_1'] = g['georisk_index'].shift(1)
            g['risk_index_lag_3'] = g['georisk_index'].shift(3)
            g['conflict_event_count_lag_1'] = g['conflict_event_count'].shift(1)
            g['fatalities_lag_1'] = g['total_fatalities'].shift(1)
            g['protest_count_lag_1'] = g['protest_event_count'].shift(1)
            g['avg_goldstein_lag_1'] = g['avg_goldstein'].shift(1)
            g['avg_tone_lag_1'] = g['avg_tone'].shift(1)

            g['event_count_rolling_3'] = g['event_count'].rolling(3).mean()
            g['event_count_rolling_6'] = g['event_count'].rolling(6).mean()
            g['fatalities_rolling_3'] = g['total_fatalities'].rolling(3).mean()
            g['conflict_event_count_rolling_3'] = g['conflict_event_count'].rolling(3).mean()

            return g.drop(columns=['lag1_event_count', 'has_conflict', 'conflict_block', 'months_since_last_conflict'])

        # We need country_iso3 after apply, so we don't drop it from the group.
        # But pandas deprecated apply with include_groups=True, so we either re-add it or keep it.
        # If we use include_groups=False, the grouper (country_iso3) is dropped from the applied dataframe.
        df = df.groupby('country_iso3', group_keys=True).apply(temporal_features, include_groups=False).reset_index()

        # Merge World Bank Data
        wb = self.db.get_worldbank()
        if not wb.empty:
            pop = wb[wb['indicator_code'] == 'SP.POP.TOTL'].copy()
            # Get latest available population per country
            pop = pop.sort_values('year').groupby('country_iso3').tail(1)[['country_iso3', 'value']].rename(columns={'value': 'population'})

            gdp = wb[wb['indicator_code'] == 'NY.GDP.MKTP.CD'].copy()
            gdp = gdp.sort_values('year').groupby('country_iso3').tail(1)[['country_iso3', 'value']]
            # Convert to per capita approximation if population is available, or just use as GDP.
            # But the spec says 'gdp_per_capita'

            wb_features = pop.merge(gdp, on='country_iso3', how='left').rename(columns={'value': 'gdp'})
            wb_features['gdp_per_capita'] = wb_features['gdp'] / wb_features['population']
            wb_features = wb_features.drop(columns=['gdp'])

            df = df.merge(wb_features, on='country_iso3', how='left')
        else:
            df['population'] = np.nan
            df['gdp_per_capita'] = np.nan

        # Clean up column format
        df['year_month'] = df['year_month_dt'].dt.to_period('M').astype(str)
        df = df.drop(columns=['year_month_dt'])

        # If reset_index didn't keep country_iso3 properly, make sure we drop rows with NaNs in primary keys
        df = df.dropna(subset=['country_iso3', 'year_month'])

        # Ensure columns exist even if null
        expected_cols = [
            'country_iso3', 'year_month', 'event_count', 'conflict_event_count', 'protest_event_count',
            'cooperation_event_count', 'avg_goldstein', 'avg_tone', 'total_mentions', 'total_fatalities',
            'event_count_mom_change', 'event_count_3m_change', 'days_since_last_conflict', 'population',
            'gdp_per_capita', 'risk_category_conflict_pct', 'georisk_index'
        ]

        extra_lag_cols = [
            'next_month_risk_index', 'risk_index_lag_1', 'risk_index_lag_3', 'conflict_event_count_lag_1',
            'fatalities_lag_1', 'protest_count_lag_1', 'avg_goldstein_lag_1', 'avg_tone_lag_1',
            'event_count_rolling_3', 'event_count_rolling_6', 'fatalities_rolling_3', 'conflict_event_count_rolling_3'
        ]

        for col in expected_cols + extra_lag_cols:
            if col not in df.columns:
                df[col] = np.nan

        # Drop rows where target (next_month_risk_index) is NaN since we can't train on them. We will keep the latest month for prediction though.
        # So we keep everything in the database. When training, we'll filter out missing targets.

        # Before saving, make sure schema matches country_month_features.
        # Actually, duckdb_manager country_month_features doesn't have the lag cols explicitly defined.
        # Let's recreate/alter the duckdb schema to accommodate these lag cols, or just alter table on the fly.

        self._update_duckdb_schema(extra_lag_cols)

        self.db.insert_features(df)
        logger.info(f"Built and inserted {len(df)} feature rows.")

    def _update_duckdb_schema(self, cols):
        for col in cols:
            try:
                self.db.execute_query(f"ALTER TABLE country_month_features ADD COLUMN {col} DOUBLE")
            except Exception:
                # Column might already exist
                pass

if __name__ == "__main__":
    FeatureBuilder().run()
