import sys
from pathlib import Path
# Add project root to sys.path for absolute imports
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

import pandas as pd
import numpy as np
from datetime import date, timedelta
from pathlib import Path

from src.utils.country_codes import ISO3_TO_NAME
from src.utils.logger import get_logger
from src.data.duckdb_manager import DuckDBManager

logger = get_logger(__name__)

def generate_demo_events(start_date: str = '2022-01-01', end_date: str = '2024-12-31') -> pd.DataFrame:
    """Generate realistic synthetic events data."""
    logger.info(f"Generating demo events from {start_date} to {end_date}")
    
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    date_range = pd.date_range(start=start, end=end, freq='D')
    
    # 30 countries mix of high, medium, low risk
    countries = list(ISO3_TO_NAME.keys())[:30]
    high_risk = ["UKR", "SYR", "YEM", "SDN", "ETH", "AFG", "IRQ"]
    low_risk = ["CHE", "NZL", "SGP", "SWE", "NOR", "FIN"]
    
    events = []
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    event_types = ["State-based conflict", "Non-state conflict", "One-sided violence", "Protest", "Verbal cooperation", "Material cooperation"]
    risk_categories = ["Armed Conflict", "Civil Protest", "Political Instability", "Diplomatic Tension", "Humanitarian Crisis", "Normal"]
    
    event_id_counter = 1
    
    for country in countries:
        # Determine base probability of an event per day
        if country in high_risk:
            prob = 0.4  # High frequency
            base_fatalities = lambda: np.random.negative_binomial(1, 0.1) # Skewed, sometimes high
            base_tone = lambda: np.random.normal(-5, 2)
            base_goldstein = lambda: np.random.normal(-6, 2)
        elif country in low_risk:
            prob = 0.02 # Very low frequency
            base_fatalities = lambda: 0
            base_tone = lambda: np.random.normal(2, 1)
            base_goldstein = lambda: np.random.normal(3, 2)
        else:
            prob = 0.1
            base_fatalities = lambda: np.random.poisson(0.5)
            base_tone = lambda: np.random.normal(-1, 3)
            base_goldstein = lambda: np.random.normal(0, 3)
            
        for d in date_range:
            if np.random.random() < prob:
                # Event occurred
                
                # Determine type
                if country in high_risk:
                    etype = np.random.choice(event_types, p=[0.4, 0.3, 0.1, 0.1, 0.05, 0.05])
                    rcat = np.random.choice(risk_categories, p=[0.5, 0.2, 0.1, 0.05, 0.1, 0.05])
                elif country in low_risk:
                    etype = np.random.choice(event_types, p=[0.0, 0.0, 0.0, 0.4, 0.3, 0.3])
                    rcat = np.random.choice(risk_categories, p=[0.0, 0.2, 0.1, 0.2, 0.0, 0.5])
                else:
                    etype = np.random.choice(event_types, p=[0.1, 0.1, 0.05, 0.25, 0.25, 0.25])
                    rcat = np.random.choice(risk_categories, p=[0.1, 0.25, 0.25, 0.1, 0.05, 0.25])
                
                fatalities = int(base_fatalities())
                if etype in ["Protest", "Verbal cooperation", "Material cooperation"]:
                    fatalities = 0
                    
                tone = base_tone()
                goldstein = base_goldstein()
                
                events.append({
                    "source": "demo",
                    "event_id": f"demo_{event_id_counter}",
                    "event_date": d.date(),
                    "country_iso3": country,
                    "country_name": ISO3_TO_NAME[country],
                    "latitude": np.random.uniform(-90, 90), # Dummy coordinates
                    "longitude": np.random.uniform(-180, 180),
                    "event_type": etype,
                    "event_subtype": "demo_subtype",
                    "actor1": "ActorA",
                    "actor2": "ActorB",
                    "fatalities": fatalities,
                    "mentions": np.random.randint(1, 100),
                    "tone": tone,
                    "goldstein_scale": goldstein,
                    "risk_category": rcat,
                    "risk_category_confidence": np.random.uniform(0.7, 0.99),
                    "source_url": "http://demo.example.com", "extracted_at": pd.Timestamp.now()
                })
                event_id_counter += 1
                
    df = pd.DataFrame(events)
    logger.info(f"Generated {len(df)} synthetic events.")
    return df

def generate_demo_worldbank(countries: list) -> pd.DataFrame:
    """Generate demo World Bank context."""
    np.random.seed(42)
    data = []
    years = [2022, 2023, 2024]
    
    for country in countries:
        base_pop = np.random.uniform(1_000_000, 1_400_000_000)
        base_gdp = np.random.uniform(1000, 70000)
        
        for year in years:
            data.append({
                "country_iso3": country,
                "indicator_code": "SP.POP.TOTL",
                "indicator_name": "Population, total",
                "year": year,
                "value": base_pop * (1 + 0.01 * (year - 2022)) # 1% growth
            })
            data.append({
                "country_iso3": country,
                "indicator_code": "NY.GDP.MKTP.CD",
                "indicator_name": "GDP (current US$)",
                "year": year,
                "value": base_gdp * (1 + 0.02 * (year - 2022)) # 2% growth
            })
    return pd.DataFrame(data)

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "data/samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    events_df = generate_demo_events()
    events_path = out_dir / "demo_events.parquet"
    events_df.to_parquet(events_path)
    logger.info(f"Saved demo events to {events_path}")
    
    wb_df = generate_demo_worldbank(list(events_df['country_iso3'].unique()))
    wb_path = out_dir / "demo_worldbank.parquet"
    wb_df.to_parquet(wb_path)
    logger.info(f"Saved demo worldbank to {wb_path}")
    
    # Also load them into DuckDB so it's ready if demo_mode is True
    db = DuckDBManager()
    db.insert_events(events_df)
    db.insert_worldbank(wb_df)
    logger.info("Demo data inserted into DuckDB.")
    
    # We will compute demo_features and insert them during the build_features.py step
