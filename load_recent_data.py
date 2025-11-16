import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
import ee
import numpy as np

from db_handler import db_connect, init_db_tables
from gee_fetcher import fetch_weekly_features_optimized as fetch_weekly_features
from sqlalchemy import text

# ---------------------------------------------------------------
# This is your new file with the last 5 weeks of cases
NEW_CASES_FILE = "synthetic_ap_last5weeks.csv"
# ---------------------------------------------------------------

def load_recent_cases():
    """
    Loads, cleans, and standardizes your new case file.
    """
    print(f"Loading new data: {NEW_CASES_FILE}")
    try:
        df_new = pd.read_csv(NEW_CASES_FILE)
        
        # --- Clean and standardize the data ---
        # Convert year/week to a proper date (Monday of that week)
        # Use %G-%V-%u format (ISO Year, ISO Week, ISO Day=1 for Monday)
        year = df_new['fiscal_year'].str.split('-').str[0]
        df_new['week_start'] = pd.to_datetime(year + '-' + df_new['week'].astype(str) + '-1', format='%G-%V-%u')
        
        # Standardize names
        df_new['district'] = df_new['district'].str.title().str.strip()
        df_new['disease'] = df_new['disease'].astype(str).str.lower()
        
        # Keep only the columns we need
        df_new = df_new[['week_start', 'district', 'disease', 'cases']]
        
        # Remove any duplicates
        df_new = df_new.drop_duplicates(subset=['week_start', 'district'], keep='last')
        
        print(f"✅ Loaded {len(df_new)} rows of case data.")
        return df_new
        
    except Exception as e:
        print(f"❌ FATAL: Could not load or parse {NEW_CASES_FILE}. Error: {e}")
        return pd.DataFrame()


def backfill_recent_data():
    """
    1. Loads your recent case file.
    2. Fetches matching GEE data for that period.
    3. Merges them.
    4. Saves to the database.
    """
    print("🚀 Starting backfill process for recent data...")
    
    try:
        ee.Initialize(project='inlaid-woods-457305-c8')
    except Exception as e:
        print("⚠️ EE already initialized or failed:", e)

    # 1. Load your recent case data
    df_cases = load_recent_cases()
    if df_cases.empty:
        return

    # 2. Define the exact date range from your file
    start_date = df_cases['week_start'].min()
    end_date = df_cases['week_start'].max()
    
    # We need to fetch GEE data up to the *end* of that last week
    end_of_last_week = end_date + timedelta(days=6)
    
    print(f"🗓️ Fetching GEE data from {start_date.date()} to {end_of_last_week.date()}...")

    # 3. Load Geodata
    gdf = gpd.read_file("data/INDIA_DISTRICTS.geojson")
    gdf_ap = gdf[gdf["stname"].str.upper() == "ANDHRA PRADESH"]
    if gdf_ap.crs is None: gdf_ap = gdf_ap.set_crs(epsg=4326)
    elif gdf_ap.crs.to_epsg() != 4326: gdf_ap = gdf_ap.to_crs(epsg=4326)
    
    print(f"🌍 Loaded {len(gdf_ap)} districts.")

    # 4. Fetch all GEE data for this period
    df_gee = fetch_weekly_features(gdf_ap, start_date.strftime("%Y-%m-%d"), end_of_last_week.strftime("%Y-%m-%d"))
    
    if df_gee.empty:
        print("❌ FATAL: No GEE data was fetched. Check GEE connection.")
        return
        
    print(f"✅ Fetched {len(df_gee)} total rows from GEE.")

    # 5. Merge GEE data with your Case data
    df_gee['week_start'] = pd.to_datetime(df_gee['week_start'])
    
    df_final_history = pd.merge(
        df_gee,
        df_cases,
        on=['week_start', 'district'],
        how='left' # Keep all GEE data, add cases where they exist
    )
    
    # Fill any missing cases (if GEE returned a week your file missed) with 0
    df_final_history['cases'] = df_final_history['cases'].fillna(0)
    # Fill disease
    df_final_history['disease'] = df_final_history['disease'].fillna('dengue')
    
    print("✅ GEE data and case data merged.")

    # 6. Save to Database
    conn = None
    try:
        conn = db_connect()
        init_db_tables(conn) # Creates tables if they don't exist
        
        # Clear old data first
        print("Clearing 'weekly_features' table...")
        conn.execute(text("TRUNCATE TABLE weekly_features;"))
        
        # Save the new, recent history
        df_final_history.to_sql('weekly_features', con=conn, if_exists='append', index=False)
        
        conn.commit()
        print(f"✅🎉 Successfully saved {len(df_final_history)} rows of recent history to 'weekly_features'.")
        
    except Exception as e:
        print(f"❌ Database save failed: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()

# --- Run the script ---
if __name__ == "__main__":
    backfill_recent_data()