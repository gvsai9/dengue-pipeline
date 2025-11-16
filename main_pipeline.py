# main_pipeline.py
import geopandas as gpd
from datetime import datetime, timedelta
from gee_fetcher import fetch_weekly_features
from feature_engineering import engineer_features
from model_predictor import load_models, run_predictions
from db_handler import db_connect, fetch_past_data, save_to_db

def main():
    print("Starting Dengue Pipeline (MySQL)")

    # Load districts geojson (place under data/INDIA_DISTRICTS.geojson)
    gdf = gpd.read_file("data/INDIA_DISTRICTS.geojson")
    gdf_ap = gdf[gdf["stname"].str.upper() == "ANDHRA PRADESH"]

    # Compute this week's Monday-Sunday period
    today = datetime.today()
    week_start = (today - timedelta(days=today.weekday())).strftime("%Y-%m-%d")
    week_end = (today + timedelta(days=6 - today.weekday())).strftime("%Y-%m-%d")

    print(f"Fetching GEE features for {week_start} → {week_end}")
    df_new = fetch_weekly_features(gdf_ap, week_start, week_end)
    if df_new is None or df_new.empty:
        print("No features fetched. Exiting.")
        return

    conn = db_connect()
    df_past = fetch_past_data(conn)

    # Load models and encoder
    spark, fire, encoder = load_models()

    print("Engineering features...")
    df_ready = engineer_features(df_new, df_past, encoder)

    # Keep only latest week rows for prediction
    latest_week = df_ready['week_start'].max()
    df_latest = df_ready[df_ready['week_start'] == latest_week]

    print("Running predictions...")
    df_preds = run_predictions(df_latest, spark, fire)

    print("Saving to MySQL...")
    save_to_db(df_ready, df_preds, conn)

    conn.close()
    print("Pipeline finished successfully.")

if __name__ == '__main__':
    main()
