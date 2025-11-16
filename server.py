# server.py (FOR 2-WEEK FORECAST)
from flask import Flask, jsonify, request
import pandas as pd
from db_handler import db_connect, fetch_past_data, save_to_db, init_db_tables
from model_predictor import load_models, run_predictions
from feature_engineering import engineer_features
from gee_fetcher import fetch_weekly_features_optimized as fetch_weekly_features
import geopandas as gpd
from datetime import datetime, timedelta

app = Flask(__name__)

# --------------------------
# Load models and setup
# --------------------------
spark, fire, FEATURES = load_models()


# --------------------------
# Endpoints
# --------------------------

@app.route('/')
def home():
    return jsonify({
        "message": "🔥 Dengue Outbreak Prediction API (Flask + MySQL)",
        "endpoints": ["/predict-latest", "/results", "/district/<district>", "/health"]
    })

@app.route('/health')
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})

@app.route('/predict-latest', methods=['POST'])
def predict_latest():
    try:
        conn = db_connect()
        init_db_tables(conn)
        print("Connected to DB")

        

        gdf = gpd.read_file("data/INDIA_DISTRICTS.geojson")
        gdf_ap = gdf[gdf["stname"].str.upper() == "ANDHRA PRADESH"]

        if gdf_ap.crs is None:
            gdf_ap = gdf_ap.set_crs(epsg=4326)
        elif gdf_ap.crs.to_epsg() != 4326:
            gdf_ap = gdf_ap.to_crs(epsg=4326)

        today = datetime.today()
        this_mon = today - timedelta(days=today.weekday())
        last_mon = this_mon - timedelta(days=7)

        # This is the week of GEE data we are fetching
        week_start_data = last_mon
        week_end_data = this_mon - timedelta(days=1) # Last Sunday
        
        print(f"📅 Fetching GEE data for: {week_start_data.strftime('%Y-%m-%d')} → {week_end_data.strftime('%Y-%m-%d')}")

        # --- NEW DEBUG PRINTS ---
        print("STEP 1 → Fetching GEE data...")
        df_new = fetch_weekly_features(gdf_ap, week_start_data.strftime("%Y-%m-%d"), week_end_data.strftime("%Y-%m-%d"))
        df_new['cases'] = 0 # This is a placeholder for feature engineering
        df_new['disease'] = request.json.get('disease', 'dengue').lower()
        print("STEP 1 ✅ Done. Rows:", len(df_new))

        print("STEP 2 → Fetching past data from DB...")
        df_past = fetch_past_data(conn)
        print("STEP 2 ✅ Rows:", len(df_past))

        print("STEP 3 → Engineering features...")
        # This now creates _lag2, _lag3, _lag4, etc.
        df_ready = engineer_features(df_new, df_past)
        print("STEP 3 ✅ Done. Shape:", df_ready.shape)

        print("STEP 4 → Filtering latest week...")
        df_latest = df_ready[df_ready["week_start"] == df_ready["week_start"].max()]
        print("STEP 4 ✅ Latest week rows:", len(df_latest))
        
        print("STEP 5 → Running predictions...")
        # The model now predicts 2 weeks *ahead* of the data it's given
        df_preds = run_predictions(df_latest, spark, fire, FEATURES=FEATURES)
        print("STEP 5 ✅ Predictions done. Rows:", len(df_preds))

        # ---------------------------------------
        # ✅ NEW: SHIFT PREDICTION DATES
        # ---------------------------------------
        # The model was given data for 'week_start_data' (last week).
        # It predicts 2 weeks ahead of that.
        FORECAST_WEEKS = 2
        
        # Calculate the actual future week the prediction is for
        predicted_week_start = week_start_data + timedelta(weeks=FORECAST_WEEKS)
        predicted_week_end = predicted_week_start + timedelta(days=6)
        
        # Update the DataFrame before saving
        df_preds['week_start'] = predicted_week_start
        df_preds['week_end'] = predicted_week_end
        df_preds['disease'] = df_new['disease'].iloc[0]
        
        print(f"✅ Prediction dates shifted. Forecast is for: {predicted_week_start.strftime('%Y-%m-%d')}")

        print("STEP 6 → Saving to DB...")
        
        pred_cols = [
            'district', 'disease', 'week_start', 'week_end',
            'outbreak_probability', 'predicted_cases_if_outbreak',
            'final_predicted_cases', 'outbreak_flag'
        ]
        df_preds_filtered = df_preds[[c for c in pred_cols if c in df_preds.columns]].copy()

        # We only save the NEW features (df_new) and the FUTURE predictions (df_preds_filtered)
        save_to_db(df_new, df_preds_filtered, conn)

        conn.close()
        print("STEP 6 ✅ Saved to DB")

        return jsonify({
            "message": "✅ 2-week-ahead forecast completed and saved.",
            "rows_predicted": len(df_preds),
            "forecast_for_week": predicted_week_start.strftime("%Y-%m-%d")
        })

    except Exception as e:
        import traceback
        print("❌ SERVER ERROR in /predict-latest:")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ... (The /results and /district endpoints are the same) ...
@app.route('/results', methods=['GET'])
def get_results():
    """
    Returns latest prediction results for all districts.
    """
    try:
        conn = db_connect()
        query = """
            SELECT disease,district, week_start, outbreak_probability, 
                   predicted_cases_if_outbreak, final_predicted_cases, outbreak_flag
            FROM predictions
            WHERE week_start = (SELECT MAX(week_start) FROM predictions)
            ORDER BY outbreak_probability DESC;
        """
        df = pd.read_sql(query, conn)
        conn.close()
        return jsonify(df.to_dict(orient='records'))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/district/<district_name>', methods=['GET'])
def get_district(district_name):
    """
    Get prediction results for a specific district.
    """
    try:
        conn = db_connect()
        query = f"""
            SELECT * FROM predictions
            WHERE LOWER(district) = LOWER('{district_name}')
            ORDER BY week_start DESC LIMIT 1;
        """
        df = pd.read_sql(query, conn)
        conn.close()
        if df.empty:
            return jsonify({"message": "No data for this district"}), 404
        return jsonify(df.to_dict(orient='records')[0])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)