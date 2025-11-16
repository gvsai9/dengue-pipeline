# model_predictor.py (FINAL-FINAL CORRECTED)

import joblib
import numpy as np
import pandas as pd
import os
import re  # <--- IMPORT 're'

# ---------------------------
# ✅ ADD THIS FUNCTION
# ---------------------------
# model_predictor.py

# ---------------------------
# ✅ ADD THIS FUNCTION
# ---------------------------
def sanitize_names(series):
    """Matches the sanitize_names function from training.py"""
    # ✅ FIX: ADD .str.lower() HERE
    series = series.astype(str).str.lower()
    series = series.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
    series = series.str.replace('__+', '_', regex=True)
    series = series.str.strip('_')
    return series

# ... (rest of the file) ...

# ---------------------------
# Load Models
# ---------------------------
def load_models(
    spark_path='models/spark_model.joblib',
    fire_path='models/fire_model.joblib',
    feature_path='models/feature_list.joblib'
):
    spark = joblib.load(spark_path)
    fire = joblib.load(fire_path)
    
    if os.path.exists(feature_path):
        FEATURES = joblib.load(feature_path)
    else:
        FEATURES = None
        print("⚠️ feature_list.joblib not found — alignment may fail.")

    return spark, fire, FEATURES

def align_features(*args):
    # This function is not needed
    pass

def run_predictions(df, spark, fire, FEATURES=None):
    """
    Runs both Spark (classifier) and Fire (regressor) models to get predictions.
    """
    
    # 1. Exclude non-feature columns
    exclude = {'week_start', 'week_end', 'cases'}
    X = df.drop(columns=[c for c in df.columns if c in exclude], errors='ignore')

    # 2. ✅ SANITIZE COLUMNS TO MATCH TRAINING
    # This turns 'EVI_mean' -> 'evi_mean', 'district' -> 'district'
    X.columns = sanitize_names(X.columns.to_series())

    if FEATURES is None:
        print("⚠️ No FEATURES list provided. Model may fail.")
        return pd.DataFrame()

    # 3. Align to the FEATURES list (which is now all lowercase)
    X = X.reindex(columns=FEATURES, fill_value=np.nan)

    # 4. Fill only numeric columns (leaves categories alone)
    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].fillna(0)
    
    # --- DEBUG: Check your final dtypes ---
    print("--- Final dtypes for prediction: ---")
    print(X[['district', 'disease']].dtypes) # Should be 'category', 'category'

    # 5. Run model predictions
    try:
        probs = spark.predict_proba(X)[:, 1]
        log_mag = fire.predict(X)
        mags = np.expm1(log_mag)

        df_out = df.copy()
        # Sanitize df_out columns too, for safety before adding new ones
        df_out.columns = sanitize_names(df_out.columns.to_series())
        
        df_out["outbreak_probability"] = probs
        df_out["predicted_cases_if_outbreak"] = mags
        df_out["final_predicted_cases"] = probs * mags
        df_out["outbreak_flag"] = (probs > 0.5).astype(int)
        return df_out
        
    except ValueError as e:
        print("--- ERROR: Dtypes Mismatch ---")
        print("Model expected categories, but got this:")
        print(X.info())
        print(f"Error: {e}")
        raise e