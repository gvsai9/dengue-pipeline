# feature_engineering.py (FOR 2-WEEK FORECAST)
import pandas as pd
import numpy as np

# ✅ CHANGED: We can only use data from 2 weeks ago or older
FEATURES_TO_LAG = [
    'precip_mean','precip_sum','NDVI_mean','EVI_mean','LAI_mean',
    'LST_Day_mean','tempC_mean','temperature_c','humidity_pct',
    'NDWI_leaf_mean','NDWI_water_mean','water_count_mean',
    'soil_moisture_mean','cases'
]

def engineer_features(df_new, df_past):
    """
    Clean df_new only, merge with df_past, then compute lag/rolling.
    """
    # ---------------------------------------
    # 1. CLEAN df_new ONLY
    # ---------------------------------------
    df_new = df_new.copy()
    df_new.replace(-999, np.nan, inplace=True)

    numeric_cols = df_new.select_dtypes(include=[np.number]).columns
    df_new[numeric_cols] = (
        df_new.groupby('district')[numeric_cols]
        .apply(lambda g: g.interpolate(limit_direction='both'))
        .reset_index(level=0, drop=True)
    )
    df_new[numeric_cols] = df_new[numeric_cols].fillna(0)

    # ---------------------------------------
    # 2. MERGE df_past + cleaned df_new
    # ---------------------------------------
    if df_past is None or df_past.empty:
        df_all = df_new.copy()
    else:
        if 'disease' in df_past.columns:
             df_past['disease'] = df_past['disease'].astype(str)
        df_all = pd.concat([df_past, df_new], ignore_index=True, sort=False)

    df_all = df_all.drop_duplicates(subset=['district', 'week_start'], keep='last')

    # ---------------------------------------
    # 3. FIX df_all before lag generation
    # ---------------------------------------
    df_all['week_start'] = pd.to_datetime(df_all['week_start'])
    df_all.sort_values(['district', 'week_start'], inplace=True)
    df_all.reset_index(drop=True, inplace=True)

    df_all.replace(-999, np.nan, inplace=True)
    
    numeric_cols = df_all.select_dtypes(include=[np.number]).columns
    df_all[numeric_cols] = df_all[numeric_cols].fillna(0)


    for col in FEATURES_TO_LAG:
        if col not in df_all.columns:
            df_all[col] = 0.0

    # ---------------------------------------
    # 4. LAG + ROLLING FEATURES (FOR 2-WEEK FORECAST)
    # ---------------------------------------
    for col in FEATURES_TO_LAG:
        grp = df_all.groupby('district')[col]

        # ✅ CHANGED: Lags now start at 2
        for lag in [2, 3, 4]: 
            df_all[f'{col}_lag{lag}'] = grp.shift(lag)

        # ✅ CHANGED: Rolling window must also be in the past
        # This looks at a 4-week window that *ended* 2 weeks ago
        df_all[f'{col}_roll4_mean_lag2'] = grp.shift(2).rolling(4, min_periods=1).mean().reset_index(level=0, drop=True)
        df_all[f'{col}_roll4_std_lag2'] = grp.shift(2).rolling(4, min_periods=1).std().reset_index(level=0, drop=True)

    lag_roll_cols = [c for c in df_all.columns if ('_lag' in c) or ('_roll4' in c)]
    df_all[lag_roll_cols] = df_all[lag_roll_cols].fillna(0)

    # ---------------------------------------
    # 5. META FEATURES & FINAL DTYPES
    # ---------------------------------------
    df_all['district_avg_temp'] = df_all.groupby('district')['tempC_mean'].transform('mean').fillna(0)
    df_all['district_avg_cases'] = df_all.groupby('district')['cases'].transform('mean').fillna(0)
    
    df_all['district'] = df_all['district'].astype('category')
    df_all['disease'] = df_all['disease'].astype(str).str.lower().astype('category')

    for col in ['month', 'day_of_week', 'week_of_year', 'calendar_year', 'week']:
        if col in df_all.columns:
            df_all.drop(columns=[col], inplace=True)

    return df_all