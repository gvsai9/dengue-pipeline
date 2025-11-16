# gee_fetcher.py
import ee
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
import traceback
import time
import os # <-- Add this import

# --------------------------------------------------------------------------
# Initialize Earth Engine (SERVER-SAFE)
# --------------------------------------------------------------------------
PROJECT_ID = "inlaid-woods-457305-c8" # Your GEE Project
SERVICE_ACCOUNT_FILE = "gee_service_account.json"

try:
    if os.path.exists(SERVICE_ACCOUNT_FILE):
        # --- This is the SERVER path ---
        # It found the JSON key file
        creds = ee.ServiceAccountCredentials(PROJECT_ID, SERVICE_ACCOUNT_FILE)
        ee.Initialize(creds, project=PROJECT_ID)
        print("✅ GEE initialized with Service Account (Server Mode).")
    else:
        # --- This is the LOCAL path ---
        # It did not find the key file, so it uses your personal login
        ee.Initialize(project=PROJECT_ID)
        print("✅ GEE initialized (Local Mode).")
except Exception as e:
    print(f"❌ GEE Initialization Failed: {e}")
    # On a server, you might want to raise the exception
    # to stop the app from starting in a broken state.
    # raise e

# --------------------------------------------------------------------------
# compute_weekly_stats  (matches your training dataset exactly)
# --------------------------------------------------------------------------
def compute_weekly_stats(feature, start, end):
    """
    Safe compute_weekly_stats: returns an ee.Feature with the same fields you expect,
    but handles empty collections and avoids 'Image.subtract' / rename errors.
    """
    geom = feature.geometry()
    start_ee = ee.Date(start)
    end_ee = ee.Date(end)
    MAX_PIXELS = float(1e13)

    # -------------------------
    # 1. Optical (S2 + L8) - safe merge with default image (5 bands)
    # -------------------------
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom).filterDate(start_ee, end_ee)
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(geom).filterDate(start_ee, end_ee)

    def safe_merge(c1, c2):
        both_empty = c1.size().eq(0).And(c2.size().eq(0))
        # Create default with 5 named bands
        default_img = (
            ee.Image.constant(-999).rename("RED")
            .addBands(ee.Image.constant(-999).rename("GREEN"))
            .addBands(ee.Image.constant(-999).rename("NIR"))
            .addBands(ee.Image.constant(-999).rename("SWIR1"))
            .addBands(ee.Image.constant(-999).rename("SWIR2"))
        )
        return ee.ImageCollection(
            ee.Algorithms.If(
                both_empty,
                ee.ImageCollection([default_img]),
                c1.select(["B4","B3","B8","B11","B12"], ["RED","GREEN","NIR","SWIR1","SWIR2"])
                  .merge(c2.select(["SR_B4","SR_B3","SR_B5","SR_B6","SR_B7"], ["RED","GREEN","NIR","SWIR1","SWIR2"]))
            )
        )

    merged = safe_merge(s2, l8)

    def add_indices(img):
        ndvi = img.normalizedDifference(["NIR","RED"]).rename("NDVI")
        ndwi_leaf = img.normalizedDifference(["NIR","SWIR1"]).rename("NDWI_leaf")
        ndwi_water = img.normalizedDifference(["GREEN","NIR"]).rename("NDWI_water")
        nbr = img.normalizedDifference(["NIR","SWIR2"]).rename("NBR")
        evi = img.expression(
            '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
            {'NIR': img.select('NIR'), 'RED': img.select('RED'), 'BLUE': img.select('GREEN')}
        ).rename("EVI")
        return img.addBands([ndvi, ndwi_leaf, ndwi_water, nbr, evi])

    images_with_indices = merged.map(add_indices)
    weekly_mean_img = images_with_indices.mean()

    reducers = ee.Reducer.mean().combine(ee.Reducer.minMax(), "", True).combine(ee.Reducer.stdDev(), "", True)
    stats_optical = weekly_mean_img.reduceRegion(reducer=reducers, geometry=geom, scale=30, maxPixels=MAX_PIXELS)

    # -------------------------
    # 2. SAR (Sentinel-1) safe mean
    # -------------------------
    s1 = ee.ImageCollection("COPERNICUS/S1_GRD") \
        .filterBounds(geom).filterDate(start_ee, end_ee) \
        .filter(ee.Filter.eq("instrumentMode", "IW")) \
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")) \
        .select("VV")

    def safe_mean_image(col, band_name="water_count", threshold=-17):
        empty = col.size().eq(0)
        true_img = col.map(lambda img: img.lt(threshold).rename(band_name)).mean()
        default_img = ee.Image.constant(-999).rename(band_name)
        return ee.Image(ee.Algorithms.If(empty, default_img, true_img))

    stats_sar = safe_mean_image(s1, "water_count").reduceRegion(
        reducer=ee.Reducer.mean().combine(ee.Reducer.minMax(), "", True),
        geometry=geom, scale=30, maxPixels=MAX_PIXELS
    )

    # -------------------------
    # 3. CHIRPS (precip mean + sum) with safe default (two bands)
    # -------------------------
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterBounds(geom).filterDate(start_ee, end_ee)
    chirps_empty = chirps.size().eq(0)
    default_precip = (
        ee.Image.constant(-999).rename("precip_mean")
        .addBands(ee.Image.constant(-999).rename("precip_sum"))
    )
    chirps_real = chirps.mean().rename("precip_mean").addBands(chirps.sum().rename("precip_sum"))
    chirps_img = ee.Image(ee.Algorithms.If(chirps_empty, default_precip, chirps_real))
    stats_precip = chirps_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=5000, maxPixels=MAX_PIXELS)

    # -------------------------
    # 4. ERA5 temperature + dew + humidity (safe)
    # -------------------------
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterBounds(geom).filterDate(start_ee, end_ee)
    era5_empty = era5.size().eq(0)
    default_temp = ee.Image.constant(-999).rename("tempC_mean")
    default_dew = ee.Image.constant(-999).rename("dewC_mean")

    temp_real = era5.select("temperature_2m").mean().subtract(273.15).rename("tempC_mean")
    dew_real = era5.select("dewpoint_temperature_2m").mean().subtract(273.15).rename("dewC_mean")

    temp_img = ee.Image(ee.Algorithms.If(era5_empty, default_temp, temp_real))
    dew_img = ee.Image(ee.Algorithms.If(era5_empty, default_dew, dew_real))

    # humidity: compute from temp_img and dew_img (both guaranteed to be images with bands)
    humidity_img = temp_img.expression(
        "100 * (exp((17.625 * dew) / (243.04 + dew)) / exp((17.625 * temp) / (243.04 + temp)))",
        {"temp": temp_img.select("tempC_mean"), "dew": dew_img.select("dewC_mean")}
    ).rename("humidity_pct")

    stats_era = temp_img.addBands(humidity_img).reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=11000, maxPixels=MAX_PIXELS)

    # -------------------------
    # 5. MODIS LAI + LST safe
    # -------------------------
    lai = ee.ImageCollection("MODIS/061/MOD15A2H").filterBounds(geom).filterDate(start_ee, end_ee).select("Lai_500m")
    lai_img = ee.Image(ee.Algorithms.If(lai.size().eq(0), ee.Image.constant(-999).rename("Lai_500m"), lai.mean()))
    stats_lai = lai_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=500, maxPixels=MAX_PIXELS)

    lst = ee.ImageCollection("MODIS/061/MOD11A2").filterBounds(geom).filterDate(start_ee, end_ee).select("LST_Day_1km")
    lst_img = ee.Image(
        ee.Algorithms.If(
            lst.size().eq(0),
            ee.Image.constant(-999).rename("LST_Day_1km"),
            lst.mean().multiply(0.02).subtract(273.15).rename("LST_Day_1km")
        )
    )
    stats_lst = lst_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=1000, maxPixels=MAX_PIXELS)

    # -------------------------
    # 6. SMAP (soil moisture) safe (use v008 or your preferred)
    # -------------------------
    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008").filterBounds(geom).filterDate(start_ee, end_ee).select("sm_surface")
    smap_img = ee.Image(ee.Algorithms.If(smap.size().eq(0), ee.Image.constant(-999).rename("ssm"), smap.mean()))
    stats_smap = smap_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=10000, maxPixels=MAX_PIXELS)

    # -------------------------
    # safe_get helper returning -999 if key missing
    # -------------------------
    def safe_get(d, key):
        return ee.Algorithms.If(d.contains(key), d.get(key), -999)

    # -------------------------
    # Final feature with fields matching training data
    # -------------------------
    return ee.Feature(geom, {
        "district": feature.get("district"),
        "week_start": start_ee.format("YYYY-MM-dd"),
        "week_end": end_ee.format("YYYY-MM-dd"),

        # Optical
        "NDVI_mean": safe_get(stats_optical, "NDVI_mean"),
        "NDVI_min": safe_get(stats_optical, "NDVI_min"),
        "NDVI_max": safe_get(stats_optical, "NDVI_max"),
        "NDVI_stdDev": safe_get(stats_optical, "NDVI_stdDev"),

        "NDWI_leaf_mean": safe_get(stats_optical, "NDWI_leaf_mean"),
        "NDWI_leaf_min": safe_get(stats_optical, "NDWI_leaf_min"),
        "NDWI_leaf_max": safe_get(stats_optical, "NDWI_leaf_max"),
        "NDWI_leaf_stdDev": safe_get(stats_optical, "NDWI_leaf_stdDev"),

        "NDWI_water_mean": safe_get(stats_optical, "NDWI_water_mean"),
        "NDWI_water_min": safe_get(stats_optical, "NDWI_water_min"),
        "NDWI_water_max": safe_get(stats_optical, "NDWI_water_max"),
        "NDWI_water_stdDev": safe_get(stats_optical, "NDWI_water_stdDev"),

        "NBR_mean": safe_get(stats_optical, "NBR_mean"),
        "NBR_min": safe_get(stats_optical, "NBR_min"),
        "NBR_max": safe_get(stats_optical, "NBR_max"),
        "NBR_stdDev": safe_get(stats_optical, "NBR_stdDev"),

        "EVI_mean": safe_get(stats_optical, "EVI_mean"),
        "RED_mean": safe_get(stats_optical, "RED_mean"),
        "GREEN_mean": safe_get(stats_optical, "GREEN_mean"),
        "NIR_mean": safe_get(stats_optical, "NIR_mean"),
        "SWIR1_mean": safe_get(stats_optical, "SWIR1_mean"),
        "SWIR2_mean": safe_get(stats_optical, "SWIR2_mean"),

        # SAR
        "water_count_mean": safe_get(stats_sar, "water_count_mean"),
        "water_count_min": safe_get(stats_sar, "water_count_min"),
        "water_count_max": safe_get(stats_sar, "water_count_max"),

        # Weather
        "precip_sum": safe_get(stats_precip, "precip_sum"),
        "precip_mean": safe_get(stats_precip, "precip_mean"),
        "tempC_mean": safe_get(stats_era, "tempC_mean"),
        "humidity_pct": safe_get(stats_era, "humidity_pct"),

        # MODIS
        "LAI_mean": safe_get(stats_lai, "Lai_500m"),
        "LST_Day_mean": safe_get(stats_lst, "LST_Day_1km"),

        # SMAP / soil moisture
        "soil_moisture_mean": safe_get(stats_smap, "ssm")
    })

# --------------------------------------------------------------------------
# fetch_weekly_features_optimized
# --------------------------------------------------------------------------
def fetch_weekly_features_optimized(gdf, start_date, end_date, batch_size=5, max_retries=1):
    """Batch fetch all districts with retry logic."""
    feats = []
    for _, r in gdf.iterrows():
        geom = r.geometry.__geo_interface__
        name = r.get("dtname") or r.get("district") or r.get("DTNAME") or "unknown"
        feats.append(ee.Feature(ee.Geometry(geom), {"district": name}))

    if not feats:
        print("No features found.")
        return pd.DataFrame()

    start_ee, end_ee = ee.Date(start_date), ee.Date(end_date)
    results = []

    print(f"Fetching {len(feats)} districts in batches of {batch_size}...")
    for i in range(0, len(feats), batch_size):
        batch = feats[i:i+batch_size]
        print(f"\n🔹 Processing batch {i//batch_size+1}/{(len(feats)//batch_size)+1} ({len(batch)} districts)...")
        fc = ee.FeatureCollection(batch).map(lambda f: compute_weekly_stats(f, start_ee, end_ee))
        for attempt in range(max_retries+1):
            try:
                info = fc.getInfo()
                props = [f["properties"] for f in info["features"]]
                dfb = pd.DataFrame(props)
                results.append(dfb)
                print(f"✅ Batch {i//batch_size+1} fetched ({len(dfb)} rows).")
                break
            except Exception as e:
                print(f"⚠️ Batch {i//batch_size+1} failed: {e}")
                time.sleep(3)

    if not results:
        print("❌ No data fetched.")
        return pd.DataFrame()

    df = pd.concat(results, ignore_index=True)
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df["week_end"] = pd.to_datetime(df["week_end"], errors="coerce")
    if "district" in df.columns:
        df["district"] = df["district"].str.lower().str.strip() 
    print(f"\n✅ Done. Total rows fetched: {len(df)}")
    return df

# --------------------------------------------------------------------------
# Test-run
# --------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        gdf = gpd.read_file("data/INDIA_DISTRICTS.geojson")
        gdf_ap = gdf[gdf["stname"].str.upper() == "ANDHRA PRADESH"].copy()
        if gdf_ap.empty:
            raise FileNotFoundError("No Andhra Pradesh districts found.")

        if gdf_ap.crs is None:
            print("Warning: CRS is None, assuming EPSG:4326.")
            gdf_ap = gdf_ap.set_crs(epsg=4326)
        elif gdf_ap.crs.to_epsg() != 4326:
            gdf_ap = gdf_ap.to_crs(epsg=4326)

        print(f"Loaded {len(gdf_ap)} AP districts (EPSG:4326).")
        today = datetime.utcnow().date()
        last_mon = today - timedelta(days=today.weekday()+7)
        ws, we = last_mon.strftime("%Y-%m-%d"), (last_mon+timedelta(days=6)).strftime("%Y-%m-%d")
        print(f"Fetching week: {ws} → {we}")

        df_new = fetch_weekly_features_optimized(gdf_ap, ws, we)
        print(df_new.head())

    except Exception as e:
        print("Fatal error:", e)
        traceback.print_exc()
