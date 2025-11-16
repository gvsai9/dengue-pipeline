# db_handler.py
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# --------------------------------------------------
# ✅ DATABASE CONNECTION (SQLAlchemy)
# --------------------------------------------------
# db_handler.py
import os # Add this import

# db_handler.py
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import os  # <-- ADD THIS IMPORT

# --------------------------------------------------
# ✅ DATABASE CONNECTION (SQLAlchemy)
# --------------------------------------------------
def db_connect():
    """
    Establishes a SQLAlchemy connection.
    Uses Environment Variables for server deployment,
    but falls back to local credentials for testing.
    """
    try:
        # --- NEW: Check for a single Render DB URL ---
        # Render and other hosts provide a single, complete URL
        render_db_url = os.environ.get("DATABASE_URL")
        
        if render_db_url:
            # --- Server Path ---
            print("Connecting via DATABASE_URL (Server Mode)...")
            # Render's URL will be for Postgres, so we update the driver
            # It will look like: postgresql://...
            # We replace 'postgresql' with 'postgresql+psycopg2' for SQLAlchemy
            if render_db_url.startswith("postgresql://"):
                render_db_url = render_db_url.replace("postgresql://", "postgresql+psycopg2://")
            
            engine = create_engine(render_db_url, pool_pre_ping=True)
            
        else:
            # --- Local Path (Fallback) ---
            print("Connecting via local credentials (Local Mode)...")
            DB_USER = os.environ.get("DB_USER", "root")
            DB_PASSWORD = os.environ.get("DB_PASSWORD", "mysqlVSLV4454")
            DB_HOST = os.environ.get("DB_HOST", "localhost")
            DB_NAME = os.environ.get("DB_NAME", "dengue_db")

            engine = create_engine(
                f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}",
                pool_pre_ping=True
            )

        conn = engine.connect()
        print("✅ Connected to Database via SQLAlchemy.")
        return conn

    except SQLAlchemyError as e:
        print(f"❌ Database connection failed: {e}")
        return None
    except Exception as e:
        print(f"❌ An unexpected error occurred in db_connect: {e}")
        return None

# ... (rest of your db_handler.py file is perfect) ...


# --------------------------------------------------
# ✅ FETCH PAST DATA
# --------------------------------------------------
def fetch_past_data(conn):
    """
    Fetches all historical weekly features.
    Returns a DataFrame. If table doesn't exist, returns an empty DataFrame.
    """
    if conn is None:
        print("⚠️ No active DB connection.")
        return pd.DataFrame()

    try:
        query = text("SELECT * FROM weekly_features ORDER BY week_start ASC;")
        df = pd.read_sql(query, conn)

        if 'week_start' in df.columns:
            df['week_start'] = pd.to_datetime(df['week_start'], errors='coerce')

        print(f"✅ Loaded {len(df)} historical rows from DB.")
        return df

    except SQLAlchemyError as e:
        print(f"⚠️ Could not fetch past data: {e}")
        return pd.DataFrame()


# --------------------------------------------------
# ✅ SAVE DATA TO DATABASE
# --------------------------------------------------
def save_to_db(df_features, df_predictions, conn):
    """
    Saves both feature and prediction results into the MySQL database.
    Automatically creates tables if they don’t exist and commits changes.
    """

    if conn is None:
        print("⚠️ No DB connection. Skipping save.")
        return

    try:
        # Save weekly features
        df_features.to_sql('weekly_features', con=conn, if_exists='append', index=False)
        print(f"✅ Saved {len(df_features)} rows to 'weekly_features'.")

        # Save predictions
        df_predictions.to_sql('predictions', con=conn, if_exists='append', index=False)
        print(f"✅ Saved {len(df_predictions)} rows to 'predictions'.")

        # ✅ Commit transaction explicitly
        conn.commit()
        print("💾 Changes committed to MySQL.")

    except Exception as e:
        print(f"⚠️ Database save failed: {e}")
        # Rollback on failure
        try:
            conn.rollback()
            print("🔁 Transaction rolled back.")
        except:
            pass


# --------------------------------------------------
# ✅ INITIALIZE TABLES (OPTIONAL)
# --------------------------------------------------
def init_db_tables(conn):
    if conn is None:
        print("⚠️ No DB connection.")
        return

    try:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS weekly_features (
            id INT AUTO_INCREMENT PRIMARY KEY,
            EVI_mean FLOAT,
            GREEN_mean FLOAT,
            LAI_mean FLOAT,
            LST_Day_mean FLOAT,
            NBR_max FLOAT,
            NBR_mean FLOAT,
            NBR_min FLOAT,
            NBR_stdDev FLOAT,
            NDVI_max FLOAT,
            NDVI_mean FLOAT,
            NDVI_min FLOAT,
            NDVI_stdDev FLOAT,
            NDWI_leaf_max FLOAT,
            NDWI_leaf_mean FLOAT,
            NDWI_leaf_min FLOAT,
            NDWI_leaf_stdDev FLOAT,
            NDWI_water_max FLOAT,
            NDWI_water_mean FLOAT,
            NDWI_water_min FLOAT,
            NDWI_water_stdDev FLOAT,
            NIR_mean FLOAT,
            RED_mean FLOAT,
            SWIR1_mean FLOAT,
            SWIR2_mean FLOAT,
            district VARCHAR(100),
            humidity_pct FLOAT,
            precip_mean FLOAT,
            precip_sum FLOAT,
            soil_moisture_mean FLOAT,
            tempC_mean FLOAT,
            water_count_max FLOAT,
            water_count_mean FLOAT,
            water_count_min FLOAT,
            week_end DATE,
            week_start DATE,
            disease VARCHAR(50),
                          cases INT DEFAULT 0
        
            
        );
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            district VARCHAR(100),
            disease VARCHAR(50),
            week_start DATE,
            week_end DATE,
            outbreak_probability FLOAT,
            predicted_cases_if_outbreak FLOAT,
            final_predicted_cases FLOAT,
            outbreak_flag INT
        );
        """))

        print("✅ Verified: MySQL tables 'weekly_features' and 'predictions' are ready.")


        print("✅ Verified: MySQL tables 'weekly_features' and 'predictions' are ready.")

    except SQLAlchemyError as e:
        print(f"⚠️ Table initialization failed: {e}")
