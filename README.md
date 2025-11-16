Dengue Weekly Pipeline (MySQL version)
=====================================

Structure
---------
- gee_fetcher.py         : Fetch weekly features from Google Earth Engine (returns pandas DataFrame)
- feature_engineering.py : Create lags, rolling averages, and meta-features
- model_predictor.py     : Load models and run predictions
- db_handler.py          : MySQL save & fetch helpers (uses dotenv for credentials)
- main_pipeline.py       : Orchestrator script to run end-to-end
- models/                : Put your spark_model.pkl, fire_model.pkl, district_label_encoder.pkl here
- data/                  : Put INDIA_DISTRICTS.geojson here
- config/.env.example    : Example environment variables

Before running
--------------
1. Install requirements:
   pip install -r requirements.txt

2. Create MySQL database and tables:
   - Create a database (e.g., dengue_data)
   - Create `weekly_features` and `predictions` tables matching your schema needs.

3. Create a .env file at config/.env with:
   DB_HOST=localhost
   DB_USER=root
   DB_PASSWORD=your_password
   DB_NAME=dengue_data

4. Place models into models/ and geojson into data/

Run
---
python main_pipeline.py
