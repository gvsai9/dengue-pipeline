# Dockerfile

# 1. Start with a stable Python 3.11 image
FROM python:3.11-slim-bookworm

# Set a working directory inside the container
WORKDIR /app

# 2. Install system-level dependencies
# This is the CRITICAL part for GeoPandas (gdal) and LightGBM (libgomp)
RUN apt-get update && apt-get install -y \
    build-essential \
    libgdal-dev \
    gdal-bin \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 3. Copy your requirements file and install Python libraries
# This caches them, so it's faster on future builds
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy your *entire* project into the container
# This includes server.py, models, GEE key, etc.
COPY . .

# 5. Set up the server command
# Install Gunicorn (production server)
RUN pip install gunicorn

# Expose the port Render expects (8080)
EXPOSE 8080

# The command to run your app
# It runs 'gunicorn', points it to your 'server.py' file,
# and the 'app' variable inside it.
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "120", "server:app"]