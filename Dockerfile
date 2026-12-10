FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY run_pipeline.py dashboard.py ./
COPY reports/best_strategy.json reports/best_strategy.json

# Data and models live on mounted volumes, never inside the image.
VOLUME ["/app/data", "/app/models"]

# Default: the daily update (download new NSE files, rebuild, print the next session's trades).
#   docker build -t nse-swing .
#   docker run --rm -v $PWD/data:/app/data -v $PWD/models:/app/models nse-swing
# Dashboard:
#   docker run --rm -p 8501:8501 -v $PWD/data:/app/data -v $PWD/reports:/app/reports nse-swing \
#       streamlit run dashboard.py --server.address 0.0.0.0
CMD ["python", "run_pipeline.py"]
