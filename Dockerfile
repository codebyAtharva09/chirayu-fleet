# Self-Healing Fleet (Chirayu): API, dashboard and pipeline in one CPU image.
#   docker build -t chirayu-fleet .
#   docker run -p 8000:8000 chirayu-fleet sh -c "python run_all.py --data data/CMAPSSData.zip --skip-tests && uvicorn api:app --host 0.0.0.0 --port 8000"
#       (pipeline, then the maintenance API, in one container; the image carries the NASA zip)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU build of PyTorch, the same version as requirements.txt (the CNN-GRU trains on CPU automatically)
RUN pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

COPY . .
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
