# Self-Healing Fleet (Chirayu): API, dashboard and pipeline in one CPU image.
#   docker build -t chirayu-fleet .
#   docker run --rm -v "$PWD/data:/data" chirayu-fleet python run_all.py --data /data/CMAPSSData.zip
#   docker run --rm -p 8000:8000 chirayu-fleet                     # maintenance API (after a pipeline run)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU build of PyTorch (the CNN-GRU trains on CPU automatically; the results were produced with the same version)
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

COPY . .
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
