FROM python:3.12-slim

WORKDIR /app

COPY requirements-docker.txt .

RUN pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements-docker.txt


COPY app.py .
COPY model_pipeline.py .
COPY models/ ./models/
COPY mlruns/ ./mlruns/
COPY mlflow.db .

ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
