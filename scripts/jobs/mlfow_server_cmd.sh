uv run mlflow server \
  --backend-store-uri sqlite:///runs/mlflow/mlflow.db \
  --default-artifact-root "$PWD/mlartifacts" \
  --host 127.0.0.1 --port 5000 \
  --allowed-hosts "marbec-gpu.ird.fr,127.0.0.1:*,localhost:*" \
  --cors-allowed-origins "https://marbec-gpu.ird.fr"
