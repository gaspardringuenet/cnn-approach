MLFLOW_ALLOW_FILE_STORE=true uv run mlflow server \
  --backend-store-uri runs/mlflow --host 127.0.0.1 --port 5000 \
  --allowed-hosts "marbec-gpu.ird.fr,127.0.0.1:*,localhost:*" \
  --cors-allowed-origins "https://marbec-gpu.ird.fr"
