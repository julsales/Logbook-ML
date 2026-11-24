# Imagem da API de inferência. O compose monta o repositório no mesmo caminho
# absoluto (como os outros serviços), então o banco do MLflow e o código valem aqui.
FROM python:3.12-slim-bookworm
COPY src/mlflow/requirements.txt /tmp/mlflow-requirements.txt
COPY api/requirements.txt /tmp/api-requirements.txt
RUN pip install --no-cache-dir -r /tmp/mlflow-requirements.txt -r /tmp/api-requirements.txt
