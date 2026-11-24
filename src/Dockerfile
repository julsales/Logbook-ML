# Imagem de treino da trilha de ML: Python com scikit-learn, MLflow e Jupyter.
# É usada pelos serviços "treino", "testes", "mlflow" e "avaliacao-socratica" do docker-compose.yml.
# Build a partir da raiz do repositório (o compose já faz isso).
FROM python:3.12-slim-bookworm
# O LightGBM precisa da libgomp (OpenMP), que a imagem slim nao traz.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY src/mlflow/requirements.txt /tmp/requirements.txt
COPY api/requirements.txt /tmp/api-requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/api-requirements.txt
