# Imagem de treino da trilha de ML: Python com scikit-learn, MLflow e Jupyter.
# É usada pelos serviços "treino", "testes", "mlflow" e "avaliacao-socratica" do docker-compose.yml.
# Build a partir da raiz do repositório (o compose já faz isso).
FROM python:3.12-slim-bookworm
COPY src/mlflow/requirements.txt /tmp/requirements.txt
COPY api/requirements.txt /tmp/api-requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/api-requirements.txt
