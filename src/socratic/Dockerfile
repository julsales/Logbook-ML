# Imagem do treino do modelo socrático (QLoRA no Qwen3-1.7B). Precisa de GPU
# NVIDIA e do NVIDIA Container Toolkit no host. Usada pelo serviço
# "treino-socratico" do docker-compose.yml (perfil gpu).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl cmake build-essential \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory '*'
COPY src/socratic/requirements.txt /tmp/socratic.txt
COPY src/mlflow/requirements.txt /tmp/mlflow.txt
RUN pip install --no-cache-dir -r /tmp/socratic.txt -r /tmp/mlflow.txt
