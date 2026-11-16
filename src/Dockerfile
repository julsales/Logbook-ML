# Imagem de treino da trilha de ML: a linha de comando logbook-ml (Go) e o
# Python do MLflow. É usada pelos serviços "treino" e "mlflow" do docker-compose.yml.
# Build a partir da raiz do repositório (o compose já faz isso).

# 1. Compila o logbook-ml junto com os pacotes do app (submódulo logbook/), do
#    mesmo jeito que src/logbook-ml/build.sh, e roda os testes dele.
FROM golang:1.26-bookworm AS cli
WORKDIR /build
COPY logbook/go.mod logbook/go.sum ./
COPY logbook/internal ./internal
COPY logbook/migrations ./migrations
COPY src/logbook-ml/*.go ./cmd/logbook-ml/
COPY docs/rag ./docs/rag
RUN --mount=type=cache,target=/root/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    go test ./cmd/logbook-ml && go build -o /out/logbook-ml ./cmd/logbook-ml

# 2. Ambiente de execução: Python com MLflow e Jupyter, mais o binário.
FROM python:3.12-slim-bookworm
COPY src/mlflow/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=cli /out/logbook-ml /usr/local/bin/logbook-ml
ENV LOGBOOK_ML=/usr/local/bin/logbook-ml
CMD ["logbook-ml"]
