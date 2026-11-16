# Imagem de treino da trilha de ML: a linha de comando logbook-ml (Go) e o
# Python do MLflow. É usada pelos serviços "treino" e "mlflow" do docker-compose.yml.
# Build a partir da raiz do repositório (o compose já faz isso).

# 1. Testa o módulo de ML (src/ml) e compila o logbook-ml junto com os pacotes
#    do app (submódulo logbook/), do mesmo jeito que src/logbook-ml/build.sh.
FROM golang:1.26-bookworm AS cli
ENV GOFLAGS=-mod=mod
WORKDIR /ml
COPY go.mod go.sum ./
COPY src/ml ./src/ml
RUN --mount=type=cache,target=/root/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    go test ./src/ml/...
WORKDIR /build
COPY logbook/go.mod logbook/go.sum ./
COPY logbook/internal ./internal
COPY logbook/migrations ./migrations
COPY src/logbook-ml/*.go ./cmd/logbook-ml/
COPY docs/rag ./docs/rag
RUN go mod edit -replace github.com/Logbook-Team/Logbook-ML=/ml \
 && { grep -q 'github.com/Logbook-Team/Logbook-ML v[0-9]' go.mod || go mod edit -require github.com/Logbook-Team/Logbook-ML@v0.0.0; }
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
