"""API de inferência do classificador questao_valida (modelo ENEM).

  POST /predict       atributos de uma questão derivada -> P(inválida) e se deve ser bloqueada
  POST /best-of-n     N candidatas de uma questão-base -> a de menor P(inválida), ou a questão original (ADR 0016)
  GET  /predictions   as inferências gravadas (mais recentes primeiro)
  GET  /health        modelo carregado (origem, versão, atributos que ele lê) e quantas inferências há
  GET  /metrics       requisições, erros e latência por rota desde que a API subiu
  POST /reload        lê de novo o modelo do Registry (depois de um treino) e diz qual é e que atributos ele lê

Os oito atributos de embedding (FEATURE_NAMES) vêm do `classify-features` do Logbook (embeddings
do Ollama). Um modelo que também usa os atributos lexicais (featureNames do validity-model.json)
recebe o vetor completo ou só os 8 mais o texto do item e da questão-base (`item`, `base`), de onde a
API calcula os lexicais. A conta do classificador é a mesma do app em Go.

  uvicorn main:app --app-dir api --port 8000
"""

import os
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from service import FEATURE_NAMES, REPO, Monitor, Predictor, Store

# Fora das contagens: o healthcheck do Compose e quem lê o próprio monitoramento.
NAO_CONTAR = {"/health", "/metrics", "/docs", "/openapi.json", "/favicon.ico"}


class PredictIn(BaseModel):
    itemId: Optional[str] = Field(None, description="identificador da questão derivada, se houver")
    features: List[float] = Field(..., description=f"na ordem do modelo (os 8 de embedding: {', '.join(FEATURE_NAMES)})")
    item: Optional[Dict[str, Any]] = Field(None, description="o item derivado (question, alternatives, derivedKey, area), para os atributos lexicais")
    base: Optional[Dict[str, Any]] = Field(None, description="a questão-base (stem, alternatives, answerKey), para os atributos lexicais")


class PredictOut(BaseModel):
    id: int
    itemId: Optional[str]
    pInvalid: float
    invalid: bool
    threshold: float
    modelSource: str
    modelVersion: str
    labelSource: str
    createdAt: str


class BestOfNIn(BaseModel):
    baseId: Optional[str] = Field(None, description="identificador da questão-base, se houver")
    candidates: List[PredictIn] = Field(..., min_length=1, description="as N candidatas derivadas da mesma questão-base")


class BestOfNOut(BaseModel):
    baseId: Optional[str]
    candidates: List[PredictOut]
    chosenIndex: Optional[int] = Field(None, description="a candidata a servir; nulo quando nenhuma passa do limiar")
    fallbackToOriginal: bool = Field(..., description="verdadeiro: servir a questão original do ENEM")
    threshold: float


def create_app(predictor=None, store=None):
    app = FastAPI(title="Logbook-ML: inferência do modelo ENEM", version="1.0")
    state = {"predictor": predictor, "store": store}
    monitor = Monitor()

    @app.middleware("http")
    async def medir(request: Request, call_next):
        if request.url.path in NAO_CONTAR:
            return await call_next(request)
        inicio = time.perf_counter()
        status = 500  # se a rota estourar, a exceção sobe e a chamada conta como 500
        try:
            resposta = await call_next(request)
            status = resposta.status_code
            return resposta
        finally:
            # o molde da rota, não o caminho pedido: endereços inventados caem todos numa linha só
            rota = getattr(request.scope.get("route"), "path", "(rota desconhecida)")
            monitor.record(rota, status, (time.perf_counter() - inicio) * 1000)

    def get_predictor():
        if state["predictor"] is None:
            try:
                state["predictor"] = Predictor.auto()
            except Exception as erro:  # noqa: BLE001
                raise HTTPException(503, f"modelo indisponível: {erro}")
        return state["predictor"]

    def get_store():
        if state["store"] is None:
            state["store"] = Store(os.environ.get("PREDICTIONS_DB", REPO / "mlruns" / "predictions.db"))
        return state["store"]

    @app.get("/health")
    def health():
        p = state["predictor"]
        return {"status": "ok", "modelLoaded": p is not None,
                "modelSource": p.source if p else None, "modelVersion": p.version if p else None,
                "featureNames": p.feature_names if p else None,
                "predictions": len(get_store().list(limit=1_000_000))}

    @app.get("/metrics")
    def metrics():
        return monitor.snapshot()

    @app.post("/reload")
    def reload():
        state["predictor"] = None
        p = get_predictor()
        return {"status": "ok", "modelSource": p.source, "modelVersion": p.version, "labelSource": p.label_source,
                "featureNames": p.feature_names}

    @app.post("/predict", response_model=PredictOut)
    def predict(entrada: PredictIn):
        p = get_predictor()
        return pontuar(p, entrada)

    def pontuar(p, entrada):
        try:
            proba, invalida, completo = p.predict(entrada.features, entrada.item, entrada.base)
        except ValueError as erro:
            raise HTTPException(422, str(erro))
        id_, quando = get_store().add(entrada.itemId, completo, proba, invalida, p)
        return PredictOut(id=id_, itemId=entrada.itemId, pInvalid=proba, invalid=invalida,
                          threshold=p.classifier.threshold, modelSource=p.source, modelVersion=p.version,
                          labelSource=p.label_source, createdAt=quando)

    @app.post("/best-of-n", response_model=BestOfNOut)
    def best_of_n(entrada: BestOfNIn):
        """Pontua as N candidatas e diz qual servir: a de menor P(inválida), se ela passa do limiar; senão a original."""
        p = get_predictor()
        pontuadas = [pontuar(p, c) for c in entrada.candidates]
        escolhida, fallback = p.melhor_de_n([c.pInvalid for c in pontuadas], p.classifier.threshold)
        return BestOfNOut(baseId=entrada.baseId, candidates=pontuadas, chosenIndex=escolhida,
                          fallbackToOriginal=fallback, threshold=p.classifier.threshold)

    @app.get("/predictions")
    def predictions(limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)):
        return get_store().list(limit, offset)

    return app


app = create_app()
