"""API de inferência do classificador questao_valida (modelo ENEM).

  POST /predict       atributos de uma questão derivada -> P(inválida) e se deve ser bloqueada
  GET  /predictions   as inferências gravadas (mais recentes primeiro)
  GET  /health        modelo carregado e quantas inferências há

Os oito atributos (FEATURE_NAMES) vêm do `classify-features` do Logbook (embeddings
do Ollama); esta API só faz a conta do classificador, a mesma do app em Go.

  uvicorn main:app --app-dir api --port 8000
"""

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from service import FEATURE_NAMES, REPO, Predictor, Store


class PredictIn(BaseModel):
    itemId: Optional[str] = Field(None, description="identificador da questão derivada, se houver")
    features: List[float] = Field(..., description=f"na ordem: {', '.join(FEATURE_NAMES)}")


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


def create_app(predictor=None, store=None):
    app = FastAPI(title="Logbook-ML: inferência do modelo ENEM", version="1.0")
    state = {"predictor": predictor, "store": store}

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
                "predictions": len(get_store().list(limit=1_000_000))}

    @app.post("/predict", response_model=PredictOut)
    def predict(entrada: PredictIn):
        p = get_predictor()
        try:
            proba, invalida = p.predict(entrada.features)
        except ValueError as erro:
            raise HTTPException(422, str(erro))
        id_, quando = get_store().add(entrada.itemId, entrada.features, proba, invalida, p)
        return PredictOut(id=id_, itemId=entrada.itemId, pInvalid=proba, invalid=invalida,
                          threshold=p.classifier.threshold, modelSource=p.source, modelVersion=p.version,
                          labelSource=p.label_source, createdAt=quando)

    @app.get("/predictions")
    def predictions(limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)):
        return get_store().list(limit, offset)

    return app


app = create_app()
