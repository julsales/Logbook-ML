"""Os serviços da solução vistos pelo dashboard: a API de inferência e o MLflow.

Só biblioteca padrão. O dashboard nunca falha por serviço fora do ar: cada chamada devolve (dados, erro).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional


def buscar_json(url: str, timeout: float = 3.0) -> tuple[Optional[Any], Optional[str]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.load(r), None
    except (urllib.error.URLError, OSError, ValueError) as erro:
        return None, str(getattr(erro, "reason", erro))


def api_url() -> str:
    return os.environ.get("API_URL", "").rstrip("/")


def mlflow_url() -> str:
    return os.environ.get("MLFLOW_URL", "").rstrip("/")


def saude(url: str, caminho: str) -> tuple[bool, str]:
    """(no ar, detalhe) de um serviço; sem URL configurada, diz que não está configurado."""
    if not url:
        return False, "não configurado"
    dados, erro = buscar_json(url + caminho)
    return (erro is None), (erro or "no ar")


def resumo_inferencias(inferencias: list[dict]) -> dict[str, Any]:
    """Números do que a API gravou: total, bloqueadas, versões do modelo e a distribuição de P(inválida)."""
    total = len(inferencias)
    bloqueadas = sum(1 for i in inferencias if i.get("invalid"))
    versoes: dict[str, int] = {}
    for i in inferencias:
        chave = f"{i.get('modelSource', '?')} v{i.get('modelVersion') or '—'}"
        versoes[chave] = versoes.get(chave, 0) + 1
    return {"total": total, "bloqueadas": bloqueadas,
            "taxaBloqueio": (bloqueadas / total) if total else None,
            "versoes": versoes, "origemRotulos": sorted({i.get("labelSource") or "—" for i in inferencias}),
            "pInvalid": [float(i["pInvalid"]) for i in inferencias if i.get("pInvalid") is not None]}
