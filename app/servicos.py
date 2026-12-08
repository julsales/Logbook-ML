"""Os serviços da solução vistos pelo dashboard: a API de inferência e o MLflow.

Só biblioteca padrão. O dashboard nunca falha por serviço fora do ar: cada chamada devolve (dados, erro).
"""

from __future__ import annotations

import json
import os
import socket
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


def responde(url: str, timeout: float = 3.0) -> tuple[bool, Optional[str]]:
    """(no ar, erro) pelo status HTTP: 2xx ou 3xx é no ar. Não lê o corpo, porque o /health do MLflow
    responde o texto "OK", não JSON."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            status = getattr(r, "status", 200)
    except urllib.error.HTTPError as erro:
        erro.close()
        return False, f"HTTP {erro.code}"
    except urllib.error.URLError as erro:
        motivo = erro.reason
        if isinstance(motivo, (TimeoutError, socket.timeout)):
            return False, "sem resposta"
        return False, str(motivo)
    except (TimeoutError, socket.timeout):
        return False, "sem resposta"
    except OSError as erro:
        return False, str(erro)
    if 200 <= status < 400:
        return True, None
    return False, f"HTTP {status}"


def saude(url: str, caminho: str) -> tuple[bool, str]:
    """(no ar, detalhe) de um serviço; sem URL configurada, diz que não está configurado."""
    if not url:
        return False, "não configurado"
    ok, erro = responde(url + caminho)
    return ok, (erro or "no ar")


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


ROTAS_DE_INFERENCIA = ("/predict", "/best-of-n")


def resumo_monitoramento(dados: dict) -> dict[str, Any]:
    """O GET /metrics da API em números de cartão (só as rotas de inferência) e linhas de tabela (todas as rotas).
    O p95 do cartão é o da rota de inferência mais lenta: percentis de rotas diferentes não se somam."""
    rotas = dados.get("routes") or []
    inferencia = [r for r in rotas if r["route"] in ROTAS_DE_INFERENCIA]
    requisicoes = sum(r["requests"] for r in inferencia)
    erros = sum(r["errors"] for r in inferencia)
    linhas = [{"Rota": r["route"], "Requisições": r["requests"], "Erros": r["errors"],
               "p50 (ms)": r["latencyMs"]["p50"], "p95 (ms)": r["latencyMs"]["p95"], "Máx. (ms)": r["latencyMs"]["max"],
               "Status": ", ".join(f"{codigo}: {n}" for codigo, n in sorted(r["byStatus"].items()))}
              for r in sorted(rotas, key=lambda r: (r["route"] not in ROTAS_DE_INFERENCIA,
                                                    r["route"] != ROTAS_DE_INFERENCIA[0], r["route"]))]
    return {"requisicoes": requisicoes, "erros": erros, "taxaErro": (erros / requisicoes) if requisicoes else None,
            "p95": max((r["latencyMs"]["p95"] for r in inferencia), default=None),
            "noArSegundos": dados.get("uptimeSeconds", 0), "rotas": linhas}
