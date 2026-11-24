"""Modelo e armazenamento da API de inferência.

Predictor: o classificador `questao_valida` do Model Registry (estágio Production)
ou, sem registry, um validity-model.json local. A conta é a de src/mlflow/models.py,
a mesma que o app faz em Go.
Store: as inferências gravadas num SQLite (GET /predictions).
"""

import contextlib
import json
import os
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "mlflow"))

from models import FEATURE_NAMES, ValidityClassifier  # noqa: E402

REGISTRY_NAME = "logbook-enem-validade"


class Predictor:
    """Devolve (p_invalida, invalida) para uma lista de atributos."""

    def __init__(self, classifier, source, version="", label_source=""):
        self.classifier = classifier
        self.source = source
        self.version = version
        self.label_source = label_source

    @classmethod
    def from_file(cls, path):
        """O validity-report.json ao lado do modelo diz de onde vêm os rótulos (silver ou human)."""
        relatorio = Path(path).with_name("validity-report.json")
        origem = ""
        if relatorio.is_file():
            origem = json.loads(relatorio.read_text(encoding="utf-8")).get("labelSource", "")
        return cls(ValidityClassifier.load(path), source=f"file:{Path(path).name}", label_source=origem)

    @classmethod
    def from_registry(cls, name=REGISTRY_NAME, stage="Production"):
        """Carrega models:/<nome>/<estágio>; o cliente nunca muda (veja registry.py)."""
        import mlflow
        from common import setup

        setup()
        client = mlflow.MlflowClient()
        versions = client.get_latest_versions(name, [stage])
        if not versions:
            raise LookupError(f"nenhuma versão de {name} em {stage}")
        v = versions[0]
        run = client.get_run(v.run_id)
        path = mlflow.artifacts.download_artifacts(f"models:/{name}/{stage}")
        arquivo = next(Path(path).rglob("validity-model.json"))
        return cls(ValidityClassifier.load(arquivo), source=f"registry:{name}/{stage}", version=str(v.version),
                   label_source=run.data.tags.get("label_source", ""))

    @classmethod
    def auto(cls):
        """VALIDITY_MODEL_PATH, se definido; senão o registry; senão data/validity-model.json."""
        caminho = os.environ.get("VALIDITY_MODEL_PATH")
        if caminho:
            return cls.from_file(caminho)
        try:
            return cls.from_registry()
        except Exception as erro:  # noqa: BLE001 - sem registry, tenta o arquivo do último treino
            padrao = REPO / "data" / "validity-model.json"
            if padrao.is_file():
                return cls.from_file(padrao)
            raise RuntimeError(f"sem modelo: {erro}; defina VALIDITY_MODEL_PATH ou treine e registre") from erro

    def predict(self, features):
        if len(features) != len(FEATURE_NAMES):
            raise ValueError(f"esperava {len(FEATURE_NAMES)} atributos ({', '.join(FEATURE_NAMES)}), recebi {len(features)}")
        invalida, p = self.classifier.invalid([float(v) for v in features])
        return float(p), bool(invalida)


class Store:
    """Inferências gravadas, em SQLite (uma conexão por chamada: seguro entre threads)."""

    def __init__(self, caminho):
        self.caminho = str(caminho)
        self.lock = threading.Lock()
        if self.caminho != ":memory:":
            Path(self.caminho).parent.mkdir(parents=True, exist_ok=True)
        self._memoria = sqlite3.connect(":memory:", check_same_thread=False) if self.caminho == ":memory:" else None
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, item_id TEXT,
                features TEXT NOT NULL, p_invalid REAL NOT NULL, invalid INTEGER NOT NULL,
                model_source TEXT NOT NULL, model_version TEXT NOT NULL, label_source TEXT NOT NULL)""")

    @contextlib.contextmanager
    def _conn(self):
        """Conexão com commit ao sair; fecha o arquivo (no Windows, senão ele fica preso)."""
        if self._memoria is not None:
            with self._memoria as c:
                yield c
            return
        c = sqlite3.connect(self.caminho)
        try:
            with c:
                yield c
        finally:
            c.close()

    def add(self, item_id, features, p, invalida, predictor):
        agora = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO predictions (created_at, item_id, features, p_invalid, invalid, model_source,"
                " model_version, label_source) VALUES (?,?,?,?,?,?,?,?)",
                (agora, item_id, json.dumps(features), p, int(invalida), predictor.source, predictor.version,
                 predictor.label_source))
            return cur.lastrowid, agora

    def list(self, limit=50, offset=0):
        with self.lock, self._conn() as c:
            linhas = c.execute("SELECT id, created_at, item_id, features, p_invalid, invalid, model_source,"
                               " model_version, label_source FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?",
                               (limit, offset)).fetchall()
        return [{"id": i, "createdAt": t, "itemId": item, "features": json.loads(f), "pInvalid": p,
                 "invalid": bool(inv), "modelSource": src, "modelVersion": ver, "labelSource": ls}
                for i, t, item, f, p, inv, src, ver, ls in linhas]
