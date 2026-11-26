"""Lê os relatórios do treino e do Logbook (cmd/logbook-ml) e monta as métricas prometidas em
docs/specs/ml-track.md (Logbook), cada uma com meta e situação.

Sem dependências além da biblioteca padrão, para ser testável sem o Streamlit.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

OK = "atingiu"
FAIL = "não atingiu"
INFO = "informativo"
MISSING = "sem dados"


@dataclass
class Metric:
    section: str
    name: str
    value: Optional[str]
    target: str
    status: str
    source: str
    note: str = ""


@dataclass
class Board:
    metrics: list[Metric] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def _load_json(path: Path, errors: list[str]) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: não consegui ler ({exc})")
        return None


def _load_jsonl(path: Path, errors: list[str]) -> Optional[list[dict]]:
    if not path.is_file():
        return None
    rows = []
    try:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: linha inválida ({exc})")
        return None
    return rows


def _load_csv(path: Path, errors: list[str]) -> Optional[list[dict]]:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error) as exc:
        errors.append(f"{path.name}: não consegui ler ({exc})")
        return None


def pct(x: Optional[float]) -> Optional[str]:
    return None if x is None else f"{100 * x:.1f}%"


def num(x: Optional[float], digits: int = 2) -> Optional[str]:
    return None if x is None else f"{x:.{digits}f}"


def seconds(x: Optional[float]) -> Optional[str]:
    return None if x is None else f"{x:.1f} s"


def _status(ok: Optional[bool]) -> str:
    if ok is None:
        return MISSING
    return OK if ok else FAIL


def _data_kind(real: Optional[bool]) -> str:
    if real is None:
        return ""
    return "dados reais" if real else "dados sintéticos"


class _Builder:
    def __init__(self, root: Path):
        self.root = root
        self.board = Board()

    def add(self, section, name, value, target, ok, source, note=""):
        status = _status(ok) if value is not None else MISSING
        if ok == INFO and value is not None:
            status = INFO
        self.board.metrics.append(Metric(section, name, value, target, status, source, note))

    def json(self, rel: str):
        return _load_json(self.root / rel, self.board.errors)


def _rag(b: _Builder):
    s, src = "RAG (RF08)", "rag-report.json"
    r = b.json(src) or {}
    enem, chat, human = r.get("enem") or {}, r.get("general_chat") or {}, r.get("human") or {}
    note = f"corpus {r['corpus_kind']}" if r.get("corpus_kind") else ""
    for label, part in (("ENEM (40 consultas)", enem), ("chat (20 perguntas)", chat)):
        hit, mrr = part.get("hit_at_8"), part.get("mrr")
        b.add(s, f"Hit@8, {label}", pct(hit), "≥ 80%", None if hit is None else hit >= 0.8, src, note)
        b.add(s, f"MRR, {label}", num(mrr), "≥ 0,50", None if mrr is None else mrr >= 0.5, src, note)
    faith = human.get("faithfulness_both_raters")
    prec = human.get("citation_precision")
    rel = human.get("mean_relevance")
    answered = bool(human.get("answers"))
    b.add(s, "Fidelidade das respostas (humana)", pct(faith) if answered else None, "≥ 80% de 20 respostas",
          None if not answered else faith >= 0.8, src)
    b.add(s, "Precisão das citações", pct(prec) if answered else None, "≥ 80%",
          None if not answered else prec >= 0.8, src)
    b.add(s, "Relevância da resposta (1–5, dois avaliadores)", num(rel) if answered else None, "média ≥ 4",
          None if not answered else rel >= 4, src)


def _generation(b: _Builder):
    s = "Geração de questões derivadas (RF02)"
    src = "derive-report.json"
    reports = b.json(src)
    if not reports:
        for name, target in (("Formato válido", "≥ 95% das gerações"), ("Diversidade", "≥ 90% das triplas"),
                             ("Latência mediana", "≤ 30 s")):
            b.add(s, name, None, target, None, src)
    else:
        b.board.tables["generation"] = reports
        for r in reports:
            tag = f"{r.get('model')} / {r.get('split')}"
            note = _data_kind(not r.get("synthetic", True))
            b.add(s, f"Formato válido, {tag}", pct(r.get("formatRate")), "≥ 95% das gerações", r.get("meetsFormat"), src, note)
            b.add(s, f"Diversidade, {tag}", pct(r.get("diversityRate")), "≥ 90% das triplas", r.get("meetsDiversity"), src, note)
            b.add(s, f"Latência mediana, {tag}", seconds(r.get("medianSeconds")),
                  "≤ 30 s", r.get("meetsLatency"), src, note)

    src = "labelled.jsonl"
    rows = _load_jsonl(b.root / src, b.board.errors)
    if not rows:
        b.add(s, "Taxa de questões derivadas válidas por modelo", None, "comparar entre modelos", None, src)
        return
    per: dict[str, list[int]] = {}
    for row in rows:
        counts = per.setdefault(row.get("model", "?"), [0, 0])
        counts[0] += 1 if row.get("questaoValida") else 0
        counts[1] += 1
    table = [{"modelo": m, "válidas": v, "total": t, "taxa": v / t} for m, (v, t) in sorted(per.items())]
    b.board.tables["valid_rate"] = table
    for r in table:
        b.add(s, f"Questões válidas, {r['modelo']}", f"{100 * r['taxa']:.1f}% ({r['válidas']}/{r['total']})",
              "comparar entre modelos", INFO, src, "rótulos humanos sobre texto sintético")


def _labelling(b: _Builder):
    s, src = "Rotulagem (RF03)", "label-agreement.json"
    r = b.json(src) or {}
    kappa = r.get("kappa")
    if not r:
        b.add(s, "Kappa de Cohen (questao_valida)", None, "κ ≥ 0,60", None, src)
        return
    b.add(s, "Kappa de Cohen (questao_valida)", num(kappa) if kappa is not None else "indefinido",
          "κ ≥ 0,60", bool(r.get("meetsTarget")), src, f"{r.get('paired', 0)} itens pareados")
    for crit, k in sorted((r.get("criteriaKappa") or {}).items()):
        b.add(s, f"Kappa, {crit}", num(k) if k is not None else "indefinido", "informativo", INFO, src)
    b.add(s, "Discordâncias para adjudicar", str(len(r.get("disagreements") or [])), "informativo", INFO, src)


def _classifier(b: _Builder):
    s, src = "Classificador questao_valida (RF04)", "validity-report.json"
    r = b.json(src) or {}
    results = r.get("results") or []
    selected = r.get("selected")
    chosen = next((x for x in results if not x.get("baseline") and x.get("family") == selected), None)
    if not results or chosen is None:
        for name, target in (("F1 da classe inválida no teste 2024", "vence os dois baselines"),
                             ("Recall da classe inválida", "≥ 0,80"), ("PR-AUC", "informativo"),
                             ("Brier", "informativo")):
            b.add(s, name, None, target, None, src)
        return
    b.board.tables["classifier"] = [
        {"família": x.get("family"), "baseline": x.get("baseline"), "parâmetros": x.get("params"),
         "F1 CV": x.get("cvF1Mean"), "F1 teste": (x.get("test") or {}).get("f1"),
         "precisão": (x.get("test") or {}).get("precision"), "recall": (x.get("test") or {}).get("recall"),
         "PR-AUC": (x.get("test") or {}).get("prAuc"), "Brier": (x.get("test") or {}).get("brier")}
        for x in results]
    test = chosen.get("test") or {}
    note = f"modelo escolhido: {chosen.get('family')} {chosen.get('params', '')}".strip()
    b.add(s, "F1 da classe inválida no teste 2024", num(test.get("f1")), "vence os dois baselines",
          chosen.get("beatsBaselines"), src, note)
    b.add(s, "Recall da classe inválida", num(test.get("recall")), "≥ 0,80", chosen.get("meetsRecall"), src)
    b.add(s, "Precisão", num(test.get("precision")), "informativo", INFO, src)
    b.add(s, "PR-AUC", num(test.get("prAuc")), "informativo", INFO, src)
    b.add(s, "Brier", num(test.get("brier"), 3), "informativo", INFO, src)


def _enem_eval(b: _Builder):
    s, src = "Modelo ENEM: com e sem", "enem-eval.json"
    r = b.json(src) or {}
    w, wo = r.get("withModel") or {}, r.get("withoutModel") or {}
    note = _data_kind(r.get("real")) if r else ""
    b.add(s, "Questões inválidas servidas, sem o modelo", pct(wo.get("invalidRate")), "informativo", INFO, src, note)
    b.add(s, "Questões inválidas servidas, com o modelo", pct(w.get("invalidRate")), "menor que sem o modelo",
          None if not r else w.get("invalidRate", 1) < wo.get("invalidRate", 0), src, note)
    b.add(s, "Válidas mantidas pelo modelo", pct(r.get("validKept")), "informativo", INFO, src, note)
    b.add(s, "Inválidas bloqueadas pelo modelo", pct(r.get("invalidBlocked")), "informativo", INFO, src, note)


def _socratic(b: _Builder):
    s, src = "Modelo socrático: com e sem (RF10)", "socratic-eval.json"
    r = b.json(src) or {}
    w, wo = r.get("withModel") or {}, r.get("withoutModel") or {}
    note = _data_kind(r.get("real")) if r else ""
    if r:
        b.board.tables["socratic"] = [
            {"condição": "com o modelo", **w}, {"condição": "sem o modelo", **wo}]
    p = r.get("mcnemarP")
    b.add(s, "Turno socrático válido, com o modelo", pct(w.get("validTurnRate")),
          "acima do baseline, McNemar p < 0,05", r.get("beatsBaseline") if r else None, src,
          f"sem o modelo: {pct(wo.get('validTurnRate'))}; p = {num(p, 4)}" if r else "")
    b.add(s, "Vazamento da resposta, com o modelo", pct(w.get("leakRate")), "não pior que o baseline",
          None if not r else w.get("leakRate", 1) <= wo.get("leakRate", 0), src,
          f"sem o modelo: {pct(wo.get('leakRate'))}" if r else "")
    b.add(s, "Resposta em português, com o modelo", pct(w.get("portugueseRate")), "não pior que o baseline",
          None if not r else w.get("portugueseRate", 0) >= wo.get("portugueseRate", 1), src,
          f"sem o modelo: {pct(wo.get('portugueseRate'))}" if r else "")

    sheet = _load_csv(b.root / "socratic-blind.csv", b.board.errors)
    key = _load_csv(b.root / "socratic-blind-key.csv", b.board.errors)
    with_scores, without_scores = blind_scores(sheet, key)
    if with_scores:
        mw, mwo = sum(with_scores) / len(with_scores), sum(without_scores) / len(without_scores)
        b.add(s, "Nota pedagógica cega (1–5), com o modelo", f"{mw:.2f}", "não inferior ao baseline",
              mw >= mwo, "socratic-blind.csv", f"sem o modelo: {mwo:.2f}; {len(with_scores)} cenários avaliados")
    else:
        b.add(s, "Nota pedagógica cega (1–5)", None, "não inferior ao baseline", None, "socratic-blind.csv")

    human = b.json("socratic-human.json") or {}
    mean = (human.get("comModelo") or {}).get("media")
    b.add(s, "Nota cega de duas pessoas (critério de promoção)", None if mean is None else f"{mean:.2f}",
          "média ≥ 3,5 e as duas preferem o modelo", human.get("atingeMeta") if human else None,
          "socratic-human.json",
          f"{human.get('avaliadores', 0)} pessoas, {human.get('cenarios', 0)} cenários, sem o modelo "
          f"{(human.get('semModelo') or {}).get('media', 0):.2f}" if human
          else "rode src/socratic/nota_cega.py com as duas planilhas preenchidas")


def blind_scores(sheet: Optional[list[dict]], key: Optional[list[dict]]) -> tuple[list[float], list[float]]:
    """Notas 1–5 da planilha cega, desembaralhadas pela chave. Só conta
    cenários com as duas notas preenchidas."""
    if not sheet or not key:
        return [], []
    order = {row.get("cenario"): row for row in key}
    with_scores, without_scores = [], []
    for row in sheet:
        k = order.get(row.get("cenario"))
        try:
            a, b = float(row.get("nota_a", "")), float(row.get("nota_b", ""))
        except ValueError:
            continue
        if not k:
            continue
        scores = {k.get("a"): a, k.get("b"): b}
        if "with" in scores and "without" in scores:
            with_scores.append(scores["with"])
            without_scores.append(scores["without"])
    return with_scores, without_scores


def _bench(b: _Builder):
    s, src = "Execução local (LOG-24)", "bench.json"
    r = b.json(src) or {}
    d, t, m = r.get("derive") or {}, r.get("tutor") or {}, r.get("machine") or {}
    machine = (f"{r.get('model')} em {m.get('os')}/{m.get('arch')}, {m.get('cpus')} CPUs, "
               f"{m.get('ramGB', 0):.0f} GB RAM, {m.get('vramGB', 0):.0f} GB VRAM") if r else ""
    med = d.get("medianSeconds")
    b.add(s, "Três questões derivadas (mediana)", seconds(med), "≤ 30 s",
          d.get("meetsLatency"), src, machine)
    med = t.get("medianSeconds")
    b.add(s, "Resposta do tutor (mediana)", seconds(med), "≤ 10 s",
          t.get("meetsLatency"), src, machine)


SECTIONS: list[Callable[[_Builder], None]] = [_rag, _generation, _labelling, _classifier, _enem_eval, _socratic, _bench]


def build(root: Path) -> Board:
    b = _Builder(Path(root))
    for section in SECTIONS:
        section(b)
    return b.board


REPORT_FILES = {
    "rag": "rag-report.json", "derive": "derive-report.json", "agreement": "label-agreement.json",
    "validity": "validity-report.json", "enem": "enem-eval.json", "socratic": "socratic-eval.json",
    "plausibility": "socratic-human.json", "bench": "bench.json",
}

# Arquivos em formato de planilha que o dashboard mostra na aba "Planilhas".
TABLE_FILES = [
    "labelled.jsonl", "labeling/sheet-a.csv", "labeling/sheet-b.csv", "labeling/disagreements.csv",
    "socratic-blind.csv", "derived.jsonl", "base-questions.jsonl",
    "features.jsonl",
]


def load_reports(root: Path) -> dict[str, Any]:
    """Os relatórios crus, para os gráficos. Ausente = None."""
    errors: list[str] = []
    out = {key: _load_json(Path(root) / name, errors) for key, name in REPORT_FILES.items()}
    out["labelled"] = _load_jsonl(Path(root) / "labelled.jsonl", errors)
    out["blind"] = blind_scores(_load_csv(Path(root) / "socratic-blind.csv", errors),
                                _load_csv(Path(root) / "socratic-blind-key.csv", errors))
    return out


def load_table(root: Path, rel: str) -> Optional[list[dict]]:
    errors: list[str] = []
    path = Path(root) / rel
    return _load_jsonl(path, errors) if rel.endswith(".jsonl") else _load_csv(path, errors)


def has_any_report(root: Path) -> bool:
    return any((Path(root) / name).is_file() for name in [*REPORT_FILES.values(), "labelled.jsonl"])


FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def safe_cell(value):
    """Texto que começa como fórmula vira texto na planilha (como safeCells no Go)."""
    if isinstance(value, str) and value.startswith(FORMULA_START):
        return "'" + value
    return value


def safe_csv(df):
    """Cópia do DataFrame com as células de texto protegidas para exportar em CSV."""
    return df.map(safe_cell) if hasattr(df, "map") else df.applymap(safe_cell)
