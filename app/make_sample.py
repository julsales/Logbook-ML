#!/usr/bin/env python3
"""Gera dashboard/sample/: relatórios FICTÍCIOS no formato real dos comandos,
só para ver o dashboard antes de existirem resultados. Nenhum número daqui é
resultado do projeto. Determinístico (semente fixa).

Uso: python3 make_sample.py
"""

import csv
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent / "sample"
rng = random.Random(20261110)
AREAS = ["linguagens", "humanas", "natureza", "matematica"]
MODELS = ["qwen3:4b", "qwen3:1.7b"]
CRITERIA = ["consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica"]


def dump(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(name, header, rows):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "LEIA-ME.txt").write_text(
        "Dados FICTÍCIOS gerados por make_sample.py para demonstrar o dashboard.\n"
        "Não são resultados do Logbook e não devem ir para nenhum relatório.\n", encoding="utf-8")

    # RF02: geração
    derive = []
    for model, fmt, div, med in (("qwen3:4b", 0.97, 0.93, 21.4), ("qwen3:1.7b", 0.91, 0.88, 12.8)):
        for split, n in (("dev", 300), ("test", 144)):
            f = min(1, fmt + rng.uniform(-0.02, 0.02))
            d = min(1, div + rng.uniform(-0.03, 0.03))
            m = med + rng.uniform(-2, 2)
            derive.append({"model": model, "split": split, "generations": n, "formatValid": round(n * f),
                           "formatRate": f, "diverseTriples": round(n * f * d), "diversityRate": d,
                           "medianSeconds": m, "p90Seconds": m * 1.6, "meetsFormat": f >= 0.95,
                           "meetsDiversity": d >= 0.9, "meetsLatency": m <= 30, "synthetic": True})
    dump("derive-report.json", derive)

    # RF03: planilhas, concordância e dataset rotulado
    items, sheet_a, sheet_b, labelled = [], [], [], []
    for i in range(120):
        model = MODELS[(i // 4) % 2]
        area = AREAS[i % 4]
        split = "test" if i % 5 == 0 else "dev"
        base_ok = rng.random() < (0.72 if model == "qwen3:4b" else 0.58)
        a = [int(base_ok or rng.random() < 0.15) for _ in CRITERIA]
        b = [v if rng.random() < 0.88 else 1 - v for v in a]
        item = f"item-{i:03d}"
        q = f"[exemplo] Questão derivada {i + 1} sobre {area}"
        sheet_a.append([item, q, f"[exemplo] resposta {i + 1}", *a])
        sheet_b.append([item, q, f"[exemplo] resposta {i + 1}", *b])
        labelled.append({"itemId": item, "baseId": f"enem-{2024 if split == 'test' else 2022 + i % 2}-{i // 3}",
                         "split": split, "area": area, "year": 2024 if split == "test" else 2022 + i % 2,
                         "model": model, "index": i % 3, "question": q, "answer": f"[exemplo] resposta {i + 1}",
                         "questaoValida": all(a), "adjudicated": a != b, "synthetic": True})
    header = ["item", "questao", "resposta", *CRITERIA]
    write_csv("labeling/sheet-a.csv", header, sheet_a)
    write_csv("labeling/sheet-b.csv", header, sheet_b)
    (OUT / "labelled.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in labelled) + "\n",
                                        encoding="utf-8")
    dump("label-agreement.json", {
        "paired": 120, "kappa": 0.68,
        "criteriaKappa": {"consistente_gabarito": 0.72, "mesmo_conteudo": 0.64, "independente": 0.57,
                          "resposta_unica": 0.70},
        "disagreements": [r[0] for r, s in zip(sheet_a, sheet_b) if r != s][:14], "meetsTarget": True})

    # RF04: classificador
    def metrics(f1, p, r, auc, brier, n=144):
        # Matriz de confusão coerente com precisão e recall: a classe inválida é 52 em cada 144 questões.
        pos = round(n * 52 / 144)
        tp = round(r * pos)
        barradas = round(tp / p) if p else 0
        return {"n": n, "f1": f1, "precision": p, "recall": r, "prAuc": auc, "brier": brier,
                "confusion": {"tp": tp, "fp": barradas - tp, "fn": pos - tp, "tn": n - pos - (barradas - tp)}}

    def nota(c, treino, valida):
        return {"params": f"C={c:g}", "cvF1Mean": valida, "cvF1Std": 0.04, "threshold": 0.41,
                "trainF1Mean": treino, "trainRocAucMean": round(treino + 0.1, 2), "cvRocAucMean": round(valida + 0.03, 2)}

    grade_c = [nota(0.01, 0.62, 0.60), nota(0.1, 0.69, 0.66), nota(1, 0.72, 0.68), nota(10, 0.78, 0.67)]
    curva_pr = [(r / 20, round(0.36 + 0.64 * (1 - (r / 20) ** 1.8), 4)) for r in range(21)]

    dump("validity-report.json", {
        "devExamples": 600, "testExamples": 144, "folds": 5, "selected": "logistic", "synthetic": True,
        "results": [
            {"family": "prior", "baseline": True, "params": "", "threshold": 0.5, "cvF1Mean": 0.0, "cvF1Std": 0.0,
             "cv": metrics(0.0, 0.0, 0.0, 0.38, 0.24, 600), "test": metrics(0.0, 0.0, 0.0, 0.36, 0.23)},
            {"family": "similarity-rule", "baseline": True, "params": "cut=0.61", "threshold": 0.61,
             "cvF1Mean": 0.52, "cvF1Std": 0.05, "cv": metrics(0.52, 0.44, 0.66, 0.49, 0.22, 600),
             "test": metrics(0.50, 0.41, 0.64, 0.47, 0.22)},
            {"family": "logistic", "baseline": False, "params": "C=1", "threshold": 0.41, "cvF1Mean": 0.68,
             "cvF1Std": 0.04, "cv": metrics(0.68, 0.58, 0.83, 0.71, 0.17, 600),
             "test": metrics(0.66, 0.55, 0.82, 0.69, 0.18), "beatsBaselines": True, "meetsRecall": True,
             "grid": grade_c},
            {"family": "knn", "baseline": False, "params": "k=15", "threshold": 0.38, "cvF1Mean": 0.63,
             "cvF1Std": 0.06, "cv": metrics(0.63, 0.52, 0.81, 0.64, 0.19, 600),
             "test": metrics(0.61, 0.50, 0.80, 0.62, 0.19), "beatsBaselines": True, "meetsRecall": True},
            {"family": "tree", "baseline": False, "params": "depth=4", "threshold": 0.35, "cvF1Mean": 0.60,
             "cvF1Std": 0.07, "cv": metrics(0.60, 0.49, 0.80, 0.58, 0.21, 600),
             "test": metrics(0.57, 0.46, 0.76, 0.55, 0.21), "beatsBaselines": True, "meetsRecall": False},
        ],
        "prCurve": {"family": "logistic", "params": "C=1", "n": 144, "prevalence": round(52 / 144, 4),
                    "recall": [r for r, _ in curva_pr], "precision": [p for _, p in curva_pr]},
        "validationCurves": {"family": "logistic", "params": "C=1", "curves": [{
            "param": "C", "selected": 1.0, "values": [0.01, 0.1, 1.0, 10.0],
            "trainF1": [g["trainF1Mean"] for g in grade_c], "valF1": [g["cvF1Mean"] for g in grade_c],
            "trainRocAuc": [g["trainRocAucMean"] for g in grade_c], "valRocAuc": [g["cvRocAucMean"] for g in grade_c]}]}})

    # Modelo ENEM com e sem
    dump("enem-eval.json", {"split": "test", "classifier": "logistic C=1", "questions": 144, "invalid": 52,
                            "withoutModel": {"served": 144, "invalidServed": 52, "invalidRate": 52 / 144},
                            "withModel": {"served": 101, "invalidServed": 10, "invalidRate": 10 / 101},
                            "validKept": 91 / 92, "invalidBlocked": 42 / 52, "real": False})

    # Best-of-N: o modelo escolhe uma entre N candidatas por questão-base (filtro-eval.json)
    def best(bases, sorteio, escolha, fallback, reserva):
        return {"baseQuestions": bases, "meanCandidates": 3.0, "randomPickValid": sorteio, "bestPickValid": escolha,
                "bestPickGain": escolha - sorteio, "fallbackRate": fallback, "validWithFallback": reserva,
                "ci95": {"bestPickGain": [escolha - sorteio - 0.06, escolha - sorteio + 0.06]}}

    dump("filtro-eval.json", {"split": "test", "threshold": 0.41, "family": "logistic", "real": False, "bestOfN": {
        "all": best(48, 0.64, 0.75, 0.30, 0.90), "linguagens": best(12, 0.70, 0.79, 0.25, 0.92),
        "humanas": best(12, 0.68, 0.78, 0.27, 0.91), "natureza": best(12, 0.60, 0.72, 0.33, 0.88),
        "matematica": best(12, 0.58, 0.71, 0.35, 0.89)}})

    # RF10: socrático com e sem
    dump("socratic-eval.json", {
        "scenarios": 60, "withOnlyValid": 17, "withoutOnlyValid": 4, "mcnemarP": 0.0072, "beatsBaseline": True,
        "real": False,
        "withModel": {"model": "hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M", "replies": 60, "errors": 0,
                      "validTurnRate": 0.78, "questionRate": 0.93, "leakRate": 0.07, "portugueseRate": 0.95},
        "withoutModel": {"model": "qwen3:1.7b", "replies": 60, "errors": 1, "validTurnRate": 0.57,
                         "questionRate": 0.80, "leakRate": 0.15, "portugueseRate": 0.97}})
    blind, key = [], []
    for i in range(60):
        w = min(5, max(1, round(rng.gauss(3.9, 0.8))))
        wo = min(5, max(1, round(rng.gauss(3.4, 0.9))))
        swap = rng.random() < 0.5
        blind.append([f"cen-{i:02d}", AREAS[i % 4], "[exemplo]", "[exemplo]", "a", "b", *( (wo, w) if swap else (w, wo))])
        key.append([f"cen-{i:02d}", *(("without", "with") if swap else ("with", "without"))])
    write_csv("socratic-blind.csv", ["cenario", "area", "enunciado", "aluno", "resposta_a", "resposta_b", "nota_a", "nota_b"], blind)
    write_csv("socratic-blind-key.csv", ["cenario", "a", "b"], key)
    dump("socratic-human.json", {
        "avaliadores": 2, "nomes": ["exemplo-a", "exemplo-b"], "cenarios": 60,
        "comModelo": {"media": 3.9}, "semModelo": {"media": 3.4}, "diferencaMedia": 0.5,
        "porAvaliador": {"exemplo-a": {"comModelo": 3.9, "semModelo": 3.5, "cenarios": 60},
                         "exemplo-b": {"comModelo": 3.9, "semModelo": 3.3, "cenarios": 60}},
        "ganhaCom": 36, "ganhaSem": 14, "empates": 10, "sinalP": 0.002,
        "concordancia": {"kappaQuadratico": 0.62}, "mediaMinima": 3.5, "cadaPessoaPrefere": True, "atingeMeta": True})

    # RF08: RAG
    dump("rag-report.json", {
        "corpus_kind": "synthetic", "chat_model": "qwen3:1.7b", "embedding_model": "nomic-embed-text",
        "relevance_basis": "derived-from-source",
        "enem": {"queries": 40, "derived_relevance_queries": 40, "hit_at_8": 0.85, "mrr": 0.58},
        "general_chat": {"queries": 20, "derived_relevance_queries": 20, "hit_at_8": 0.80, "mrr": 0.47},
        "human": {"answers": 20, "faithfulness_both_raters": 0.85, "citation_precision": 0.78,
                  "mean_relevance": 4.2}, "targets_met": False})

    # Benchmark
    dump("bench.json", {"ranAt": "2026-11-10T00:00:00Z", "model": "qwen3:1.7b",
                        "machine": {"os": "linux", "arch": "amd64", "cpus": 4, "ramGB": 8, "vramGB": 0},
                        "derive": {**derive[2], "medianSeconds": 24.6, "p90Seconds": 33.0, "meetsLatency": True},
                        "tutor": {"replies": 10, "errors": 0, "medianSeconds": 7.9, "p90Seconds": 11.2,
                                  "targetSeconds": 10, "meetsLatency": True}})
    print(f"dados de exemplo em {OUT}")


if __name__ == "__main__":
    main()
