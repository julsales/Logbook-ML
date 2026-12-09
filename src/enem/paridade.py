"""Gera os arquivos de paridade que o Logbook usa para testar, em Go, o que o app roda.

Dois arquivos, um contrato cada um:

- `--saida`: treina uma configuração de cada família exportável (inclusive LightGBM e XGBoost) em dados
  sintéticos, exporta no formato do app e grava, para as mesmas linhas, o P(inválida) da própria biblioteca.
  O teste do Logbook (internal/ml/validity, TestClassifiersScoreLikeTheirLibrary) carrega esses
  classificadores e confere que o Go dá o mesmo número.
- `--lexicais`: itens derivados reais dos lotes de data/input/, mais casos de borda escritos à mão, com os 34 atributos
  lexicais calculados por `atributos_lexicais.atributos_do_app`. O teste do Logbook
  (TestLexicalFeaturesMatchPython) confere que o Go calcula os mesmos números.

- `--juiz`: o contrato do juiz local (ADR 0029). Para cada caso: o item e a questão-base, o documento que vai ao
  juiz (`juiz.documento`), a resposta crua do modelo no formato de `ESQUEMA_JUIZ`, a cópia calculada por
  `texto.copiada_do_texto`, o veredito de `juiz.decidir` e os 11 atributos `juiz_*` de `atributos_juiz.atributos`.
  Traz também as instruções e a versão do prompt, e vereditos reais guardados (veredito -> atributos).

    python3 src/enem/paridade.py --saida ../Logbook/internal/ml/validity/testdata/sklearn-paridade.json \\
        --lexicais ../Logbook/internal/ml/validity/testdata/lexical-paridade.json \\
        --juiz ../Logbook/internal/ml/validity/testdata/juiz-paridade.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exportar import FEATURE_NAMES, exportar, proba_exportado  # noqa: E402
from treino import familias  # noqa: E402

EXPORTAVEIS = ("logistic_regression", "knn", "decision_tree", "random_forest", "lightgbm", "xgboost")
# O boosting do XGBoost guarda os cortes em float32 e as folhas em float32; as demais famílias batem a 1e-9.
TOLERANCIA = {"lightgbm": 1e-9, "xgboost": 1e-6}
LOTES_LEXICAIS = ("go-sem-filtro", "python-filtrado")


def dados_sinteticos(n=240, semente=7):
    rng = np.random.default_rng(semente)
    x = rng.normal(size=(n, len(FEATURE_NAMES)))
    x[:, 6:] = np.abs(x[:, 6:]) * 2 + 1  # contagens de palavras em log
    logito = -1.5 * x[:, 1] + 0.8 * x[:, 2] - 0.6 * x[:, 3] + rng.normal(scale=0.7, size=n)
    return x, logito > 0.2


def gerar(semente=7):
    x, y = dados_sinteticos(semente=semente)
    treino, linhas = x[:200], x[200:]
    modelos = []
    for familia in familias():
        if familia["nome"] not in EXPORTAVEIS:
            continue
        params, fabrica = familia["configs"][1]
        modelo = fabrica().fit(treino, y[:200])
        classificador = exportar(modelo, familia["nome"], params, 0.5)
        sk = modelo.predict_proba(linhas)[:, 1]
        py = np.array([proba_exportado(classificador, r) for r in linhas])
        if np.max(np.abs(sk - py)) > TOLERANCIA.get(familia["nome"], 1e-9):
            raise AssertionError(f"{familia['nome']}: a conta exportada difere do scikit-learn ({np.max(np.abs(sk - py))})")
        modelos.append({"classifier": classificador, "proba": [float(p) for p in sk],
                        "tolerance": TOLERANCIA.get(familia["nome"], 1e-9)})
    return {"rows": [[float(v) for v in r] for r in linhas], "models": modelos}


def _ler(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def _casos_de_borda():
    """Itens escritos à mão para o que os lotes cobrem pouco: comando cortado, números, acentos, tudo-das-anteriores."""
    base = {"id": "borda-1", "area": "natureza", "stem": "Um gás ocupa 2 L a 300 K. Qual é a pressão?\nCalcule, em atm:",
            "alternatives": ["0,5", "1,0", "1,5", "2,0", "2,5"], "answerKey": "B"}
    base2 = {"id": "borda-2", "area": "linguagens",
             "stem": "O poeta escreve sobre a saudade da infância e da casa onde cresceu, com versos curtos e simples.\nO texto expressa:",
             "alternatives": ["tristeza", "alegria", "raiva", "medo", "nojo"], "answerKey": "A"}
    brutos = [
        (base, "Qual é o valor de x em", "C", ["0,5", "1,0", "1,5.", "2,0", "2,5"]),
        (base, "Calcule a pressão, em atm:", "A", ["a) 0,5 atm", "B) 1,0 atm", "2 atm", "-1,5 atm", "2,5 atm."]),
        (base2, "O texto expressa saudade...", "B",
         ["tristeza pela casa", "Todas as alternativas anteriores", "raiva", "nenhuma das anteriores.", "medo"]),
        (base2, "Segundo a figura, o poeta expressa:", "D",
         ["a ação do tempo", "a Saudade da infância", "uma Raiva sempre presente", "O medo da noite", "nunca esquece"]),
        (base2, "O poeta escreve sobre a saudade da infância e da casa onde cresceu, com versos curtos e simples; o texto expressa", "E",
         ["tristeza", "alegria", "raiva", "medo", "O poeta escreve sobre a saudade da infância e da casa onde cresceu"]),
        (base2, "", "A", ["a", "b", "c", "d", "e"]),
    ]
    casos = []
    for i, (b, comando, chave, alts) in enumerate(brutos):
        item = {"question": comando, "alternatives": alts, "derivedKey": chave, "area": b["area"]}
        casos.append((f"borda-{i}", b, item))
    return casos


def gerar_lexicais(raiz, por_lote=24):
    """Itens derivados dos lotes silver (espaçados, sempre os mesmos) e casos de borda, com os atributos do app."""
    from atributos_lexicais import NOMES, atributos_do_app
    bases, casos = {}, []
    for lote in LOTES_LEXICAIS:
        pasta = raiz / "input" / lote
        todas = {b["question"]["id"]: b["question"] for b in _ler(pasta / "base-questions.jsonl")}
        itens = sorted(_ler(pasta / "labelled-silver.jsonl"), key=lambda i: i["itemId"])
        passo = max(1, len(itens) // por_lote)
        for item in itens[::passo][:por_lote]:
            b = todas[item["baseId"]]
            bases[b["id"]] = {"stem": b["stem"], "alternatives": b["alternatives"], "answerKey": b["answerKey"], "area": b["area"]}
            casos.append({"id": item["itemId"], "baseId": b["id"], "question": item["question"],
                          "alternatives": item["alternatives"], "key": item["derivedKey"], "area": item["area"],
                          "features": atributos_do_app(item, b)})
    for nome, b, item in _casos_de_borda():
        bases[b["id"]] = {"stem": b["stem"], "alternatives": b["alternatives"], "answerKey": b["answerKey"], "area": b["area"]}
        casos.append({"id": nome, "baseId": b["id"], "question": item["question"], "alternatives": item["alternatives"],
                      "key": item["derivedKey"], "area": item["area"], "features": atributos_do_app(item, b)})
    return {"names": list(NOMES), "bases": bases, "cases": casos}


def gerar_juiz(raiz, n_reais=12):
    """Casos do juiz local: resposta crua -> veredito -> atributos, e vereditos reais -> atributos."""
    import atributos_juiz
    import juiz
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geracao"))
    import texto
    lote = raiz / "input-humano" / "lote-py"
    itens = {i["itemId"]: i for i in _ler(lote / "labelled.jsonl")}
    bases = {b["question"]["id"]: b for b in _ler(lote / "base-questions.jsonl")}
    item = itens[sorted(itens)[0]]
    base = bases[item["baseId"]]
    chave = item["derivedKey"]
    outras = [l for l in "ABCDE" if l != chave][:2]

    def resposta(corretas, **campos):
        r = {"julgamentos": [{"letra": l, "correta": l in corretas, "motivo": "-"} for l in "ABCDE"],
             "consistente_gabarito": True, "mesmo_conteudo": True, "independente": True,
             "concorda_com_comando": True, "mantem_a_area": True, "qualidade": 3, "motivo": "-"}
        r.update(campos)
        return r

    copiado = dict(item, alternatives=list(item["alternatives"]))
    trecho = " ".join(texto.separar_enunciado(base["question"]["stem"])[0].split()[:14])
    copiado["alternatives"][ord(chave) - 65] = trecho
    cenarios = [
        ("tudo certo, só a chave correta", item, resposta([chave])),
        ("critérios mistos", item, resposta([chave], mesmo_conteudo=False, concorda_com_comando=False, qualidade=2)),
        ("alternativa copiada do texto-base", copiado, resposta([chave])),
        ("várias corretas, sem a chave", item, resposta(outras)),
        ("juiz falhou ou não rodou", item, None),
    ]
    casos = []
    for nome, it, bruto in cenarios:
        copiou = texto.copiada_do_texto(base["question"]["stem"], it["alternatives"])
        veredito = juiz.decidir(bruto, it["derivedKey"], copiou) if bruto else None
        casos.append({"caso": nome, "item": {k: it[k] for k in ("question", "alternatives", "derivedKey")},
                      "base": base["question"], "documento": juiz.documento(it, base), "respostaDoModelo": bruto,
                      "copiaTexto": copiou, "veredito": veredito,
                      "atributos": atributos_juiz.atributos(veredito, it["derivedKey"])})
    reais = []
    for v in list(atributos_juiz.ler(lote / atributos_juiz.PASTA / "llama-3.1-8b.jsonl").values())[:n_reais]:
        chave_real = itens[v["itemId"]]["derivedKey"]
        reais.append({"itemId": v["itemId"], "derivedKey": chave_real, "veredito": v,
                      "atributos": atributos_juiz.atributos(v, chave_real)})

    def resposta_cega(corretas, **extras):
        return {"corretas": list(corretas), "melhor_letra": corretas[0] if corretas else "",
                "confianca_unica": 0.9 if len(corretas) == 1 else 0.2,
                "mesmo_conteudo": 1, "independente": 1, "concorda_comando": 1, "mantem_area": 1,
                "copia_texto": 0, "qualidade": 3, "p_invalida": 0.1 if len(corretas) == 1 else 0.8, **extras}

    cenarios_cegos = [
        ("cego: tudo certo, só a chave correta", item, resposta_cega([chave])),
        ("cego: critérios mistos", item, resposta_cega([chave], mesmo_conteudo=0, concorda_comando=0, qualidade=2)),
        ("cego: alternativa copiada do texto-base", copiado, resposta_cega([chave])),
        ("cego: cópia marcada pelo modelo", item, resposta_cega([chave], copia_texto=1)),
        ("cego: várias corretas, sem a chave", item, resposta_cega(outras)),
        ("cego: juiz falhou ou não rodou", item, None),
    ]
    casos_cegos = []
    for nome, it, bruto in cenarios_cegos:
        copiou = texto.copiada_do_texto(base["question"]["stem"], it["alternatives"])
        veredito = juiz.decidir(bruto, it["derivedKey"], copiou, cego=True) if bruto else None
        casos_cegos.append({"caso": nome, "item": {k: it[k] for k in ("question", "alternatives", "derivedKey")},
                            "base": base["question"], "documento": juiz.documento(it, base, cego=True),
                            "respostaDoModelo": bruto, "copiaTexto": copiou, "veredito": veredito,
                            "atributos": atributos_juiz.atributos(veredito, it["derivedKey"])})
    reais_cegos = []
    for v in list(atributos_juiz.ler(lote / atributos_juiz.PASTA / "gemma4-e4b.jsonl").values())[:n_reais]:
        chave_real = itens[v["itemId"]]["derivedKey"]
        reais_cegos.append({"itemId": v["itemId"], "derivedKey": chave_real, "veredito": v,
                            "atributos": atributos_juiz.atributos(v, chave_real)})

    return {"instrucoes": juiz.INSTRUCOES_JUIZ, "prompt": atributos_juiz.versao_do_prompt(),
            "esquema": juiz.ESQUEMA_JUIZ, "nomes": atributos_juiz.nomes(["llama-3.1-8b"]),
            "casos": casos, "vereditosReais": reais,
            "cego": {"instrucoes": juiz.INSTRUCOES_JUIZ_CEGO, "prompt": atributos_juiz.versao_do_prompt(cego=True),
                     "esquema": juiz.ESQUEMA_JUIZ_CEGO, "casos": casos_cegos, "vereditosReais": reais_cegos}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saida", type=Path, required=True, help="classificadores exportados e o P(inválida) da biblioteca")
    ap.add_argument("--juiz", type=Path, help="contrato do juiz local: resposta crua, veredito e atributos juiz_*")
    ap.add_argument("--lexicais", type=Path, help="itens e os 34 atributos lexicais que o app tem de reproduzir")
    ap.add_argument("--dados", type=Path, default=Path(__file__).resolve().parents[2] / "data",
                    help="pasta data/ com input/<lote>/ (para --lexicais)")
    args = ap.parse_args()
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(json.dumps(gerar(), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"gravei {args.saida}")
    if args.juiz:
        args.juiz.parent.mkdir(parents=True, exist_ok=True)
        args.juiz.write_text(json.dumps(gerar_juiz(args.dados), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"gravei {args.juiz}")
    if args.lexicais:
        args.lexicais.parent.mkdir(parents=True, exist_ok=True)
        args.lexicais.write_text(json.dumps(gerar_lexicais(args.dados), separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"gravei {args.lexicais}")


if __name__ == "__main__":
    main()
