"""Gera as figuras, as tabelas e o numeros.tex do relatório a partir de resultados/.

numeros.tex é a única fonte dos números do texto: para atualizar depois de um novo treino, rode
rodar-experimentos.sh (e coletar.py, se os dados mudaram) e depois este script. Nada aqui é digitado à mão,
a não ser a lista MANUAIS, que traz os valores que só existem em ADRs ou em pull requests.

Uso (precisa de matplotlib e numpy; a imagem logbook-ml-treino já tem):
  python3 reports/relatorio-sbc/figuras.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AQUI = Path(__file__).resolve().parent
RES, FIG = AQUI / "resultados", AQUI / "figuras"

AZUL, LARANJA, VERDE, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
CINZA, TINTA = "#8a8983", "#0b0b0b"
AREAS = ["linguagens", "humanas", "natureza", "matematica"]
NOME_AREA = {"linguagens": "Linguagens", "humanas": "Humanas", "natureza": "Natureza", "matematica": "Matemática"}
COR_AREA = dict(zip(AREAS, [AZUL, LARANJA, VERDE, AMARELO]))
FAMILIAS = {"majority": "Classe majoritária", "similarity_rule": "Regra de similaridade",
            "logistic_regression": "Regressão Logística", "knn": "KNN", "decision_tree": "Árvore de Decisão",
            "random_forest": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
CONFIGS = {"juiz-llama": "juiz Llama 3.1 8B", "juiz-gemma4": "Gemma 4 E4B (cego)",
           "juiz-qwen": "juiz Qwen3 14B (recall)", "painel": "painel de 4 juízes",
           "juiz-qwen-aceite": "Qwen3, limiar de aceite"}
SUFIXOS = {"juiz-llama": "Llama", "juiz-gemma4": "GemmaQuatro", "juiz-qwen": "Qwen",
           "painel": "Painel", "juiz-qwen-aceite": "Aceite"}
# Rodadas que só existem registradas em ADRs (sem artefato salvo): (rótulo, AUC na CV, AUC no teste, IC95, ADR).
ADRS = [
    ("só texto (42 atributos)", 0.49, 0.56, None, "0027"),
    ("texto + solucionador", 0.56, 0.56, (0.42, 0.70), "0027"),
    ("texto + solucionador + flags", 0.63, 0.61, (0.43, 0.76), "0027"),
    ("área + juiz Ministral 8B", 0.56, 0.63, (0.49, 0.76), "0029"),
    ("área + juiz Llama 3.1 8B", 0.50, 0.66, (0.53, 0.79), "0029"),
    ("área + juiz Qwen3 14B", 0.57, 0.68, (0.56, 0.81), "0029"),
    ("área + painel de 4 juízes", 0.58, 0.70, (0.56, 0.82), "0029"),
    ("área + juiz hy4 (só API)", 0.72, 0.72, (0.60, 0.84), "0029"),
]
FALHAS = {"resposta_unica": "resposta única", "consistente_gabarito": "consistente com o gabarito",
          "independente": "independente", "nao_copia_texto": "não copia o texto", "mesmo_conteudo": "mesmo conteúdo",
          "mantem_a_area": "mantém a área", "concorda_com_comando": "concorda com o comando"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": CINZA, "axes.axisbelow": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.5, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
LARGURA = 5.9  # largura do texto do template SBC, em polegadas


def salvar(fig, nome):
    fig.savefig(FIG / f"{nome}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def br(v, casas=2):
    return f"{v:.{casas}f}".replace(".", "{,}")


def pct(v, casas=1):
    return br(100 * v, casas) + "\\%"


def mil(v):
    return f"{v:,}".replace(",", ".")


# ------------------------------------------------------------------ EDA

def fig_composicao(e):
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.4), gridspec_kw={"width_ratios": [1.7, 1]})
    anos = e["edicoes"]
    x, base = np.arange(len(anos)), np.zeros(len(anos))
    for area in AREAS:
        v = np.array([e["edicao_area"][ano].get(area, 0) for ano in anos])
        a.bar(x, v, bottom=base, color=COR_AREA[area], label=NOME_AREA[area], width=0.75,
              edgecolor="white", linewidth=0.5)
        base += v
    for i, ano in enumerate(anos):
        if ano == "2024":
            a.annotate("teste", (i, base[i]), ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    a.set_xticks(x, anos, rotation=60)
    a.set_ylabel("questões só de texto")
    a.set_ylim(0, base.max() * 1.55)
    a.set_yticks(range(0, 251, 50))
    a.legend(ncol=2, loc="upper left", handlelength=1, columnspacing=0.8)
    a.set_title("(a) Composição por edição e área")
    b.plot(x, [100 * e["imagem_por_edicao"][ano] for ano in anos], color=AZUL, marker="o", markersize=3.5, lw=1.5)
    b.set_xticks(x, anos, rotation=60)
    b.set_ylabel("% que depende de imagem")
    b.grid(axis="y")
    b.set_title("(b) Questões excluídas")
    fig.tight_layout(w_pad=1.5)
    salvar(fig, "eda-composicao")


def fig_tamanho(e):
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.3))
    caixas = a.boxplot([e["palavras_por_area"][x] for x in AREAS], showfliers=False, patch_artist=True, widths=0.6,
                       medianprops={"color": TINTA, "linewidth": 1.2})
    for caixa, area in zip(caixas["boxes"], AREAS):
        caixa.set(facecolor=COR_AREA[area], alpha=0.75, linewidth=0.6)
    a.set_xticks(range(1, 5), [NOME_AREA[x] for x in AREAS])
    a.set_ylabel("palavras no enunciado")
    a.grid(axis="y")
    a.set_title("(a) Tamanho por área")
    bins = np.linspace(0, 300, 31)
    b.hist(e["palavras_dev"], bins=bins, density=True, color=AZUL, alpha=0.55, label="desenvolvimento")
    b.hist(e["palavras_teste"], bins=bins, density=True, histtype="step", color=LARANJA, lw=1.4,
           label="teste (2024)")
    b.set_xlabel("palavras no enunciado")
    b.set_ylabel("densidade")
    b.legend()
    b.set_title("(b) Desenvolvimento e teste")
    fig.tight_layout(w_pad=1.5)
    salvar(fig, "eda-tamanho")


def fig_atalhos(e):
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.0))
    letras = list(e["letra"])
    a.bar(letras, [100 * e["letra"][x] for x in letras], color=AZUL, width=0.6)
    a.axhline(20, color=CINZA, ls="--", lw=0.9)
    a.annotate("uniforme (20%)", (4.4, 20.6), ha="right", fontsize=7)
    a.set_ylim(0, 25)
    a.set_ylabel("% das questões")
    a.set_title("(a) Letra do gabarito")
    chaves = [("maior", "mais longa"), ("igual", "igual"), ("menor", "mais curta")]
    valores = [100 * e["certa_vs_erradas"][k] for k, _ in chaves]
    barras = b.barh([n for _, n in chaves], valores, color=AZUL, height=0.6)
    b.bar_label(barras, labels=[f"{v:.1f}%".replace(".", ",") for v in valores], padding=2, fontsize=7.5)
    b.set_xlim(0, 45)
    b.invert_yaxis()
    b.set_xlabel("% das questões")
    b.set_title("(b) Alternativa certa vs. média das erradas")
    fig.tight_layout(w_pad=1.5)
    salvar(fig, "eda-atalhos")


def fig_rotulos(l):
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.3), gridspec_kw={"width_ratios": [1, 1.15]})
    taxas = [100 * l["areas"][x]["invalidos"] / (l["areas"][x]["invalidos"] + l["areas"][x]["validos"]) for x in AREAS]
    barras = a.bar([NOME_AREA[x] for x in AREAS], taxas, color=[COR_AREA[x] for x in AREAS], width=0.65)
    a.bar_label(barras, labels=[f"{t:.0f}%" for t in taxas], fontsize=7.5, padding=1)
    geral = 100 * l["invalidos"] / l["itens"]
    a.axhline(geral, color=CINZA, ls="--", lw=0.9)
    a.set_ylim(0, 55)
    a.set_ylabel("% de itens inválidos")
    a.set_title("(a) Inválidas por área")
    a.tick_params(axis="x", rotation=30)
    ordem = sorted(l["falhas"], key=lambda k: -l["falhas"][k])
    barras = b.barh([FALHAS[k] for k in ordem], [l["falhas"][k] for k in ordem], color=AZUL, height=0.65)
    b.bar_label(barras, padding=2, fontsize=7.5)
    b.invert_yaxis()
    b.set_xlim(0, max(l["falhas"].values()) * 1.15)
    b.set_xlabel(f"itens inválidos que falham (de {l['invalidos']})")
    b.set_title("(b) Critério violado")
    fig.tight_layout(w_pad=1.0)
    salvar(fig, "eda-rotulos")


def fig_atributos(l):
    nomes = list(l["distribuicoes"])
    rotulos = {"cos_answer_correct": "cos(resposta, gabarito da base)",
               "margin_correct_minus_wrong": "margem certa − errada",
               "resp_apoio_no_texto": "apoio da resposta no texto-base",
               "resp_razao_comprimento": "comprimento resposta / distratores"}
    fig, eixos = plt.subplots(2, 2, figsize=(LARGURA, 3.4))
    for ax, nome in zip(eixos.ravel(), nomes):
        d = l["distribuicoes"][nome]
        tudo = np.array(d["validos"] + d["invalidos"])
        bins = np.linspace(tudo.min(), np.percentile(tudo, 99), 25)
        ax.hist(d["validos"], bins=bins, density=True, color=AZUL, alpha=0.55, label="válidas")
        ax.hist(d["invalidos"], bins=bins, density=True, histtype="step", color=LARANJA, lw=1.4, label="inválidas")
        ax.set_title(f"{rotulos.get(nome, nome)} (AUC {l['auc_por_atributo_dev'][nome]:.2f})".replace(".", ","),
                     fontsize=8)
        ax.set_yticks([])
    eixos[0, 0].legend()
    fig.tight_layout()
    salvar(fig, "eda-atributos")


def fig_auc_atributos(l):
    valores = {k: v for k, v in l["auc_por_atributo_dev"].items() if v is not None}
    fig, ax = plt.subplots(figsize=(LARGURA, 1.7))
    v = np.sort(np.array(list(valores.values())))
    ax.axvspan(0.45, 0.55, color="#efeeea")
    ax.axvline(0.5, color=CINZA, lw=0.9, ls="--")
    ax.hist(v, bins=np.arange(0.40, 0.62, 0.01), color=AZUL, edgecolor="white", linewidth=0.5)
    ax.set_xlim(0.30, 0.70)
    ax.set_xlabel("ROC-AUC de cada atributo sozinho (desenvolvimento)")
    ax.set_ylabel("atributos")
    salvar(fig, "eda-auc-atributos")


# ------------------------------------------------------------------ resultados

def selecionado(t):
    r = t["relatorio"]
    return next(x for x in r["results"] if x["family"] == r["selected"])


def familia(t, nome):
    return next(x for x in t["relatorio"]["results"] if x["family"] == nome)


def matriz_de(bloco, invalidos):
    """Matriz de confusão a partir do que a rodada gravou: recall, taxa de rejeição e n. Confere com a precisão."""
    n = bloco["n"]
    tp, previstos = round(bloco["recall"] * invalidos), round(bloco["rejectionRate"] * n)
    fp = previstos - tp
    assert previstos == 0 or abs(tp / previstos - bloco["precision"]) < 1e-6, bloco
    return np.array([[tp, invalidos - tp], [fp, n - invalidos - fp]])


def fig_auc_configs(treinos):
    rodadas = [n for n in CONFIGS if n in treinos]
    total = len(ADRS) + len(rodadas)
    fig, ax = plt.subplots(figsize=(LARGURA, 3.6))
    for i, (_, _, auc, ic, _) in enumerate(ADRS):
        erro = [[auc - ic[0]], [ic[1] - auc]] if ic else None
        ax.errorbar(auc, i, xerr=erro, fmt="D", mfc="white", color=CINZA, ms=4, lw=1.1, capsize=2,
                    label="registrado em ADR" if i == 0 else None)
    for j, n in enumerate(rodadas):
        i, t = len(ADRS) + j, treinos[n]
        v = t["escolhido"]
        ax.errorbar(v["rocAuc"], i - 0.14, xerr=[[v["rocAuc"] - v["ic95"][0]], [v["ic95"][1] - v["rocAuc"]]],
                    fmt="s", color=LARANJA, ms=4, lw=1.1, capsize=2,
                    label="rodada salva: família escolhida pela CV" if j == 0 else None)
        ax.plot(familia(t, "logistic_regression")["test"]["rocAuc"], i + 0.2, "o", color=AZUL, ms=4,
                label="rodada salva: Regressão Logística (sem IC)" if j == 0 else None)
    prior = treinos[rodadas[0]]["priorTeste"]
    ax.axvline(prior, color=TINTA, ls="--", lw=0.9)
    ax.annotate("prior por área", (prior, -0.8), fontsize=7, ha="left", xytext=(3, 0), textcoords="offset points")
    ax.axvline(0.5, color=CINZA, ls=":", lw=0.9)
    ax.axhline(len(ADRS) - 0.5, color="#e4e3df", lw=0.8)
    rotulos = [a[0] for a in ADRS] + [f"área/cópia + {CONFIGS[n]}" for n in rodadas]
    ax.set_yticks(range(total), rotulos)
    ax.set_ylim(total - 0.4, -1.1)
    ax.set_xlim(0.38, 0.86)
    ax.set_xlabel("ROC-AUC no teste ENEM 2024")
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, 1.17), ncol=2, columnspacing=1)
    salvar(fig, "res-auc-configs")


def fig_confusao(treinos, nomes, invalidos_dev, invalidos_teste):
    fig, eixos = plt.subplots(2, len(nomes), figsize=(LARGURA, 3.4))
    for j, n in enumerate(nomes):
        s = selecionado(treinos[n])
        for i, (parte, titulo, inv) in enumerate((("cv", "CV (dev)", invalidos_dev),
                                                  ("test", "teste 2024", invalidos_teste))):
            m = matriz_de(s[parte], inv)
            ax = eixos[i, j]
            frac = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
            ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, str(m[a, b]), ha="center", va="center", fontsize=9,
                            color="white" if frac[a, b] > 0.55 else TINTA)
            ax.set_xticks([0, 1], ["inv.", "vál."])
            ax.set_yticks([0, 1], ["inv.", "vál."] if j == 0 else ["", ""])
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(f"{CONFIGS[n]}\n{FAMILIAS[s['family']]}", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{titulo}\nrótulo")
            if i == 1:
                ax.set_xlabel("previsto")
    fig.tight_layout(w_pad=0.6)
    salvar(fig, "res-confusao")


def fig_pr(treinos, nomes):
    fig, ax = plt.subplots(figsize=(LARGURA * 0.75, 2.5))
    estilos = [(AZUL, "-"), (LARANJA, "--"), (VERDE, "-.")]
    for n, (cor, ls) in zip(nomes, estilos):
        c = treinos[n]["escolhido"]["prCurve"]
        s = selecionado(treinos[n])
        ax.step(c["recall"], c["precision"], where="pre", color=cor, ls=ls, lw=1.4,
                label=f"{CONFIGS[n]}, {FAMILIAS[s['family']]} (AP {br_txt(s['test']['prAuc'])})")
    prev = treinos[nomes[0]]["escolhido"]["prCurve"]["prevalence"]
    ax.axhline(prev, color=CINZA, ls=":", lw=1)
    ax.annotate("prevalência de inválidas", (0.02, prev - 0.07), fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall da classe inválida")
    ax.set_ylabel("precisão")
    ax.grid()
    ax.legend(loc="upper right", fontsize=6.8)
    salvar(fig, "res-pr")


def fig_sobreajuste(treinos, nomes, grade_de):
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(nomes))
    series = [("no próprio treino", LARANJA, [treinos[n]["escolhido"]["devRocAuc"] for n in nomes]),
              ("validação cruzada", AZUL, [selecionado(treinos[n])["cv"]["rocAuc"] for n in nomes]),
              ("teste 2024", VERDE, [treinos[n]["escolhido"]["rocAuc"] for n in nomes])]
    for k, (rotulo, cor, valores) in enumerate(series):
        a.bar(x + (k - 1) * 0.27, valores, width=0.25, color=cor, label=rotulo)
    a.axhline(0.5, color=CINZA, ls=":", lw=0.9)
    a.set_xticks(x, [{"juiz-llama": "Llama", "juiz-gemma4": "Gemma4\ncego", "juiz-qwen": "Qwen3\nrecall",
                      "painel": "painel", "juiz-qwen-aceite": "Qwen3\naceite"}[n] for n in nomes])
    a.set_ylim(0, 1.25)
    a.set_yticks(np.arange(0, 1.01, 0.2))
    a.set_ylabel("ROC-AUC")
    a.legend(loc="upper left", fontsize=7)
    a.set_title("(a) Modelo escolhido")
    linhas = []
    for r in treinos[grade_de]["relatorio"]["results"]:
        if not r["baseline"]:
            linhas += [(FAMILIAS[r["family"]], g, g["params"] == r["params"]) for g in r["grid"]]
    for i, (_, g, melhor) in enumerate(linhas):
        b.errorbar(g["cvF1Mean"], i, xerr=g["cvF1Std"], fmt="o", color=LARANJA if melhor else AZUL, ms=2.8,
                   lw=0.8, capsize=1.2)
    inicio, marcas, nomes_f = 0, [], []
    for f in dict.fromkeys(l[0] for l in linhas):
        n = sum(l[0] == f for l in linhas)
        marcas.append(inicio + (n - 1) / 2)
        nomes_f.append(f)
        inicio += n
        b.axhline(inicio - 0.5, color="#e4e3df", lw=0.8)
    b.set_yticks(marcas, nomes_f)
    b.set_ylim(len(linhas) - 0.5, -0.5)
    b.set_xlabel("F1 na validação cruzada (média ± desvio)")
    b.set_title(f"(b) Toda a grade: {CONFIGS[grade_de]}")
    fig.tight_layout(w_pad=0.8)
    salvar(fig, "res-sobreajuste")


# ------------------------------------------------------------------ números e tabelas

# Valores que não saem de resultados/: só existem em ADRs ou pull requests, ou são julgamentos já registrados.
MANUAIS = {
    "kappaRubrica": ("0{,}45", "ADR 0027: releitura cega dos 70 itens de teste"),
    "concordaRubrica": ("53 de 70", "ADR 0027"),
    "solverEnem": ("97\\%", "ADR 0027: MiniMax M4 em 100 itens oficiais"),
    "mlflowBaseline": ("14", "mlruns/mlflow.db do checkout principal, rodadas silver de 2026-12-02"),
    "mlflowComparacao": ("42", "idem"),
    "mlflowHiper": ("168", "idem"),
    "mlflowModelo": ("14", "idem"),
    "mlflowVersoes": ("7", "idem: versões no Registry, em Staging"),
}


def br_txt(v, casas=2):
    return f"{v:.{casas}f}".replace(".", ",")


def intervalo(v):
    return "[" + "; ".join(br(x) for x in v) + "]"


def macros(d, treinos):
    e, l, p = d["enem"], d["lote"], d["piloto"]
    m = {
        "nRegistros": mil(e["registros"]), "nTexto": mil(e["so_texto"]), "nImagem": str(e["com_imagem"]),
        "nTextoDev": mil(e["dev_so_texto"]), "nTextoTeste": str(e["teste_so_texto"]),
        "nItens": str(l["itens"]), "nValidos": str(l["validos"]), "nInvalidos": str(l["invalidos"]),
        "pctInvalidos": pct(l["invalidos"] / l["itens"], 0),
        "nDev": str(l["partes"]["dev"]["validos"] + l["partes"]["dev"]["invalidos"]),
        "nDevInvalidos": str(l["partes"]["dev"]["invalidos"]),
        "nTeste": str(l["partes"]["test"]["validos"] + l["partes"]["test"]["invalidos"]),
        "nTesteInvalidos": str(l["partes"]["test"]["invalidos"]),
        "nBasesDev": str(l["partes"]["dev"]["bases"]), "nBasesTeste": str(l["partes"]["test"]["bases"]),
        "nRespostaUnica": str(l["falhas"]["resposta_unica"]), "nAtributos": str(l["n_atributos"]),
        "aucAtributoMin": br(min(v for v in l["auc_por_atributo_dev"].values() if v is not None)),
        "aucAtributoMax": br(max(v for v in l["auc_por_atributo_dev"].values() if v is not None)),
        "kappaPiloto": br(p["questao_valida"]), "nPiloto": str(p["pareados"]),
        "resDisparos": str(l["resolvedor"]["disparos"]),
        "resDisparosInvalidos": str(l["resolvedor"]["disparos_invalidos"]),
        "resInvalidos": str(l["resolvedor"]["invalidos_respondidos"]),
        "resRespondidos": str(l["resolvedor"]["respondidos"]),
        "origemPiloto": str(l["origem"]["piloto A"]), "origemPre": str(l["origem"]["pre-rotulo aceito"]),
        "origemCorrigido": str(l["origem"]["corrigido na revisao"]),
        "origemEscopo": str(l["origem"]["fora do escopo do ENEM"]),
        "viesMudaram": str(d["vies"]["mudaram"]), "viesMudaramTeste": str(d["vies"]["mudaram_teste"]),
        "adrTextoCv": br(ADRS[0][1]), "adrTextoTeste": br(ADRS[0][2]),
        "adrSolFlagsTeste": br(ADRS[2][2]), "adrSolFlagsIc": intervalo(ADRS[2][3]),
        "adrPainelTeste": br(ADRS[6][2]), "adrPainelIc": intervalo(ADRS[6][3]),
        "adrQwenTeste": br(ADRS[5][2]), "adrLlamaTeste": br(ADRS[4][2]), "adrMinistralTeste": br(ADRS[3][2]),
    }
    for chave, (valor, _) in MANUAIS.items():
        m[chave] = valor
    for nome, s in SUFIXOS.items():
        t = treinos.get(nome)
        if not t:
            continue
        sel, lr, v = selecionado(t), familia(t, "logistic_regression"), t["escolhido"]
        m.update({
            f"famSel{s}": FAMILIAS[sel["family"]], f"aucCvSel{s}": br(sel["cv"]["rocAuc"]),
            f"aucTesteSel{s}": br(v["rocAuc"]), f"icSel{s}": intervalo(v["ic95"]),
            f"deltaSel{s}": br(v["deltaPrior"]), f"icDeltaSel{s}": intervalo(v["deltaPriorIc95"]),
            f"aucDevSel{s}": br(v["devRocAuc"]), f"fSel{s}": br(sel["test"]["f1"]),
            f"recSel{s}": br(sel["test"]["recall"]), f"precSel{s}": br(sel["test"]["precision"]),
            f"rejSel{s}": pct(sel["test"]["rejectionRate"], 0),
            f"aucTesteLr{s}": br(lr["test"]["rocAuc"]), f"aucCvLr{s}": br(lr["cv"]["rocAuc"]),
        })
    rodadas = [treinos[n] for n in CONFIGS if n in treinos]
    escolhidos = [t["escolhido"]["rocAuc"] for t in rodadas]
    m["selTesteMin"], m["selTesteMax"] = br(min(escolhidos)), br(max(escolhidos))
    lr_teste = [familia(t, "logistic_regression")["test"]["rocAuc"] for t in rodadas]
    lr_cv = [familia(t, "logistic_regression")["cv"]["rocAuc"] for t in rodadas]
    m["aucTesteLrMax"] = br(max(lr_teste))
    m["aucCvLrMin"], m["aucCvLrMax"] = br(min(lr_cv)), br(max(lr_cv))
    devs = [t["escolhido"]["devRocAuc"] for t in rodadas]
    cvs = [selecionado(t)["cv"]["rocAuc"] for t in rodadas]
    m["devMin"], m["devMax"], m["cvMin"], m["cvMax"] = br(min(devs)), br(max(devs)), br(min(cvs)), br(max(cvs))
    ref = treinos["juiz-qwen"]
    m["priorTeste"] = br(ref["priorTeste"])
    m["priorCv"] = br(ref["relatorio"]["priorBaseline"]["cvRocAuc"])
    # F1 de quem barra tudo (precisão = prevalência de inválidas, recall 1): o piso trivial do F1.
    for chave, parte in (("trivialFCv", "dev"), ("trivialFTeste", "test")):
        prevalencia = l["partes"][parte]["invalidos"] / sum(l["partes"][parte][k] for k in ("validos", "invalidos"))
        m[chave] = br(2 * prevalencia / (1 + prevalencia))
    regra = next((x for x in ref["relatorio"]["results"] if x["family"] == "similarity_rule"), None)
    m["regraF"] = br(regra["test"]["f1"]) if regra else "0{,}47"
    m["regraAuc"] = br(regra["test"]["rocAuc"]) if regra else "0{,}47"
    ac = treinos["juiz-qwen-aceite"]
    m["grupoEmbCv"], m["grupoEmbTeste"] = "0{,}50", "0{,}53"
    for g in ac["relatorio"]["featureGroups"]["groups"]:
        nome = {"embeddings": "Emb", "lexicais": "Lex", "juiz": "Juiz", "todos": "Todos"}[g["key"]]
        m[f"grupo{nome}Cv"], m[f"grupo{nome}Teste"] = br(g["cvRocAuc"]), br(g["testRocAuc"])
    f = ac["filtro"]
    m.update({
        "filtroSem": pct(f["invalidServedWithout"]), "filtroCom": pct(1 - f["validServedWith"]),
        "filtroServidas": str(f["served"]), "filtroGanho": br(f["gain"]), "filtroGanhoIc": intervalo(f["ci95"]["gain"]),
        "filtroValidasMantidas": pct(f["validKept"], 0), "filtroBloqueadas": pct(f["invalidBlocked"], 0),
    })
    g4 = treinos["juiz-gemma4"]
    fg4 = g4["filtro"]
    m.update({
        "gemmaFiltroCom": pct(1 - fg4["validServedWith"]),
        "gemmaFiltroServidas": str(fg4["served"]),
        "gemmaFiltroGanhoPp": br(100 * fg4["gain"], 1),
        "gemmaFiltroValidasMantidas": pct(fg4["validKept"], 0),
        "gemmaFiltroBloqueadas": pct(fg4["invalidBlocked"], 0),
    })
    bon = (g4.get("bestOfN") or {}).get("all")
    if bon:
        mat = g4["bestOfN"].get("matematica") or {}
        m.update({
            "bonBases": str(bon["baseQuestions"]),
            "bonMediaCand": br(bon["meanCandidates"], 1),
            "bonSorteio": pct(bon["randomPickValid"]),
            "bonEscolha": pct(bon["bestPickValid"]),
            "bonGanhoPp": f"{100 * bon['bestPickGain']:+.1f}".replace(".", "{,}"),
            "bonGanhoIcPp": "[" + "; ".join(f"{100 * x:+.1f}".replace(".", "{,}") for x in bon["ci95"]["bestPickGain"]) + "]",
            "bonReserva": pct(bon["fallbackRate"]),
            "bonComReserva": pct(bon["validWithFallback"]),
            "bonComReservaPp": f"{100 * bon['withFallbackGain']:+.1f}".replace(".", "{,}"),
            "bonComReservaIcPp": "[" + "; ".join(f"{100 * x:+.1f}".replace(".", "{,}") for x in bon["ci95"]["withFallbackGain"]) + "]",
            "bonMatSorteio": pct(mat["randomPickValid"]),
            "bonMatEscolha": pct(mat["bestPickValid"]),
            "bonMatGanhoPp": f"{100 * mat['bestPickGain']:+.1f}".replace(".", "{,}"),
            "bonMatIcPp": "[" + "; ".join(f"{100 * x:+.1f}".replace(".", "{,}") for x in mat["ci95"]["bestPickGain"]) + "]",
        })
    return m


def tabela_familias(t, caminho):
    linhas = []
    resultados = t["relatorio"]["results"]
    ultimo_base = max((i for i, x in enumerate(resultados) if x["baseline"]), default=-1)
    for idx, x in enumerate(resultados):
        n, lg = x.get("nestedCv") or {}, x.get("logo")
        nome = FAMILIAS[x["family"]] + (r"$^{\star}$" if x["family"] == t["relatorio"]["selected"] else "")
        linhas.append(" & ".join([
            nome, f"{br(x['cvF1Mean'])}$\\pm${br(x['cvF1Std'])}",
            br(n["f1Mean"]) if n else "--", br(lg["f1"]) if lg and not x["baseline"] else "--",
            br(x["cv"]["rocAuc"]), br(x["test"]["precision"]), br(x["test"]["recall"]), br(x["test"]["f1"]),
            br(x["test"]["prAuc"]), br(x["test"]["rocAuc"]), br(x["test"]["brier"])]) + r" \\")
        if idx == ultimo_base:
            linhas.append(r"\midrule")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tabela_grade(t, caminho):
    linhas = []
    for x in t["relatorio"]["results"]:
        if x["baseline"]:
            continue
        valores = [g["cvF1Mean"] for g in x["grid"]]
        escolhida = (x["params"].replace("n_estimators=", "árvores=").replace("max_depth=", "prof.=")
                     .replace(",learning_rate=0.05", "").replace("min_leaf=", "folha=").replace(",", ", "))
        linhas.append(f"{FAMILIAS[x['family']]} & {len(x['grid'])} & {br(min(valores))}--{br(max(valores))} & "
                      f"{escolhida} & {br(x['threshold'])} \\\\")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tabela_configs(treinos, caminho):
    linhas = []
    for nome, rotulo in CONFIGS.items():
        t = treinos.get(nome)
        if not t:
            continue
        sel, v = selecionado(t), t["escolhido"]
        linhas.append(" & ".join([
            rotulo, str(t["nAtributos"]), FAMILIAS[sel["family"]], br(sel["cv"]["rocAuc"]),
            f"{br(v['rocAuc'])} {intervalo(v['ic95'])}",
            f"{br(v['deltaPrior'])} {intervalo(v['deltaPriorIc95'])}",
            br(sel["test"]["f1"]), pct(sel["test"]["rejectionRate"], 0)]) + r" \\")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tabela_bestofn(t, caminho):
    bon = t.get("bestOfN") or {}
    escopos = [("all", "Todas as áreas"), ("linguagens", "Linguagens"), ("humanas", "Humanas"),
               ("natureza", "Ciências da Natureza"), ("matematica", "Matemática")]
    linhas = []
    for idx, (chave, rotulo) in enumerate(escopos):
        b = bon.get(chave)
        if not b:
            continue
        ganho = f"{100 * b['bestPickGain']:+.1f}".replace(".", "{,}")
        ganho_fb = f"{100 * b['withFallbackGain']:+.1f}".replace(".", "{,}")
        linhas.append(" & ".join([
            rotulo, str(b["baseQuestions"]), br(b["meanCandidates"], 1),
            pct(b["randomPickValid"]), pct(b["bestPickValid"]), ganho,
            pct(b["fallbackRate"]), pct(b["validWithFallback"]), ganho_fb]) + r" \\")
        if idx == 0:
            linhas.append(r"\midrule")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tabela_juizes(l, caminho):
    nomes = {"hy4-flash": "hy4-flash (API)", "qwen3-14b": "Qwen3 14B", "gemma4-e4b": "Gemma 4 E4B (cego)",
             "llama-3.1-8b": "Llama 3.1 8B", "ministral-8b": "Ministral 8B", "gemma-3-12b": "Gemma 3 12B"}
    linhas = []
    for chave, rotulo in nomes.items():
        j = l["juizes"][chave]
        c = j["todos"]
        linhas.append(" & ".join([
            rotulo, str(c["n"]), str(c["tp"]), str(c["fp"]), str(c["fn"]), str(c["tn"]),
            br(c["tp"] / max(c["tp"] + c["fp"], 1)), br(c["tp"] / max(c["tp"] + c["fn"], 1)),
            br(c["kappa"]), str(j["test"]["n"])]) + r" \\")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tabela_vies(v, caminho):
    nomes = {"hy4-flash": "hy4-flash (API)", "qwen3-14b": "Qwen3 14B", "llama-3.1-8b": "Llama 3.1 8B",
             "ministral-8b": "Ministral 8B"}
    linhas = [" & ".join([rotulo, br(v["juizes"][k]["antes"]["kappa"]), br(v["juizes"][k]["depois"]["kappa"]),
                          br(v["juizes"][k]["avaliadorA"]["kappa"]), str(v["juizes"][k]["avaliadorA"]["n"])]) + r" \\"
              for k, rotulo in nomes.items()]
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def componentes(o, m, pasta):
    g, r, rag, soc, tr = o["geracao"], o["geracaoReal"], o["rag"], o["socratico"], o["socraticoTreino"]
    m.update({
        "gerN": str(g["n"]), "gerFormato": pct(g["formato"] / g["n"], 0), "gerDiversas": pct(g["diversas"] / g["n"]),
        "realEfeito": br(r["efeito"]), "realIcMin": br(r["ic"][0]), "realIcMax": br(r["ic"][1]),
        "realKappaOutro": br(r["kappaOutro"]), "realKappaDeepseek": br(r["kappaDeepseek"]),
        "realKappaRepetido": br(r["kappaRepetido"]),
        "ragEnemHit": br(rag["enem"]["hit_at_8"]), "ragEnemMrr": br(rag["enem"]["mrr"]),
        "ragChatHit": br(rag["general_chat"]["hit_at_8"]), "ragChatMrr": br(rag["general_chat"]["mrr"]),
        "ragEnemN": str(rag["enem"]["queries"]), "ragChatN": str(rag["general_chat"]["queries"]),
        "ragChatTrechos": str(rag["corpus_sizes"]["chat"]),
        "socExemplos": mil(tr["train_examples"]), "socMinutos": str(round(tr["minutes"])),
        "socVram": br(tr["peak_vram_gb"], 1), "socPerda": br(tr["eval_loss"]),
        "socAjustadoMin": pct(min(v["ajustado"] for v in soc.values()), 0),
        "socAjustadoMax": pct(max(v["ajustado"] for v in soc.values()), 0),
        "socBaseMin": pct(min(v["base"] for v in soc.values()), 0),
        "socBaseMax": pct(max(v["base"] for v in soc.values()), 0),
    })
    rotulos = {"pt-nota": "Português, questão na nota", "pt-busca": "Português, com busca",
               "en-nota": "Inglês, questão traduzida", "en-nota-pt": "Aluno em inglês, questão em português",
               "en-busca": "Inglês, com busca"}
    linhas = [f"{rotulos[k]} & {pct(v['ajustado'])} & {pct(v['base'])} & "
              + ("$<0{,}001$" if v["p"] < 0.001 else br(v["p"], 3)) + r" \\" for k, v in soc.items()]
    (pasta / "tabela-socratico.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    d = json.loads((RES / "dados.json").read_text(encoding="utf-8"))
    treinos = {n: json.loads((RES / f"treino-{n}.json").read_text(encoding="utf-8"))
               for n in CONFIGS if (RES / f"treino-{n}.json").exists()}

    fig_composicao(d["enem"])
    fig_tamanho(d["enem"])
    fig_atalhos(d["enem"])
    fig_rotulos(d["lote"])
    fig_atributos(d["lote"])
    fig_auc_atributos(d["lote"])
    tabela_juizes(d["lote"], AQUI / "tabela-juizes.tex")
    tabela_vies(d["vies"], AQUI / "tabela-vies.tex")

    nomes = [n for n in CONFIGS if n in treinos]
    inv = d["lote"]["partes"]
    fig_auc_configs(treinos)
    fig_confusao(treinos, nomes, inv["dev"]["invalidos"], inv["test"]["invalidos"])
    fig_pr(treinos, ["juiz-gemma4", "painel", "juiz-qwen-aceite"])
    fig_sobreajuste(treinos, nomes, "painel")
    tabela_familias(treinos["painel"], AQUI / "tabela-familias-painel.tex")
    tabela_grade(treinos["painel"], AQUI / "tabela-grade.tex")
    tabela_configs(treinos, AQUI / "tabela-configs.tex")
    if "juiz-gemma4" in treinos and treinos["juiz-gemma4"].get("bestOfN"):
        tabela_bestofn(treinos["juiz-gemma4"], AQUI / "tabela-bestofn.tex")

    linhas = ["% Gerado por figuras.py a partir de resultados/. Não edite à mão: rode o script de novo."]
    m = macros(d, treinos)
    componentes(d["outros"], m, AQUI)
    m["gemmaTeste"] = str(d["lote"]["juizes"]["gemma-3-12b"]["test"]["n"])
    for chave, valor in sorted(m.items()):
        origem = f"  % {MANUAIS[chave][1]}" if chave in MANUAIS else ""
        linhas.append(f"\\newcommand{{\\{chave}}}{{{valor}}}{origem}")
    (AQUI / "numeros.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"{len(treinos)} treinos; numeros.tex com {len(linhas) - 2} macros")


if __name__ == "__main__":
    main()
