"""Dashboard das métricas de ML do Logbook.

Lê os relatórios do treino e os que o Logbook (cmd/logbook-ml) grava em data/ e mostra cada
métrica prometida em docs/specs/ml-track.md: gráficos por área, a tabela de
metas e as planilhas.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import glossario
import metrics
import servicos

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", HERE.parent / "data"))

# Paleta do design do Logbook (canvas "Logbook Wireframe"). A ordem categórica
# foi validada (faixa de luminosidade, croma, separação para daltonismo, contraste).
INK, INK2, MUTED = "#1B2527", "#526064", "#7F8B8C"
BG, CARD, SURFACE, BORDER, GRID = "#F4F6F6", "#FFFFFF", "#ECEFEF", "#D0D7D7", "#E1E6E6"
PRIMARY, SEL = "#1F5F68", "#FFD9C9"
CAT = ["#0087A0", "#C96350", "#7A4E86", "#9A7A2E"]   # teal, argila, roxo, ocre
WITH, WITHOUT = CAT[0], "#9AA6A7"                     # com o modelo / sem o modelo (referência neutra)
OK_C, BAD_C = "#4E7F3A", "#B5452F"

STATUS = {
    metrics.OK: ("atingiu", OK_C, "●"),
    metrics.FAIL: ("não atingiu", BAD_C, "▲"),
    metrics.INFO: ("informativo", INK2, "◆"),
    metrics.MISSING: ("sem dados", MUTED, "○"),
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=JetBrains+Mono&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input, select {{ font-family: 'Hanken Grotesk', system-ui, sans-serif; }}
.stApp {{ background: {BG}; }}
h1, h2, h3 {{ font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; color: {INK}; letter-spacing: -0.01em; }}
code {{ font-family: 'JetBrains Mono', monospace; }}
[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
.lb-sub {{ color: {INK2}; margin-top: -0.6rem; }}
.lb-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 8px 0 20px; }}
.lb-tile {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(28,35,48,.05), 0 1px 3px rgba(28,35,48,.07); }}
.lb-tile .k {{ color: {INK2}; font-size: 0.82rem; }}
.lb-tile .v {{ font-family: 'Newsreader', Georgia, serif; font-size: 2rem; color: {INK}; line-height: 1.15; }}
.lb-tile .s {{ font-size: 0.8rem; color: {INK2}; }}
.lb-bar {{ height: 6px; border-radius: 3px; background: {GRID}; overflow: hidden; margin-top: 8px; display: flex; gap: 2px; }}
.lb-bar span {{ display: block; height: 100%; }}
.lb-tag {{ display: inline-block; font-size: 0.72rem; font-weight: 600; padding: 2px 8px; border-radius: 999px;
  background: {SEL}; color: #6B3B2C; margin-left: 6px; vertical-align: middle; }}
.lb-empty {{ background: {CARD}; border: 1px dashed {BORDER}; border-radius: 12px; padding: 18px; color: {INK2}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
</style>
"""


def sources() -> dict[str, Path]:
    found = {}
    if metrics.has_any_report(DATA_ROOT):
        found["Última execução (data/)"] = DATA_ROOT
    evals = DATA_ROOT / "evals"
    if evals.is_dir():
        for run in sorted(p for p in evals.glob("*/*") if p.is_dir()):
            found[metrics.sem_silver(f"data/evals/{run.parent.name}/{run.name}")] = run
    if not found:
        found["Última execução (data/)"] = DATA_ROOT
    return found


def fig_base(fig: go.Figure, title: str, height: int = 320, pct: bool = False) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"family": "Newsreader, Georgia, serif", "size": 18, "color": INK}},
        height=height, margin={"l": 8, "r": 8, "t": 48, "b": 8}, paper_bgcolor=CARD, plot_bgcolor=CARD,
        font={"family": "Hanken Grotesk, system-ui, sans-serif", "color": INK2, "size": 13},
        legend={"orientation": "h", "y": -0.18, "x": 0, "title": None}, barcornerradius=4, bargap=0.35,
        bargroupgap=0.08, hoverlabel={"bgcolor": CARD, "bordercolor": BORDER, "font": {"color": INK}},
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont={"color": INK2})
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=BORDER, tickfont={"color": INK2},
                     tickformat=".0%" if pct else None, rangemode="tozero")
    return fig


def target(fig: go.Figure, y: float, label: str, horizontal: bool = True) -> None:
    """Linha tracejada da meta; o rótulo vai para a legenda, para nunca cobrir os valores."""
    line = dict(line_dash="dash", line_color=INK2, line_width=1.5)
    if horizontal:
        fig.add_hline(y=y, **line)
    else:
        fig.add_vline(x=y, **line)
    fig.add_scatter(x=[None], y=[None], mode="lines", name=label, showlegend=True,
                    line={"dash": "dash", "color": INK2, "width": 1.5}, hoverinfo="skip")
    fig.update_layout(showlegend=True)
    for trace in fig.data:
        if not trace.name:
            trace.showlegend = False


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def empty(msg: str) -> None:
    st.markdown(f"<div class='lb-empty'>○ Sem dados ainda: {metrics.sem_silver(msg)}</div>", unsafe_allow_html=True)


def pergunta(texto: str, aba: str) -> None:
    """O topo de cada aba: a pergunta que ela responde e um parágrafo curto, do glossário, sobre o que ela mostra."""
    st.caption(texto)
    st.markdown(glossario.abertura(aba))


def explicar(*chaves: str) -> None:
    """O "O que é isto?" embaixo de um gráfico, tabela ou cartão: o texto de cada chave do glossário.
    Chave que não existe levanta KeyError (test_glossario.py confere todas as chaves usadas aqui)."""
    with st.expander("O que é isto?"):
        st.markdown("\n\n".join(glossario.texto(c) for c in chaves))


def metric_table(section_prefix: str, *chaves: str) -> None:
    items = [m for m in BOARD.metrics if m.section.startswith(section_prefix)]
    if not items:
        return
    frame = pd.DataFrame([{
        "Métrica": m.name, "Valor": m.value if m.value is not None else "—", "Meta": m.target,
        "Situação": f"{STATUS[m.status][2]} {STATUS[m.status][0]}", "Observação": m.note, "Arquivo": m.source,
    } for m in items])
    with st.expander(f"Tabela de metas · {items[0].section}", expanded=False):
        st.dataframe(frame, hide_index=True, use_container_width=True)
        # Dentro de um expander não cabe outro: as explicações entram como texto.
        st.markdown("\n\n".join([glossario.texto("tabela_metas"), *(glossario.texto(c) for c in chaves)]))


AJUDA_SECAO = {
    "Geração": "formato e diversidade das questões geradas pela IA",
    "Rotulagem": "concordância entre dois avaliadores no piloto (κ ≥ 0,60)",
    "Classificador": "o modelo que barra questões inválidas, avaliado no teste 2024",
    "Modelo ENEM": "o que muda para o aluno com e sem o modelo",
    "Modelo socrático": "turnos válidos, vazamento e idioma (nota cega humana pendente)",
    "RAG": "busca no ENEM e nas anotações (julgamento humano das respostas pendente)",
    "Execução": "tempo de resposta na máquina de teste",
}


# A parte das metas que pertence a cada aba opcional: some junto com a aba quando ela não tem dados.
SECAO_DA_ABA = {"socratic": "Modelo socrático", "rag": "RAG", "bench": "Execução"}


def tiles(ocultas: tuple[str, ...] = ()) -> None:
    st.markdown("### Metas")
    st.caption("Cada cartão resume uma parte do projeto: verde = atingidas, vermelho = abaixo da meta e cinza = "
               "avaliação humana ainda pendente. Os detalhes de cada parte estão nas abas acima.")
    html = ["<div class='lb-tiles'>"]
    for section in dict.fromkeys(m.section for m in BOARD.metrics if not m.section.startswith(ocultas)):
        items = [m for m in BOARD.metrics if m.section == section and m.status != metrics.INFO]
        met = sum(m.status == metrics.OK for m in items)
        fail = sum(m.status == metrics.FAIL for m in items)
        miss = sum(m.status == metrics.MISSING for m in items)
        total = max(len(items), 1)
        bar = "".join(f"<span style='width:{100 * n / total:.1f}%;background:{c}'></span>"
                      for n, c in ((met, OK_C), (fail, BAD_C), (miss, BORDER)) if n)
        partes = []
        if fail:
            partes.append(f"{fail} abaixo da meta")
        if miss:
            partes.append(f"{miss} pendente" if miss == 1 else f"{miss} pendentes")
        detail = " · ".join(partes) if partes else "todas as metas"
        ajuda = next((h for k, h in AJUDA_SECAO.items() if section.startswith(k)), "")
        html.append(f"<div class='lb-tile' title='{ajuda}'><div class='k'>{section}</div><div class='v'>{met}/{len(items)}</div>"
                    f"<div class='s'>metas atingidas · {detail}</div><div class='s'>{ajuda}</div>"
                    f"<div class='lb-bar'>{bar}</div></div>")
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


# ---------------------------------------------------------------- abas


def tab_dados() -> None:
    pergunta("De onde vêm as questões e o que o juiz rejeitou?", "aba_dados")
    _, rotulo_pasta = metrics.pasta_de_lotes(DATA_ROOT, R["pipeline"])
    lotes = metrics.load_lotes(DATA_ROOT, R["pipeline"])
    for l in lotes:
        l["nome"], l["pasta"] = metrics.sem_silver(l["nome"]), metrics.sem_silver(l["pasta"])
    st.markdown("#### Lote de questões geradas pela IA" if len(lotes) == 1 else "#### Lotes de questões geradas pela IA")
    st.caption(f"Lido de `{rotulo_pasta}`: o que o pipeline usa para treinar. Cada lote traz as questões derivadas "
               "(geradas a partir de questões do ENEM) e o veredito de cada uma.")
    if not lotes:
        empty(f"nenhum lote em {rotulo_pasta} (coloque lá uma pasta com as questões rotuladas e base-questions.jsonl)")
    else:
        total = sum(l["itens"] for l in lotes)
        dev_total = sum(l["dev"] for l in lotes)
        teste_total = sum(l["teste"] for l in lotes)
        bases_total = sum(l["bases"] for l in lotes)
        bases_dev = sum(l["basesDev"] for l in lotes)
        bases_teste = sum(l["basesTeste"] for l in lotes)
        invalidos = sum(l["invalidos"] for l in lotes)
        media_base = f" · {total / bases_total:.2f} derivadas/base" if bases_total else ""
        st.markdown(stat_html([
            ("Questões derivadas", str(total), f"{dev_total} desenvolvimento · {teste_total} teste 2024"),
            ("Questões-base do ENEM", str(bases_total), f"{bases_dev} dev · {bases_teste} teste{media_base}"),
            ("Inválidas", f"{invalidos / total:.0%}" if total else "—",
             f"{invalidos} de {total}: é a classe que o modelo aprende a barrar"),
        ]), unsafe_allow_html=True)
        if len(lotes) == 1:
            l = lotes[0]
            areas_txt = " · ".join(f"{metrics.AREA_NOME.get(a, a)} {v['itens']}" for a, v in l["porArea"].items())
            gerador = metrics.sem_silver(l["modelo"] or ", ".join(l["gerador"]) or "—")
            if l["descricao"]:
                st.markdown(f"**{l['nome']}** <small>({l['pasta']})</small>: {metrics.sem_silver(l['descricao'])}",
                            unsafe_allow_html=True)
            st.caption(f"Por área: {areas_txt} · Gerador: {gerador}.")
            regra = metrics.regra_do_rotulo(R["pipeline"], lotes)
            if regra:
                explicar(f"regra_do_rotulo_{regra}".lower())
            explicar("questao_base", "questao_derivada", "questao_invalida", "gerador", "juiz_ia")
        else:
            regra = metrics.regra_do_rotulo(R["pipeline"], lotes)
            if regra:
                explicar(f"regra_do_rotulo_{regra}".lower())
            explicar("lote", "questao_base", "questao_derivada", "questao_invalida")
            st.markdown("#### Os dois lotes" if len(lotes) == 2 else "#### Os lotes")
            for l in lotes:
                if l["descricao"]:
                    st.markdown(f"**{l['nome']}** <small>({l['pasta']})</small>: {metrics.sem_silver(l['descricao'])}",
                                unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{
                "Lote": l["nome"], "Pasta": l["pasta"], "Questões derivadas": l["itens"],
                "Desenvolvimento": l["dev"], "Teste (2024)": l["teste"],
                "Questões-base": f"{l['bases']} ({l['basesDev']} dev · {l['basesTeste']} teste)",
                "Derivadas por base": round(l["itens"] / l["bases"], 2) if l["bases"] else None,
                "Por área": " · ".join(f"{metrics.AREA_NOME.get(a, a)} {v['itens']}" for a, v in l["porArea"].items()),
                "Gerador": metrics.sem_silver(l["modelo"] or ", ".join(l["gerador"]) or "—"),
                "Filtro prévio": metrics.sem_silver(l["filtroPrevio"] or "—"),
                "Juiz": ", ".join(l["juiz"]) or "—"} for l in lotes]),
                hide_index=True, use_container_width=True)
            contagem: dict[str, int] = {}
            for l in lotes:
                for b in l["idsBase"]:
                    contagem[b] = contagem.get(b, 0) + 1
            comuns = sum(1 for n in contagem.values() if n > 1)
            st.caption(f"As questões-base quase não se repetem entre os lotes: {comuns} em comum, "
                       f"{len(contagem)} distintas no total. "
                       "A tabela mostra só tamanho e origem; os gráficos abaixo somam todos os lotes como um conjunto só.")
            if {l["pasta"] for l in lotes} == {"go-sem-filtro", "python-filtrado"}:
                explicar("lotes_do_repositorio", "gerador", "juiz_ia")
            else:
                explicar("gerador", "juiz_ia")
        todos = metrics.somar_lotes(lotes)
        juizados = metrics.somar_lotes([l for l in lotes if l["temJuiz"]])
        areas = list(todos["porArea"])
        nomes = [metrics.AREA_NOME.get(a, a) for a in areas]

        def parte(soma: dict, a: str, campo: str) -> float:
            v = soma["porArea"].get(a) or {}
            return v.get(campo, 0) / max(v.get("itens", 0), 1)

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=nomes, y=[parte(todos, a, "invalidos") for a in areas], marker_color=CAT[0],
                                   customdata=[[todos["porArea"][a]["invalidos"], todos["porArea"][a]["itens"]] for a in areas],
                                   hovertemplate="%{x}<br>%{y:.0%} inválidas (%{customdata[0]} de %{customdata[1]})<extra></extra>"))
            show(fig_base(fig, "Questões inválidas, por área", pct=True))
            st.caption("Mostra onde a IA mais erra: em exatas, o esperado é errar a conta; em texto, errar o comando "
                       "ou as alternativas.")
            explicar("questao_invalida", "area")
        with c2:
            if juizados["itens"]:
                fig = go.Figure(go.Bar(x=nomes, y=[parte(juizados, a, "comandoDiscorda") for a in areas], marker_color=CAT[1],
                                       hovertemplate="%{x}<br>%{y:.0%} com comando e alternativas discordando<extra></extra>"))
                show(fig_base(fig, "Comando e alternativas não combinam, por área", pct=True))
                st.caption("O juiz acha que o comando está cortado ou que alguma alternativa não completa a frase.")
                explicar("comando_alternativas")
            else:
                empty("nenhum lote com o veredito do juiz")
        if juizados["itens"]:
            crit = list(metrics.CRITERIOS.items())
            total_j = max(juizados["itens"], 1)
            fig = go.Figure(go.Bar(x=[n for _, n in crit],
                                   y=[sum(v["criterios"][c] for v in juizados["porArea"].values()) / total_j for c, _ in crit],
                                   marker_color=CAT[2],
                                   hovertemplate="%{x}<br>reprovado em %{y:.0%} das questões julgadas<extra></extra>"))
            show(fig_base(fig, "Critérios em que o juiz reprovou (parte das questões julgadas)", pct=True, height=300))
            st.caption("Estes quatro critérios são os mesmos das planilhas das pessoas. O juiz também confere comando, habilidade "
                       "da área, cópia do texto-base e dá uma nota de qualidade; a regra completa está no começo desta aba.")
            explicar("juiz_ia", "crit_consistente_gabarito", "crit_mesmo_conteudo", "crit_independente",
                     "crit_resposta_unica")
            manter = [(a, juizados["porArea"][a]) for a in ("matematica", "natureza") if a in juizados["porArea"]]
            if manter:
                st.caption("Em matemática e natureza o juiz também checa se a questão ainda exige cálculo ou conceito da área, "
                           "e não só a leitura do texto: " + "; ".join(
                               f"{metrics.AREA_NOME[a]}: {v['naoMantemArea']} de {v['itens']} perderam a habilidade"
                               for a, v in manter) + ".")
                explicar("mantem_area")
    st.markdown("#### Rotulagem humana")
    andamento = metrics.load_rotulagem(DATA_ROOT)
    if andamento:
        st.dataframe(pd.DataFrame([{
            "Lote": metrics.sem_silver(a["lote"]), "Planilha": a["planilha"], "Questões": a["itens"], "Preenchidas": a["preenchidos"],
            "Andamento": f"{a['preenchidos'] / a['itens']:.0%}" if a["itens"] else "—"} for a in andamento]),
            hide_index=True, use_container_width=True)
        st.caption("Planilhas em `data/labeling/`. Pessoa 1 preenche as `a`, pessoa 2 as `b`, sem olhar a do outro, "
                   "começando pelo piloto. Uma linha conta como preenchida quando os quatro critérios têm resposta.")
        explicar("rotulagem_humana")
    else:
        empty("nenhuma planilha em data/labeling/")
    agreement, labelled = R["agreement"], R["labelled"]
    if agreement:
        crit = agreement.get("criteriaKappa") or {}
        names = list(crit)
        vals = [crit[n] if crit[n] is not None else 0 for n in names]
        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=CAT[0],
                               text=[f"{v:.2f}" if crit[n] is not None else "indef." for v, n in zip(vals, names)],
                               textposition="outside", textfont_color=INK,
                               hovertemplate="%{y}: κ %{x:.2f}<extra></extra>"))
        target(fig, 0.60, "meta κ 0,60", horizontal=False)
        k = agreement.get("kappa")
        fig = fig_base(fig, f"Concordância entre as duas pessoas · geral κ = {k:.2f}" if k is not None else "Concordância entre as duas pessoas")
        fig.update_xaxes(range=[0, 1], gridcolor=GRID, showgrid=True)
        show(fig)
        st.caption("Kappa de Cohen: 1 = concordam sempre, 0 = só o que o acaso daria. A meta do projeto é 0,60 ou mais.")
        explicar("kappa")
    else:
        st.caption("A concordância (kappa) aparece quando as duas pessoas terminarem as planilhas e o arquivo "
                   "`label-agreement.json` for gerado.")
        explicar("kappa")
    if labelled:
        df = pd.DataFrame(labelled)
        rate = df.groupby(["area", "model"]).questaoValida.mean().reset_index()
        fig = go.Figure()
        for i, model in enumerate(sorted(rate.model.unique())):
            part = rate[rate.model == model]
            fig.add_bar(x=part.area, y=part.questaoValida, name=model, marker_color=CAT[i % len(CAT)],
                        hovertemplate="%{x}<br>válidas %{y:.1%}<extra>" + model + "</extra>")
        show(fig_base(fig, "Questões válidas segundo as pessoas, por área e modelo", pct=True))
        explicar("validas_pessoas")
    derive = R["derive"]
    if derive:
        df = pd.DataFrame(derive)
        fig = go.Figure()
        for i, (split, label) in enumerate((("dev", "2009–2017, 2022, 2023, 2025"), ("test", "2024"))):
            part = df[df.split == split]
            fig.add_bar(x=part.model, y=part.formatRate, name=label, marker_color=CAT[i],
                        hovertemplate="%{x}<br>formato válido %{y:.1%}<extra>" + label + "</extra>")
        target(fig, 0.95, "meta 95%")
        show(fig_base(fig, "Formato válido por modelo (derive-report.json)", pct=True))
        explicar("formato_valido", "divisao_dev_teste")
    metric_table("Geração")
    metric_table("Rotulagem")


def descrever_atributos(rep: dict, atributos: dict) -> str:
    """De onde vêm as colunas do modelo, a partir dos grupos do relatório (com ou sem o juiz)."""
    grupos = {g["key"]: g.get("columns") for g in ((rep.get("featureGroups") or {}).get("groups") or [])}
    partes = []
    if grupos.get("embeddings"):
        partes.append(f"{grupos['embeddings']} de embedding (o quanto o texto se parece com a original)")
    if grupos.get("lexicais"):
        partes.append(f"{grupos['lexicais']} léxicos (tamanho, números, formato)")
    if grupos.get("juiz"):
        juizes = ", ".join(atributos.get("juizes") or []) or "juiz local"
        partes.append(f"{grupos['juiz']} do veredito do juiz ({juizes})")
    return " + ".join(partes) or "8 de embedding + 34 léxicos"


def tab_juizes() -> None:
    pergunta("Qual juiz local ajuda o filtro, e quanto?", "aba_juizes")
    rep = R["juizes"]
    linhas = metrics.tabela_de_juizes(rep)
    if not linhas:
        empty("juizes-report.json (python3 src/enem/compara_juizes.py data/input-humano/lote-py --saida data/juizes-report.json)")
        return
    base = rep.get("baseline") or {}
    st.caption(f"Lote {rep.get('lote')}: {rep.get('devItems')} questões de desenvolvimento e {rep.get('testItems')} do "
               f"teste 2024, rótulos humanos. Cada juiz recebe o mesmo prompt ({rep.get('prompt')}); o modelo é uma "
               "regressão logística com a área + os 11 campos do veredito. Só a área já dá ROC-AUC "
               f"{(base.get('testRocAuc') or 0):.2f} no teste: um juiz só ajuda se passar disso.")
    nomes = [x["juiz"] + ("" if x["local"] else " (API)") + ("" if x["raciocinio"] else " sem raciocínio") for x in linhas]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_bar(x=nomes, y=[x["cv"] or 0 for x in linhas], name="CV agrupada (dev)", marker_color=WITHOUT)
        fig.add_bar(x=nomes, y=[x["teste"] or 0 for x in linhas], name="Teste 2024", marker_color=CAT[0],
                    error_y={"type": "data", "symmetric": False,
                             "array": [(x["icAlto"] or x["teste"] or 0) - (x["teste"] or 0) for x in linhas],
                             "arrayminus": [(x["teste"] or 0) - (x["icBaixo"] or x["teste"] or 0) for x in linhas],
                             "color": GRID})
        target(fig, base.get("testRocAuc") or 0.5, "só a área (teste)")
        fig = fig_base(fig, "ROC-AUC com área + veredito do juiz")
        fig.update_yaxes(range=[0, 1])
        show(fig)
    with c2:
        fig = go.Figure()
        fig.add_bar(x=nomes, y=[x["invalidasSemFiltroDev"] or 0 for x in linhas], name="sem filtro", marker_color=WITHOUT)
        fig.add_bar(x=nomes, y=[x["invalidasServidasDev"] or 0 for x in linhas], name="aceitas pelo juiz", marker_color=CAT[0])
        fig.add_bar(x=nomes, y=[x["invalidasEntreRejeitadasDev"] or 0 for x in linhas], name="rejeitadas pelo juiz",
                    marker_color=CAT[1])
        fig = fig_base(fig, "% de inválidas no dev, usando só o veredito do juiz")
        show(fig)
    st.caption("Um juiz útil deixa menos inválidas entre as que aceita do que sem filtro, e muitas entre as que rejeita. "
               "Os juízes de API e o juiz sem raciocínio são só de estudo: o app usa um juiz local com raciocínio ligado, "
               "do jeito que os vereditos de treino saíram.")
    st.dataframe(pd.DataFrame([{
        "Juiz": n, "ROC-AUC CV": None if x["cv"] is None else round(x["cv"], 2),
        "ROC-AUC teste 2024": None if x["teste"] is None else round(x["teste"], 2),
        "IC 95% teste": "—" if x["icBaixo"] is None else f"{x['icBaixo']:.2f}–{x['icAlto']:.2f}",
        "Aceita (dev)": f"{x['aceitaDev']}%", "Inválidas aceitas (dev)": f"{x['invalidasServidasDev']}%",
        "Inválidas rejeitadas (dev)": f"{x['invalidasEntreRejeitadasDev']}%",
        "Aceita (teste)": f"{x['aceitaTeste']}%"} for n, x in zip(nomes, linhas)]), hide_index=True, use_container_width=True)


def grafico_confusao(rep: dict) -> None:
    """Mapa de calor da matriz de confusão do modelo escolhido, na CV agrupada e no teste 2024."""
    mc = metrics.matrizes_de_confusao(rep)
    if not mc:
        empty("a matriz de confusão não aparece neste relatório (relatórios anteriores a ela não a gravaram; rode o treino de novo)")
        return
    st.caption(f"Acertos e erros do modelo escolhido ({mc['familia']}, {mc['params']}) no limiar dele. Cada linha soma as "
               "questões daquela classe; a cor mostra a fração da linha e o número dentro é a contagem.")
    colunas = st.columns(2)
    for coluna, chave, titulo in zip(colunas, ("cv", "teste"), ("CV agrupada (5 dobras)", "Teste 2024")):
        m = mc[chave]
        if m is None:
            with coluna:
                empty(f"a matriz de {titulo.lower()} não aparece neste relatório")
            continue
        linhas = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        frac = [[v / (sum(l) or 1) for v in l] for l in linhas]
        fig = go.Figure(go.Heatmap(
            z=frac, x=["liberada", "barrada"], y=["válida", "inválida"], zmin=0, zmax=1, showscale=False,
            colorscale=[[0, CARD], [1, PRIMARY]], xgap=3, ygap=3,
            text=[[f"{v}<br>{f:.0%}" for v, f in zip(l, fr)] for l, fr in zip(linhas, frac)], texttemplate="%{text}",
            textfont={"size": 15}, hovertemplate="real: %{y}<br>modelo: %{x}<br>%{text}<extra></extra>"))
        fig = fig_base(fig, f"Matriz de confusão: {titulo}", height=320)
        fig.update_xaxes(title="o que o modelo fez", side="bottom")
        fig.update_yaxes(title="o que a questão é", autorange="reversed", rangemode="normal")
        with coluna:
            show(fig)
    st.caption("Inválida barrada = acerto (verdadeiro positivo). Inválida liberada = a questão ruim chega ao aluno. "
               "Válida barrada = uma boa questão descartada à toa.")
    explicar("matriz_de_confusao", "recall", "precisao")


def grafico_pr(rep: dict) -> None:
    """Curva precisão × recall do modelo escolhido no teste, com os baselines como pontos."""
    pr = metrics.curva_pr(rep)
    if not pr:
        empty("a curva precisão × recall não aparece neste relatório (relatórios anteriores a ela não a gravaram; rode o treino de novo)")
        return
    fig = go.Figure()
    fig.add_scatter(x=pr["recall"], y=pr["precisao"], mode="lines", name=f"{pr['familia']} (todos os limiares)",
                    line={"color": CAT[0], "width": 2.5, "shape": "hv"},
                    hovertemplate="recall %{x:.2f}<br>precisão %{y:.2f}<extra></extra>")
    modelo = pr["modelo"]
    if modelo["recall"] is not None and modelo["precisao"] is not None:
        fig.add_scatter(x=[modelo["recall"]], y=[modelo["precisao"]], mode="markers", name="limiar escolhido",
                        marker={"size": 13, "color": CAT[0], "symbol": "diamond", "line": {"color": CARD, "width": 1.5}},
                        hovertemplate="limiar escolhido<br>recall %{x:.2f}<br>precisão %{y:.2f}<extra></extra>")
    for i, b in enumerate(pr["baselines"]):
        if b["recall"] is None or b["precisao"] is None:
            continue
        fig.add_scatter(x=[b["recall"]], y=[b["precisao"]], mode="markers", name=f"baseline: {b['familia']}",
                        marker={"size": 11, "color": [WITHOUT, CAT[1], CAT[3]][i % 3], "line": {"color": CARD, "width": 1.5}},
                        hovertemplate=b["familia"] + "<br>recall %{x:.2f}<br>precisão %{y:.2f}<extra></extra>")
    if pr["prevalencia"] is not None:
        fig.add_scatter(x=[0, 1], y=[pr["prevalencia"]] * 2, mode="lines", name=f"chute ({pr['prevalencia']:.0%} inválidas)",
                        line={"dash": "dash", "color": INK2, "width": 1.5}, hoverinfo="skip")
    fig = fig_base(fig, "Precisão × recall no teste 2024", height=360)
    fig.update_xaxes(title="recall (das inválidas, quantas o modelo pegou)", range=[0, 1.02])
    fig.update_yaxes(title="precisão (das barradas, quantas eram inválidas)", range=[0, 1.05])
    show(fig)
    st.caption("A curva mostra o que se ganha e se perde ao mexer no limiar. Um baseline só decide sim ou não, então é um "
               "ponto. O modelo vale quando a curva passa acima desses pontos e da linha do chute.")
    explicar("curva_pr", "pr_auc", "limiar")


def grafico_treino_x_validacao(rep: dict) -> None:
    """F1 no treino × F1 fora do fold ao variar k, a profundidade, o número de árvores ou C da família escolhida."""
    tv = metrics.treino_x_validacao(rep)
    if not tv:
        empty("a comparação treino × validação não aparece neste relatório (relatórios anteriores a ela não a gravaram; rode o treino de novo)")
        return
    st.markdown(f"**Treino × validação: {tv['familia']}**")
    if tv["curvas"]:
        colunas = st.columns(min(2, len(tv["curvas"])))
        for i, c in enumerate(tv["curvas"]):
            fig = go.Figure()
            for chave, rotulo, cor in (("treinoF1", "treino (questões que o modelo viu)", CAT[1]),
                                       ("validacaoF1", "validação (fora do fold)", CAT[0])):
                fig.add_scatter(x=c["valores"], y=c[chave], mode="lines+markers", name=rotulo,
                                line={"color": cor, "width": 2.5}, marker={"size": 8, "color": cor},
                                hovertemplate=c["rotulo"] + " %{x:g}<br>F1 %{y:.2f}<extra>" + rotulo + "</extra>")
            if c["selecionado"] in c["valores"]:
                at = c["valores"].index(c["selecionado"])
                fig.add_scatter(x=[c["selecionado"]], y=[c["validacaoF1"][at]], mode="markers", name="escolhida",
                                marker={"size": 15, "color": CAT[0], "symbol": "diamond", "line": {"color": CARD, "width": 1.5}},
                                hoverinfo="skip")
            fig = fig_base(fig, f"F1 de treino e de validação por {c['rotulo']}", height=320)
            fig.update_xaxes(title=c["rotulo"], type="log" if c["param"] == "C" else "linear",
                             tickmode="array", tickvals=c["valores"])
            fig.update_yaxes(title="F1 da classe inválida", range=[0, 1.05])
            with colunas[i % len(colunas)]:
                show(fig)
    for frase in metrics.leitura_do_ajuste(tv):
        st.markdown(f"- {frase}")
    explicar("treino_x_validacao", "hiperparametro", "f1")


def tab_treino() -> None:
    pergunta("Como o modelo foi escolhido?", "aba_treino")
    rep, run = R["validity"], R["pipeline"]
    if not rep:
        empty("validity-report.json (o pipeline principal grava: docker compose up --build)")
    else:
        res = rep.get("results") or []
        tabela = metrics.comparacao_de_modelos(rep)
        grade = metrics.grade_de_hiperparametros(rep)
        selecionado = rep.get("selected", "—")
        st.markdown("#### 1. Dados e atributos")
        atributos = (run or {}).get("atributos") or {}
        st.markdown(stat_html([
            ("Questões", str((run or {}).get("itens", rep.get("devExamples", 0) + rep.get("testExamples", 0))),
             f"{rep.get('devExamples', '—')} para desenvolver · {rep.get('testExamples', '—')} no teste (ENEM 2024)"),
            ("Atributos por questão", str(atributos.get("colunas", "—")), descrever_atributos(rep, atributos)),
            ("Validação", f"{rep.get('folds', 5)} dobras", "a CV agrupa por questão-base: o modelo nunca vê a base no treino e no teste"),
        ]), unsafe_allow_html=True)
        explicar("divisao_dev_teste", "atributos", "dobras", "cv_agrupada")

        st.markdown("#### 2. Baselines × modelos")
        st.caption("Baseline é a régua mínima: um \"modelo\" que não aprende nada (classe majoritária, regra de similaridade). "
                   "Um modelo só vale se bater os baselines. A métrica é o **F1 da classe inválida** (0 a 1, quanto maior melhor): "
                   "ele pesa acertar as inválidas e não barrar as válidas à toa.")
        explicar("baseline", "baseline_majoritaria", "baseline_similaridade", "baseline_area_lote", "roc_auc")
        nomes = [("◆ " if x["escolhido"] else "") + x["familia"] for x in tabela]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for i, (chave, rotulo) in enumerate((("cv", "CV agrupada (5 dobras)"), ("logo", "Leave-one-group-out"),
                                                 ("teste", "Teste 2024 (só relatório)"))):
                fig.add_bar(x=nomes, y=[x[chave] if x[chave] is not None else 0 for x in tabela], name=rotulo,
                            marker_color=[WITHOUT, CAT[0], CAT[1]][i],
                            hovertemplate="%{x}<br>" + rotulo + ": F1 %{y:.2f}<extra></extra>")
            fig = fig_base(fig, "F1 da classe inválida, por forma de validar")
            fig.update_yaxes(range=[0, 1])
            show(fig)
            st.caption(f"◆ = modelo exportado: **{selecionado}**. Ele é escolhido só pela CV de desenvolvimento; "
                       "o teste 2024 nunca decide nada.")
            explicar("f1", "cv_agrupada", "logo", "teste_2024")
        with c2:
            fig = go.Figure()
            for i, (chave, rotulo) in enumerate((("precisao", "precisão"), ("recall", "recall"), ("prAuc", "PR-AUC"))):
                fig.add_bar(x=nomes, y=[x[chave] or 0 for x in tabela], name=rotulo, marker_color=CAT[i],
                            hovertemplate="%{x}<br>" + rotulo + " %{y:.2f}<extra></extra>")
            por_aceite = rep.get("thresholdRule") == "aceite"
            if not por_aceite:
                target(fig, 0.80, "recall mínimo 0,80")
            fig = fig_base(fig, "No teste 2024: precisão, recall e PR-AUC")
            fig.update_yaxes(range=[0, 1])
            show(fig)
            if por_aceite:
                alvo = rep.get("acceptRateTarget") or 0.8
                st.caption(f"O limiar deixa passar {alvo:.0%} das questões do desenvolvimento (previsões fora do fold). "
                           "Com o sinal fraco, a regra antiga (recall 0,80) rejeitava ~90% e o app quase sempre servia a "
                           "original do ENEM (ADR 0029). Recall = das inválidas, quantas o modelo pegou. Precisão = das "
                           "que ele barrou, quantas eram mesmo inválidas. PR-AUC resume as duas em todos os limiares.")
            else:
                st.caption("Recall = das inválidas, quantas o modelo pegou (a meta é 0,80). Precisão = das que ele barrou, "
                           "quantas eram mesmo inválidas. PR-AUC resume as duas em todos os limiares.")
            explicar("recall", "precisao", "pr_auc", "limiar")
        st.dataframe(pd.DataFrame([{
            "Modelo": ("◆ " if x["escolhido"] else "") + x["familia"], "Tipo": "baseline" if x["baseline"] else "modelo",
            "Melhor configuração": x["params"] or "—", "F1 CV": x["cv"], "± desvio": x["cvDesvio"], "F1 LOGO": x["logo"],
            "F1 CV aninhada": x["aninhada"], "F1 teste 2024": x["teste"], "Recall teste": x["recall"],
            "Configurações testadas": x["configuracoes"]} for x in tabela]),
            hide_index=True, use_container_width=True)
        explicar("familias", "regressao_logistica", "knn", "arvore", "floresta", "lightgbm", "xgboost",
                 "desvio", "cv_aninhada", "configuracoes")
        grafico_confusao(rep)
        grafico_pr(rep)

        st.markdown("#### 3. Quais atributos fazem diferença?")
        comparacao = metrics.grupos_de_atributos(rep)
        if comparacao:
            st.caption(f"O modelo escolhido ({comparacao['familia']}, {comparacao['params']}) treinado de novo só com os "
                       "atributos de embedding, só com os lexicais e com todos. A medida é o **ROC-AUC** (0,5 = chute, "
                       "1 = separa tudo). Isto é só um relatório: o modelo exportado não muda.")
            fig = go.Figure()
            for i, (chave, rotulo) in enumerate((("cv", "CV agrupada (5 dobras)"), ("teste", "Teste 2024"))):
                fig.add_bar(x=[g["rotulo"] for g in comparacao["grupos"]],
                            y=[g[chave] if g[chave] is not None else 0 for g in comparacao["grupos"]], name=rotulo,
                            marker_color=[WITHOUT, CAT[0]][i],
                            hovertemplate="%{x}<br>" + rotulo + ": ROC-AUC %{y:.2f}<extra></extra>")
            target(fig, 0.5, "chute (0,5)")
            fig = fig_base(fig, "ROC-AUC por grupo de atributos (todos os lotes juntos)")
            fig.update_yaxes(range=[0, 1])
            show(fig)
            for frase in metrics.leitura_dos_grupos(comparacao):
                st.markdown(f"- {frase}")
            explicar("grupos_de_atributos", "roc_auc")
            if comparacao["lotes"]:
                st.markdown("**Dentro de cada lote**")
                st.dataframe(pd.DataFrame([{
                    "Lote": x["lote"], "Atributos": x["rotulo"], "Questões": x["itens"], "Inválidas": x["invalidas"],
                    "ROC-AUC CV": None if x["cv"] is None else round(x["cv"], 2),
                    "ROC-AUC teste 2024": None if x["teste"] is None else round(x["teste"], 2)}
                    for x in comparacao["lotes"]]), hide_index=True, use_container_width=True)
                explicar("auc_por_lote")
        else:
            empty("a comparação de grupos de atributos não aparece neste relatório (ela sai do treino com os 42 atributos)")

        st.markdown("#### 4. Busca de hiperparâmetros")
        if grade:
            st.caption(f"{len(grade)} configurações testadas nas {len({g['familia'] for g in grade})} famílias de modelo, "
                       "cada uma avaliada na CV de desenvolvimento. Cada ponto é uma configuração; o losango é a escolhida.")
            fig = go.Figure()
            familias = list(dict.fromkeys(g["familia"] for g in grade))
            for g in grade:
                fig.add_scatter(x=[g["familia"]], y=[g["cvF1"]], mode="markers", showlegend=False,
                                marker={"size": 13 if g["escolhida"] else 9, "color": CAT[0] if g["escolhida"] else WITHOUT,
                                        "symbol": "diamond" if g["escolhida"] else "circle", "line": {"color": CARD, "width": 1}},
                                error_y={"array": [g["cvF1Desvio"] or 0], "color": GRID, "thickness": 1},
                                hovertemplate=g["params"] + "<br>F1 CV %{y:.2f}<extra>" + g["familia"] + "</extra>")
            fig = fig_base(fig, "F1 de CV de cada configuração, por família")
            fig.update_xaxes(categoryorder="array", categoryarray=familias)
            fig.update_yaxes(range=[0, max(1.0, max(g["cvF1"] or 0 for g in grade) * 1.1)])
            show(fig)
            explicar("hiperparametro", "hp_c", "hp_k", "hp_profundidade", "hp_min_folha", "hp_n_arvores",
                     "hp_taxa_aprendizado")
            grafico_treino_x_validacao(rep)
        else:
            empty("a busca de hiperparâmetros não aparece neste relatório")

        st.markdown("#### 5. Modelo escolhido e registro")
        registro = (run or {}).get("registro") or {}
        escolhido = next((x for x in tabela if x["escolhido"]), None)
        experimentos = [("Baselines", sum(1 for x in tabela if x["baseline"])),
                        ("Comparação de modelos", sum(1 for x in tabela if not x["baseline"])),
                        ("Hiperparâmetros", len(grade))]
        st.markdown(stat_html([
            ("Escolhido", selecionado, f"{escolhido['params']} · F1 CV {escolhido['cv']:.2f}" if escolhido and escolhido["cv"] is not None else ""),
            ("Model Registry", f"v{registro.get('versao', '—')} · {registro.get('estagio', '—')}",
             "estágio no MLflow"),
            ("Experimentos no MLflow", " · ".join(f"{n} {v}" for n, v in experimentos), "uma rodada por baseline, por modelo e por configuração"),
        ]), unsafe_allow_html=True)
        explicar("modelo_escolhido", "model_registry", "mlflow")
        link = servicos.mlflow_url()
        if link:
            st.caption(f"Abra o MLflow em {link.replace('mlflow:5000', 'localhost:5000')} para ver cada rodada: "
                       "experimentos `logbook-enem-baseline`, `logbook-enem-comparacao` e `logbook-enem-hiperparametros`.")
    metric_table("Classificador", "f1", "recall", "precisao", "pr_auc", "brier")


def pp(x: float) -> str:
    return f"{x:+.1f}".replace(".", ",")


def tab_ganho() -> None:
    pergunta("O modelo ajuda?", "aba_ganho")
    enem = R["enem"]
    principal = metrics.ganho_principal(R["filtro"])
    if principal:
        ic = principal["ic95"]
        st.markdown(stat_html([
            ("Best-of-N contra sorteio", f"{pp(principal['pp'])} p.p.",
             " · ".join(([f"IC 95%: {pp(ic[0])} a {pp(ic[1])} p.p."] if ic else [])
                        + ([f"{principal['bases']} questões-base"] if principal["bases"] else []))),
            ("Candidata sorteada", f"{principal['sorteio']:.0%}" if principal["sorteio"] is not None else "—",
             "válidas sem o modelo escolher"),
            ("Candidata escolhida", f"{principal['escolha']:.0%}" if principal["escolha"] is not None else "—",
             "válidas com o modelo escolhendo"),
        ]), unsafe_allow_html=True)
        explicar("best_of_n", "sorteio", "ganho_pp", "ic95")
    else:
        empty("filtro-eval.json (o pipeline principal grava: docker compose up --build)")
    st.markdown("#### Com e sem o modelo")
    if not enem:
        empty("enem-eval.json (src/pipeline/run.py)")
    else:
        c1, c2 = st.columns([3, 2])
        with c1:
            w, wo = enem["withModel"], enem["withoutModel"]
            fig = go.Figure(go.Bar(
                x=["sem o modelo", "com o modelo"], y=[wo["invalidRate"], w["invalidRate"]],
                marker_color=[WITHOUT, WITH], text=[f"{wo['invalidRate']:.0%}", f"{w['invalidRate']:.0%}"],
                textposition="outside", textfont_color=INK,
                customdata=[[wo["invalidServed"], wo["served"]], [w["invalidServed"], w["served"]]],
                hovertemplate="%{x}<br>%{customdata[0]} inválidas de %{customdata[1]} servidas<extra></extra>"))
            fig = fig_base(fig, "Questões inválidas que chegam ao aluno", pct=True)
            fig.update_yaxes(range=[0, max(wo["invalidRate"], w["invalidRate"]) * 1.25])
            show(fig)
        with c2:
            st.markdown(stat_html([("Válidas mantidas", f"{enem['validKept']:.0%}", "o filtro não joga fora o que presta"),
                                   ("Inválidas bloqueadas", f"{enem['invalidBlocked']:.0%}", f"de {enem['invalid']} inválidas no teste")]),
                        unsafe_allow_html=True)
        explicar("com_sem_modelo", "validas_mantidas", "invalidas_bloqueadas")
    # Os escopos batch-<lote> de filtro-eval.json ficam de fora: um lote contra outro não diz nada do modelo.
    rows = [r for r in metrics.best_of_n_rows(R["filtro"]) if not str(r["escopo"]).startswith("batch-")]
    if rows:
        st.markdown("#### Best-of-N: o uso do modelo no app")
        st.caption("Cada questão-base tem N candidatas; o modelo escolhe a de menor P(inválida) e, se ela ainda passa do "
                   "limiar, o app serve a questão original do ENEM. Fonte: `filtro-eval.json`.")
        todos = [r for r in rows if r["escopo"] in ("all", "linguagens", "humanas", "natureza", "matematica")] or rows
        fig = go.Figure()
        for i, (key, label) in enumerate((("sorteio", "candidata sorteada"), ("escolha", "candidata escolhida"),
                                          ("comFallback", "com a original como reserva"))):
            fig.add_bar(x=[r["escopo"] for r in todos], y=[r[key] or 0 for r in todos], name=label,
                        marker_color=[WITHOUT, WITH, CAT[2]][i],
                        hovertemplate="%{x}<br>" + label + " %{y:.0%}<extra></extra>")
        show(fig_base(fig, "Questões válidas servidas, por área", pct=True))
        st.dataframe(pd.DataFrame([{
            "Escopo": metrics.sem_silver(r["escopo"]), "Questões-base": r["bases"], "Sorteio": r["sorteio"],
            "Escolha do modelo": r["escolha"], "Ganho (p.p.)": None if r["ganho"] is None else round(100 * r["ganho"], 1),
            "Usa a original": r["fallback"], "Com a original como reserva": r["comFallback"]} for r in rows]),
            hide_index=True, use_container_width=True)
        explicar("best_of_n", "sorteio", "fallback", "ganho_pp")
    metric_table("Modelo ENEM")


def stat_html(items) -> str:
    return "<div class='lb-tiles'>" + "".join(
        f"<div class='lb-tile'><div class='k'>{k}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>"
        for k, v, s in items) + "</div>"


def render_status_body() -> None:
    status = metrics.read_status(DATA_ROOT)
    if not status:
        st.info("Nenhuma execução do pipeline neste ambiente ainda. Ela começa assim que a API fica no ar "
                "(sem baixar nenhum modelo: os atributos de embedding já vêm nos lotes); esta página atualiza sozinha.")
        return
    situacao = status.get("situacao")
    chave = f"{status.get('rodada')}|{situacao}"
    anterior = st.session_state.get("status_chave")
    st.session_state["status_chave"] = chave
    if anterior and anterior != chave and situacao in ("ok", "falhou"):
        st.rerun(scope="app")  # a execução acabou: recarrega as abas com os resultados novos
    feitos, total = metrics.status_progress(status)
    linhas = "  \n".join(f"{metrics.STATUS_ICON.get(p['situacao'], '○')} **{p['passo']}**"
                         + (f" · {p['segundos']} s" if p.get("segundos") else "")
                         + (" · rodando agora" if p["situacao"] == "rodando" else "")
                         + (f" · pulado: {metrics.sem_silver(p['motivo'])}" if p["situacao"] == "pulado" and p.get("motivo") else "")
                         for p in status.get("passos", []))
    if situacao in ("rodando", "em andamento"):
        st.markdown(f"##### ● Treino em andamento · execução {status.get('rodada')}")
        st.progress(feitos / total if total else 0.0, text=f"{feitos} de {total} passos prontos")
        st.caption("Os gráficos e tabelas das outras abas continuam sendo os da última execução completa. Eles só mudam "
                   "quando esta terminar com sucesso.")
    elif situacao == "falhou":
        st.error(f"A execução {status.get('rodada')} falhou: {metrics.sem_silver(status.get('erro') or 'veja o log')}. "
                 "Os resultados das outras abas continuam sendo os da última execução completa (nada foi trocado).")
    else:
        st.success(f"Última execução {status.get('rodada')} terminou com sucesso: {feitos} de {total} passos.")
    with st.expander("Passos e log", expanded=situacao in ("rodando", "em andamento", "falhou")):
        st.markdown(linhas)
        log = metrics.log_tail(DATA_ROOT)
        if log:
            st.code(metrics.sem_silver(log), language="text")


if hasattr(st, "fragment"):
    render_status = st.fragment(run_every=3)(render_status_body)
else:  # streamlit antigo: sem atualização automática, só o botão "Recarregar"
    render_status = render_status_body


def render_monitoramento() -> None:
    st.markdown("#### Funcionamento da API")
    if not servicos.api_url():
        empty("API_URL não configurada (docker compose up --build configura sozinho)")
        return
    dados, erro = servicos.buscar_json(servicos.api_url() + "/metrics")
    if erro:
        empty(f"a API não respondeu ({erro})")
        return
    r = servicos.resumo_monitoramento(dados)
    minutos = r["noArSegundos"] // 60
    st.markdown(stat_html([
        ("Requisições de inferência", str(r["requisicoes"]), f"/predict e /best-of-n, em {minutos} min no ar"),
        ("Erros", "—" if r["taxaErro"] is None else f"{r['taxaErro']:.0%}", f"{r['erros']} com status 400 ou maior"),
        ("Latência p95", "—" if r["p95"] is None else f"{r['p95']:g} ms", "da rota de inferência mais lenta"),
    ]), unsafe_allow_html=True)
    if r["rotas"]:
        st.dataframe(pd.DataFrame(r["rotas"]), hide_index=True, use_container_width=True)
    explicar("monitoramento_api")


def tab_producao() -> None:
    pergunta("O que está rodando agora?", "aba_producao")
    render_status()
    explicar("execucao", "passos_pipeline")
    run = R["pipeline"]
    st.markdown("#### Última execução completa do pipeline")
    if not run:
        empty("pipeline-run.json (docker compose up --build, ou python3 src/pipeline/run.py)")
    else:
        lotes = run.get("lotes") or []
        nomes = {l["pasta"]: l["nome"] for l in metrics.load_lotes(DATA_ROOT, run)}  # nome legível do lote.json
        st.markdown(stat_html([
            ("Execução", run.get("rodada", "—"), run.get("inicio", "")),
            ("Itens", f"{run.get('itens', 0)}",
             ", ".join(f"{metrics.sem_silver(nomes.get(l['lote'], l['lote']))} ({l['itens']})" for l in lotes) or "—"),
            ("Modelo escolhido", (run.get("treino") or {}).get("selecionado", "—"),
             f"Registry: versão {(run.get('registro') or {}).get('versao', '—')} em {(run.get('registro') or {}).get('estagio', '—')}"),
        ]), unsafe_allow_html=True)
        steps = metrics.pipeline_steps(run)
        st.dataframe(pd.DataFrame([{"Passo": s["passo"], "Situação": metrics.sem_silver(metrics.step_label(s)),
                                    "Segundos": s["segundos"]} for s in steps]), hide_index=True, use_container_width=True)
        explicar("execucao", "passos_pipeline", "model_registry")
        st.caption(f"Dados lidos de `{metrics.sem_silver(run.get('entrada', 'data/input'))}`. Para treinar com outros dados, troque os arquivos "
                   "dessa pasta e rode o pipeline de novo; este painel muda junto.")
        regra = metrics.regra_do_rotulo(run)
        if regra:
            explicar(f"regra_do_rotulo_{regra}".lower())
    st.markdown("#### Serviços")
    cols = st.columns(2)
    for col, (nome, url, caminho) in zip(cols, (("API de inferência", servicos.api_url(), "/health"),
                                                 ("MLflow", servicos.mlflow_url(), "/health"))):
        ok, detalhe = servicos.saude(url, caminho)
        col.markdown(stat_html([(nome, "● no ar" if ok else "○ fora do ar", detalhe if not ok else url)]),
                     unsafe_allow_html=True)
    explicar("api", "mlflow")
    render_monitoramento()
    st.markdown("#### Inferências da API")
    nota = metrics.inference_note(R["pipeline"])
    if nota:
        st.caption(metrics.sem_silver(nota))
    if not servicos.api_url():
        empty("API_URL não configurada (docker compose up --build configura sozinho)")
        return
    dados, erro = servicos.buscar_json(servicos.api_url() + "/predictions?limit=1000")
    if erro:
        empty(f"a API não respondeu ({erro})")
        return
    resumo = servicos.resumo_inferencias(dados)
    if not resumo["total"]:
        empty("a API ainda não gravou inferências (passo inferencia do pipeline, ou a DAG inferencia_enem)")
        return
    taxa = resumo["taxaBloqueio"]
    st.markdown(stat_html([("Inferências", str(resumo["total"]), "gravadas pela API"),
                           ("Bloqueadas", f"{taxa:.0%}", f"{resumo['bloqueadas']} acima do limiar"),
                           ("Modelo", metrics.sem_silver(", ".join(resumo["versoes"])), "origem e versão")]),
                unsafe_allow_html=True)
    explicar("inferencia", "bloqueadas", "versao_modelo")
    fig = go.Figure(go.Histogram(x=resumo["pInvalid"], nbinsx=20, marker_color=WITH,
                                 hovertemplate="P(inválida) %{x}<br>%{y} questões<extra></extra>"))
    fig.update_xaxes(range=[0, 1])
    show(fig_base(fig, "P(inválida) das questões que passaram pela API"))
    explicar("p_invalida", "limiar")
    st.dataframe(pd.DataFrame([{"Quando": i["createdAt"], "Item": i.get("itemId"), "P(inválida)": round(i["pInvalid"], 3),
                                "Bloqueada": i["invalid"],
                                "Modelo": metrics.sem_silver(f"{i['modelSource']} v{i['modelVersion'] or '—'}")}
                               for i in dados[:100]]), hide_index=True, use_container_width=True)


def tab_socratic() -> None:
    pergunta("O tutor socrático pergunta melhor que o modelo sem ajuste?", "aba_socratic")
    rep, (ws, wos), plaus = R["socratic"], R["blind"], R["plausibility"]
    c1, c2 = st.columns([3, 2])
    with c1:
        if rep:
            w, wo = rep["withModel"], rep["withoutModel"]
            keys = [("validTurnRate", "turno válido"), ("questionRate", "faz pergunta"),
                    ("leakRate", "vaza a resposta"), ("portugueseRate", "em português")]
            fig = go.Figure()
            for cond, name, color in ((wo, "sem o modelo", WITHOUT), (w, "com o modelo", WITH)):
                fig.add_bar(x=[l for _, l in keys], y=[cond.get(k, 0) for k, _ in keys], name=name, marker_color=color,
                            hovertemplate="%{x}: %{y:.0%}<extra>" + name + "</extra>")
            show(fig_base(fig, f"Turnos do tutor em {rep.get('scenarios', 60)} cenários do ENEM 2024", pct=True))
            st.caption("Vazar a resposta: quanto menor, melhor. Os outros: quanto maior, melhor.")
            explicar("turno_socratico")
        else:
            empty("socratic-eval.json (src/socratic/avaliacao.py)")
    with c2:
        if rep:
            p = rep.get("mcnemarP")
            st.markdown(stat_html([
                ("McNemar exato", f"p = {p:.3f}" if p is not None else "—", "meta: p < 0,05 a favor do modelo"),
                ("Pares discordantes", f"{rep.get('withOnlyValid', 0)} × {rep.get('withoutOnlyValid', 0)}",
                 "só o modelo válido × só o base válido")]), unsafe_allow_html=True)
        mean = ((plaus or {}).get("comModelo") or {}).get("media")
        if mean is not None:
            sem = ((plaus.get("semModelo") or {}).get("media") or 0)
            verdict = "meta atingida" if plaus.get("atingeMeta") else "meta não atingida"
            st.markdown(stat_html([("Nota cega de duas pessoas", f"{mean:.2f} × {sem:.2f}",
                                    f"com × sem o modelo, {plaus.get('cenarios', 0)} cenários · {verdict} "
                                    f"(média ≥ 3,5 e as duas preferem o modelo)")]),
                        unsafe_allow_html=True)
        else:
            empty("socratic-human.json (src/socratic/nota_cega.py, com as planilhas preenchidas por duas pessoas)")
        explicar("mcnemar", "nota_cega")
    if ws:
        fig = go.Figure()
        for scores, name, color in ((wos, "sem o modelo", WITHOUT), (ws, "com o modelo", WITH)):
            counts = pd.Series(scores).value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
            fig.add_bar(x=[str(i) for i in counts.index], y=counts.values, name=name, marker_color=color,
                        hovertemplate="nota %{x}: %{y} cenários<extra>" + name + "</extra>")
        mw, mwo = sum(ws) / len(ws), sum(wos) / len(wos)
        fig = fig_base(fig, f"Nota pedagógica cega (1–5) · média {mw:.2f} com × {mwo:.2f} sem", height=300)
        fig.update_xaxes(title_text="nota")
        show(fig)
        explicar("nota_cega")
    else:
        empty("socratic-blind.csv com as notas preenchidas")
    metric_table("Modelo socrático")


def tab_rag() -> None:
    pergunta("A busca nas anotações do aluno acha o trecho certo?", "aba_rag")
    rep = R["rag"]
    if not rep:
        empty("rag-report.json (src/rag/relatorio.py)")
        metric_table("RAG")
        return
    parts = [("ENEM (40)", rep.get("enem") or {}), ("chat (20)", rep.get("general_chat") or {})]
    c1, c2, c3 = st.columns(3)
    for col, key, title, goal, pct in ((c1, "hit_at_8", "Hit@8", 0.8, True), (c2, "mrr", "MRR", 0.5, False)):
        with col:
            labels = [("pendente" if key not in p else f"{p[key]:.0%}" if pct else f"{p[key]:.2f}")
                      for _, p in parts]
            fig = go.Figure(go.Bar(x=[n for n, _ in parts], y=[p.get(key, 0) for _, p in parts],
                                   marker_color=[CAT[0], CAT[1]], text=labels,
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{text}<extra></extra>"))
            target(fig, goal, f"meta {goal:.0%}" if pct else f"meta {goal:.2f}".replace(".", ","))
            fig = fig_base(fig, title, pct=pct)
            fig.update_yaxes(range=[0, 1.1])
            show(fig)
    with c3:
        h = rep.get("human") or {}
        if h.get("answers"):
            names = ["fidelidade", "precisão das citações"]
            vals = [h.get("faithfulness_both_raters", 0), h.get("citation_precision", 0)]
            fig = go.Figure(go.Bar(x=names, y=vals, marker_color=CAT[2], text=[f"{v:.0%}" for v in vals],
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
            target(fig, 0.8, "meta 80%")
            fig = fig_base(fig, f"Julgamento humano · relevância {h.get('mean_relevance', 0):.1f}/5", pct=True)
            fig.update_yaxes(range=[0, 1.1])
            show(fig)
        else:
            st.markdown("<div class='lb-empty'>○ Julgamento humano das respostas pendente: fidelidade, precisão das "
                        "citações e relevância, por duas pessoas.</div>", unsafe_allow_html=True)
    origem = metrics.ORIGEM_RAG.get(rep.get("relevance_basis"))
    if origem:
        st.caption(f"Busca medida com {origem}: o item certo é aquele de onde a consulta saiu.")
    explicar("hit_at_8", "mrr", "julgamento_rag")
    metric_table("RAG")


def tab_bench() -> None:
    pergunta("Quanto tempo o modelo leva para responder na máquina de teste?", "aba_bench")
    rep = R["bench"]
    if not rep:
        empty("bench.json (Logbook: logbook-ml bench)")
        metric_table("Execução")
        return
    m = rep.get("machine") or {}
    st.caption(f"{rep.get('model')} em {m.get('os')}/{m.get('arch')}, {m.get('cpus')} CPUs, "
               f"{m.get('ramGB', 0):.0f} GB de RAM, {m.get('vramGB', 0):.0f} GB de VRAM")
    c1, c2 = st.columns(2)
    for col, part, title, goal in ((c1, rep.get("derive") or {}, "Três questões derivadas", 30),
                                   (c2, rep.get("tutor") or {}, "Resposta do tutor", 10)):
        with col:
            fig = go.Figure(go.Bar(x=["mediana", "p90"], y=[part.get("medianSeconds", 0), part.get("p90Seconds", 0)],
                                   marker_color=[CAT[0], CAT[3]],
                                   text=[f"{part.get('medianSeconds', 0):.1f} s", f"{part.get('p90Seconds', 0):.1f} s"],
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{y:.1f} s<extra></extra>"))
            target(fig, goal, f"meta {goal} s (mediana)")
            fig = fig_base(fig, title)
            fig.update_yaxes(title_text="segundos", range=[0, max(goal, part.get("p90Seconds", 0)) * 1.25])
            show(fig)
    explicar("mediana_p90")
    metric_table("Execução")


def tab_tables() -> None:
    pergunta("Quais são os arquivos que alimentam as outras abas? Aqui dá para conferir e baixar cada um.", "aba_planilhas")
    available = [rel for rel in metrics.TABLE_FILES if (ROOT / rel).is_file()]
    if not available:
        empty("nenhuma planilha nesta origem")
        return
    rel = st.selectbox("Planilha", available)
    rows = metrics.load_table(ROOT, rel) or []
    df = pd.DataFrame(rows)
    if "year" in df:
        df["year"] = df["year"].astype(str)
    df = df.drop(columns=["labelSource"], errors="ignore")  # a origem dos rótulos não aparece no dashboard
    query = st.text_input("Filtrar linhas (texto em qualquer coluna)")
    if query:
        mask = df.astype(str).apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
        df = df[mask]
    st.caption(f"{len(df)} linhas · {rel}")
    st.dataframe(df, hide_index=True, use_container_width=True, height=480)
    st.download_button("Baixar CSV", metrics.safe_csv(df).to_csv(index=False).encode("utf-8"),
                       file_name=Path(rel).stem + ".csv", mime="text/csv")


# ---------------------------------------------------------------- página

st.set_page_config(page_title="Logbook ML", page_icon="📓", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

options = sources()
choice = st.sidebar.selectbox("Origem dos relatórios", list(options))
ROOT = options[choice]
st.sidebar.caption(f"Pasta: `{metrics.sem_silver(ROOT)}`")
if st.sidebar.button("Recarregar"):
    st.rerun()
st.sidebar.markdown("Metas: `docs/specs/ml-track.md` no Logbook.")

BOARD = metrics.build(ROOT)
R = metrics.load_reports(ROOT)

st.markdown("# Logbook ML")
st.markdown("<p class='lb-sub'>Do dado ao modelo: os lotes de questões que a IA gerou, o treino com baselines e "
            "famílias de modelo, a busca de hiperparâmetros, a validação (CV, LOGO e teste 2024), o MLflow e a API. "
            "Tudo vem dos arquivos que o pipeline gravou em <code>data/</code>.</p>", unsafe_allow_html=True)
for message in BOARD.errors:
    st.warning(metrics.sem_silver(message))

# As quatro abas principais sempre aparecem; as outras, só quando a origem tem os arquivos delas.
ABAS = [("Dados", tab_dados), ("Treino", tab_treino), ("Ganho", tab_ganho), ("Produção", tab_producao)]
OPCIONAIS = {"juizes": ("Juízes", tab_juizes), "socratic": ("Modelo socrático", tab_socratic), "rag": ("RAG", tab_rag),
             "bench": ("Desempenho local", tab_bench), "tables": ("Planilhas", tab_tables)}
com_dados = metrics.abas_com_dados(ROOT)
ABAS += [OPCIONAIS[k] for k in OPCIONAIS if k in com_dados]

for tab, (_, fn) in zip(st.tabs([nome for nome, _ in ABAS]), ABAS):
    with tab:
        fn()

st.divider()
tiles(tuple(SECAO_DA_ABA[k] for k in SECAO_DA_ABA if k not in com_dados))
