"""Dashboard das métricas de ML do Logbook.

Lê os relatórios do treino e os que o Logbook (cmd/logbook-ml) grava em data/ e mostra cada
métrica prometida na especificação: gráficos por área, tabela de metas e planilhas.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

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

FAMILIA_NOME = {
    "random_forest": "Floresta aleatória",
    "logistic_regression": "Regressão logística",
    "logistic": "Regressão logística",
    "decision_tree": "Árvore de decisão",
    "knn": "KNN",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "majority": "Classe majoritária",
    "similarity_rule": "Regra de similaridade",
    "area_batch": "Área × lote",
}

ESCOPO_NOME = {
    "all": "Todas as áreas",
    **metrics.AREA_NOME,
}

GRUPO_DESCRICAO = {
    "embeddings": "só embeddings",
    "lexicais": "só lexicais",
    "juiz": "só veredito do juiz local",
    "todos": "todos juntos",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=JetBrains+Mono&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input, select {{ font-family: 'Hanken Grotesk', system-ui, sans-serif; }}
.stApp {{ background: {BG}; }}
h1, h2, h3, h4 {{ font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; color: {INK}; letter-spacing: -0.01em; }}
h3, h4 {{ margin-top: 1.75rem !important; margin-bottom: 0.35rem !important; padding-top: 0.9rem; border-top: 1px solid {GRID}; }}
code {{ font-family: 'JetBrains Mono', monospace; }}
[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
.lb-sub, .lb-lead {{ max-width: 72ch; color: {INK2}; line-height: 1.55; }}
.lb-sub {{ margin-top: -0.5rem; margin-bottom: 1rem; }}
.lb-lead {{ margin: 0 0 1rem; }}
.lb-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 8px 0 20px; }}
.lb-tile {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(28,35,48,.05), 0 1px 3px rgba(28,35,48,.07); }}
.lb-tile .k {{ color: {INK2}; font-size: 0.82rem; }}
.lb-tile .v {{ font-family: 'Newsreader', Georgia, serif; font-size: 1.85rem; color: {INK}; line-height: 1.15; margin: 2px 0; }}
.lb-tile .s {{ font-size: 0.8rem; color: {INK2}; line-height: 1.35; }}
[data-testid="stPlotlyChart"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 8px 10px 4px;
  box-shadow: 0 1px 2px rgba(28,35,48,.05), 0 1px 3px rgba(28,35,48,.07); overflow: hidden; }}
[data-testid="stExpander"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
[data-testid="stExpander"] details {{ border: none; }}
[data-testid="stExpander"] summary {{ font-weight: 500; color: {INK}; }}
.lb-empty {{ background: {CARD}; border: 1px dashed {BORDER}; border-radius: 12px; padding: 16px 18px; color: {INK2}; margin: 8px 0 14px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
</style>
"""


def nome_familia(familia: str) -> str:
    return FAMILIA_NOME.get(familia, familia)


def nome_escopo(escopo: str) -> str:
    return ESCOPO_NOME.get(escopo, metrics.sem_silver(escopo))


def fmt_num(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}".replace(".", ",")


def fmt_pct(x: Optional[float], digits: int = 0) -> str:
    return "—" if x is None else f"{100 * x:.{digits}f}%".replace(".", ",")


def pp(x: float) -> str:
    return f"{x:+.1f}".replace(".", ",")


def sources() -> dict[str, Path]:
    found = {}
    if metrics.has_any_report(DATA_ROOT):
        found["Última execução"] = DATA_ROOT
    evals = DATA_ROOT / "evals"
    if evals.is_dir():
        for run in sorted(p for p in evals.glob("*/*") if p.is_dir()):
            found[metrics.sem_silver(f"{run.parent.name}/{run.name}")] = run
    if not found:
        found["Última execução"] = DATA_ROOT
    return found


def fig_base(fig: go.Figure, title: str, height: int = 360, pct: bool = False) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"family": "Newsreader, Georgia, serif", "size": 18, "color": INK}},
        height=height, margin={"l": 8, "r": 8, "t": 70, "b": 8}, paper_bgcolor=CARD, plot_bgcolor=CARD,
        font={"family": "Hanken Grotesk, system-ui, sans-serif", "color": INK2, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "xanchor": "left", "title": None},
        barcornerradius=4, bargap=0.35,
        bargroupgap=0.08, hoverlabel={"bgcolor": CARD, "bordercolor": BORDER, "font": {"color": INK}},
    )
    # automargin abre espaço para os rótulos rotacionados do eixo X em vez de deixá-los
    # embaixo da legenda ou cortados pelo cartão.
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont={"color": INK2}, automargin=True)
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
    """O topo de cada aba: a pergunta que ela responde e um resumo curto do glossário."""
    st.caption(texto)
    st.markdown(f"<p class='lb-lead'>{glossario.abertura(aba)}</p>", unsafe_allow_html=True)


def explicar(*chaves: str, titulo: str = "Como ler esta seção", extras: tuple[str, ...] = ()) -> None:
    """Expander de glossário com título descritivo.
    Chaves posicionais são conferidas por test_glossario.py; chave inexistente levanta KeyError."""
    todas = [c for c in (*extras, *chaves) if c]
    if not todas:
        return
    with st.expander(titulo):
        st.markdown("\n\n".join(glossario.texto(c) for c in todas))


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


# ---------------------------------------------------------------- abas


def tab_dados() -> None:
    pergunta("De onde vêm as questões e quais critérios mais reprovam?", "aba_dados")
    _, rotulo_pasta = metrics.pasta_de_lotes(DATA_ROOT, R["pipeline"])
    lotes = metrics.load_lotes(DATA_ROOT, R["pipeline"])
    for l in lotes:
        l["nome"], l["pasta"] = metrics.sem_silver(l["nome"]), metrics.sem_silver(l["pasta"])
    revisao_humana = bool(lotes) and all(l.get("origem") == ["human"] for l in lotes)
    st.markdown("#### Lote de questões derivadas" if len(lotes) == 1 else "#### Lotes de questões derivadas")
    if not lotes:
        empty(f"nenhum lote encontrado em {rotulo_pasta}")
    else:
        total = sum(l["itens"] for l in lotes)
        dev_total = sum(l["dev"] for l in lotes)
        teste_total = sum(l["teste"] for l in lotes)
        bases_total = sum(l["bases"] for l in lotes)
        bases_dev = sum(l["basesDev"] for l in lotes)
        bases_teste = sum(l["basesTeste"] for l in lotes)
        invalidos = sum(l["invalidos"] for l in lotes)
        media_base = f" · {fmt_num(total / bases_total)} derivadas/base" if bases_total else ""
        st.markdown(stat_html([
            ("Questões derivadas", str(total), f"{dev_total} desenvolvimento · {teste_total} teste 2024"),
            ("Questões-base do ENEM", str(bases_total), f"{bases_dev} dev · {bases_teste} teste{media_base}"),
            ("Inválidas", f"{invalidos / total:.0%}" if total else "—",
             f"{invalidos} de {total}: classe que o modelo aprende a barrar"),
        ]), unsafe_allow_html=True)
        regra = metrics.regra_do_rotulo(R["pipeline"], lotes)
        regra_extra = (f"regra_do_rotulo_{regra}".lower(),) if regra else ()
        if len(lotes) == 1:
            l = lotes[0]
            areas_txt = " · ".join(f"{metrics.AREA_NOME.get(a, a)} {v['itens']}" for a, v in l["porArea"].items())
            gerador = metrics.sem_silver(l["modelo"] or ", ".join(l["gerador"]) or "—")
            if l["descricao"]:
                st.markdown(f"<p class='lb-lead'><strong>{l['nome']}</strong>: {metrics.sem_silver(l['descricao'])}</p>",
                            unsafe_allow_html=True)
            st.caption(f"Por área: {areas_txt} · Gerador: {gerador}.")
            explicar("lote", "questao_base", "questao_derivada", "questao_invalida", "gerador", "juiz_ia",
                     titulo="Entenda o lote e a regra de validade", extras=regra_extra)
        else:
            for l in lotes:
                if l["descricao"]:
                    st.markdown(f"<p class='lb-lead'><strong>{l['nome']}</strong>: {metrics.sem_silver(l['descricao'])}</p>",
                                unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{
                "Lote": l["nome"], "Questões derivadas": l["itens"],
                "Desenvolvimento": l["dev"], "Teste (2024)": l["teste"],
                "Questões-base": f"{l['bases']} ({l['basesDev']} dev · {l['basesTeste']} teste)",
                "Derivadas por base": fmt_num(l["itens"] / l["bases"]) if l["bases"] else "—",
                "Por área": " · ".join(f"{metrics.AREA_NOME.get(a, a)} {v['itens']}" for a, v in l["porArea"].items()),
                "Gerador": metrics.sem_silver(l["modelo"] or ", ".join(l["gerador"]) or "—"),
                "Filtro prévio": metrics.sem_silver(l["filtroPrevio"] or "—"),
                "Avaliação": ", ".join(l["juiz"]) or ("revisão humana" if l.get("origem") == ["human"] else "—")}
                for l in lotes]),
                hide_index=True, use_container_width=True)
            contagem: dict[str, int] = {}
            for l in lotes:
                for b in l["idsBase"]:
                    contagem[b] = contagem.get(b, 0) + 1
            comuns = sum(1 for n in contagem.values() if n > 1)
            st.caption(f"As questões-base quase não se repetem entre os lotes: {comuns} em comum, "
                       f"{len(contagem)} distintas no total. Os gráficos abaixo somam todos os lotes como um conjunto só.")
            if {l["pasta"] for l in lotes} == {"go-sem-filtro", "python-filtrado"}:
                explicar("lote", "lotes_do_repositorio", "questao_base", "questao_derivada", "questao_invalida",
                         "gerador", "juiz_ia", titulo="Entenda os lotes e a regra de validade", extras=regra_extra)
            else:
                explicar("lote", "questao_base", "questao_derivada", "questao_invalida", "gerador", "juiz_ia",
                         titulo="Entenda os lotes e a regra de validade", extras=regra_extra)

        todos = metrics.somar_lotes(lotes)
        juizados = metrics.somar_lotes([l for l in lotes if l["temJuiz"]])
        areas = list(todos["porArea"])
        nomes = [metrics.AREA_NOME.get(a, a) for a in areas]

        def parte(soma: dict, a: str, campo: str) -> float:
            v = soma["porArea"].get(a) or {}
            return v.get(campo, 0) / max(v.get("itens", 0), 1)

        st.markdown("#### Qualidade por área e critérios")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=nomes, y=[parte(todos, a, "invalidos") for a in areas], marker_color=CAT[0],
                                   customdata=[[todos["porArea"][a]["invalidos"], todos["porArea"][a]["itens"]] for a in areas],
                                   hovertemplate="%{x}<br>%{y:.0%} inválidas (%{customdata[0]} de %{customdata[1]})<extra></extra>"))
            show(fig_base(fig, "Questões inválidas por área", pct=True))
            st.caption("Mostra onde há mais reprovações: em exatas costuma ser erro de conta; em texto, comando ou alternativas.")
        with c2:
            if juizados["itens"]:
                fig = go.Figure(go.Bar(x=nomes, y=[parte(juizados, a, "comandoDiscorda") for a in areas], marker_color=CAT[1],
                                       hovertemplate="%{x}<br>%{y:.0%} com comando e alternativas discordando<extra></extra>"))
                show(fig_base(fig, "Comando e alternativas não combinam, por área", pct=True))
                st.caption("Casos em que a revisão apontou comando cortado ou alternativa que não completa a frase."
                           if revisao_humana else
                           "Casos em que o juiz apontou comando cortado ou alternativa que não completa a frase.")
            else:
                empty("nenhum lote com detalhamento de critérios")
        if juizados["itens"]:
            crit = list(metrics.CRITERIOS.items())
            total_j = max(juizados["itens"], 1)
            fig = go.Figure(go.Bar(x=[n for _, n in crit],
                                   y=[sum(v["criterios"][c] for v in juizados["porArea"].values()) / total_j for c, _ in crit],
                                   marker_color=CAT[2],
                                   hovertemplate="%{x}<br>reprovado em %{y:.0%} das questões avaliadas<extra></extra>"))
            titulo_crit = ("Critérios reprovados na avaliação" if revisao_humana
                           else "Critérios reprovados pelo juiz")
            show(fig_base(fig, titulo_crit, pct=True, height=300))
            st.caption("Os quatro critérios principais da rubrica. A revisão também confere comando, habilidade da área, "
                       "cópia do texto-base e nota de qualidade."
                       if revisao_humana else
                       "Os quatro critérios das planilhas de avaliação. O juiz também confere comando, habilidade da área, "
                       "cópia do texto-base e nota de qualidade.")
            manter = [(a, juizados["porArea"][a]) for a in ("matematica", "natureza") if a in juizados["porArea"]]
            if manter:
                ator = "a avaliação" if revisao_humana else "o juiz"
                st.caption(f"Em matemática e natureza {ator} também confere se a questão exige cálculo ou conceito da área: "
                           + "; ".join(f"{metrics.AREA_NOME[a]}: {v['naoMantemArea']} de {v['itens']} perderam a habilidade"
                                       for a, v in manter) + ".")
            explicar("area", "comando_alternativas", "crit_consistente_gabarito", "crit_mesmo_conteudo",
                     "crit_independente", "crit_resposta_unica", "mantem_area",
                     titulo="Como ler os critérios por área")
        else:
            explicar("area", titulo="Como ler os resultados por área")

    st.markdown("#### Rotulagem humana")
    andamento = metrics.load_rotulagem(DATA_ROOT)
    if andamento:
        st.dataframe(pd.DataFrame([{
            "Lote": metrics.sem_silver(a["lote"]), "Planilha": a["planilha"], "Questões": a["itens"], "Preenchidas": a["preenchidos"],
            "Andamento": fmt_pct(a["preenchidos"] / a["itens"]) if a["itens"] else "—"} for a in andamento]),
            hide_index=True, use_container_width=True)
        st.caption("Pessoa 1 preenche as planilhas `a` e pessoa 2 as `b`, de forma independente. Uma linha conta como "
                   "preenchida quando os quatro critérios têm resposta.")
    else:
        empty("nenhuma planilha de rotulagem humana encontrada")
    agreement, labelled = R["agreement"], R["labelled"]
    if agreement:
        crit = agreement.get("criteriaKappa") or {}
        names = list(crit)
        vals = [crit[n] if crit[n] is not None else 0 for n in names]
        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=CAT[0],
                               text=[fmt_num(v) if crit[n] is not None else "indef." for v, n in zip(vals, names)],
                               textposition="outside", textfont_color=INK,
                               hovertemplate="%{y}: κ %{x:.2f}<extra></extra>"))
        target(fig, 0.60, "meta κ 0,60", horizontal=False)
        k = agreement.get("kappa")
        fig = fig_base(fig, f"Concordância entre avaliadores · geral κ = {fmt_num(k)}" if k is not None
                       else "Concordância entre avaliadores")
        fig.update_xaxes(range=[0, 1], gridcolor=GRID, showgrid=True)
        show(fig)
        st.caption("Kappa de Cohen: 1 = concordam sempre, 0 = acaso. Meta do projeto: 0,60 ou mais.")
    else:
        st.caption("A concordância (kappa) aparece assim que as duas pessoas concluírem o preenchimento das planilhas.")
    if labelled:
        df = pd.DataFrame(labelled)
        rate = df.groupby(["area", "model"]).questaoValida.mean().reset_index()
        fig = go.Figure()
        for i, model in enumerate(sorted(rate.model.unique())):
            part = rate[rate.model == model]
            fig.add_bar(x=[nome_escopo(a) for a in part.area], y=part.questaoValida, name=model,
                        marker_color=CAT[i % len(CAT)],
                        hovertemplate="%{x}<br>válidas %{y:.1%}<extra>" + model + "</extra>")
        show(fig_base(fig, "Questões válidas segundo as pessoas, por área e modelo", pct=True))
        explicar("rotulagem_humana", "kappa", "validas_pessoas",
                 titulo="Como ler a rotulagem humana e a concordância")
    else:
        explicar("rotulagem_humana", "kappa", titulo="Como ler a rotulagem humana e a concordância")

    derive = R["derive"]
    if derive:
        st.markdown("#### Formato da geração")
        df = pd.DataFrame(derive)
        fig = go.Figure()
        for i, (split, label) in enumerate((("dev", "Desenvolvimento"), ("test", "Teste 2024"))):
            part = df[df.split == split]
            fig.add_bar(x=part.model, y=part.formatRate, name=label, marker_color=CAT[i],
                        hovertemplate="%{x}<br>formato válido %{y:.1%}<extra>" + label + "</extra>")
        target(fig, 0.95, "meta 95%")
        show(fig_base(fig, "Formato válido por modelo", pct=True))
        explicar("formato_valido", "divisao_dev_teste", titulo="Como ler formato válido e divisão dos dados")
    metric_table("Geração")
    metric_table("Rotulagem")


def descrever_atributos(rep: dict, atributos: dict) -> str:
    """De onde vêm as colunas do modelo, a partir dos grupos do relatório (com ou sem o juiz)."""
    grupos = {g["key"]: g.get("columns") for g in ((rep.get("featureGroups") or {}).get("groups") or [])}
    partes = []
    if grupos.get("embeddings"):
        partes.append(f"{grupos['embeddings']} de embedding")
    if grupos.get("lexicais"):
        partes.append(f"{grupos['lexicais']} lexicais")
    if grupos.get("juiz"):
        juizes = ", ".join(atributos.get("juizes") or []) or "juiz local"
        partes.append(f"{grupos['juiz']} do juiz ({juizes})")
    return " + ".join(partes) or "atributos lexicais e de avaliação"


def tab_juizes() -> None:
    pergunta("Qual juiz local ajuda o filtro, e quanto?", "aba_juizes")
    rep = R["juizes"]
    linhas = metrics.tabela_de_juizes(rep)
    if not linhas:
        empty("relatório de comparação de juízes ainda não gerado")
        return
    base = rep.get("baseline") or {}
    lote_id = str(rep.get("lote") or "")
    nomes_lote = {l["pasta"]: l["nome"] for l in metrics.load_lotes(DATA_ROOT, R["pipeline"])}
    lote_nome = metrics.sem_silver(nomes_lote.get(lote_id, lote_id))
    st.caption(f"{lote_nome}: {rep.get('devItems')} questões de desenvolvimento e "
               f"{rep.get('testItems')} do teste 2024, com rótulos humanos. Todos os juízes recebem o mesmo prompt; "
               "o filtro testa uma regressão logística com área + veredito. Só a área alcança ROC-AUC "
               f"{fmt_num(base.get('testRocAuc') or 0)} no teste: um juiz só agrega valor acima dessa linha.")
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
        fig = fig_base(fig, "ROC-AUC com área + veredito do juiz", height=440)
        fig.update_yaxes(range=[0, 1])
        show(fig)
    with c2:
        fig = go.Figure()
        fig.add_bar(x=nomes, y=[x["invalidasSemFiltroDev"] or 0 for x in linhas], name="sem filtro", marker_color=WITHOUT)
        fig.add_bar(x=nomes, y=[x["invalidasServidasDev"] or 0 for x in linhas], name="aceitas pelo juiz", marker_color=CAT[0])
        fig.add_bar(x=nomes, y=[x["invalidasEntreRejeitadasDev"] or 0 for x in linhas], name="rejeitadas pelo juiz",
                    marker_color=CAT[1])
        fig = fig_base(fig, "% de inválidas no dev, usando só o veredito do juiz", height=440)
        show(fig)
    st.caption("Um juiz útil reduz as inválidas entre as aceitas e concentra inválidas entre as rejeitadas. "
               "Juízes de API e o juiz sem raciocínio aparecem apenas para estudo: o app usa um juiz local com raciocínio.")
    with st.expander("Ver tabela completa dos juízes", expanded=False):
        st.dataframe(pd.DataFrame([{
            "Juiz": n, "ROC-AUC CV": fmt_num(x["cv"]),
            "ROC-AUC teste 2024": fmt_num(x["teste"]),
            "IC 95% teste": "—" if x["icBaixo"] is None else f"{fmt_num(x['icBaixo'])}–{fmt_num(x['icAlto'])}",
            "Aceita (dev)": f"{x['aceitaDev']}%" if x["aceitaDev"] is not None else "—",
            "Inválidas aceitas (dev)": f"{x['invalidasServidasDev']}%" if x["invalidasServidasDev"] is not None else "—",
            "Inválidas rejeitadas (dev)": f"{x['invalidasEntreRejeitadasDev']}%" if x["invalidasEntreRejeitadasDev"] is not None else "—",
            "Aceita (teste)": f"{x['aceitaTeste']}%" if x["aceitaTeste"] is not None else "—"}
            for n, x in zip(nomes, linhas)]), hide_index=True, use_container_width=True)
    explicar("juiz_ia", "roc_auc", titulo="Como ler a comparação de juízes")


def grafico_confusao(rep: dict) -> None:
    """Mapa de calor da matriz de confusão do modelo escolhido, na CV agrupada e no teste 2024."""
    mc = metrics.matrizes_de_confusao(rep)
    if not mc:
        empty("matriz de confusão não disponível neste relatório")
        return
    st.caption(f"Acertos e erros de **{nome_familia(mc['familia'])}** ({mc['params']}) no limiar escolhido. "
               "A cor mostra a proporção por linha e o número dentro é a contagem.")
    colunas = st.columns(2)
    for coluna, chave, titulo in zip(colunas, ("cv", "teste"), ("CV agrupada (5 dobras)", "Teste 2024")):
        m = mc[chave]
        if m is None:
            with coluna:
                empty(f"matriz de {titulo.lower()} não disponível neste relatório")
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
    st.caption("Inválida barrada = acerto. Inválida liberada = questão ruim chega ao aluno. "
               "Válida barrada = boa questão descartada à toa.")
    if rep.get("thresholdRule") == "aceite":
        alvo = rep.get("acceptRateTarget") or 0.8
        cv = mc.get("cv")
        cv_prec = (cv["tp"] / (cv["tp"] + cv["fp"])) if cv and (cv["tp"] + cv["fp"]) else None
        extra_prec = f" (precisão de {fmt_pct(cv_prec)} na CV)" if cv_prec is not None else ""
        st.caption(f"Como o limiar é calibrado para aceitar cerca de {alvo:.0%} das questões no desenvolvimento, o filtro "
                   f"atua como uma peneira seletiva: barra só os casos mais suspeitos{extra_prec} para não descartar "
                   "boas questões em excesso — por isso o recall e o F1 ficam propositalmente mais baixos.")


def grafico_pr(rep: dict) -> None:
    """Curva precisão × recall do modelo escolhido no teste, com os baselines como pontos."""
    pr = metrics.curva_pr(rep)
    if not pr:
        empty("curva precisão × recall não disponível neste relatório")
        return
    fig = go.Figure()
    fam = nome_familia(pr["familia"])
    fig.add_scatter(x=pr["recall"], y=pr["precisao"], mode="lines", name=f"{fam} (todos os limiares)",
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
        bnome = nome_familia(b["familia"])
        fig.add_scatter(x=[b["recall"]], y=[b["precisao"]], mode="markers", name=f"baseline: {bnome}",
                        marker={"size": 11, "color": [WITHOUT, CAT[1], CAT[3]][i % 3], "line": {"color": CARD, "width": 1.5}},
                        hovertemplate=bnome + "<br>recall %{x:.2f}<br>precisão %{y:.2f}<extra></extra>")
    if pr["prevalencia"] is not None:
        fig.add_scatter(x=[0, 1], y=[pr["prevalencia"]] * 2, mode="lines", name=f"chute ({pr['prevalencia']:.0%} inválidas)",
                        line={"dash": "dash", "color": INK2, "width": 1.5}, hoverinfo="skip")
    fig = fig_base(fig, "Precisão × recall no teste 2024", height=380)
    fig.update_xaxes(title="recall (das inválidas, quantas o modelo pegou)", range=[0, 1.02])
    fig.update_yaxes(title="precisão (das barradas, quantas eram inválidas)", range=[0, 1.05])
    show(fig)
    st.caption("A curva mostra a troca entre precisão e recall ao variar o limiar. O modelo agrega sinal quando "
               "passa acima dos baselines e da linha de chute.")


def grafico_treino_x_validacao(rep: dict) -> None:
    """F1 no treino × F1 fora do fold ao variar k, a profundidade, o número de árvores ou C da família escolhida."""
    tv = metrics.treino_x_validacao(rep)
    if not tv:
        empty("comparação treino × validação não disponível neste relatório")
        return
    st.markdown(f"**Curvas treino × validação: {nome_familia(tv['familia'])}**")
    if tv["curvas"]:
        colunas = st.columns(min(2, len(tv["curvas"])))
        for i, c in enumerate(tv["curvas"]):
            fig = go.Figure()
            for chave, rotulo, cor in (("treinoF1", "treino (visto pelo modelo)", CAT[1]),
                                       ("validacaoF1", "validação (fora do fold)", CAT[0])):
                fig.add_scatter(x=c["valores"], y=c[chave], mode="lines+markers", name=rotulo,
                                line={"color": cor, "width": 2.5}, marker={"size": 8, "color": cor},
                                hovertemplate=c["rotulo"] + " %{x:g}<br>F1 %{y:.2f}<extra>" + rotulo + "</extra>")
            if c["selecionado"] in c["valores"]:
                at = c["valores"].index(c["selecionado"])
                fig.add_scatter(x=[c["selecionado"]], y=[c["validacaoF1"][at]], mode="markers", name="escolhida",
                                marker={"size": 15, "color": CAT[0], "symbol": "diamond", "line": {"color": CARD, "width": 1.5}},
                                hoverinfo="skip")
            fig = fig_base(fig, f"F1 de treino e validação por {c['rotulo']}", height=320)
            fig.update_xaxes(title=c["rotulo"], type="log" if c["param"] == "C" else "linear",
                             tickmode="array", tickvals=c["valores"])
            fig.update_yaxes(title="F1 da classe inválida", range=[0, 1.05])
            with colunas[i % len(colunas)]:
                show(fig)
    for frase in metrics.leitura_do_ajuste({**tv, "familia": nome_familia(tv["familia"])}):
        st.markdown(f"- {frase}")


def tab_treino() -> None:
    pergunta("Como o modelo foi escolhido e avaliado?", "aba_treino")
    rep, run = R["validity"], R["pipeline"]
    if not rep:
        empty("relatório de treino ainda não gerado pelo pipeline")
    else:
        tabela = metrics.comparacao_de_modelos(rep)
        grade = metrics.grade_de_hiperparametros(rep)
        selecionado = rep.get("selected", "—")
        selecionado_nome = nome_familia(selecionado)
        escolhido = next((x for x in tabela if x["escolhido"]), None)
        atributos = (run or {}).get("atributos") or {}
        registro = (run or {}).get("registro") or {}
        experimentos = [("Baselines", sum(1 for x in tabela if x["baseline"])),
                        ("Modelos", sum(1 for x in tabela if not x["baseline"])),
                        ("Configs", len(grade))]

        st.markdown("#### 1. Resumo do modelo escolhido")
        prior_cv = (rep.get("priorBaseline") or {}).get("cvRocAuc")
        sinal_v = "—"
        sinal_s = "vencedor na CV"
        if escolhido:
            if escolhido["cvRocAuc"] is not None:
                sinal_v = f"ROC-AUC {fmt_num(escolhido['cvRocAuc'])}"
                partes_sinal = []
                if escolhido["cvPrecisao"] is not None:
                    partes_sinal.append(f"Precisão {fmt_pct(escolhido['cvPrecisao'])}")
                if escolhido["cvBrier"] is not None:
                    partes_sinal.append(f"Brier {fmt_num(escolhido['cvBrier'], 3)}")
                if prior_cv is not None:
                    partes_sinal.append(f"prior {fmt_num(prior_cv)}")
                sinal_s = " · ".join(partes_sinal) or f"F1 CV {fmt_num(escolhido['cv'])}"
            elif escolhido["cv"] is not None:
                sinal_v = f"F1 CV {fmt_num(escolhido['cv'])}"
                sinal_s = "validação cruzada agrupada"
        total_itens = (run or {}).get("itens", rep.get("devExamples", 0) + rep.get("testExamples", 0))
        n_cols = atributos.get("colunas")
        st.markdown(stat_html([
            ("Modelo escolhido", selecionado_nome,
             escolhido["params"] if escolhido and escolhido["params"] else "vencedor na CV"),
            ("Sinal na validação (CV)", sinal_v, sinal_s),
            ("Base e atributos",
             f"{total_itens} · {n_cols} atrib." if n_cols is not None else str(total_itens),
             f"{rep.get('devExamples', '—')} dev · {rep.get('testExamples', '—')} teste · {descrever_atributos(rep, atributos)}"),
            ("Model Registry", f"v{registro.get('versao', '—')} · {registro.get('estagio', '—')}",
             " · ".join(f"{n} {v}" for n, v in experimentos)),
        ]), unsafe_allow_html=True)
        link = servicos.mlflow_url()
        if link:
            st.caption(f"Histórico completo de rodadas disponível no MLflow em {link.replace('mlflow:5000', 'localhost:5000')}.")
        explicar("modelo_escolhido", "roc_auc", "brier", "divisao_dev_teste", "atributos", "dobras", "cv_agrupada",
                 "model_registry", "mlflow", titulo="Entenda o resumo do treino e o registro")

        st.markdown("#### 2. Comparação de modelos e baselines")
        usa_brier = any(x["cvBrier"] is not None for x in tabela if not x["baseline"])
        if usa_brier:
            st.caption("Baselines são as réguas mínimas de comparação. A escolha usa o menor **Brier score** na validação "
                       "cruzada agrupada (com desempate por ROC-AUC e PR-AUC) para priorizar probabilidades bem "
                       "calibradas; o teste 2024 entra só como relatório final.")
        else:
            st.caption("Baselines são as réguas mínimas de comparação. A escolha usa a validação cruzada agrupada; "
                       "o teste 2024 entra só como relatório final.")
        nomes = [("◆ " if x["escolhido"] else "") + nome_familia(x["familia"]) for x in tabela]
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
            st.caption(f"◆ = modelo exportado: **{selecionado_nome}**, escolhido só pelo desenvolvimento.")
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
                st.caption(f"O limiar é calibrado para aceitar cerca de {alvo:.0%} das questões no desenvolvimento "
                           "(previsões fora do fold), preservando o aproveitamento de questões novas.")
            else:
                st.caption("O limiar busca manter o recall da classe inválida em pelo menos 0,80 na validação cruzada.")
        with st.expander("Ver tabela completa de modelos e baselines", expanded=False):
            st.dataframe(pd.DataFrame([{
                "Modelo": ("◆ " if x["escolhido"] else "") + nome_familia(x["familia"]),
                "Tipo": "baseline" if x["baseline"] else "modelo",
                "Melhor configuração": x["params"] or "—",
                "ROC-AUC CV": fmt_num(x["cvRocAuc"]),
                "Precisão CV": fmt_pct(x["cvPrecisao"]),
                "Brier CV": fmt_num(x["cvBrier"], 3),
                "F1 CV": fmt_num(x["cv"]), "± desvio": fmt_num(x["cvDesvio"]),
                "F1 LOGO": fmt_num(x["logo"]), "F1 CV aninhada": fmt_num(x["aninhada"]),
                "ROC-AUC teste": fmt_num(x["testeRocAuc"]),
                "F1 teste 2024": fmt_num(x["teste"]), "Recall teste": fmt_num(x["recall"]),
                "Configurações testadas": x["configuracoes"]} for x in tabela]),
                hide_index=True, use_container_width=True)
        grafico_confusao(rep)
        grafico_pr(rep)
        explicar("baseline", "baseline_majoritaria", "baseline_similaridade", "baseline_area_lote",
                 "familias", "regressao_logistica", "knn", "arvore", "floresta", "lightgbm", "xgboost",
                 "f1", "precisao", "recall", "pr_auc", "limiar", "logo", "cv_aninhada", "desvio",
                 "teste_2024", "configuracoes", "matriz_de_confusao", "curva_pr",
                 titulo="Glossário de modelos, baselines e métricas")

        st.markdown("#### 3. Quais atributos fazem diferença?")
        comparacao = metrics.grupos_de_atributos(rep)
        if comparacao:
            chaves_grupos = [GRUPO_DESCRICAO.get(g["chave"], g["rotulo"]) for g in comparacao["grupos"]]
            lista_grupos = ", ".join(chaves_grupos[:-1]) + f" e {chaves_grupos[-1]}" if len(chaves_grupos) > 1 else (chaves_grupos[0] if chaves_grupos else "")
            st.caption(f"O modelo escolhido ({nome_familia(comparacao['familia'])}, {comparacao['params']}) reavaliado por grupo "
                       f"de atributos ({lista_grupos}). A medida é o **ROC-AUC** (0,5 = chute, 1 = separa tudo). "
                       "Isto é apenas um diagnóstico: o modelo exportado não muda.")
            lotes_distintos = sorted({x["lote"] for x in comparacao["lotes"]})
            fig = go.Figure()
            for i, (chave, rotulo) in enumerate((("cv", "CV agrupada (5 dobras)"), ("teste", "Teste 2024"))):
                fig.add_bar(x=[g["rotulo"] for g in comparacao["grupos"]],
                            y=[g[chave] if g[chave] is not None else 0 for g in comparacao["grupos"]], name=rotulo,
                            marker_color=[WITHOUT, CAT[0]][i],
                            hovertemplate="%{x}<br>" + rotulo + ": ROC-AUC %{y:.2f}<extra></extra>")
            target(fig, 0.5, "chute (0,5)")
            titulo_grupos = ("ROC-AUC por grupo de atributos (todos os lotes)" if len(lotes_distintos) > 1
                             else "ROC-AUC por grupo de atributos")
            fig = fig_base(fig, titulo_grupos)
            fig.update_yaxes(range=[0, 1])
            show(fig)
            for frase in metrics.leitura_dos_grupos(comparacao):
                st.markdown(f"- {frase}")
            if len(lotes_distintos) > 1:
                st.markdown("**Dentro de cada lote**")
                st.dataframe(pd.DataFrame([{
                    "Lote": metrics.sem_silver(x["lote"]), "Atributos": x["rotulo"], "Questões": x["itens"],
                    "Inválidas": x["invalidas"], "ROC-AUC CV": fmt_num(x["cv"]),
                    "ROC-AUC teste 2024": fmt_num(x["teste"])}
                    for x in comparacao["lotes"]]), hide_index=True, use_container_width=True)
                explicar("grupos_de_atributos", "roc_auc", "auc_por_lote", titulo="Como ler os grupos de atributos")
            else:
                explicar("grupos_de_atributos", "roc_auc", titulo="Como ler os grupos de atributos")
        else:
            empty("a comparação de grupos de atributos não aparece neste relatório")

        st.markdown("#### 4. Busca de hiperparâmetros e curvas de ajuste")
        if grade:
            st.caption(f"{len(grade)} configurações testadas nas {len({g['familia'] for g in grade})} famílias de modelo, "
                       "avaliadas na validação cruzada de desenvolvimento. O losango marca a configuração escolhida.")
            fig = go.Figure()
            familias = list(dict.fromkeys(nome_familia(g["familia"]) for g in grade))
            for g in grade:
                fnome = nome_familia(g["familia"])
                fig.add_scatter(x=[fnome], y=[g["cvF1"]], mode="markers", showlegend=False,
                                marker={"size": 13 if g["escolhida"] else 9, "color": CAT[0] if g["escolhida"] else WITHOUT,
                                        "symbol": "diamond" if g["escolhida"] else "circle", "line": {"color": CARD, "width": 1}},
                                error_y={"array": [g["cvF1Desvio"] or 0], "color": GRID, "thickness": 1},
                                hovertemplate=g["params"] + "<br>F1 CV %{y:.2f}<extra>" + fnome + "</extra>")
            fig = fig_base(fig, "F1 de CV de cada configuração, por família")
            fig.update_xaxes(categoryorder="array", categoryarray=familias)
            fig.update_yaxes(range=[0, max(1.0, max(g["cvF1"] or 0 for g in grade) * 1.1)])
            show(fig)
            grafico_treino_x_validacao(rep)
            explicar("hiperparametro", "treino_x_validacao", "hp_c", "hp_k", "hp_profundidade",
                     "hp_min_folha", "hp_n_arvores", "hp_taxa_aprendizado",
                     titulo="Como ler hiperparâmetros e curvas de ajuste")
        else:
            empty("a busca de hiperparâmetros não aparece neste relatório")
    metric_table("Classificador", "f1", "recall", "precisao", "pr_auc", "brier")


def tab_ganho() -> None:
    pergunta("O modelo aumenta as questões válidas entregues ao aluno?", "aba_ganho")
    enem = R["enem"]
    principal = metrics.ganho_principal(R["filtro"])
    # Os escopos batch-<lote> de filtro-eval.json ficam de fora: um lote contra outro não diz nada do modelo.
    rows = [r for r in metrics.best_of_n_rows(R["filtro"]) if not str(r["escopo"]).startswith("batch-")]

    st.markdown("#### Best-of-N: escolha do modelo no app")
    if principal:
        ic = principal["ic95"]
        fb_val = principal.get("comFallback")
        fb_pp = principal.get("ganhoComFallbackPp")
        fb_rate = principal.get("fallback")
        media_cand = principal.get("mediaCandidatas")
        if fb_val is not None and fb_pp is not None:
            detalhe_app = [f"{pp(fb_pp)} p.p. sobre o sorteio"]
            if fb_rate is not None:
                detalhe_app.append(f"usa a original em {fmt_pct(fb_rate)}")
            detalhe_sorteio = []
            if principal["bases"]:
                detalhe_sorteio.append(f"{principal['bases']} questões-base")
            if media_cand is not None:
                detalhe_sorteio.append(f"média de {fmt_num(media_cand, 1)} candidatas/base")
            detalhe_puro = [f"{pp(principal['pp'])} p.p. sem reserva"]
            if ic:
                detalhe_puro.append(f"IC 95%: {pp(ic[0])} a {pp(ic[1])} p.p.")
            st.markdown(stat_html([
                ("Válidas no fluxo do app", fmt_pct(fb_val), " · ".join(detalhe_app)),
                ("Sem o modelo (sorteio)", fmt_pct(principal["sorteio"]), " · ".join(detalhe_sorteio) or "sem filtro nem reserva"),
                ("Só ranqueando candidatas", fmt_pct(principal["escolha"]), " · ".join(detalhe_puro)),
            ]), unsafe_allow_html=True)
        else:
            st.markdown(stat_html([
                ("Best-of-N contra sorteio", f"{pp(principal['pp'])} p.p.",
                 " · ".join(([f"IC 95%: {pp(ic[0])} a {pp(ic[1])} p.p."] if ic else [])
                            + ([f"{principal['bases']} questões-base"] if principal["bases"] else []))),
                ("Candidata sorteada", fmt_pct(principal["sorteio"]), "válidas sem o modelo escolher"),
                ("Candidata escolhida", fmt_pct(principal["escolha"]), "válidas com o modelo escolhendo"),
            ]), unsafe_allow_html=True)
    else:
        empty("avaliação de Best-of-N ainda não gerada pelo pipeline")

    if rows:
        melhor_area = max((r for r in rows if r["escopo"] in metrics.AREA_NOME and r["ganho"] is not None),
                          key=lambda r: r["ganho"], default=None)
        nota_cand = ""
        if principal and principal.get("mediaCandidatas") is not None and principal.get("bases"):
            nota_cand = (f" Como o teste 2024 tem {principal['bases']} questões-base com média de "
                         f"{fmt_num(principal['mediaCandidatas'], 1)} candidatas por base, muitas bases têm pouca margem "
                         "para ranqueamento puro — o ganho prático aparece principalmente quando o filtro barra as piores "
                         "e recorre à questão original")
            if melhor_area and melhor_area["ganho"] > 0.05:
                nota_cand += (f" (e em {nome_escopo(melhor_area['escopo'])}, o ranqueamento sozinho já soma "
                              f"{pp(100 * melhor_area['ganho'])} p.p.).")
            else:
                nota_cand += "."
        st.caption("Para cada questão-base há N candidatas; o modelo escolhe a de menor chance de ser inválida e, "
                   "se ela ainda passar do limiar, o app recorre à questão original do ENEM." + nota_cand)
        todos = [r for r in rows if r["escopo"] in ("all", "linguagens", "humanas", "natureza", "matematica")] or rows
        fig = go.Figure()
        for i, (key, label) in enumerate((("sorteio", "candidata sorteada"), ("escolha", "candidata escolhida"),
                                          ("comFallback", "com a original como reserva"))):
            fig.add_bar(x=[nome_escopo(r["escopo"]) for r in todos], y=[r[key] or 0 for r in todos], name=label,
                        marker_color=[WITHOUT, WITH, CAT[2]][i],
                        hovertemplate="%{x}<br>" + label + " %{y:.0%}<extra></extra>")
        show(fig_base(fig, "Questões válidas servidas, por área", pct=True))
        with st.expander("Ver tabela por área", expanded=False):
            st.dataframe(pd.DataFrame([{
                "Escopo": nome_escopo(r["escopo"]),
                "Questões-base": r["bases"],
                "Sorteio": fmt_pct(r["sorteio"]),
                "Escolha do modelo": fmt_pct(r["escolha"]),
                "Ganho (p.p.)": "—" if r["ganho"] is None else pp(100 * r["ganho"]),
                "Usa a original": fmt_pct(r["fallback"]),
                "Com a original como reserva": fmt_pct(r["comFallback"])} for r in rows]),
                hide_index=True, use_container_width=True)
    if principal or rows:
        explicar("best_of_n", "sorteio", "fallback", "ganho_pp", "ic95", titulo="Como ler o ganho (Best-of-N)")

    st.markdown("#### Filtro direto (com e sem o modelo)")
    if not enem:
        empty("avaliação comparativa com e sem o modelo ainda não gerada")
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
            fig.update_yaxes(range=[0, max(wo["invalidRate"], w["invalidRate"], 0.05) * 1.25])
            show(fig)
        with c2:
            queda_pp = 100 * (wo["invalidRate"] - w["invalidRate"])
            st.markdown(stat_html([("Válidas mantidas", fmt_pct(enem["validKept"]), "boas questões preservadas pelo filtro"),
                                   ("Inválidas bloqueadas", fmt_pct(enem["invalidBlocked"]), f"de {enem['invalid']} inválidas no teste")]),
                        unsafe_allow_html=True)
            if queda_pp > 0:
                st.caption(f"Reduz as inválidas servidas de {fmt_pct(wo['invalidRate'])} para {fmt_pct(w['invalidRate'])} "
                           f"(-{fmt_num(queda_pp, 1)} p.p.), preservando {fmt_pct(enem['validKept'])} das boas questões.")
        explicar("com_sem_modelo", "validas_mantidas", "invalidas_bloqueadas", titulo="Como ler o filtro direto")
    metric_table("Modelo ENEM")


def stat_html(items) -> str:
    return "<div class='lb-tiles'>" + "".join(
        f"<div class='lb-tile'><div class='k'>{k}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>"
        for k, v, s in items) + "</div>"


def render_status_body() -> None:
    status = metrics.read_status(DATA_ROOT)
    if not status:
        st.info("Nenhuma execução do pipeline registrada neste ambiente ainda. Esta seção atualiza automaticamente "
                "assim que uma rodada começar.")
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
        st.caption("As outras abas continuam exibindo a última execução completa até que esta termine com sucesso.")
    elif situacao == "falhou":
        st.error(f"A execução {status.get('rodada')} falhou: {metrics.sem_silver(status.get('erro') or 'veja o log')}. "
                 "Os resultados das outras abas continuam sendo os da última execução completa.")
    else:
        st.success(f"Última execução {status.get('rodada')} terminou com sucesso: {feitos} de {total} passos.")
    with st.expander("Passos e log da execução atual", expanded=situacao in ("rodando", "em andamento", "falhou")):
        st.markdown(linhas)
        log = metrics.log_tail(DATA_ROOT)
        if log:
            st.code(metrics.sem_silver(log), language="text")


if hasattr(st, "fragment"):
    render_status = st.fragment(run_every=3)(render_status_body)
else:  # streamlit antigo: sem atualização automática, só o botão "Recarregar"
    render_status = render_status_body


def tab_producao() -> None:
    pergunta("O que está rodando agora e como estão os serviços?", "aba_producao")
    render_status()
    run = R["pipeline"]
    status_atual = metrics.read_status(DATA_ROOT) or {}
    st.markdown("#### Última execução completa")
    if not run:
        empty("nenhuma execução completa registrada ainda")
    else:
        lotes = run.get("lotes") or []
        nomes = {l["pasta"]: l["nome"] for l in metrics.load_lotes(DATA_ROOT, run)}  # nome legível do lote.json
        sel_prod = (run.get("treino") or {}).get("selecionado", "—")
        st.markdown(stat_html([
            ("Execução", run.get("rodada", "—"), run.get("inicio", "")),
            ("Questões", f"{run.get('itens', 0)}",
             ", ".join(f"{metrics.sem_silver(nomes.get(l['lote'], l['lote']))} ({l['itens']})" for l in lotes) or "—"),
            ("Modelo escolhido", nome_familia(sel_prod),
             f"Registry: v{(run.get('registro') or {}).get('versao', '—')} · {(run.get('registro') or {}).get('estagio', '—')}"),
        ]), unsafe_allow_html=True)
        if status_atual.get("rodada") != run.get("rodada"):
            steps = metrics.pipeline_steps(run)
            with st.expander("Ver detalhes dos passos", expanded=False):
                st.dataframe(pd.DataFrame([{
                    "Passo": s["passo"], "Situação": metrics.sem_silver(metrics.step_label(s)),
                    "Segundos": fmt_num(s["segundos"], 1)} for s in steps]),
                    hide_index=True, use_container_width=True)
        explicar("execucao", "passos_pipeline", "model_registry", titulo="Como funciona a execução do pipeline")

    st.markdown("#### Serviços")
    cols = st.columns(2)
    for col, (nome, url, caminho) in zip(cols, (("API de inferência", servicos.api_url(), "/health"),
                                                 ("MLflow", servicos.mlflow_url(), "/health"))):
        ok, detalhe = servicos.saude(url, caminho)
        col.markdown(stat_html([(nome, "● no ar" if ok else "○ fora do ar", detalhe if not ok else url)]),
                     unsafe_allow_html=True)
    explicar("api", "mlflow", titulo="Sobre a API e o MLflow")

    api_url = servicos.api_url()
    if not api_url:
        st.markdown("#### API de inferência")
        empty("API de inferência não configurada neste ambiente")
        return
    metricas_api, erro_metricas = servicos.buscar_json(api_url + "/metrics")
    if erro_metricas:
        st.markdown("#### API de inferência")
        empty(f"a API de inferência está indisponível no momento ({erro_metricas})")
        return

    st.markdown("#### Funcionamento da API")
    r = servicos.resumo_monitoramento(metricas_api)
    minutos = r["noArSegundos"] // 60
    st.markdown(stat_html([
        ("Requisições de inferência", str(r["requisicoes"]), f"/predict e /best-of-n, em {minutos} min no ar"),
        ("Erros", "—" if r["taxaErro"] is None else fmt_pct(r["taxaErro"]), f"{r['erros']} com status 400 ou maior"),
        ("Latência p95", "—" if r["p95"] is None else f"{r['p95']:g} ms", "da rota de inferência mais lenta"),
    ]), unsafe_allow_html=True)
    if r["rotas"]:
        st.dataframe(pd.DataFrame(r["rotas"]), hide_index=True, use_container_width=True)
    explicar("monitoramento_api", titulo="Como ler o monitoramento da API")

    st.markdown("#### Inferências da API")
    nota = metrics.inference_note(R["pipeline"])
    if nota:
        st.caption(metrics.sem_silver(nota))
    dados, erro = servicos.buscar_json(api_url + "/predictions?limit=1000")
    if erro:
        empty(f"não foi possível consultar as inferências gravadas ({erro})")
        return
    resumo = servicos.resumo_inferencias(dados)
    if not resumo["total"]:
        empty("a API ainda não registrou inferências")
        return
    st.markdown(stat_html([("Inferências", str(resumo["total"]), "gravadas pela API"),
                           ("Bloqueadas", fmt_pct(resumo["taxaBloqueio"]), f"{resumo['bloqueadas']} acima do limiar"),
                           ("Modelo", metrics.sem_silver(", ".join(resumo["versoes"])), "origem e versão")]),
                unsafe_allow_html=True)
    fig = go.Figure(go.Histogram(x=resumo["pInvalid"], nbinsx=20, marker_color=WITH,
                                 hovertemplate="P(inválida) %{x}<br>%{y} questões<extra></extra>"))
    fig.update_xaxes(range=[0, 1])
    show(fig_base(fig, "P(inválida) das questões que passaram pela API"))
    with st.expander("Ver últimas inferências", expanded=False):
        st.dataframe(pd.DataFrame([{
            "Quando": i["createdAt"], "Item": i.get("itemId"),
            "P(inválida)": fmt_num(i["pInvalid"], 3),
            "Bloqueada": "Sim" if i["invalid"] else "Não",
            "Modelo": metrics.sem_silver(f"{i['modelSource']} v{i['modelVersion'] or '—'}")}
            for i in dados[:100]]), hide_index=True, use_container_width=True)
    explicar("inferencia", "bloqueadas", "versao_modelo", "p_invalida", titulo="Como ler as inferências da API")


def tab_socratic() -> None:
    pergunta("O tutor socrático pergunta melhor que o modelo sem ajuste?", "aba_socratic")
    rep, (ws, wos), plaus = R["socratic"], R["blind"], R["plausibility"]
    mean = ((plaus or {}).get("comModelo") or {}).get("media")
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
            st.caption("Vazar a resposta: quanto menor, melhor. Nos demais critérios: quanto maior, melhor.")
        else:
            empty("avaliação automática do tutor socrático ainda não disponível")
    with c2:
        if rep:
            p = rep.get("mcnemarP")
            st.markdown(stat_html([
                ("McNemar exato", f"p = {fmt_num(p, 3)}" if p is not None else "—", "meta: p < 0,05 a favor do modelo"),
                ("Pares discordantes", f"{rep.get('withOnlyValid', 0)} × {rep.get('withoutOnlyValid', 0)}",
                 "só o modelo válido × só o base válido")]), unsafe_allow_html=True)
        if mean is not None:
            sem = ((plaus.get("semModelo") or {}).get("media") or 0)
            verdict = "meta atingida" if plaus.get("atingeMeta") else "meta não atingida"
            st.markdown(stat_html([("Nota cega de duas pessoas", f"{fmt_num(mean)} × {fmt_num(sem)}",
                                    f"com × sem o modelo, {plaus.get('cenarios', 0)} cenários · {verdict} "
                                    "(média ≥ 3,5 e as duas preferem o modelo)")]),
                        unsafe_allow_html=True)
        elif not ws:
            empty("avaliação humana cega ainda pendente (notas das duas pessoas não preenchidas)")
    if ws:
        fig = go.Figure()
        for scores, name, color in ((wos, "sem o modelo", WITHOUT), (ws, "com o modelo", WITH)):
            counts = pd.Series(scores).value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
            fig.add_bar(x=[str(i) for i in counts.index], y=counts.values, name=name, marker_color=color,
                        hovertemplate="nota %{x}: %{y} cenários<extra>" + name + "</extra>")
        mw, mwo = sum(ws) / len(ws), sum(wos) / len(wos)
        fig = fig_base(fig, f"Nota pedagógica cega (1–5) · média {fmt_num(mw)} com × {fmt_num(mwo)} sem", height=300)
        fig.update_xaxes(title_text="nota")
        show(fig)
    explicar("turno_socratico", "mcnemar", "nota_cega", titulo="Como ler a avaliação do tutor socrático")
    metric_table("Modelo socrático")


def tab_rag() -> None:
    pergunta("A busca nas anotações do aluno acha o trecho certo?", "aba_rag")
    rep = R["rag"]
    if not rep:
        empty("relatório de avaliação do RAG ainda não disponível")
        metric_table("RAG")
        return
    parts = [("ENEM (40)", rep.get("enem") or {}), ("chat (20)", rep.get("general_chat") or {})]
    c1, c2, c3 = st.columns(3)
    for col, key, title, goal, pct in ((c1, "hit_at_8", "Hit@8", 0.8, True), (c2, "mrr", "MRR", 0.5, False)):
        with col:
            labels = [("pendente" if key not in p else fmt_pct(p[key]) if pct else fmt_num(p[key]))
                      for _, p in parts]
            fig = go.Figure(go.Bar(x=[n for n, _ in parts], y=[p.get(key, 0) for _, p in parts],
                                   marker_color=[CAT[0], CAT[1]], text=labels,
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{text}<extra></extra>"))
            target(fig, goal, f"meta {goal:.0%}" if pct else f"meta {fmt_num(goal)}")
            fig = fig_base(fig, title, pct=pct)
            fig.update_yaxes(range=[0, 1.1])
            show(fig)
    with c3:
        h = rep.get("human") or {}
        if h.get("answers"):
            names = ["fidelidade", "precisão das citações"]
            vals = [h.get("faithfulness_both_raters", 0), h.get("citation_precision", 0)]
            fig = go.Figure(go.Bar(x=names, y=vals, marker_color=CAT[2], text=[fmt_pct(v) for v in vals],
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
            target(fig, 0.8, "meta 80%")
            fig = fig_base(fig, f"Julgamento humano · relevância {fmt_num(h.get('mean_relevance', 0), 1)}/5", pct=True)
            fig.update_yaxes(range=[0, 1.1])
            show(fig)
        else:
            empty("julgamento humano das respostas ainda pendente (fidelidade, precisão das citações e relevância)")
    origem = metrics.ORIGEM_RAG.get(rep.get("relevance_basis"))
    if origem:
        st.caption(f"Busca medida com {origem}: o item certo é aquele de onde a consulta saiu.")
    explicar("hit_at_8", "mrr", "julgamento_rag", titulo="Como ler as métricas do RAG")
    metric_table("RAG")


def tab_bench() -> None:
    pergunta("Quanto tempo o modelo leva para responder localmente?", "aba_bench")
    rep = R["bench"]
    if not rep:
        empty("medição de desempenho local ainda não disponível")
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
                                   text=[f"{fmt_num(part.get('medianSeconds', 0), 1)} s",
                                         f"{fmt_num(part.get('p90Seconds', 0), 1)} s"],
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{y:.1f} s<extra></extra>"))
            target(fig, goal, f"meta {goal} s (mediana)")
            fig = fig_base(fig, title)
            fig.update_yaxes(title_text="segundos", range=[0, max(goal, part.get("p90Seconds", 0)) * 1.25])
            show(fig)
    explicar("mediana_p90", titulo="Como ler mediana e p90")
    metric_table("Execução")


def tab_tables() -> None:
    pergunta("Onde conferir os dados brutos?", "aba_planilhas")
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
st.sidebar.caption("Selecione a execução para inspecionar os resultados.")
if st.sidebar.button("Recarregar"):
    st.rerun()

BOARD = metrics.build(ROOT)
R = metrics.load_reports(ROOT)

st.markdown("# Logbook ML")
st.markdown("<p class='lb-sub'>Acompanhamento dos dados, do treino do filtro de validade, do ganho para o aluno e "
            "dos serviços em produção.</p>", unsafe_allow_html=True)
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
