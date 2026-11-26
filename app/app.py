"""Dashboard das métricas de ML do Logbook.

Lê os relatórios do treino e os que o Logbook (cmd/logbook-ml) grava em data/ e mostra cada
métrica prometida em docs/specs/ml-track.md: gráficos por área, a tabela de
metas e as planilhas. Sem relatórios, mostra os dados FICTÍCIOS de sample/,
sempre com o aviso de exemplo.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import metrics

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", HERE.parent / "data"))
SAMPLE_ROOT = HERE / "sample"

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
.lb-sample {{ background: {SEL}; color: #6B3B2C; border: 1px solid #E39B85; border-radius: 10px;
  padding: 12px 16px; font-weight: 600; margin: 8px 0 16px; }}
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
            found[f"data/evals/{run.parent.name}/{run.name}"] = run
    found["Exemplo (dados fictícios)"] = SAMPLE_ROOT
    return found


def fig_base(fig: go.Figure, title: str, height: int = 320, pct: bool = False) -> go.Figure:
    if IS_SAMPLE:
        title = f"{title}  <span style='color:#6B3B2C;font-size:12px'>· EXEMPLO</span>"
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
    st.markdown(f"<div class='lb-empty'>○ Sem dados ainda: {msg}</div>", unsafe_allow_html=True)


def metric_table(section_prefix: str) -> None:
    items = [m for m in BOARD.metrics if m.section.startswith(section_prefix)]
    if not items:
        return
    frame = pd.DataFrame([{
        "Métrica": m.name, "Valor": m.value if m.value is not None else "—", "Meta": m.target,
        "Situação": f"{STATUS[m.status][2]} {STATUS[m.status][0]}", "Observação": m.note, "Arquivo": m.source,
    } for m in items])
    with st.expander(f"Tabela de metas · {items[0].section}", expanded=False):
        st.dataframe(frame, hide_index=True, use_container_width=True)


def tiles() -> None:
    html = ["<div class='lb-tiles'>"]
    for section in dict.fromkeys(m.section for m in BOARD.metrics):
        items = [m for m in BOARD.metrics if m.section == section and m.status != metrics.INFO]
        met = sum(m.status == metrics.OK for m in items)
        fail = sum(m.status == metrics.FAIL for m in items)
        miss = sum(m.status == metrics.MISSING for m in items)
        total = max(len(items), 1)
        bar = "".join(f"<span style='width:{100 * n / total:.1f}%;background:{c}'></span>"
                      for n, c in ((met, OK_C), (fail, BAD_C), (miss, BORDER)) if n)
        detail = f"{fail} não atingiu · {miss} sem dados" if (fail or miss) else "todas as metas"
        html.append(f"<div class='lb-tile'><div class='k'>{section}</div><div class='v'>{met}/{len(items)}</div>"
                    f"<div class='s'>metas atingidas · {detail}</div><div class='lb-bar'>{bar}</div></div>")
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


# ---------------------------------------------------------------- abas


def tab_generation() -> None:
    derive, labelled, agreement = R["derive"], R["labelled"], R["agreement"]
    c1, c2 = st.columns(2)
    with c1:
        if derive:
            df = pd.DataFrame(derive)
            fig = go.Figure()
            for i, (split, label) in enumerate((("dev", "2009–2017, 2022, 2023, 2025"), ("test", "2024"))):
                part = df[df.split == split]
                fig.add_bar(x=part.model, y=part.formatRate, name=label, marker_color=CAT[i],
                            hovertemplate="%{x}<br>formato válido %{y:.1%}<extra>" + label + "</extra>")
            target(fig, 0.95, "meta 95%")
            show(fig_base(fig, "Formato válido por modelo", pct=True))
        else:
            empty("derive-report.json (Logbook: logbook-ml derive-report -json)")
    with c2:
        if derive:
            fig = go.Figure()
            for i, (split, label) in enumerate((("dev", "2009–2017, 2022, 2023, 2025"), ("test", "2024"))):
                part = df[df.split == split]
                fig.add_bar(x=part.model, y=part.diversityRate, name=label, marker_color=CAT[i],
                            hovertemplate="%{x}<br>triplas diversas %{y:.1%}<extra>" + label + "</extra>")
            target(fig, 0.90, "meta 90%")
            show(fig_base(fig, "Diversidade das triplas", pct=True))
    c1, c2 = st.columns(2)
    with c1:
        if labelled:
            df = pd.DataFrame(labelled)
            rate = df.groupby(["area", "model"]).questaoValida.mean().reset_index()
            fig = go.Figure()
            for i, model in enumerate(sorted(rate.model.unique())):
                part = rate[rate.model == model]
                fig.add_bar(x=part.area, y=part.questaoValida, name=model, marker_color=CAT[i],
                            hovertemplate="%{x}<br>válidas %{y:.1%}<extra>" + model + "</extra>")
            show(fig_base(fig, "Questões derivadas válidas, por área e modelo", pct=True))
        else:
            empty("labelled.jsonl (label-merge)")
    with c2:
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
            fig = fig_base(fig, f"Kappa por critério · geral κ = {k:.2f}" if k is not None else "Kappa por critério")
            fig.update_xaxes(range=[0, 1], gridcolor=GRID, showgrid=True)
            show(fig)
        else:
            empty("label-agreement.json (Logbook: logbook-ml label-agreement -json)")
    metric_table("Geração")
    metric_table("Rotulagem")


def tab_classifier() -> None:
    rep, enem = R["validity"], R["enem"]
    if not rep:
        empty("validity-report.json (src/enem/train.sh)")
    else:
        res = rep.get("results") or []
        fams = [x["family"] for x in res]
        colors = [WITHOUT if x.get("baseline") else CAT[0] for x in res]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_bar(x=fams, y=[(x.get("test") or {}).get("f1", 0) for x in res], marker_color=colors,
                        name="teste 2024", showlegend=False,
                        hovertemplate="%{x}<br>F1 teste %{y:.2f}<extra></extra>")
            fig.add_scatter(x=fams, y=[x.get("cvF1Mean", 0) for x in res], mode="markers", name="média da CV",
                            marker={"size": 10, "color": INK, "symbol": "diamond", "line": {"color": CARD, "width": 2}},
                            error_y={"array": [x.get("cvF1Std", 0) for x in res], "color": INK2, "thickness": 1.5},
                            hovertemplate="%{x}<br>F1 CV %{y:.2f}<extra></extra>")
            fig = fig_base(fig, "F1 da classe inválida (barras: teste 2024 · ◆ CV)")
            fig.update_yaxes(range=[0, 1])
            show(fig)
            st.caption(f"Cinza = baselines. Modelo exportado: **{rep.get('selected', '—')}** "
                       "(escolhido pela CV, nunca pelo teste).")
        with c2:
            fig = go.Figure()
            for i, (key, label) in enumerate((("precision", "precisão"), ("recall", "recall"), ("prAuc", "PR-AUC"))):
                fig.add_bar(x=fams, y=[(x.get("test") or {}).get(key, 0) for x in res], name=label,
                            marker_color=CAT[i], hovertemplate="%{x}<br>" + label + " %{y:.2f}<extra></extra>")
            target(fig, 0.80, "recall mínimo 0,80")
            fig = fig_base(fig, "Precisão, recall e PR-AUC no teste 2024")
            fig.update_yaxes(range=[0, 1])
            show(fig)
    st.markdown("#### Modelo ENEM: com e sem")
    if not enem:
        empty("enem-eval.json (src/enem/train.sh)")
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
    metric_table("Classificador")
    metric_table("Modelo ENEM")


def stat_html(items) -> str:
    return "<div class='lb-tiles'>" + "".join(
        f"<div class='lb-tile'><div class='k'>{k}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>"
        for k, v, s in items) + "</div>"


def tab_socratic() -> None:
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
    else:
        empty("socratic-blind.csv com as notas preenchidas")
    metric_table("Modelo socrático")


def tab_rag() -> None:
    rep = R["rag"]
    if not rep:
        empty("rag-report.json (rag-score)")
        metric_table("RAG")
        return
    parts = [("ENEM (40)", rep.get("enem") or {}), ("chat (20)", rep.get("general_chat") or {})]
    c1, c2, c3 = st.columns(3)
    for col, key, title, goal, pct in ((c1, "hit_at_8", "Hit@8", 0.8, True), (c2, "mrr", "MRR", 0.5, False)):
        with col:
            fig = go.Figure(go.Bar(x=[n for n, _ in parts], y=[p.get(key, 0) for _, p in parts],
                                   marker_color=[CAT[0], CAT[1]],
                                   text=[f"{p.get(key, 0):.0%}" if pct else f"{p.get(key, 0):.2f}" for _, p in parts],
                                   textposition="outside", textfont_color=INK,
                                   hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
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
            empty("planilhas humanas do RAG")
    metric_table("RAG")


def tab_bench() -> None:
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
    metric_table("Execução")


def tab_tables() -> None:
    available = [rel for rel in metrics.TABLE_FILES if (ROOT / rel).is_file()]
    if not available:
        empty("nenhuma planilha nesta origem")
        return
    rel = st.selectbox("Planilha", available)
    rows = metrics.load_table(ROOT, rel) or []
    df = pd.DataFrame(rows)
    if "year" in df:
        df["year"] = df["year"].astype(str)
    query = st.text_input("Filtrar linhas (texto em qualquer coluna)")
    if query:
        mask = df.astype(str).apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
        df = df[mask]
    st.caption(f"{len(df)} linhas · {rel}" + ("  · EXEMPLO" if IS_SAMPLE else ""))
    st.dataframe(df, hide_index=True, use_container_width=True, height=480)
    st.download_button("Baixar CSV", metrics.safe_csv(df).to_csv(index=False).encode("utf-8"),
                       file_name=Path(rel).stem + ".csv", mime="text/csv")


# ---------------------------------------------------------------- página

st.set_page_config(page_title="Logbook ML", page_icon="📓", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

options = sources()
choice = st.sidebar.selectbox("Origem dos relatórios", list(options))
ROOT = options[choice]
IS_SAMPLE = ROOT == SAMPLE_ROOT
st.sidebar.caption(f"Pasta: `{ROOT}`")
if st.sidebar.button("Recarregar"):
    st.rerun()
st.sidebar.markdown("Metas: `docs/specs/ml-track.md` no Logbook.")

BOARD = metrics.build(ROOT)
R = metrics.load_reports(ROOT)

st.markdown("# Logbook ML")
st.markdown("<p class='lb-sub'>Métricas prometidas da trilha de ML: geração, rotulagem, classificador ENEM, "
            "modelo socrático, RAG e desempenho local.</p>", unsafe_allow_html=True)
if IS_SAMPLE:
    st.markdown("<div class='lb-sample'>DADOS DE EXEMPLO. Nenhum número desta página é resultado do projeto: "
                "são valores fictícios para mostrar o formato. Os resultados reais aparecem quando os relatórios "
                "forem gerados.</div>", unsafe_allow_html=True)
for message in BOARD.errors:
    st.warning(message)

tiles()

tabs = st.tabs(["Geração e rotulagem", "Classificador e modelo ENEM", "Modelo socrático", "RAG",
                "Desempenho local", "Planilhas"])
for tab, fn in zip(tabs, (tab_generation, tab_classifier, tab_socratic, tab_rag, tab_bench, tab_tables)):
    with tab:
        fn()
