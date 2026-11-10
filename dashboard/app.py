"""Dashboard das métricas de ML do Logbook.

Lê os relatórios que o logbook-ml escreve neste repositório e mostra cada
métrica prometida em specs/features/ml-track.md com a meta e a situação.
Métrica sem relatório aparece como "sem dados".
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

import metrics

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent.parent))

STATUS_ICON = {
    metrics.OK: "✅ atingiu",
    metrics.FAIL: "❌ não atingiu",
    metrics.INFO: "ℹ️ informativo",
    metrics.MISSING: "⏳ sem dados",
}


def sources(root: Path) -> dict[str, Path]:
    """A raiz (última execução de cada comando) e cada rodada congelada em evals/."""
    found = {"Última execução (raiz do repositório)": root}
    evals = root / "evals"
    if evals.is_dir():
        for run in sorted(p for p in evals.glob("*/*") if p.is_dir()):
            found[f"evals/{run.parent.name}/{run.name}"] = run
    return found


st.set_page_config(page_title="Logbook ML", page_icon="📊", layout="wide")
st.title("Logbook ML: métricas da trilha de ML")
st.caption("Metas de specs/features/ml-track.md no Logbook. Cada métrica mostra de qual arquivo veio.")

options = sources(DATA_ROOT)
choice = st.sidebar.selectbox("Origem dos relatórios", list(options))
root = options[choice]
st.sidebar.write(f"Pasta: `{root}`")
if st.sidebar.button("Recarregar"):
    st.rerun()

board = metrics.build(root)
rows = board.metrics

counts = {status: sum(1 for m in rows if m.status == status) for status in STATUS_ICON}
cols = st.columns(4)
for col, (status, label) in zip(cols, STATUS_ICON.items()):
    col.metric(label, counts[status])

for message in board.errors:
    st.warning(message)

only_missing = st.sidebar.checkbox("Mostrar só o que está sem dados")

for section in dict.fromkeys(m.section for m in rows):
    items = [m for m in rows if m.section == section and (not only_missing or m.status == metrics.MISSING)]
    if not items:
        continue
    st.subheader(section)
    frame = pd.DataFrame(
        [
            {
                "Métrica": m.name,
                "Valor": m.value if m.value is not None else "—",
                "Meta": m.target,
                "Situação": STATUS_ICON[m.status],
                "Observação": m.note,
                "Arquivo": m.source,
            }
            for m in items
        ]
    )
    st.dataframe(frame, hide_index=True, use_container_width=True)

    if section.startswith("Classificador") and "classifier" in board.tables:
        with st.expander("Todas as famílias do classificador"):
            st.dataframe(pd.DataFrame(board.tables["classifier"]), hide_index=True, use_container_width=True)
            chart = pd.DataFrame(board.tables["classifier"]).set_index("família")[["F1 CV", "F1 teste"]]
            st.bar_chart(chart)
    if section.startswith("Geração") and "valid_rate" in board.tables:
        with st.expander("Questões válidas por modelo"):
            st.bar_chart(pd.DataFrame(board.tables["valid_rate"]).set_index("modelo")["taxa"])
    if section.startswith("Modelo socrático") and "socratic" in board.tables:
        with st.expander("Com e sem o modelo socrático"):
            st.dataframe(pd.DataFrame(board.tables["socratic"]), hide_index=True, use_container_width=True)

with st.expander("Como gerar os relatórios"):
    st.markdown(
        """
Rode os comandos no Logbook com este repositório clonado como `ml-experiments/`:

| Arquivo | Comando |
| --- | --- |
| `rag-report.json` | `logbook-ml rag-score ...` |
| `derive-report.json` | `logbook-ml derive-report -json > ml-experiments/derive-report.json` |
| `labelled.jsonl` | `logbook-ml label-merge ...` |
| `label-agreement.json` | `logbook-ml label-agreement -json -a ... -b ... > ml-experiments/label-agreement.json` |
| `validity-report.json` | `logbook-ml classify-train` |
| `enem-eval.json` | `logbook-ml enem-eval` |
| `socratic-eval.json`, `socratic-blind.csv` | `logbook-ml socratic-eval` (as notas da planilha cega são preenchidas à mão) |
| `socratic-plausibility.json` | ainda não existe comando; formato esperado: `{"rate": 0.0–1.0, "sampled": 100}` |
| `bench.json` | `logbook-ml bench` |
"""
    )
