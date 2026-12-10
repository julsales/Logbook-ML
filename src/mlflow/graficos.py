"""Imagens do relatório do treino ENEM para anexar à rodada do MLflow: matriz de confusão (contagens e fração da
linha), curva precisão × recall e treino × validação. Só lê o validity-report.json; um relatório sem esses campos
(outros tipos de rodada, relatórios antigos) não gera nada."""

from pathlib import Path


def matriz(c):
    """(contagens, frações por linha) com linhas válida e inválida e colunas liberada e barrada."""
    contagens = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
    return contagens, [[v / (sum(linha) or 1) for v in linha] for linha in contagens]


def desenhar(relatorio, pasta):
    """Grava os PNGs que o relatório permite em `pasta` e devolve os caminhos."""
    if not isinstance(relatorio, dict):
        return []
    escolhido = next((r for r in relatorio.get("results") or []
                      if r.get("family") == relatorio.get("selected") and not r.get("baseline")), {})
    matrizes = [(titulo, (escolhido.get(chave) or {}).get("confusion"))
                for chave, titulo in (("cv", "CV agrupada"), ("test", "Teste 2024"))]
    matrizes = [(titulo, c) for titulo, c in matrizes if c]
    pr = relatorio.get("prCurve") or {}
    curvas = [c for c in (relatorio.get("validationCurves") or {}).get("curves") or [] if c.get("values")]
    if not (matrizes or pr.get("recall") or curvas):
        return []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pasta = Path(pasta)
    saida = []

    def salvar(fig, nome):
        fig.tight_layout()
        fig.savefig(pasta / nome, dpi=130)
        plt.close(fig)
        saida.append(pasta / nome)

    if matrizes:
        fig, eixos = plt.subplots(1, len(matrizes), figsize=(4.5 * len(matrizes), 4), squeeze=False)
        for ax, (titulo, c) in zip(eixos[0], matrizes):
            contagens, fracoes = matriz(c)
            ax.imshow(fracoes, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{contagens[i][j]}\n{fracoes[i][j]:.0%}", ha="center", va="center",
                            color="white" if fracoes[i][j] > 0.5 else "black")
            ax.set_xticks([0, 1], ["liberada", "barrada"])
            ax.set_yticks([0, 1], ["válida", "inválida"])
            ax.set_title(titulo)
        salvar(fig, "matriz-de-confusao.png")

    if pr.get("recall"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.step(pr["recall"], pr["precision"], where="post", label=pr.get("family", "modelo"))
        if pr.get("prevalence") is not None:
            ax.axhline(pr["prevalence"], ls="--", color="gray", label="chute")
        ax.set(xlabel="recall", ylabel="precisão", xlim=(0, 1.02), ylim=(0, 1.05),
               title="Precisão × recall no teste 2024")
        ax.legend()
        salvar(fig, "curva-pr.png")

    if curvas:
        fig, eixos = plt.subplots(1, len(curvas), figsize=(5 * len(curvas), 4), squeeze=False)
        for ax, c in zip(eixos[0], curvas):
            ax.plot(c["values"], c["trainF1"], marker="o", label="treino")
            ax.plot(c["values"], c["valF1"], marker="o", label="validação")
            ax.set(xlabel=c["param"], ylabel="F1", ylim=(0, 1.05))
            if c["param"] == "C":
                ax.set_xscale("log")
            ax.legend()
        salvar(fig, "treino-x-validacao.png")

    return saida
