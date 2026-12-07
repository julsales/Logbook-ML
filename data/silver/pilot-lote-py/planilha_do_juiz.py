
import csv
import json
import sys

CRITERIOS = ["consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica"]


def main(pilot_b, silver, saida):
    juiz = {}
    with open(silver, encoding="utf-8") as f:
        for linha in f:
            d = json.loads(linha)
            juiz[d["itemId"]] = d

    with open(pilot_b, encoding="utf-8-sig", newline="") as f:
        leitor = csv.DictReader(f)
        cab = leitor.fieldnames
        linhas = list(leitor)

    rotulos = CRITERIOS + ["concorda_com_comando", "nao_copia_texto", "mantem_a_area", "qualidade"]
    ja_rotuladas = [r["item_id"] for r in linhas if any(r[c].strip() for c in rotulos)]
    if ja_rotuladas:
        sys.exit(f"o pilot-b já tem rótulo em {len(ja_rotuladas)} itens; esta planilha parte do pilot-b vazio")

    sem_juiz, texto_diferente = [], []
    for r in linhas:
        d = juiz.get(r["item_id"])
        if d is None:
            sem_juiz.append(r["item_id"])
            continue
        if d["question"].strip() not in r["pergunta_derivada"]:
            texto_diferente.append(r["item_id"])
        b = lambda v: "1" if v else "0"
        for c in CRITERIOS:
            r[c] = b(d["judgeCriteria"][c])
        r["concorda_com_comando"] = b(d["judgeCommandAgrees"])
        r["nao_copia_texto"] = b(not d["judgeCopiedText"])
        r["mantem_a_area"] = b(d["judgeKeepsArea"])
        r["qualidade"] = str(d["judgeQuality"])
    if sem_juiz:
        sys.exit(f"{len(sem_juiz)} itens do piloto sem veredito do juiz: {sem_juiz}")
    if texto_diferente:
        sys.exit(f"{len(texto_diferente)} itens com pergunta diferente da do juiz: {texto_diferente}")

    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cab, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    print(f"{len(linhas)} itens gravados em {saida}, todos com veredito do juiz e a mesma pergunta derivada")


if __name__ == "__main__":
    main(*sys.argv[1:4])
