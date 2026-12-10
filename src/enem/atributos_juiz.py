"""Atributos do juiz: vereditos de LLMs que auditam cada item derivado (ADR 0029).

Cada juiz (src/enem/juiz.py, mesmo prompt) lê a questão-base com o gabarito original e a derivada e responde os
critérios de validade. Os vereditos ficam em `juizes/<juiz>.jsonl` na pasta do lote, uma linha por item, e entram
como atributos com ATRIBUTOS_JUIZ=<juiz>[,<juiz>...] (src/pipeline/run.py). Um painel de juízes pequenos de
famílias diferentes funciona melhor que um juiz só: o classificador aprende quanto pesar cada um.

Os juízes de JUIZES_LOCAIS rodam no Ollama do usuário, então o app consegue montar estes atributos (em segundo
plano, ao gerar uma questão). Um juiz de API (hy4-flash) é só de estudo: o modelo treinado com ele não vai para o
app. Os vereditos não fizeram os rótulos humanos (ADR 0023).
"""

import hashlib
import json
import os
import re
from pathlib import Path

PASTA = "juizes"
CRITERIOS = ("consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica")
CAMPOS = (*CRITERIOS, "concorda_comando", "mantem_area", "copia_texto", "qualidade", "n_corretas", "chave_correta",
          "sem_veredito")
# juiz -> modelo no Ollama do usuário. Só estes podem ir para o app.
JUIZES_LOCAIS = {"qwen3-14b": "qwen3:14b", "gemma4-e4b": "gemma4:e4b", "gemma-3-12b": "gemma3:12b",
                 "ministral-8b": "ministral-3:8b", "llama-3.1-8b": "llama3.1:8b"}
PAINEL = ("qwen3-14b", "gemma-3-12b", "ministral-8b", "llama-3.1-8b")


# Atributos base enxutos com sinal real (área + cópia do texto-base), já conhecidos pelo Go (`LexicalNames`):
# evita diluir os 11 atributos do juiz em 36 atributos ruidosos com N pequeno (ADR 0029).
ATRIBUTOS_BASE_ENXUTOS = (
    "resp_apoio_no_texto",
    "resp_apoio_diferenca",
    "resp_maior_trecho_do_texto",
    "area_matematica",
    "area_natureza",
    "area_humanas",
)


def base_enxuta():
    """ATRIBUTOS_BASE=enxuto (padrão quando há juiz) mantém só área + 3 sinais de cópia antes do juiz.
    ATRIBUTOS_BASE=todos mantém todos os 42 atributos de texto + embedding."""
    valor = os.environ.get("ATRIBUTOS_BASE", "").strip().lower()
    if valor in ("todos", "all", "0", "nao", "não", "false", "no"):
        return False
    if valor in ("enxuto", "limpo", "clean", "1", "sim", "true", "yes"):
        return True
    return bool(juizes_pedidos())


def juizes_pedidos():
    """Lista de ATRIBUTOS_JUIZ: '' = nenhum, '1' ou 'painel' = PAINEL, senão nomes separados por vírgula."""
    valor = os.environ.get("ATRIBUTOS_JUIZ", "").strip().lower()
    if valor in ("", "0", "nao", "não", "false", "no"):
        return []
    if valor in ("1", "sim", "true", "yes", "painel"):
        return list(PAINEL)
    return [j.strip() for j in valor.split(",") if j.strip()]


def so_estudo(juizes):
    """True se o app não consegue montar estes atributos: um juiz de API, ou um painel (o app chama um juiz só,
    o par do gerador)."""
    return len(juizes) > 1 or any(j not in JUIZES_LOCAIS for j in juizes)


def suporta_raciocinio(juiz):
    """True para famílias locais com modo de raciocínio (espelha `canReason` em Go)."""
    ollama = JUIZES_LOCAIS.get(juiz, juiz).lower()
    return ollama.startswith(("qwen3", "gemma4"))


def nomes(juizes):
    """Um juiz: nomes sem o juiz (juiz_<campo>), para o app usar qualquer par; o juiz vai nos metadados do modelo.
    Painel (estudo): juiz_<juiz>_<campo>."""
    if len(juizes) == 1:
        return [f"juiz_{c}" for c in CAMPOS]
    return [f"juiz_{re.sub(r'[^a-z0-9]+', '_', j.lower())}_{c}" for j in juizes for c in CAMPOS]


def ler(caminho):
    """{itemId: veredito}; com várias rodadas do mesmo item vale a primeira, e linhas com erro são ignoradas."""
    caminho, vereditos = Path(caminho), {}
    if caminho.is_file():
        with open(caminho, encoding="utf-8") as f:
            for linha in f:
                if linha.strip():
                    v = json.loads(linha)
                    if not v.get("erro"):
                        vereditos.setdefault(v["itemId"], v)
    return vereditos


def atributos(veredito, chave):
    """Vetor na ordem de CAMPOS. Sem veredito (o juiz falhou ou não rodou), tudo 0 e sem_veredito = 1."""
    if not veredito:
        return [0.0] * (len(CAMPOS) - 1) + [1.0]
    criterios = veredito.get("criterios") or {}
    corretas = veredito.get("corretas") or []
    chave_norm = (chave or "").strip().upper()
    return [*(float(bool(criterios.get(c))) for c in CRITERIOS),
            float(bool(veredito.get("concordaComComando"))), float(bool(veredito.get("mantemAArea"))),
            float(bool(veredito.get("copiaTexto"))), (veredito.get("qualidade") or 0) / 3,
            len(corretas) / 5, float(chave_norm in corretas), 0.0]


def versao_do_prompt(cego=False):
    """SHA-256 (12 primeiros) das instruções do juiz: o app tem de usar exatamente o mesmo texto."""
    import juiz
    texto = juiz.INSTRUCOES_JUIZ_CEGO if cego else juiz.INSTRUCOES_JUIZ
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12]


def metadados(juizes, cego=False):
    """O que vai no validity-model.json para o app saber qual juiz chamar. Só para um juiz local."""
    if len(juizes) != 1 or juizes[0] not in JUIZES_LOCAIS:
        return None
    meta = {"nome": juizes[0], "ollama": JUIZES_LOCAIS[juizes[0]], "prompt": versao_do_prompt(cego=cego),
            "campos": list(CAMPOS)}
    if cego:
        meta["cego"] = True
    return meta
