"""Cliente da OpenRouter com saída JSON por schema, só para gerar dados offline.

A chave vem de OPENROUTER_API_KEY (ou OPENROUTER_KEY) no ambiente ou no arquivo .env
da raiz do repositório, e nunca é impressa nem gravada. Os provedores não impõem
minItems, então um schema de lista de tamanho fixo vai como objeto com uma propriedade
por elemento e volta a ser lista na resposta.
"""

import json
import os
import pathlib
import time
import urllib.error
import urllib.request

import prompts

NOMES_DA_CHAVE = ("OPENROUTER_API_KEY", "OPENROUTER_KEY")
URL = "https://openrouter.ai/api/v1/chat/completions"
NOMES_OPENCODE = ("OPENCODE_KEY", "OPENCODE_API_KEY")
URL_OPENCODE = "https://opencode.ai/zen/go/v1/chat/completions"
RAIZ = pathlib.Path(__file__).resolve().parents[2]


def local(url):
    """Endpoint no próprio computador (Ollama): não precisa de chave."""
    return url.startswith(("http://127.0.0.1", "http://localhost"))


class SemChave(RuntimeError):
    pass


def ler_chave(arquivo_env=None, nomes=NOMES_DA_CHAVE):
    for nome in nomes:
        valor = os.environ.get(nome, "").strip()
        if valor:
            return valor
    arquivo = pathlib.Path(arquivo_env) if arquivo_env else RAIZ / ".env"
    try:
        linhas = arquivo.read_text(encoding="utf-8").splitlines()
    except OSError:
        raise SemChave(f"defina {nomes[0]} no ambiente ou em {arquivo}") from None
    for linha in linhas:
        nome, _, valor = linha.strip().partition("=")
        if nome.strip() in nomes and valor.strip().strip("\"'"):
            return valor.strip().strip("\"'")
    raise SemChave(f"{nomes[0]} não encontrada em {arquivo}")


def objeto_para_lista_fixa(esquema):
    """Troca {"type":"array","maxItems":n} por um objeto item_1..item_n; devolve (esquema, n)."""
    if not isinstance(esquema, dict) or esquema.get("type") != "array":
        return esquema, 0
    n = esquema.get("maxItems")
    if not isinstance(n, int) or n <= 0:
        return esquema, 0
    chaves = [f"item_{i}" for i in range(1, n + 1)]
    return {"type": "object", "properties": {c: esquema["items"] for c in chaves}, "required": chaves}, n


def lista_do_objeto(conteudo, n):
    objeto = json.loads(conteudo)
    return json.dumps([objeto[f"item_{i}"] for i in range(1, n + 1) if f"item_{i}" in objeto], ensure_ascii=False)


def esquema_estrito(v):
    """Copia o schema com additionalProperties:false em todo objeto (saída estruturada estrita)."""
    if isinstance(v, dict):
        saida = {k: esquema_estrito(x) for k, x in v.items()}
        if saida.get("type") == "object":
            saida["additionalProperties"] = False
        return saida
    if isinstance(v, list):
        return [esquema_estrito(x) for x in v]
    return v


def extrair_json(conteudo):
    """Fica com o objeto ou lista mais externo quando o modelo escreve texto ou cercas ao redor."""
    conteudo = conteudo.strip()
    if _valido(conteudo):
        return conteudo
    for abre, fecha in (("{", "}"), ("[", "]")):
        i, j = conteudo.find(abre), conteudo.rfind(fecha)
        if 0 <= i < j and _valido(conteudo[i:j + 1]):
            return conteudo[i:j + 1]
    return conteudo


def _valido(texto):
    try:
        json.loads(texto)
        return True
    except ValueError:
        return False


class OpenRouter:
    """Implementa completar_json(instrucoes, documento, esquema, pensar) -> str."""

    def __init__(self, modelo, chave, url=URL, temperatura=0.3, max_tokens=12000, timeout=300, dormir=time.sleep, cabecalhos=None):
        self.modelo, self.chave, self.url = modelo, chave, url
        self.cabecalhos = cabecalhos or {}
        self.temperatura, self.max_tokens, self.timeout, self.dormir = temperatura, max_tokens, timeout, dormir

    def completar_json(self, instrucoes, documento, esquema, pensar=True):
        fio, fixo = objeto_para_lista_fixa(esquema)
        limpar = lambda t: t.replace(prompts.INICIO_DOCUMENTO, "").replace(prompts.FIM_DOCUMENTO, "")
        usuario = f"{limpar(instrucoes)}\n\n{prompts.INICIO_DOCUMENTO}\n{limpar(documento)}\n{prompts.FIM_DOCUMENTO}"
        pedido = {
            "model": self.modelo, "temperature": self.temperatura, "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": prompts.PROMPT_SISTEMA}, {"role": "user", "content": usuario}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "saida", "strict": True, "schema": esquema_estrito(fio)}},
            "reasoning": {"enabled": bool(pensar)},
        }
        if local(self.url):  # Ollama liga e desliga o raciocínio por reasoning_effort
            pedido["reasoning_effort"] = "medium" if pensar else "none"
        corpo = json.dumps(pedido).encode("utf-8")
        conteudo = extrair_json(self._enviar(corpo))
        if not _valido(conteudo):
            if pensar:  # alguns provedores vazam o raciocínio no conteúdo: pede de novo sem ele
                return self.completar_json(instrucoes, documento, esquema, False)
            raise RuntimeError("a resposta não é JSON")
        return lista_do_objeto(conteudo, fixo) if fixo else conteudo

    def _enviar(self, corpo):
        ultimo = None
        for tentativa in range(4):
            if tentativa:
                self.dormir(2 << tentativa)
            cabecalhos = {"Content-Type": "application/json", **self.cabecalhos}
            if self.chave:
                cabecalhos["Authorization"] = f"Bearer {self.chave}"
            pedido = urllib.request.Request(self.url, data=corpo, method="POST", headers=cabecalhos)
            try:
                with urllib.request.urlopen(pedido, timeout=self.timeout) as resposta:
                    dados = json.loads(resposta.read(8 << 20))
            except urllib.error.HTTPError as erro:
                try:
                    dados = json.loads(erro.read(8 << 20))
                except ValueError:
                    dados = {"error": {"message": f"HTTP {erro.code}"}}
            except (OSError, ValueError) as erro:
                ultimo = RuntimeError(f"falha de rede ou resposta ilegível: {type(erro).__name__}")
                continue
            if dados.get("error"):
                ultimo = RuntimeError(f"openrouter: {dados['error'].get('message', 'erro')}")
                continue
            escolhas = dados.get("choices") or []
            texto = ((escolhas[0].get("message") or {}).get("content") or "").strip() if escolhas else ""
            if not texto:
                ultimo = RuntimeError("resposta vazia")
                continue
            return texto
        raise ultimo
