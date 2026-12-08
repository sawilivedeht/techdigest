"""Classificação dos itens de feeds `auto` (ou sem pasta), antes da extração (frente 12, E3b).

Três camadas, sem banco nem rede:
1. Pelo feed: um feed com pasta fixa (em `config.PASTAS`, menos "auto") dá a pasta aos seus itens.
   Exceção: conteúdo pago (`filtro.conteudo_pago`) sai como `fora` em qualquer feed, inclusive nos de pasta fixa.
2. Regras baratas: todos os segmentos do caminho da URL (sem acento e sem caixa) e as `<category>` do feed.
   - Uma lista descarta (trânsito, previsão do tempo, loterias, pop e arte, carros, turismo, esporte, horóscopo,
     playlists, edições em vídeo e transmissões ao vivo de telejornais).
   - Outra classifica (`politica` → `politica-regional` com a UF quando o feed tem região, senão `politica-nacional`;
     `tecnologia` → `tecnologia-nacional`; `esports`/`e-sports` → `esports`).
   - O que nenhuma regra decide segue para a camada 3.
3. O modelo: lotes de até `CLASSIFICACAO_LOTE` itens via `chat_json` do provider da execução (com as travas da máquina).
   Item ausente, com pasta inválida ou com UF inválida fica sem pasta ("auto"), com o motivo — nunca é descartado por
   erro do modelo. Uma exceção na chamada deixa o lote inteiro sem pasta; `ExecucaoInterrompida` (SystemExit) passa.
"""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import html
import logging
import re
import unicodedata
from urllib.parse import unquote, urlsplit

from techdigest.config import PASTAS, UFS
from techdigest.processing import filtro

logger = logging.getLogger("techdigest.processing.classificacao")

PASTAS_CLASSIFICAVEIS = tuple(p for p in PASTAS if p != "auto")
PASTAS_ACEITAS = frozenset((*PASTAS_CLASSIFICAVEIS, "fora"))
UFS_VALIDAS = frozenset(UFS)

MAX_RESUMO_CHARS = 400
TEMPERATURA_CLASSIFICACAO = 0.1
MAX_SAIDA_CLASSIFICACAO = 2048
CHAVES_CLASSIFICADOR = frozenset({"itens"})

# Prompt da camada 3 (frente 12, E3b). Só definições gerais das pastas, sem exemplos tirados de amostras nem veículos reais.
PROMPT_CLASSIFICADOR = """Você é o editor de triagem dos boletins TechDigest e PulsoBR. Receberá uma lista numerada de notícias (título, resumo curto do RSS e, quando houver, a UF do feed regional de origem). Classifique CADA notícia em uma única pasta, ou em "fora".

## AS PASTAS
- "tecnologia-nacional": tecnologia, ciência, telecomunicações, internet, startups e regulação digital no Brasil ou com foco brasileiro.
- "tecnologia-mundial": tecnologia, ciência, IA, cibersegurança e indústria de tecnologia no mundo (sem foco exclusivo no Brasil ou na China).
- "tecnologia-chinesa": tecnologia, IA, semicondutores, telecomunicações e empresas de tecnologia da China.
- "politica-nacional": política federal do Brasil — Presidência, ministérios, Congresso Nacional, STF e tribunais superiores, órgãos federais (PF, PRF, Abin, Banco Central), políticas públicas nacionais e eleições nacionais.
- "politica-regional": política de um estado ou município brasileiro — governo estadual, secretarias, prefeituras, assembleias legislativas, câmaras municipais, contas e verbas públicas locais, licitações, decretos e serviços públicos decididos pelo poder público local, órgãos estaduais e eleições locais. Exige a sigla da UF em duas letras maiúsculas.
- "politica-mundial": política internacional, diplomacia, governos estrangeiros, conflitos e organismos internacionais (sem foco exclusivo no Brasil ou na China).
- "politica-chinesa": política interna e externa da China, governo de Pequim, Hong Kong, Macau e geopolítica centrada na China.
- "esports": esportes eletrônicos (campeonatos, times, jogadores e bastidores de jogos competitivos).
- "fora": tudo o que não se encaixa nas pastas acima — crime comum e operações policiais contra crime comum (homicídios, roubos, tráfico, violência doméstica, estelionato, prisões comuns), acidentes, incêndios, desastres naturais, previsão do tempo e clima, boletins epidemiológicos ou saúde rotineira sem decisão política, concursos, matrículas e vagas de emprego, programação cultural, religiosa ou de shows, esportes tradicionais (futebol, vôlei, olimpíadas), celebridades, vida ou saúde pessoal de figuras públicas, curiosidades, trânsito e conteúdo promocional.

## OBSERVAÇÕES
- Os títulos e resumos podem vir em outros idiomas (inglês, espanhol, francês, chinês ou português de Portugal): classifique sempre pelo assunto real da notícia.
- Quando houver "UF do feed", ela indica apenas o estado do portal regional de origem: a maioria dos itens desses feeds é "fora", e um item de lá também pode ser "politica-nacional" ou "politica-regional" de outra UF.
- Em "politica-regional", preencha "uf" com a sigla da UF em maiúsculas (2 letras). Em todas as outras pastas e em "fora", deixe "uf" vazio ("").
- Classifique TODOS os ids recebidos, sem pular nenhum.

## FORMATO DE SAÍDA
Responda EXCLUSIVAMENTE com JSON válido, sem qualquer texto ao redor:
{
  "itens": [
    {"id": 1, "pasta": "<pasta ou fora>", "uf": "<UF só em politica-regional, senão vazio>", "motivo": "<motivo curto em poucas palavras>"}
  ]
}"""

# Segmentos do caminho da URL (sem acento e em minúsculas) que descartam o item na camada 2.
# Nenhum segmento aqui pode tirar notícia de política ou tecnologia.
SECOES_DESCARTADAS: dict[str, str] = {
    "transito": "trânsito",
    "previsao-do-tempo": "previsão do tempo",
    "clima-e-tempo": "previsão do tempo",
    "loterias": "loterias",
    "loteria": "loterias",
    "pop-arte": "pop e arte",
    "musica": "pop e arte",
    "cinema": "pop e arte",
    "entretenimento": "entretenimento",
    "famosos": "entretenimento",
    "tv-e-famosos": "entretenimento",
    "novelas": "entretenimento",
    "bbb": "entretenimento",
    "carnaval": "entretenimento",
    "carros": "carros",
    "autoesporte": "carros",
    "turismo": "turismo",
    "turismo-e-viagem": "turismo",
    "viagem": "turismo",
    "gastronomia": "gastronomia",
    "receitas": "gastronomia",
    "esporte": "esporte",
    "esportes": "esporte",
    "sport": "esporte",
    "sports": "esporte",
    "desporto": "esporte",
    "futebol": "esporte",
    "horoscopo": "horóscopo",
    "astrologia": "horóscopo",
    "ofertas": "ofertas",
    "achados": "ofertas",
    "hardware-indica": "ofertas",
    "seleccion": "ofertas",
    # Padrões estruturais encontrados na amostra dos G1 regionais (telejornais em vídeo e transmissões ao vivo).
    "playlist": "vídeos de telejornal",
    "edicao": "edição de telejornal",
    "ao-vivo": "transmissão ao vivo",
}

CATEGORIAS_DESCARTADAS: dict[str, str] = {
    "transito": "trânsito",
    "previsao do tempo": "previsão do tempo",
    "loterias": "loterias",
    "loteria": "loterias",
    "pop & arte": "pop e arte",
    "pop e arte": "pop e arte",
    "pop-arte": "pop e arte",
    "carros": "carros",
    "turismo": "turismo",
    "turismo e viagem": "turismo",
    "esporte": "esporte",
    "esportes": "esporte",
    "desporto": "esporte",
    "sport": "esporte",
    "sports": "esporte",
    "futebol": "esporte",
    "horoscopo": "horóscopo",
    "entretenimento": "entretenimento",
    "famosos": "entretenimento",
    "gastronomia": "gastronomia",
    "receitas": "gastronomia",
    "ofertas": "ofertas",
    "achados": "ofertas",
}

# "politica" vira politica-regional quando o feed tem região, e politica-nacional quando não tem ou quando a URL está na
# editoria nacional, na raiz do site (`_resolver_alvo`). "tecnologia" não tem regra: a editoria de tecnologia do G1, da
# BBC e da DW cobre o Brasil, o mundo e a China, e quem separa é o modelo (revisão da branch, 04/12/2026).
SECOES_CLASSIFICADAS: dict[str, str] = {
    "politica": "politica",
    "esports": "esports",
    "e-sports": "esports",
}

CATEGORIAS_CLASSIFICADAS: dict[str, str] = {
    "politica": "politica",
    "esports": "esports",
    "e-sports": "esports",
}


@dataclass(frozen=True)
class ItemClassificacao:
    """Os dados de um item usados antes da extração para classificá-lo."""
    url: str
    titulo: str
    resumo: str = ""
    categorias: tuple[str, ...] = ()
    pasta_do_feed: str = ""
    regiao_do_feed: str = ""


@dataclass(frozen=True)
class Classificacao:
    """O veredito de classificação de um item.

    `pasta` é uma de `PASTAS_CLASSIFICAVEIS`, `"fora"` ou `"auto"` (sem decisão / erro do modelo).
    `uf` só vem preenchida quando `pasta == "politica-regional"`.
    `camada` é `"feed"`, `"regra"` ou `"modelo"` (ou `""` quando rodou sem modelo e nenhuma regra decidiu).
    """
    pasta: str
    uf: str = ""
    camada: str = ""
    motivo: str = ""


def _dobrar(texto: str) -> str:
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    return " ".join(sem_acento.lower().split())


def _segmentos_url(url: str) -> list[str]:
    caminho = urlsplit(url.strip()).path.strip("/")
    if not caminho:
        return []
    return [_dobrar(unquote(s)) for s in caminho.split("/") if s]


def _resumo_limpo(texto: str, limite: int = MAX_RESUMO_CHARS) -> str:
    """Tira HTML/entidades do resumo do RSS e corta em até `limite` caracteres sem partir palavra no meio."""
    sem_tags = re.sub(r"<[^>]+>", " ", texto or "")
    limpo = re.sub(r"\s+", " ", html.unescape(sem_tags)).strip()
    if len(limpo) <= limite:
        return limpo
    corte = limpo[:limite]
    if limpo[limite].isspace():
        return corte.rstrip()
    return re.sub(r"\s+\S*$", "", corte) or corte


def _no_site(dominio: str, sites: Sequence[str]) -> str:
    return next((s for s in sites if dominio == s or dominio.endswith("." + s)), "")


def _numero(valor: object) -> int | None:
    """Id da resposta como inteiro (aceita "2" e 2.0, que alguns modelos devolvem)."""
    if isinstance(valor, bool):
        return None
    if isinstance(valor, int):
        return valor
    if isinstance(valor, float) and valor.is_integer():
        return int(valor)
    if isinstance(valor, str) and valor.strip().isdigit():
        return int(valor.strip())
    return None


def pasta_fixa(pasta: str) -> bool:
    """Se `pasta` é uma pasta editorial fixa (não vazia e diferente de "auto")."""
    return bool(pasta) and pasta != "auto" and pasta in PASTAS_CLASSIFICAVEIS


def _resolver_alvo(alvo: str, regiao: str, segmentos: list[str]) -> tuple[str, str]:
    """A pasta e a UF de uma regra de classificação. "politica" de feed com região é regional, com a UF da seção da URL
    quando ela começa por uma (`g1.globo.com/pe/...`) e a do feed nos outros casos; a URL na editoria nacional, na raiz do
    site (`g1.globo.com/politica/...`), é nacional mesmo num feed por UF."""
    if alvo != "politica":
        return alvo, ""
    primeiro = segmentos[0] if segmentos else ""
    if regiao in UFS_VALIDAS and primeiro != "politica":
        return "politica-regional", primeiro.upper() if primeiro.upper() in UFS_VALIDAS else regiao
    return "politica-nacional", ""


# ── Camadas 1 e 2 (sem rede e sem modelo) ─────────────────────────────────────────────────

def classificar_sem_modelo(item: ItemClassificacao) -> Classificacao | None:
    """Camadas 1 (feed) e 2 (regras de URL e categorias). Devolve None se nenhuma regra decidiu (segue para a camada 3)."""
    # Conteúdo pago sai sempre, em qualquer feed, inclusive nos de pasta fixa.
    if filtro.conteudo_pago(item.url, item.categorias):
        return Classificacao(pasta="fora", uf="", camada="regra", motivo="conteúdo pago")

    # Camada 1: pasta fixa do feed.
    if pasta_fixa(item.pasta_do_feed):
        uf = item.regiao_do_feed if item.pasta_do_feed == "politica-regional" and item.regiao_do_feed in UFS_VALIDAS else ""
        return Classificacao(pasta=item.pasta_do_feed, uf=uf, camada="feed",
                             motivo=f"pasta fixa do feed ({item.pasta_do_feed})")

    # Camada 2a: regras de descarte (site inteiro de esporte, segmentos da URL e categorias do feed).
    dominio = (urlsplit(item.url.strip()).hostname or "").removeprefix("www.")
    if dominio and (site := _no_site(dominio, filtro.SITES_DE_ESPORTE)):
        return Classificacao(pasta="fora", uf="", camada="regra", motivo=f"esporte: site {site}")

    segmentos = _segmentos_url(item.url)
    for seg in segmentos:
        if razao := SECOES_DESCARTADAS.get(seg):
            return Classificacao(pasta="fora", uf="", camada="regra", motivo=f"{razao}: seção /{seg}/")

    for cat in item.categorias:
        if razao := CATEGORIAS_DESCARTADAS.get(_dobrar(cat)):
            return Classificacao(pasta="fora", uf="", camada="regra", motivo=f"{razao}: categoria {cat}")

    # Camada 2b: regras de classificação (segmentos da URL e categorias do feed).
    for seg in segmentos:
        if alvo := SECOES_CLASSIFICADAS.get(seg):
            pasta, uf = _resolver_alvo(alvo, item.regiao_do_feed, segmentos)
            return Classificacao(pasta=pasta, uf=uf, camada="regra", motivo=f"seção /{seg}/")

    for cat in item.categorias:
        if alvo := CATEGORIAS_CLASSIFICADAS.get(_dobrar(cat)):
            pasta, uf = _resolver_alvo(alvo, item.regiao_do_feed, segmentos)
            return Classificacao(pasta=pasta, uf=uf, camada="regra", motivo=f"categoria {cat}")

    return None


# ── Camada 3 (o modelo) ───────────────────────────────────────────────────────────────────

def entrada_classificador(itens: Sequence[ItemClassificacao]) -> str:
    """Texto enviado ao modelo para um lote de notícias numeradas a partir de 1."""
    partes = [f"CLASSIFIQUE ESTAS {len(itens)} NOTÍCIAS"]
    for i, item in enumerate(itens, 1):
        linhas = [f"\nID {i}", f"Título: {item.titulo.strip()}"]
        resumo = _resumo_limpo(item.resumo)
        if resumo:
            linhas.append(f"Resumo: {resumo}")
        if item.regiao_do_feed in UFS_VALIDAS:
            linhas.append(f"UF do feed: {item.regiao_do_feed}")
        partes.append("\n".join(linhas))
    partes.append(
        '\nLEMBRETE: responda só com o JSON {"itens": [{"id": ..., "pasta": ..., "uf": ..., "motivo": ...}]}. '
        'Inclua todos os ids. "uf" só em "politica-regional".'
    )
    return "\n".join(partes)


def interpretar_resposta(resposta: object, n: int) -> list[Classificacao]:
    """Valida a resposta JSON do modelo para `n` itens. Item ausente, pasta inválida ou UF inválida fica como "auto"."""
    bruto_itens = resposta.get("itens") if isinstance(resposta, Mapping) else None
    if not isinstance(bruto_itens, list):
        motivo = 'resposta do modelo fora do formato ("itens" não é lista)'
        logger.warning("Classificação: %s", motivo)
        return [Classificacao(pasta="auto", uf="", camada="modelo", motivo=motivo) for _ in range(n)]

    por_id: dict[int, Mapping] = {}
    for entrada in bruto_itens:
        if not isinstance(entrada, Mapping):
            continue
        ident = _numero(entrada.get("id"))
        if ident is None or not 1 <= ident <= n:
            continue
        por_id.setdefault(ident, entrada)

    resultados: list[Classificacao] = []
    for ident in range(1, n + 1):
        entrada = por_id.get(ident)
        if entrada is None:
            resultados.append(Classificacao(pasta="auto", uf="", camada="modelo",
                                            motivo="item ausente na resposta do modelo"))
            continue
        pasta_bruta = entrada.get("pasta")
        pasta = pasta_bruta.strip() if isinstance(pasta_bruta, str) else ""
        motivo_bruto = entrada.get("motivo")
        motivo = motivo_bruto.strip() if isinstance(motivo_bruto, str) else ""
        if pasta not in PASTAS_ACEITAS:
            resultados.append(Classificacao(pasta="auto", uf="", camada="modelo",
                                            motivo=f"pasta inválida na resposta do modelo ({pasta_bruta!r})"))
            continue
        if pasta == "politica-regional":
            uf_bruta = entrada.get("uf")
            uf = uf_bruta.strip().upper() if isinstance(uf_bruta, str) else ""
            if uf not in UFS_VALIDAS:
                resultados.append(Classificacao(pasta="auto", uf="", camada="modelo",
                                                motivo=f"UF inválida na resposta do modelo ({uf_bruta!r})"))
                continue
            resultados.append(Classificacao(pasta=pasta, uf=uf, camada="modelo",
                                            motivo=motivo or "classificado pelo modelo"))
        else:
            resultados.append(Classificacao(pasta=pasta, uf="", camada="modelo",
                                            motivo=motivo or "classificado pelo modelo"))
    return resultados


def classificar_lote_modelo(
    chamar: Callable[..., dict],
    itens: Sequence[ItemClassificacao],
    max_saida: int = MAX_SAIDA_CLASSIFICACAO,
    pensar: bool | None = False,
) -> list[Classificacao]:
    """Chama o modelo para um único lote de itens.

    `chamar` é o `chat_json` do provider (com as travas da máquina). Uma exceção comum deixa o lote inteiro sem pasta
    ("auto") e registra o motivo; `ExecucaoInterrompida` (SystemExit) não é engolida. `pensar` liga ou desliga o
    raciocínio do modelo só nesta chamada (None segue o OLLAMA_THINK): com ele ligado, o Gemma gastou os 2048 tokens
    de saída raciocinando num lote de 25 e não chegou ao JSON (medida de 04/12/2026).
    """
    if not itens:
        return []
    try:
        resposta = chamar(
            PROMPT_CLASSIFICADOR,
            entrada_classificador(itens),
            chaves=CHAVES_CLASSIFICADOR,
            temperatura=TEMPERATURA_CLASSIFICACAO,
            max_saida=max_saida,
            pensar=pensar,
        )
    except Exception as e:
        motivo = f"erro na chamada ao modelo ({type(e).__name__}: {str(e)[:200]})"
        logger.warning("Classificação: lote de %d item(ns) sem pasta (%s)", len(itens), motivo)
        return [Classificacao(pasta="auto", uf="", camada="modelo", motivo=motivo) for _ in itens]
    return interpretar_resposta(resposta, len(itens))


def classificar_itens(
    itens: Sequence[ItemClassificacao],
    chamar: Callable[..., dict] | None = None,
    tamanho_lote: int = 25,
    permitir_modelo: bool = True,
    motivo_sem_modelo: str = "sem modelo",
    max_saida: int = MAX_SAIDA_CLASSIFICACAO,
    pensar: bool | None = False,
) -> list[Classificacao]:
    """Classifica uma lista de itens pelas 3 camadas, na mesma ordem da entrada.

    Quando `chamar` é None ou `permitir_modelo` é False, os itens não decididos pelas camadas 1 e 2 ficam com
    `pasta="auto"`, `camada=""` e `motivo=motivo_sem_modelo`.
    """
    resultados: list[Classificacao | None] = [classificar_sem_modelo(item) for item in itens]
    pendentes = [i for i, res in enumerate(resultados) if res is None]

    if pendentes and chamar is not None and permitir_modelo:
        passo = max(1, tamanho_lote)
        for inicio in range(0, len(pendentes), passo):
            indices = pendentes[inicio:inicio + passo]
            lote = [itens[i] for i in indices]
            for i, res in zip(indices, classificar_lote_modelo(chamar, lote, max_saida=max_saida, pensar=pensar)):
                resultados[i] = res

    return [
        res if res is not None else Classificacao(pasta="auto", uf="", camada="", motivo=motivo_sem_modelo)
        for res in resultados
    ]
