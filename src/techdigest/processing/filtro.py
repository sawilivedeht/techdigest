"""O filtro de esporte, ofertas e sites de partido, com o agrupamento ligado ou desligado (fase 4).

Decisões do dono de 16, 17 e 25/10/2026:
- esporte e ofertas pela seção da URL e pela categoria do feed, nunca pelo título ("agenda" aparece em manchete de fato
  único, e notícia de preço não se separa de oferta por palavras);
- sites de partido por uma lista de domínios, `config/sites_de_partido.txt`, aplicada à URL final, depois de resolver o
  link do Google Notícias; cada domínio vale também para os subdomínios. O pt.org.br entrou como veículo "Partido dos
  Trabalhadores" numa pauta da amostra de 12/10, e o episódio atribuiu ao PT, como veículo, um relatório que o site não
  menciona.

A seção é o primeiro segmento do caminho da URL (o esporte vale também até o 3º, para o ANSA), como na medida de 16/10 (`data/agrupamento/filtros_20261016.txt`:
esporte 12 de 12 e ofertas 16 de 21 nas duas amostras, nenhum falso positivo; ficaram de fora notícias de preço do
Canaltech, em seções de assunto, que a categoria também não pega, porque o Canaltech não manda categoria). A categoria
do feed (<category>) entra por uma lista fechada, comparada sem acento, sem caixa e sem espaço repetido.

O link do Google Notícias só mostra o site depois de resolvido. Por isso o pipeline usa o filtro duas vezes: antes da
extração, com o link do feed e a categoria, o que não custa uma extração; e depois dela, com a URL resolvida.
"""
import functools
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote, urlsplit

from techdigest.config import BASE_DIR

CAMINHO_DOS_SITES_DE_PARTIDO = BASE_DIR / "config" / "sites_de_partido.txt"

SECOES_DE_ESPORTE = frozenset({"esporte", "esportes", "sports"})
# "seleccion" é a seção de ofertas do Xataka (espanhol); "sports" vem do ANSA ("/english/news/sports/"), onde a seção não é
# o 1º segmento: o esporte vale até o `SEGMENTOS_DO_ESPORTE`-ésimo, as ofertas só no 1º (feeds de 20/11/2026, frente 10)
SECOES_DE_OFERTAS = frozenset({"achados", "hardware-indica", "ofertas", "seleccion"})
# Conteúdo pago (frente 12, E3b): vale em qualquer posição do caminho e em qualquer feed, mesmo de pasta fixa e com a
# classificação desligada.
SECOES_DE_CONTEUDO_PAGO = frozenset({
    "especial-publicitario",
    "publieditorial",
    "patrocinado",
    "conteudo-patrocinado",
    "branded-content",
    "informe-publicitario",
})
CATEGORIAS_DE_CONTEUDO_PAGO = frozenset({
    "especial publicitario",
    "publieditorial",
    "patrocinado",
    "conteudo patrocinado",
    "branded content",
    "informe publicitario",
})
SEGMENTOS_DO_ESPORTE = 3
SITES_DE_ESPORTE = ("ge.globo.com", "lance.com.br", "goal.com", "cbf.com.br")   # o site inteiro é de esporte
# A categoria do feed, sem acento nem caixa, e o que ela marca. O Hardware.com.br manda "Hardware Indica", a mesma seção
# que a URL já mostra; o Tecnoblog manda só etiquetas de assunto; o Canaltech e o Google Notícias não mandam nenhuma.
CATEGORIAS = {"esporte": "esporte", "esportes": "esporte", "ofertas": "ofertas", "achados": "ofertas",
              "hardware indica": "ofertas", "desporto": "esporte", "sport": "esporte", "black friday": "ofertas"}
_DOMINIO = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$")


def _dobrar(texto: str) -> str:
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    return " ".join(sem_acento.lower().split())


def ler_sites_de_partido(caminho: str | Path = CAMINHO_DOS_SITES_DE_PARTIDO) -> tuple[str, ...]:
    """Os domínios do arquivo, em minúsculas e sem "www.": um por linha, com o que vem depois de "#" como comentário.

    Uma linha que não é um domínio ("https://...", um caminho, um espaço no meio) levanta ValueError com o número dela:
    um erro de digitação na lista não pode deixar um site de partido passar calado.
    """
    dominios = []
    for numero, linha in enumerate(Path(caminho).read_text(encoding="utf-8").splitlines(), 1):
        dominio = linha.split("#", 1)[0].strip().lower().removeprefix("www.")
        if not dominio:
            continue
        if not _DOMINIO.match(dominio):
            raise ValueError(f"{caminho}, linha {numero}: {dominio!r} não é um domínio (um por linha, sem https:// nem caminho)")
        dominios.append(dominio)
    return tuple(dominios)


@functools.cache
def sites_de_partido() -> tuple[str, ...]:
    """A lista de `config/sites_de_partido.txt`, lida uma vez por processo."""
    return ler_sites_de_partido()


def _no_site(dominio: str, sites: Iterable[str]) -> str:
    """O site da lista que contém o domínio (ele mesmo ou um subdomínio dele); vazio se nenhum."""
    return next((s for s in sites if dominio == s or dominio.endswith("." + s)), "")


def _segmentos(caminho: str) -> list[str]:
    """Todos os segmentos do caminho da URL, sem acento e em minúsculas."""
    return [_dobrar(unquote(s)) for s in caminho.strip("/").split("/") if s]


def conteudo_pago(url: str, categorias: Iterable[str] = ()) -> str:
    """Devolve "conteúdo pago" se algum segmento da URL ou categoria do feed marcar matéria paga; vazio se não."""
    partes = urlsplit(url.strip())
    if any(s in SECOES_DE_CONTEUDO_PAGO for s in _segmentos(partes.path)):
        return "conteúdo pago"
    if any(_dobrar(c) in CATEGORIAS_DE_CONTEUDO_PAGO for c in categorias):
        return "conteúdo pago"
    return ""


def pela_url(url: str, partidos: Iterable[str] | None = None) -> str:
    """Por que a URL fica fora ("site de partido (pt.org.br)", "conteúdo pago", "esporte: seção /esportes/"...); vazio se ela segue.

    `partidos` troca a lista do arquivo (nos testes).
    """
    partes = urlsplit(url.strip())
    dominio = (partes.hostname or "").removeprefix("www.")
    if not dominio:
        return ""
    if site := _no_site(dominio, sites_de_partido() if partidos is None else partidos):
        return f"site de partido ({site})"
    if site := _no_site(dominio, SITES_DE_ESPORTE):
        return f"esporte: site {site}"
    segmentos = _segmentos(partes.path)
    if any(s in SECOES_DE_CONTEUDO_PAGO for s in segmentos):
        return "conteúdo pago"
    if not segmentos:
        return ""
    secao = segmentos[0]
    if esporte := next((s for s in segmentos[:SEGMENTOS_DO_ESPORTE] if s in SECOES_DE_ESPORTE), ""):
        return f"esporte: seção /{esporte}/"
    if secao in SECOES_DE_OFERTAS:
        return f"ofertas: seção /{secao}/"
    return ""


def pela_categoria(categorias: Iterable[str]) -> str:
    """Por que a categoria do feed tira o item ("conteúdo pago", "ofertas: categoria Hardware Indica"); vazio se nenhuma tira."""
    for categoria in categorias:
        dobrada = _dobrar(categoria)
        if dobrada in CATEGORIAS_DE_CONTEUDO_PAGO:
            return "conteúdo pago"
        if tipo := CATEGORIAS.get(dobrada):
            return f"{tipo}: categoria {categoria}"
    return ""


def motivo_do_filtro(url: str, categorias: Iterable[str] = (), partidos: Iterable[str] | None = None) -> str:
    """Por que o item fica fora da execução, pela URL e pela categoria do feed; vazio se ele segue. Nunca pelo título."""
    return pela_url(url, partidos) or pela_categoria(categorias)
