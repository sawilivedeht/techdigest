"""Números de um texto, em algarismos ou por extenso, e se eles têm fonte nos textos da pauta.

Serve ao QA, que reprova percentual e número a partir de 10 que nenhum texto da pauta traz, e ao
diagnóstico de scripts/checar_fidelidade.py. Compara valor com valor, não sentido: um número
certo usado para dizer outra coisa passa.
"""
import math
import re
import unicodedata
from dataclasses import dataclass

_TOKEN = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?|[^\W\d_]+")

_UNIDADES = {
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8,
    "nove": 9, "dez": 10, "onze": 11, "doze": 12, "treze": 13, "catorze": 14, "quatorze": 14, "quinze": 15,
    "dezesseis": 16, "dezessete": 17, "dezoito": 18, "dezenove": 19,
}
_DEZENAS = {"vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70,
            "oitenta": 80, "noventa": 90}
_CENTENAS = {"cem": 100, "cento": 100} | {
    radical + final: valor
    for radical, valor in (("duzent", 200), ("trezent", 300), ("quatrocent", 400), ("quinhent", 500),
                           ("seiscent", 600), ("setecent", 700), ("oitocent", 800), ("novecent", 900))
    for final in ("os", "as")
}
_PARCELAS = _UNIDADES | _DEZENAS | _CENTENAS
_ESCALAS = {"mil": 10**3, "milhao": 10**6, "milhoes": 10**6, "bilhao": 10**9, "bilhoes": 10**9,
            "trilhao": 10**12, "trilhoes": 10**12}
_ESCALAS_PT_PT = _ESCALAS | {"biliao": 10**12, "bilioes": 10**12}
_TERCOS = {"terco", "tercos"}
_DEPOIS_DE_UM = {"milhao", "bilhao", "trilhao"} | _TERCOS   # "um" só é número antes destas palavras
_DEPOIS_DE_UM_PT_PT = _DEPOIS_DE_UM | {"biliao"}
_SEPARADORES = ("virgula", "ponto")   # o separador decimal falado: "um vírgula oito", "um ponto setenta e dois"

# ── Detecção de idioma (mesma heurística do critério 7 de scripts/testar_feeds.py) ────────

_PALAVRAS_FREQUENTES = {
    "pt": frozenset("""
        não também são está uma um pelo pela pelos pelas ao aos às do da dos das no na nos nas em foi já
        seu sua seus suas isso este esta quando ainda após até mais como para com que de o os as e
    """.split()),
    "es": frozenset("""
        el los las del y que de en con una un por más pero también fue está sus al ya este esta
        es se lo le para como
    """.split()),
    "en": frozenset("""
        the and of to in is that for with on as by was are from this it be has have at an its which
        will not or
    """.split()),
    "de": frozenset("""
        der die und das ist nicht mit den von zu auf für sich des ein eine dem auch im wird werden bei
        nach wie oder aus
    """.split()),
    "fr": frozenset("""
        le la les des et est une un du que pour dans qui pas sur au avec ce par plus il en de sont aux
        été
    """.split()),
    "it": frozenset("""
        il di che la per una un non gli della sono del con alla anche più nel delle dei è le si
    """.split()),
}
_MARCAS_PT_PT = frozenset("""
    económico económica económicos económicas prémio prémios género géneros fenómeno fenómenos académico académica
    académicos académicas anónimo anónima eletrónico eletrónica eletrónicos eletrónicas electrónico electrónica facto
    factos equipa equipas utilizador utilizadores utilizadora utilizadoras ecrã ecrãs telemóvel telemóveis registo
    registos autocarro autocarros comboio comboios bilião biliões contacto contactos aceder partilhar
""".split())
_MARCAS_PT_BR = frozenset("""
    econômico econômica econômicos econômicas prêmio prêmios gênero gêneros fenômeno fenômenos acadêmico acadêmica
    acadêmicos acadêmicas anônimo anônima eletrônico eletrônica eletrônicos eletrônicas fato fatos equipe equipes
    usuário usuários usuária usuárias tela telas celular celulares registro registros ônibus trem trens bilhão
    bilhões contato contatos acessar compartilhar
""".split())
_FORMAS_DE_ESTAR = r"(?:estou|está|estamos|estão|estava|estavam|esteve|estiveram|estar|estará|estarão)"
_ESTAR_A = re.compile(rf"\b{_FORMAS_DE_ESTAR}\s+a\s+[^\W\d_]+(?:ar|er|ir)\b", re.IGNORECASE)
_ESTAR_GERUNDIO = re.compile(rf"\b{_FORMAS_DE_ESTAR}\s+[^\W\d_]+ndo\b", re.IGNORECASE)
_IDEOGRAMA = re.compile(r"[㐀-䶿一-鿿]")

# ── Formatos de inglês, francês e chinês ──────────────────────────────────────────────────

_TOKEN_EN = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|[^\W\d_]+")
_MOEDA_ANTES = re.compile(
    r"(?:[$€£¥]|(?<![^\W\d_])(?:usd|eur|gbp|aud|cad|hkd|sgd|cny|rmb|jpy)[ \t\u00a0]+)[ \t\u00a0]*$",
    re.IGNORECASE,
)
_UNIDADES_EN = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_DEZENAS_EN = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_PARCELAS_EN = _UNIDADES_EN | _DEZENAS_EN
_DIGITOS_EN = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_ESCALAS_EN = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}
_SUFIXOS_EN = {"bn": 10**9, "mn": 10**6, "tn": 10**12}
_SUFIXOS_MOEDA_EN = {"k": 10**3, "m": 10**6, "b": 10**9, "t": 10**12}
_ABRE_INTERVALO_EN = re.compile(r"\bbetween[ \t]+[$€£¥]?[ \t]*$", re.IGNORECASE)
_ABRE_INTERVALO_HIFEN_EN = re.compile(r"\b(?:between|from)[ \t]+[$€£¥]?[ \t]*$", re.IGNORECASE)
_MEIO_EN_TO = re.compile(r"[ \t]+to[ \t]+(?:[$€£¥][ \t]*)?|[-–][$€£¥]?", re.IGNORECASE)
_MEIO_EN_TRACO = re.compile(r"[ \t]*[-–—][ \t]*[$€£¥]?[ \t]*")
_MEIO_EN_AND = re.compile(r"[ \t]+and[ \t]+[$€£¥]?[ \t]*", re.IGNORECASE)

_ESPACO_MILHAR = r"[ \u00a0\u202f\u2009]"
_TOKEN_FR = re.compile(
    rf"\d{{1,3}}(?:{_ESPACO_MILHAR}\d{{3}})+(?!\d)(?:,\d+)?|\d{{1,3}}(?:\.\d{{3}})+(?!\d)(?:,\d+)?|\d+(?:,\d+)?|[^\W\d_]+"
)
_MOEDA_DEPOIS_FR = re.compile(r"^[ \t\u00a0\u202f]*(?:[€$£¥]|(?:eur|usd|gbp)(?![^\W\d_]))", re.IGNORECASE)
_UNIDADES_FR = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
    "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16,
}
_DEZENAS_FR = {
    "vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60,
    "septante": 70, "huitante": 80, "octante": 80, "nonante": 90,
}
_PARCELAS_FR = _UNIDADES_FR | _DEZENAS_FR
_ESCALAS_FR = {
    "mille": 10**3,
    "million": 10**6, "millions": 10**6,
    "milliard": 10**9, "milliards": 10**9,
    "billion": 10**12, "billions": 10**12,
}
_SUFIXOS_MOEDA_FR = {"k": 10**3, "m": 10**6, "md": 10**9, "mds": 10**9}
_ABRE_INTERVALO_FR = re.compile(r"\b(?:entre|de)[ \t\u00a0]+(?:[€$£¥][ \t\u00a0]*)?$", re.IGNORECASE)
_MEIO_INTERVALO_FR = re.compile(r"[ \t\u00a0]+(?:et|a)[ \t\u00a0]+(?:[€$£¥][ \t\u00a0]*)?")

_ESCALAS_ZH = {
    "万": 10**4, "萬": 10**4,
    "百万": 10**6, "百萬": 10**6,
    "千万": 10**7, "千萬": 10**7,
    "亿": 10**8, "億": 10**8,
    "百亿": 10**10, "百億": 10**10,
    "千亿": 10**11, "千億": 10**11,
    "万亿": 10**12, "萬億": 10**12,
}
_NUM_ZH = re.compile(
    r"(?P<pct_antes>百分之[ \t]*)?(?P<num>\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?)(?:[ \t\u00a0\u202f]*(?P<escala>万亿|萬億|千亿|千億|百亿|百億|亿|億|千万|千萬|百万|百萬|万|萬))?(?P<pct_depois>[ \t]*[%％])?"
)
_ESCALA_EN_DEPOIS_ZH = re.compile(
    r"^[ \t\u00a0]*(?P<escala>thousand|million|billion|trillion|bn|mn|tn)(?![A-Za-z])",
    re.IGNORECASE,
)
_SUFIXO_MOEDA_ZH = re.compile(r"^[ \t\u00a0]*(?P<escala>[kmbt])(?![A-Za-z]|-[A-Za-z])", re.IGNORECASE)
# a letra seguida de hífen e letra é o começo de uma palavra composta (T-Mobile, K-pop), não o sufixo do número; o
# hífen antes de outro número ("$10m-$20m") continua deixando a letra ser o sufixo
_COMPOSTA_DEPOIS = re.compile(r"-[A-Za-z]")
_MEIO_INTERVALO_ZH = re.compile(r"[ \t]*(?:到|至|[~～])[ \t]*(?:[$€£¥][ \t]*)?|[-–][$€£¥]?")

MENOR_NUMERO_COM_FONTE = 10   # abaixo disto, só o percentual precisa de fonte ("dois lados" é contagem de quem fala)
TOLERANCIA = 0.05             # o quanto o número dito pode se afastar do da fonte quando vem com um qualificador
# O qualificador que vem logo antes do número e o que ele admite (ver `tem_fonte`).
_QUALIFICADOR = re.compile(r"\b(cerca de|aproximadamente|quase|mais de)\s+$")


def dobrar(texto: str) -> str:
    """`texto` sem acentos e em minúsculas, com o mesmo comprimento: as posições valem nos dois."""
    saida = []
    for c in texto:
        base = "".join(d for d in unicodedata.normalize("NFKD", c) if not unicodedata.combining(d)).lower()
        saida.append(base if len(base) == 1 else c)
    return "".join(saida)


@dataclass(frozen=True)
class Token:
    texto: str
    norm: str      # sem acento e em minúsculas
    inicio: int
    fim: int

    @property
    def numerico(self) -> bool:
        return self.texto[0].isdigit()

    @property
    def maiuscula(self) -> bool:
        return not self.numerico and self.texto[0].isupper()


def _tokens_com(texto: str, padrao: re.Pattern[str]) -> list[Token]:
    return [Token(m.group(), dobrar(m.group()), m.start(), m.end()) for m in padrao.finditer(texto)]


def tokens(texto: str) -> list[Token]:
    return _tokens_com(texto, _TOKEN)


def junto(texto: str, a: Token, b: Token) -> bool:
    """Só espaço entre os dois tokens: nenhuma pontuação."""
    meio = texto[a.fim:b.inicio]
    return meio != "" and meio.strip(" \t") == ""


def detectar_idioma(texto: str) -> str:
    """O idioma provável de `texto`, só com a biblioteca padrão: "zh", "en", "fr", "pt-PT", "pt-BR" (ou outro código
    como "es", "de", "it"), com fallback "pt-BR" quando o texto não traz pistas suficientes.

    Usa a mesma heurística do critério 7 de `scripts/testar_feeds.py`: ideogramas acima de 20% das letras são chinês;
    senão, o idioma com mais palavras frequentes; no português, as marcas de Portugal contra as do Brasil.
    """
    texto = unicodedata.normalize("NFC", texto)
    letras = sum(1 for c in texto if c.isalpha())
    if not letras:
        return "pt-BR"
    if len(_IDEOGRAMA.findall(texto)) / letras > 0.2:
        return "zh"
    palavras = re.findall(r"[^\W\d_]+", texto.lower())
    if not palavras:
        return "pt-BR"
    contagem = {idioma: sum(1 for p in palavras if p in lista) for idioma, lista in _PALAVRAS_FREQUENTES.items()}
    idioma = max(contagem, key=lambda i: contagem[i])
    pt_pt = sum(1 for p in palavras if p in _MARCAS_PT_PT) + len(_ESTAR_A.findall(texto))
    pt_br = sum(1 for p in palavras if p in _MARCAS_PT_BR) + len(_ESTAR_GERUNDIO.findall(texto))
    if contagem[idioma] < 0.05 * len(palavras):
        return "pt-PT" if pt_pt > pt_br else "pt-BR"
    if idioma != "pt":
        return idioma
    return "pt-PT" if pt_pt > pt_br else "pt-BR"


def _normalizar_idioma(idioma: str) -> str:
    codigo = idioma.strip().replace("_", "-").lower()
    if codigo == "pt-pt":
        return "pt-PT"
    if codigo in ("en", "es", "fr", "zh") or codigo.startswith(("en-", "es-", "fr-", "zh-")):
        return codigo.split("-", 1)[0]
    return "pt-BR"


@dataclass(frozen=True)
class Numero:
    valor: float
    percentual: bool
    trecho: str     # como está escrito
    inicio: int
    fim: int
    escala: int = 1   # a escala em que é dito: 10**6 em "245 milhões" e "duzentos milhões"; 1 em "mil e quinhentos"


def _escala_em(lidos: list[Token], j: int, texto: str, escalas: dict[str, int] = _ESCALAS) -> tuple[int, int]:
    """A escala que começa no token `j` e o índice depois dela; (0, j) se ali não há escala. "Mil milhões", como Portugal
    escreve o bilhão, é uma escala só, 10**9 (decisão do dono de 21/11/2026): "81,3 mil milhões" vale 81.300.000.000."""
    if j >= len(lidos) or lidos[j].norm not in escalas:
        return 0, j
    if lidos[j].norm == "mil" and j + 1 < len(lidos) and lidos[j + 1].norm == "milhoes" and junto(texto, lidos[j], lidos[j + 1]):
        return 10**9, j + 2
    return escalas[lidos[j].norm], j + 1


def _continua(texto: str, a: Token, b: Token, escalas: dict[str, int] = _ESCALAS) -> bool:
    """Se `b` continua o número por extenso que vai até `a`: só espaço entre os dois, ou uma vírgula depois da escala,
    antes de uma parcela menor que ela ("nove mil, quinhentas e quarenta e quatro" vale 9.544; decisão de 29/10/2026)."""
    if junto(texto, a, b):
        return True
    return (a.norm in escalas and texto[a.fim:b.inicio].strip(" \t") == "," and b.norm in _PARCELAS
            and b.norm not in ("um", "uma") and _PARCELAS[b.norm] < escalas[a.norm])


def _pode_somar(atual: float, parcela: int) -> bool:
    """Se `parcela` continua o grupo já lido ("duzentos" + "noventa", "vinte" + "um"); "dois e três" são dois números."""
    if atual == 0:
        return True
    if atual % 100 == 0:
        return parcela < 100
    return atual % 10 == 0 and atual % 100 >= 20 and parcela < 10


def _antes_de_decimal(lidos: list[Token], j: int, texto: str) -> bool:
    """Se o token `j` é "vírgula" ou "ponto" seguido de um número ("um vírgula oito"), e não "um ponto de vista"."""
    if not (j + 1 < len(lidos) and lidos[j].norm in _SEPARADORES and junto(texto, lidos[j], lidos[j + 1])):
        return False
    proximo = lidos[j + 1]
    return proximo.texto.isdigit() or proximo.norm in _PARCELAS


def _por_cento_em(lidos: list[Token], k: int, texto: str) -> bool:
    """Se os tokens `k` e `k + 1` são "por cento", colados ao token de antes, sem pontuação no meio."""
    return (0 < k and k + 1 < len(lidos) and lidos[k].norm == "por" and lidos[k + 1].norm == "cento"
            and junto(texto, lidos[k - 1], lidos[k]) and junto(texto, lidos[k], lidos[k + 1]))


def _antes_de_por_cento(lidos: list[Token], j: int, texto: str) -> bool:
    """Se os tokens a partir de `j` são "por cento" ou "e meio por cento": o "um" de "um por cento" e de "um e meio por
    cento" é número (revisão de código de 20/11/2026), e o de "um por dia", artigo."""
    return _por_cento_em(lidos, j, texto) or bool((depois := _e_meio(lidos, j, texto)) and _por_cento_em(lidos, depois, texto))


def _ler_por_extenso(lidos: list[Token], i: int, texto: str, escalas: dict[str, int] = _ESCALAS,
                     depois_de_um: set[str] = _DEPOIS_DE_UM) -> tuple[int, float | None, int]:
    """Lê um número por extenso a partir do token `i`: o índice depois dele, o valor (None se ali não há número) e a
    escala em que ele termina ("um milhão e duzentos mil" termina em mil; "mil e quinhentos", em unidades)."""
    total = atual = 0
    escala = 1
    j = i
    virgula = None   # onde a leitura atravessou a vírgula depois de uma escala: (índice, total, atual, escala, a escala)
    while j < len(lidos):
        t = lidos[j]
        if j > i and not junto(texto, lidos[j - 1], t):
            if not _continua(texto, lidos[j - 1], t, escalas):
                break
            virgula = (j, total, atual, escala, escala)   # a escala lida logo antes da vírgula ("mil milhões" vale 10**9)
        if virgula and _escala_em(lidos, j, texto, escalas)[0] >= virgula[4]:
            j, total, atual, escala = virgula[:4]   # "dez mil, vinte mil": a vírgula separava dois números
            break
        if t.norm == "e" and j > i:
            proxima = lidos[j + 1] if j + 1 < len(lidos) and junto(texto, t, lidos[j + 1]) else None
            parcela = _PARCELAS.get(proxima.norm) if proxima else None
            if parcela is None or not _pode_somar(atual, parcela) or (parcela == 1 and atual == 0):
                break                                                      # "três milhões e uma promessa"
            atual += parcela
            j += 2
        elif t.norm in escalas and (j > i or t.norm == "mil"):
            escala, j = _escala_em(lidos, j, texto, escalas)          # "cento e vinte mil milhões": 120 × 10**9
            total += (atual or 1) * escala
            atual = 0
        elif t.norm in _PARCELAS and (j == i or (atual == 0 and total)):   # sem "e", só depois de mil ou milhão
            if j == i and t.norm in ("um", "uma") and not (
                    j + 1 < len(lidos) and junto(texto, t, lidos[j + 1])
                    and (lidos[j + 1].norm in depois_de_um or _antes_de_decimal(lidos, j + 1, texto)
                         or _antes_de_por_cento(lidos, j + 1, texto))):
                break                                                      # artigo, não número
            if j == i and t.norm == "cento" and i > 0 and lidos[i - 1].norm == "por":
                break                                                      # "por cento" sem número antes
            atual = _PARCELAS[t.norm]
            j += 1
        else:
            break
    return (j, total + atual, 1 if atual else escala) if j > i else (i, None, 1)


def _decimal_falado(lidos: list[Token], j: int, texto: str, escalas: dict[str, int] = _ESCALAS,
                    depois_de_um: set[str] = _DEPOIS_DE_UM) -> tuple[int, float | None]:
    """A parte decimal dita depois de "vírgula" ou "ponto" ("cinquenta e oito vírgula oito", "um ponto setenta e
    dois"): o índice depois dela e o valor. "Ponto percentual" não é decimal: depois dele não vem número."""
    if not (j + 1 < len(lidos) and lidos[j].norm in _SEPARADORES and junto(texto, lidos[j - 1], lidos[j])
            and junto(texto, lidos[j], lidos[j + 1])):
        return j, None
    proximo = lidos[j + 1]
    if proximo.numerico:
        if not proximo.texto.isdigit():
            return j, None
        fim, casas = j + 2, proximo.texto
    else:
        if proximo.norm in ("um", "uma"):                # depois de "vírgula", "um" é algarismo, não artigo
            fim, parte = j + 2, 1
        else:
            fim, parte, escala_da_parte = _ler_por_extenso(lidos, j + 1, texto, escalas, depois_de_um)
            if (parte is not None and escala_da_parte > 1 and lidos[fim - 1].norm in escalas
                    and parte == int(parte / escala_da_parte) * escala_da_parte):
                tamanho = 2 if escala_da_parte == 10**9 and lidos[fim - 1].norm == "milhoes" else 1   # "mil milhões"
                fim, parte = fim - tamanho, parte / escala_da_parte   # "seis bilhões": o decimal é 6, e a escala fica para depois
        if parte is None or parte != int(parte) or parte >= 1000:
            return j, None
        casas = str(int(parte))
    return fim, int(casas) / 10 ** len(casas)


def _e_meio(lidos: list[Token], j: int, texto: str) -> int:
    """O índice depois de "e meio", se ele vem a partir de `j` ("dois milhões e meio"); 0 se não vem."""
    if (j + 1 < len(lidos) and lidos[j].norm == "e" and lidos[j + 1].norm == "meio"
            and junto(texto, lidos[j - 1], lidos[j]) and junto(texto, lidos[j], lidos[j + 1])):
        return j + 2
    return 0


def _numeros_pt(texto: str, com_biliao: bool = False) -> list[Numero]:
    escalas = _ESCALAS_PT_PT if com_biliao else _ESCALAS
    depois_de_um = _DEPOIS_DE_UM_PT_PT if com_biliao else _DEPOIS_DE_UM
    lidos = tokens(texto)
    achados, i = [], 0
    while i < len(lidos):
        t = lidos[i]
        if t.numerico:
            j, valor, escala = i + 1, float(t.texto.replace(".", "").replace(",", ".")), 1
            if j < len(lidos) and junto(texto, t, lidos[j]) and _escala_em(lidos, j, texto, escalas)[0]:
                escala, j = _escala_em(lidos, j, texto, escalas)          # "81,3 mil milhões": 81,3 × 10**9
                valor *= escala
        elif t.norm == "zero" and i + 1 < len(lidos) and junto(texto, t, lidos[i + 1]) \
                and _antes_de_decimal(lidos, i + 1, texto):
            j, valor, escala = i + 1, 0, 1            # "zero vírgula vinte e cinco"; "zero" sozinho não conta
        else:
            j, valor, escala = _ler_por_extenso(lidos, i, texto, escalas, depois_de_um)
            if valor is None:
                i += 1
                continue
        if escala >= 10**6 and (depois := _e_meio(lidos, j, texto)):
            valor, j = valor + escala / 2, depois
        elif escala == 1 and valor == int(valor) and (depois := _e_meio(lidos, j, texto)) and _por_cento_em(lidos, depois, texto):
            valor, j = valor + 0.5, depois                                   # "dois e meio por cento": 2,5%
        if valor == int(valor):
            sem_escala = escala == 1
            j, decimal = _decimal_falado(lidos, j, texto, escalas, depois_de_um)
            if decimal:
                valor, escala = valor + decimal, 1
                if sem_escala and j < len(lidos) and junto(texto, lidos[j - 1], lidos[j]) and _escala_em(lidos, j, texto, escalas)[0]:
                    escala, j = _escala_em(lidos, j, texto, escalas)
                    valor *= escala                                  # "três vírgula seis bilhões": 3,6 bilhões
        if j < len(lidos) and lidos[j].norm in _TERCOS and 1 <= valor <= 2 and junto(texto, lidos[j - 1], lidos[j]):
            valor /= 3
            j += 1
        fim, percentual = lidos[j - 1].fim, False
        sinal = re.match(r"\s*%", texto[fim:])
        if sinal:
            fim, percentual = fim + sinal.end(), True
        elif _por_cento_em(lidos, j, texto):
            fim, percentual, j = lidos[j + 1].fim, True, j + 2
            if escala == 1 and valor == int(valor) and (depois := _e_meio(lidos, j, texto)) and not (
                    depois < len(lidos) and lidos[depois].norm in escalas and junto(texto, lidos[depois - 1], lidos[depois])):
                valor, fim, j = valor + 0.5, lidos[depois - 1].fim, depois   # "um por cento e meio": 1,5%, e não "e meio milhão"
        achados.append(Numero(round(valor, 6), percentual, texto[t.inicio:fim], t.inicio, fim, escala))
        i = j
    return _intervalos(texto, achados)


# ── Inglês ────────────────────────────────────────────────────────────────────────────────

def _espaco_ou_hifen(texto: str, a: Token, b: Token) -> bool:
    meio = texto[a.fim:b.inicio]
    return meio != "" and meio.strip(" \t\u00a0") in ("", "-")


def _percent_em_en(lidos: list[Token], k: int, texto: str) -> int:
    """O índice depois de "percent" ou "per cent" a partir de `k`; 0 se não há."""
    if not (0 < k < len(lidos) and _espaco_ou_hifen(texto, lidos[k - 1], lidos[k])):
        return 0
    if lidos[k].norm == "percent":
        return k + 1
    if (lidos[k].norm == "per" and k + 1 < len(lidos) and lidos[k + 1].norm == "cent"
            and _espaco_ou_hifen(texto, lidos[k], lidos[k + 1])):
        return k + 2
    return 0


def _escala_en(lidos: list[Token], j: int, texto: str, com_moeda: bool) -> tuple[int, int]:
    """A escala em inglês a partir do token `j`: palavras (thousand, million, billion, trillion), sufixos sem
    ambiguidade (bn, mn, tn) e, só depois de símbolo ou código de moeda, k/m/b/t ("$5.5m", "$3B")."""
    if not (0 < j < len(lidos)):
        return 0, j
    anterior, t = lidos[j - 1], lidos[j]
    meio = texto[anterior.fim:t.inicio]
    if t.norm in _ESCALAS_EN and meio.strip(" \t\u00a0") in ("", "-"):
        return _ESCALAS_EN[t.norm], j + 1
    if t.norm in _SUFIXOS_EN and meio.strip(" \t\u00a0") == "":
        return _SUFIXOS_EN[t.norm], j + 1
    if com_moeda and t.norm in _SUFIXOS_MOEDA_EN and meio.strip(" \t\u00a0") == "" and not _COMPOSTA_DEPOIS.match(texto, t.fim):
        return _SUFIXOS_MOEDA_EN[t.norm], j + 1
    return 0, j


def _e_meio_en(lidos: list[Token], j: int, texto: str) -> int:
    """O índice depois de "and a half" a partir de `j`; 0 se não há."""
    if (0 < j and j + 2 < len(lidos)
            and lidos[j].norm == "and" and lidos[j + 1].norm == "a" and lidos[j + 2].norm == "half"
            and _espaco_ou_hifen(texto, lidos[j - 1], lidos[j])
            and _espaco_ou_hifen(texto, lidos[j], lidos[j + 1])
            and _espaco_ou_hifen(texto, lidos[j + 1], lidos[j + 2])):
        return j + 3
    return 0


def _antes_de_point_en(lidos: list[Token], j: int, texto: str) -> bool:
    if not (0 < j and j + 1 < len(lidos) and lidos[j].norm == "point"
            and _espaco_ou_hifen(texto, lidos[j - 1], lidos[j]) and _espaco_ou_hifen(texto, lidos[j], lidos[j + 1])):
        return False
    proximo = lidos[j + 1]
    return proximo.texto.isdigit() or proximo.norm in _PARCELAS_EN or proximo.norm == "zero"


def _ler_por_extenso_en(lidos: list[Token], i: int, texto: str) -> tuple[int, float | None, int]:
    """Lê um número por extenso em inglês a partir do token `i`: (índice seguinte, valor ou None, escala)."""
    total = atual = 0
    escala = 1
    j = i
    virgula: tuple[int, int, int, int, int] | None = None
    while j < len(lidos):
        t = lidos[j]
        if j > i:
            meio = texto[lidos[j - 1].fim:t.inicio]
            if meio.strip(" \t\u00a0") not in ("", "-"):
                if (lidos[j - 1].norm in _ESCALAS_EN and meio.strip(" \t\u00a0") == ","
                        and t.norm in _PARCELAS_EN and t.norm != "one"):
                    virgula = (j, total, atual, escala, escala)
                else:
                    break
        if virgula and t.norm in _ESCALAS_EN and _ESCALAS_EN[t.norm] >= virgula[4]:
            j, total, atual, escala = virgula[:4]
            break
        if t.norm == "and" and j > i:
            proximo = lidos[j + 1] if j + 1 < len(lidos) and _espaco_ou_hifen(texto, t, lidos[j + 1]) else None
            if atual == 0 and total > 0:
                if proximo is None:
                    break
                fim_sub, valor_sub, escala_sub = _ler_por_extenso_en(lidos, j + 1, texto)
                if valor_sub is None and proximo.norm == "one":   # "two thousand and one": aqui o "one" é parcela
                    fim_sub, valor_sub, escala_sub = j + 2, 1.0, 1
                # o que vem depois do trecho somado é de outro número: "point", "percent" ou "and a half <escala>"
                if (valor_sub is None or valor_sub >= escala or (escala >= 10**6 and valor_sub < 1000)
                        or _antes_de_point_en(lidos, fim_sub, texto) or _percent_em_en(lidos, fim_sub, texto)
                        or _e_meio_en(lidos, fim_sub, texto)):
                    break
                total += int(valor_sub)
                escala = escala_sub
                j = fim_sub
                break
            parcela = _PARCELAS_EN.get(proximo.norm) if proximo else None
            pode = atual > 0 and atual % 100 == 0
            outra_centena = pode and j + 2 < len(lidos) and lidos[j + 2].norm == "hundred"
            if parcela is None or not pode or outra_centena:
                break
            atual += parcela
            j += 2
        elif t.norm == "hundred" and j > i and 0 < atual < 100:
            atual *= 100
            j += 1
        elif t.norm in _ESCALAS_EN and j > i:
            escala = _ESCALAS_EN[t.norm]
            total += (atual or 1) * escala
            atual = 0
            j += 1
        elif t.norm in ("a", "one") and j == i:
            seguinte = lidos[j + 1] if j + 1 < len(lidos) and _espaco_ou_hifen(texto, t, lidos[j + 1]) else None
            if seguinte is None:
                break
            depois_meio = _e_meio_en(lidos, j + 1, texto) if t.norm == "one" else 0
            eh_numero = (
                seguinte.norm == "hundred"
                or seguinte.norm in _ESCALAS_EN
                or (t.norm == "one" and (
                    _antes_de_point_en(lidos, j + 1, texto)
                    or bool(_percent_em_en(lidos, j + 1, texto))
                    or (0 < depois_meio < len(lidos) and (
                        lidos[depois_meio].norm in _ESCALAS_EN or bool(_percent_em_en(lidos, depois_meio, texto))
                    ))
                ))
            )
            if not eh_numero:
                break
            atual = 1
            j += 1
        elif t.norm in _PARCELAS_EN:
            parcela = _PARCELAS_EN[t.norm]
            if j == i:
                atual = parcela
                j += 1
            elif _pode_somar(atual, parcela):
                if atual == 0 and total >= 10**6:
                    proximo = lidos[j + 1] if j + 1 < len(lidos) else None
                    continua = proximo is not None and _espaco_ou_hifen(texto, t, proximo) and (
                        proximo.norm == "hundred"
                        or (proximo.norm in _ESCALAS_EN and _ESCALAS_EN[proximo.norm] < escala)
                        or (parcela >= 20 and parcela % 10 == 0 and proximo.norm in _UNIDADES_EN and _UNIDADES_EN[proximo.norm] < 10)
                    )
                    if not continua:
                        break
                atual += parcela
                j += 1
            else:
                break
        else:
            break
    return (j, float(total + atual), 1 if atual else escala) if j > i else (i, None, 1)


def _decimal_falado_en(lidos: list[Token], j: int, texto: str) -> tuple[int, float | None]:
    if not _antes_de_point_en(lidos, j, texto):
        return j, None
    proximo = lidos[j + 1]
    if proximo.numerico:
        if not proximo.texto.isdigit():
            return j, None
        return j + 2, int(proximo.texto) / 10 ** len(proximo.texto)
    if proximo.norm in _DIGITOS_EN:
        k = j + 1
        digitos = [_DIGITOS_EN[proximo.norm]]
        while (k + 1 < len(lidos) and _espaco_ou_hifen(texto, lidos[k], lidos[k + 1])
               and lidos[k + 1].norm in _DIGITOS_EN):
            k += 1
            digitos.append(_DIGITOS_EN[lidos[k].norm])
        casas = "".join(digitos)
        return k + 1, int(casas) / 10 ** len(casas)
    fim, parte, escala_da_parte = _ler_por_extenso_en(lidos, j + 1, texto)
    if (parte is not None and escala_da_parte > 1 and lidos[fim - 1].norm in _ESCALAS_EN
            and parte == int(parte / escala_da_parte) * escala_da_parte):
        fim, parte = fim - 1, parte / escala_da_parte
    if parte is None or parte != int(parte) or parte >= 1000:
        return j, None
    casas = str(int(parte))
    return fim, int(casas) / 10 ** len(casas)


def _intervalos_en(texto: str, achados: list[Numero]) -> list[Numero]:
    for i in range(len(achados) - 1):
        a, b = achados[i], achados[i + 1]
        if a.percentual or a.escala != 1 or a.valor < 1 or a.valor >= 1000:
            continue
        if not (b.percentual or b.escala >= 1000):
            continue
        meio = texto[a.fim:b.inicio]
        antes = texto[:a.inicio]
        eh_intervalo = bool(
            _MEIO_EN_TO.fullmatch(meio)
            or (_MEIO_EN_AND.fullmatch(meio) and _ABRE_INTERVALO_EN.search(antes))
            or (_MEIO_EN_TRACO.fullmatch(meio) and _ABRE_INTERVALO_HIFEN_EN.search(antes))
        )
        if not eh_intervalo:
            continue
        if b.percentual:
            achados[i] = Numero(a.valor, True, a.trecho, a.inicio, a.fim, 1)
        elif a.valor * b.escala <= b.valor:
            achados[i] = Numero(round(a.valor * b.escala, 6), False, a.trecho, a.inicio, a.fim, b.escala)
    return achados


def _numeros_en(texto: str) -> list[Numero]:
    lidos = _tokens_com(texto, _TOKEN_EN)
    achados: list[Numero] = []
    i = 0
    while i < len(lidos):
        t = lidos[i]
        com_moeda = bool(_MOEDA_ANTES.search(texto[:t.inicio]))
        if t.numerico:
            j = i + 1
            valor = float(t.texto.replace(",", ""))
            escala = 1
            nova_escala, novo_j = _escala_en(lidos, j, texto, com_moeda)
            if nova_escala:
                escala, j = nova_escala, novo_j
                valor *= escala
        elif t.norm == "zero" and i + 1 < len(lidos) and _antes_de_point_en(lidos, i + 1, texto):
            j, valor, escala = i + 1, 0.0, 1
        else:
            j, lido, escala = _ler_por_extenso_en(lidos, i, texto)
            if lido is None:
                i += 1
                continue
            valor = lido
        if escala >= 10**6 and (depois := _e_meio_en(lidos, j, texto)):
            valor, j = valor + escala / 2, depois
        elif escala == 1 and valor == int(valor) and (depois := _e_meio_en(lidos, j, texto)):
            nova_escala, novo_j = _escala_en(lidos, depois, texto, False)
            if nova_escala >= 10**6:
                valor, escala, j = (valor + 0.5) * nova_escala, nova_escala, novo_j
            elif _percent_em_en(lidos, depois, texto):
                valor, j = valor + 0.5, depois
        if valor == int(valor):
            sem_escala = escala == 1
            j, decimal = _decimal_falado_en(lidos, j, texto)
            if decimal is not None:
                valor, escala = valor + decimal, 1
                if sem_escala:
                    nova_escala, novo_j = _escala_en(lidos, j, texto, com_moeda)
                    if nova_escala:
                        escala, j = nova_escala, novo_j
                        valor *= escala
        fim, percentual = lidos[j - 1].fim, False
        sinal = re.match(r"\s*%", texto[fim:])
        if sinal:
            fim, percentual = fim + sinal.end(), True
        elif depois_pct := _percent_em_en(lidos, j, texto):
            fim, percentual, j = lidos[depois_pct - 1].fim, True, depois_pct
        achados.append(Numero(round(valor, 6), percentual, texto[t.inicio:fim], t.inicio, fim, escala))
        i = j
    return _intervalos_en(texto, achados)


# ── Francês ───────────────────────────────────────────────────────────────────────────────

def _junto_fr(texto: str, a: Token, b: Token) -> bool:
    meio = texto[a.fim:b.inicio]
    return meio != "" and meio.strip(" \t\u00a0\u202f") == ""


def _liga_fr(texto: str, a: Token, b: Token) -> bool:
    meio = texto[a.fim:b.inicio]
    return meio != "" and meio.strip(" \t\u00a0\u202f") in ("", "-")


def _pour_cent_em_fr(lidos: list[Token], k: int, texto: str) -> bool:
    return (0 < k and k + 1 < len(lidos) and lidos[k].norm == "pour" and lidos[k + 1].norm == "cent"
            and _junto_fr(texto, lidos[k - 1], lidos[k]) and _junto_fr(texto, lidos[k], lidos[k + 1]))


def _escala_fr(lidos: list[Token], j: int, texto: str, com_moeda_antes: bool) -> tuple[int, int]:
    if not (0 < j < len(lidos)):
        return 0, j
    t = lidos[j]
    meio = texto[lidos[j - 1].fim:t.inicio]
    if t.norm in _ESCALAS_FR and meio.strip(" \t\u00a0\u202f") == "":
        return _ESCALAS_FR[t.norm], j + 1
    if t.norm in _SUFIXOS_MOEDA_FR and meio.strip(" \t\u00a0\u202f") == "" and not _COMPOSTA_DEPOIS.match(texto, t.fim):
        if com_moeda_antes or _MOEDA_DEPOIS_FR.match(texto[t.fim:]):
            return _SUFIXOS_MOEDA_FR[t.norm], j + 1
    return 0, j


def _et_demi_fr(lidos: list[Token], j: int, texto: str) -> int:
    if (0 < j and j + 1 < len(lidos) and lidos[j].norm == "et" and lidos[j + 1].norm in ("demi", "demie")
            and _junto_fr(texto, lidos[j - 1], lidos[j]) and _junto_fr(texto, lidos[j], lidos[j + 1])):
        return j + 2
    return 0


def _pode_somar_fr(atual: int, parcela: int) -> bool:
    if atual == 0:
        return True
    if atual % 100 == 0:
        return parcela < 100
    if atual % 100 in (60, 80):
        return parcela < 20
    if atual % 100 in (10, 70, 90):
        return 7 <= parcela <= 9
    return atual % 10 == 0 and atual % 100 >= 20 and parcela < 10


def _antes_de_virgule_fr(lidos: list[Token], j: int, texto: str) -> bool:
    if not (0 < j and j + 1 < len(lidos) and lidos[j].norm == "virgule"
            and _junto_fr(texto, lidos[j - 1], lidos[j]) and _junto_fr(texto, lidos[j], lidos[j + 1])):
        return False
    proximo = lidos[j + 1]
    return proximo.texto.isdigit() or proximo.norm in _PARCELAS_FR or proximo.norm in ("cent", "cents")


def _ler_por_extenso_fr(lidos: list[Token], i: int, texto: str) -> tuple[int, float | None, int]:
    total = atual = 0
    escala = 1
    j = i
    while j < len(lidos):
        t = lidos[j]
        if j > i and not _liga_fr(texto, lidos[j - 1], t):
            break
        if t.norm == "et" and j > i:
            proximo = lidos[j + 1] if j + 1 < len(lidos) and _liga_fr(texto, t, lidos[j + 1]) else None
            parcela = _UNIDADES_FR.get(proximo.norm) if proximo else None
            pode = (parcela == 1 and atual % 10 == 0 and 20 <= atual % 100 <= 70) or (parcela == 11 and atual % 100 == 60)
            if parcela is None or not pode:
                break
            atual += parcela
            j += 2
        elif t.norm in ("cent", "cents"):
            if j == i:
                if i > 0 and lidos[i - 1].norm == "pour":
                    break
                atual = 100
                j += 1
            elif 0 < atual < 10:
                atual *= 100
                j += 1
            elif atual == 0 and total > 0:
                atual = 100
                j += 1
            else:
                break
        elif t.norm in ("vingt", "vingts") and j > i and atual % 100 == 4:
            atual = atual - 4 + 80
            j += 1
        elif t.norm in _ESCALAS_FR and (j > i or t.norm == "mille"):
            escala = _ESCALAS_FR[t.norm]
            total += (atual or 1) * escala
            atual = 0
            j += 1
        elif t.norm in _PARCELAS_FR:
            if j == i and t.norm in ("un", "une"):
                seguinte = lidos[j + 1] if j + 1 < len(lidos) and _junto_fr(texto, t, lidos[j + 1]) else None
                eh_numero = seguinte is not None and (
                    seguinte.norm in ("million", "milliard", "billion")
                    or _antes_de_virgule_fr(lidos, j + 1, texto)
                    or _pour_cent_em_fr(lidos, j + 1, texto)
                )
                if not eh_numero:
                    break
            parcela = _PARCELAS_FR[t.norm]
            if j == i or _pode_somar_fr(atual, parcela):
                if j > i and atual == 0 and total >= 10**6:
                    proximo = lidos[j + 1] if j + 1 < len(lidos) else None
                    continua = proximo is not None and _liga_fr(texto, t, proximo) and (
                        proximo.norm in ("cent", "cents")
                        or (proximo.norm in _ESCALAS_FR and _ESCALAS_FR[proximo.norm] < escala)
                    )
                    if not continua:
                        break
                atual += parcela
                j += 1
            else:
                break
        else:
            break
    return (j, float(total + atual), 1 if atual else escala) if j > i else (i, None, 1)


def _decimal_falado_fr(lidos: list[Token], j: int, texto: str) -> tuple[int, float | None]:
    if not _antes_de_virgule_fr(lidos, j, texto):
        return j, None
    proximo = lidos[j + 1]
    if proximo.numerico:
        if not proximo.texto.isdigit():
            return j, None
        fim, casas = j + 2, proximo.texto
    else:
        if proximo.norm in ("un", "une"):
            fim, parte = j + 2, 1.0
        else:
            fim, parte, escala_da_parte = _ler_por_extenso_fr(lidos, j + 1, texto)
            if (parte is not None and escala_da_parte > 1 and lidos[fim - 1].norm in _ESCALAS_FR
                    and parte == int(parte / escala_da_parte) * escala_da_parte):
                fim, parte = fim - 1, parte / escala_da_parte
        if parte is None or parte != int(parte) or parte >= 1000:
            return j, None
        casas = str(int(parte))
    return fim, int(casas) / 10 ** len(casas)


def _intervalos_fr(texto: str, achados: list[Numero]) -> list[Numero]:
    for i in range(len(achados) - 1):
        a, b = achados[i], achados[i + 1]
        if a.percentual or a.escala != 1 or a.valor < 1 or a.valor >= 1000:
            continue
        if not (b.percentual or b.escala >= 1000):
            continue
        if not (_ABRE_INTERVALO_FR.search(dobrar(texto[:a.inicio])) and _MEIO_INTERVALO_FR.fullmatch(dobrar(texto[a.fim:b.inicio]))):
            continue
        if b.percentual:
            achados[i] = Numero(a.valor, True, a.trecho, a.inicio, a.fim, 1)
        elif a.valor * b.escala <= b.valor:
            achados[i] = Numero(round(a.valor * b.escala, 6), False, a.trecho, a.inicio, a.fim, b.escala)
    return achados


def _numeros_fr(texto: str) -> list[Numero]:
    lidos = _tokens_com(texto, _TOKEN_FR)
    achados: list[Numero] = []
    i = 0
    while i < len(lidos):
        t = lidos[i]
        com_moeda = bool(_MOEDA_ANTES.search(texto[:t.inicio]))
        if t.numerico:
            j = i + 1
            valor = float(re.sub(r"[ \u00a0\u202f\u2009.]", "", t.texto).replace(",", "."))
            escala = 1
            nova_escala, novo_j = _escala_fr(lidos, j, texto, com_moeda)
            if nova_escala:
                escala, j = nova_escala, novo_j
                valor *= escala
        elif t.norm == "zero" and i + 1 < len(lidos) and _antes_de_virgule_fr(lidos, i + 1, texto):
            j, valor, escala = i + 1, 0.0, 1
        else:
            j, lido, escala = _ler_por_extenso_fr(lidos, i, texto)
            if lido is None:
                i += 1
                continue
            valor = lido
        if escala >= 10**6 and (depois := _et_demi_fr(lidos, j, texto)):
            valor, j = valor + escala / 2, depois
        if valor == int(valor):
            sem_escala = escala == 1
            j, decimal = _decimal_falado_fr(lidos, j, texto)
            if decimal is not None:
                valor, escala = valor + decimal, 1
                if sem_escala:
                    nova_escala, novo_j = _escala_fr(lidos, j, texto, com_moeda)
                    if nova_escala:
                        escala, j = nova_escala, novo_j
                        valor *= escala
        fim, percentual = lidos[j - 1].fim, False
        sinal = re.match(r"\s*%", texto[fim:])
        if sinal:
            fim, percentual = fim + sinal.end(), True
        elif _pour_cent_em_fr(lidos, j, texto):
            fim, percentual, j = lidos[j + 1].fim, True, j + 2
        achados.append(Numero(round(valor, 6), percentual, texto[t.inicio:fim], t.inicio, fim, escala))
        i = j
    return _intervalos_fr(texto, achados)


# ── Espanhol ──────────────────────────────────────────────────────────────────────────────

_UNIDADES_ES = {
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8,
    "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiun": 21, "veintiuno": 21,
    "veintiuna": 21, "veintidos": 22, "veintitres": 23, "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26,
    "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
}
_DEZENAS_ES = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_CENTENAS_ES = {"cien": 100, "ciento": 100} | {
    radical + final: valor
    for radical, valor in (("doscient", 200), ("trescient", 300), ("cuatrocient", 400), ("quinient", 500),
                           ("seiscient", 600), ("setecient", 700), ("ochocient", 800), ("novecient", 900))
    for final in ("os", "as")
}
_PARCELAS_ES = _UNIDADES_ES | _DEZENAS_ES | _CENTENAS_ES
_ESCALAS_ES = {"mil": 10**3, "millon": 10**6, "millones": 10**6, "billon": 10**12, "billones": 10**12}
_DEPOIS_DE_UN_ES = {"millon", "billon"}
_SEPARADORES_ES = ("coma", "punto")
_ABRE_INTERVALO_ES = re.compile(r"\b(?:entre(?:\s+(?:el|un|una))?|de(?:l)?)\s+(?:[$€£¥]\s*)?$")
_MEIO_INTERVALO_ES = re.compile(r"\s+(?:y(?:\s+(?:el|un|una))?|a(?:l)?)\s+(?:[$€£¥]\s*)?")


def _escala_em_es(lidos: list[Token], j: int, texto: str) -> tuple[int, int]:
    if j >= len(lidos) or lidos[j].norm not in _ESCALAS_ES:
        return 0, j
    if lidos[j].norm == "mil" and j + 1 < len(lidos) and lidos[j + 1].norm == "millones" and junto(texto, lidos[j], lidos[j + 1]):
        return 10**9, j + 2
    return _ESCALAS_ES[lidos[j].norm], j + 1


def _por_ciento_em_es(lidos: list[Token], k: int, texto: str) -> bool:
    return (0 < k and k + 1 < len(lidos) and lidos[k].norm == "por" and lidos[k + 1].norm == "ciento"
            and junto(texto, lidos[k - 1], lidos[k]) and junto(texto, lidos[k], lidos[k + 1]))


def _y_medio_es(lidos: list[Token], j: int, texto: str, aceitar_media: bool = False) -> int:
    formas = ("medio", "media") if aceitar_media else ("medio",)
    if (0 < j and j + 1 < len(lidos) and lidos[j].norm == "y" and lidos[j + 1].norm in formas
            and junto(texto, lidos[j - 1], lidos[j]) and junto(texto, lidos[j], lidos[j + 1])):
        return j + 2
    return 0


def _antes_de_por_ciento_es(lidos: list[Token], j: int, texto: str) -> bool:
    return _por_ciento_em_es(lidos, j, texto) or bool((depois := _y_medio_es(lidos, j, texto, True)) and _por_ciento_em_es(lidos, depois, texto))


def _antes_de_decimal_es(lidos: list[Token], j: int, texto: str) -> bool:
    if not (j + 1 < len(lidos) and lidos[j].norm in _SEPARADORES_ES and junto(texto, lidos[j], lidos[j + 1])):
        return False
    proximo = lidos[j + 1]
    return proximo.texto.isdigit() or proximo.norm in _PARCELAS_ES


def _decimal_falado_es(lidos: list[Token], j: int, texto: str) -> tuple[int, float | None]:
    if not (0 < j and j + 1 < len(lidos) and lidos[j].norm in _SEPARADORES_ES
            and junto(texto, lidos[j - 1], lidos[j]) and junto(texto, lidos[j], lidos[j + 1])):
        return j, None
    proximo = lidos[j + 1]
    if proximo.numerico:
        if not proximo.texto.isdigit():
            return j, None
        fim, casas = j + 2, proximo.texto
    else:
        if proximo.norm in ("un", "uno", "una"):
            fim, parte = j + 2, 1.0
        else:
            fim, parte, escala_da_parte = _ler_por_extenso_es(lidos, j + 1, texto)
            if (parte is not None and escala_da_parte > 1 and lidos[fim - 1].norm in _ESCALAS_ES
                    and parte == int(parte / escala_da_parte) * escala_da_parte):
                tamanho = 2 if escala_da_parte == 10**9 and lidos[fim - 1].norm == "millones" else 1
                fim, parte = fim - tamanho, parte / escala_da_parte
        if parte is None or parte != int(parte) or parte >= 1000:
            return j, None
        casas = str(int(parte))
    return fim, int(casas) / 10 ** len(casas)


def _ler_por_extenso_es(lidos: list[Token], i: int, texto: str) -> tuple[int, float | None, int]:
    total = atual = 0
    escala = 1
    j = i
    while j < len(lidos):
        t = lidos[j]
        if j > i and not junto(texto, lidos[j - 1], t):
            break
        if t.norm == "y" and j > i:
            proxima = lidos[j + 1] if j + 1 < len(lidos) and junto(texto, t, lidos[j + 1]) else None
            if atual == 0 and total > 0:
                if proxima is None:
                    break
                fim_sub, valor_sub, escala_sub = _ler_por_extenso_es(lidos, j + 1, texto)
                if (valor_sub is None or valor_sub >= escala or (escala >= 10**6 and valor_sub < 1000)
                        or _antes_de_decimal_es(lidos, fim_sub, texto) or _por_ciento_em_es(lidos, fim_sub, texto)
                        or _y_medio_es(lidos, fim_sub, texto, True)):
                    break
                total += int(valor_sub)
                escala = escala_sub
                j = fim_sub
                break
            parcela = _UNIDADES_ES.get(proxima.norm) if proxima else None
            if parcela is None or not (atual % 10 == 0 and atual % 100 >= 30 and 1 <= parcela <= 9):
                break
            atual += parcela
            j += 2
        elif t.norm in _ESCALAS_ES and (j > i or t.norm == "mil"):
            escala, j = _escala_em_es(lidos, j, texto)
            total += (atual or 1) * escala
            atual = 0
        elif t.norm in _PARCELAS_ES:
            parcela = _PARCELAS_ES[t.norm]
            if j == i:
                if t.norm in ("un", "uno", "una") and not (
                        j + 1 < len(lidos) and junto(texto, t, lidos[j + 1])
                        and (lidos[j + 1].norm in _DEPOIS_DE_UN_ES or _antes_de_decimal_es(lidos, j + 1, texto)
                             or _antes_de_por_ciento_es(lidos, j + 1, texto))):
                    break
                if t.norm == "ciento" and i > 0 and lidos[i - 1].norm == "por":
                    break
                atual = parcela
                j += 1
            elif atual > 0 and atual % 100 == 0 and lidos[j - 1].norm != "cien" and parcela < 100:
                if t.norm in ("un", "uno", "una") and lidos[j - 1].norm == "ciento":
                    atual += parcela
                    j += 1
                elif t.norm not in ("un", "uno", "una"):
                    atual += parcela
                    j += 1
                else:
                    break
            elif atual == 0 and total > 0:
                if t.norm in ("un", "uno", "una"):
                    break
                if total >= 10**6:
                    proximo = lidos[j + 1] if j + 1 < len(lidos) else None
                    continua = proximo is not None and junto(texto, t, proximo) and (
                        proximo.norm in _ESCALAS_ES and _escala_em_es(lidos, j + 1, texto)[0] < escala
                    )
                    if not continua:
                        break
                atual = parcela
                j += 1
            else:
                break
        else:
            break
    return (j, float(total + atual), 1 if atual else escala) if j > i else (i, None, 1)


def _intervalos_es(texto: str, achados: list[Numero]) -> list[Numero]:
    for i in range(len(achados) - 1):
        a, b = achados[i], achados[i + 1]
        if a.percentual or a.escala != 1 or a.valor < 1 or a.valor >= 1000:
            continue
        if not (b.percentual or b.escala >= 1000):
            continue
        if not (_ABRE_INTERVALO_ES.search(dobrar(texto[:a.inicio])) and _MEIO_INTERVALO_ES.fullmatch(dobrar(texto[a.fim:b.inicio]))):
            continue
        if b.percentual:
            achados[i] = Numero(a.valor, True, a.trecho, a.inicio, a.fim, 1)
        elif a.valor * b.escala <= b.valor:
            achados[i] = Numero(round(a.valor * b.escala, 6), False, a.trecho, a.inicio, a.fim, b.escala)
    return achados


def _numeros_es(texto: str) -> list[Numero]:
    lidos = tokens(texto)
    achados: list[Numero] = []
    i = 0
    while i < len(lidos):
        t = lidos[i]
        if t.numerico:
            j, valor, escala = i + 1, float(t.texto.replace(".", "").replace(",", ".")), 1
            if j < len(lidos) and junto(texto, t, lidos[j]) and _escala_em_es(lidos, j, texto)[0]:
                escala, j = _escala_em_es(lidos, j, texto)
                valor *= escala
        elif t.norm == "cero" and i + 1 < len(lidos) and junto(texto, t, lidos[i + 1]) and _antes_de_decimal_es(lidos, i + 1, texto):
            j, valor, escala = i + 1, 0.0, 1
        else:
            j, lido, escala = _ler_por_extenso_es(lidos, i, texto)
            if lido is None:
                i += 1
                continue
            valor = lido
        if escala >= 10**6 and (depois := _y_medio_es(lidos, j, texto)):
            valor, j = valor + escala / 2, depois
        elif escala == 1 and valor == int(valor) and (depois := _y_medio_es(lidos, j, texto, True)) and _por_ciento_em_es(lidos, depois, texto):
            valor, j = valor + 0.5, depois
        if valor == int(valor) and escala == 1:
            j, decimal = _decimal_falado_es(lidos, j, texto)
            if decimal is not None:
                valor, escala = valor + decimal, 1
                if j < len(lidos) and junto(texto, lidos[j - 1], lidos[j]) and _escala_em_es(lidos, j, texto)[0]:
                    escala, j = _escala_em_es(lidos, j, texto)
                    valor *= escala
        fim, percentual = lidos[j - 1].fim, False
        sinal = re.match(r"\s*%", texto[fim:])
        if sinal:
            fim, percentual = fim + sinal.end(), True
        elif _por_ciento_em_es(lidos, j, texto):
            fim, percentual, j = lidos[j + 1].fim, True, j + 2
            if escala == 1 and valor == int(valor) and (depois := _y_medio_es(lidos, j, texto, True)) and not (
                    depois < len(lidos) and lidos[depois].norm in _ESCALAS_ES and junto(texto, lidos[depois - 1], lidos[depois])):
                valor, fim, j = valor + 0.5, lidos[depois - 1].fim, depois
        achados.append(Numero(round(valor, 6), percentual, texto[t.inicio:fim], t.inicio, fim, escala))
        i = j
    return _intervalos_es(texto, achados)


# ── Chinês ────────────────────────────────────────────────────────────────────────────────

def _numeros_zh(texto: str) -> list[Numero]:
    """Os números em chinês: decimal com ponto ("97.17", "4.12%"), milhar com vírgula ("1,200") e escalas em
    ideogramas ("9948万", "410 亿", "1.27 万亿", "18.78万元"), além de escalas em inglês quando citadas no texto."""
    achados: list[Numero] = []
    for m in _NUM_ZH.finditer(texto):
        inicio, fim = m.start(), m.end()
        valor = float(m["num"].replace(",", ""))
        escala = 1
        percentual = bool(m.group("pct_antes") or m.group("pct_depois"))
        escala_zh = m.group("escala")
        if escala_zh:
            escala = _ESCALAS_ZH[escala_zh]
            valor *= escala
        elif not percentual:
            depois = texto[fim:]
            if achado := _ESCALA_EN_DEPOIS_ZH.match(depois):
                chave = achado["escala"].lower()
                escala = _ESCALAS_EN.get(chave) or _SUFIXOS_EN[chave]
                valor *= escala
                fim += achado.end()
            elif _MOEDA_ANTES.search(texto[:m.start("num")]) and (achado := _SUFIXO_MOEDA_ZH.match(depois)):
                escala = _SUFIXOS_MOEDA_EN[achado["escala"].lower()]
                valor *= escala
                fim += achado.end()
        achados.append(Numero(round(valor, 6), percentual, texto[inicio:fim], inicio, fim, escala))
    for i in range(len(achados) - 1):
        a, b = achados[i], achados[i + 1]
        teto = 10_000 if b.escala in (10**4, 10**8) else 1000
        if a.percentual or a.escala != 1 or a.valor < 1 or a.valor >= teto:
            continue
        if not (b.percentual or b.escala >= 1000):
            continue
        if not _MEIO_INTERVALO_ZH.fullmatch(texto[a.fim:b.inicio]):
            continue
        if b.percentual:
            achados[i] = Numero(a.valor, True, a.trecho, a.inicio, a.fim, 1)
        elif a.valor * b.escala <= b.valor:
            achados[i] = Numero(round(a.valor * b.escala, 6), False, a.trecho, a.inicio, a.fim, b.escala)
    return achados


def numeros(texto: str, idioma: str = "pt-BR") -> list[Numero]:
    """Os números de `texto`, em algarismos ou por extenso, com o valor e se é percentual.

    O `idioma` decide como ler os algarismos, as escalas e o extenso:
    - "pt-BR" (padrão, usado também no episódio): "1.200" vale 1200, "67,50" vale 67,5, "3,2 milhões" vale
      3.200.000, "dois milhões e meio" vale 2.500.000, "duzentos e setenta e um por cento" vale 271 (percentual),
      "cinquenta e oito vírgula oito por cento" vale 58,8 (percentual), "zero vírgula vinte e cinco" vale 0,25,
      "um ponto setenta e dois" vale 1,72, "três vírgula seis bilhões" vale 3.600.000.000, "81,3 mil milhões"
      (decisão do dono de 21/11/2026) vale 81.300.000.000 e "um terço" vale 1/3. Ordinais por extenso e "um"/"uma"
      sozinhos não contam. O "e meio" conta depois de milhão, bilhão ou trilhão e no percentual ("dois e meio por
      cento" e "um por cento e meio" valem 2,5% e 1,5%, decisão do dono de 20/11/2026); "dez e meia" é hora.
    - "pt-PT": o mesmo de "pt-BR", mais "bilião"/"biliões" = 10**12 ("um bilião" vale 1.000.000.000.000).
    - "en": ponto decimal e vírgula no milhar ("$1,200" vale 1200, "3.5%" e "2.2 percent" são percentuais),
      escalas por extenso ("4.18 billion", "20 million"), sufixos ("4bn", "3.68bn") e sufixos com moeda
      ("$5.5m", "$11.5m", "$3B").
    - "es": vírgula decimal e ponto no milhar ("1.200 millones", "2,4 mil millones", "un billón" = 10**12,
      "25 por ciento", "dos millones y medio", decimais falados e intervalos "entre el 10 y el 20%").
    - "fr": espaço no milhar ("250 000", "12 000"), vírgula decimal e escalas em francês ("mille", "million",
      "milliard", "billion", "M€", "Md€").
    - "zh": ponto decimal ("97.17", "4.12%"), vírgula no milhar e escalas em ideogramas ("9948万", "410 亿",
      "1.27 万亿").
    """
    codigo = _normalizar_idioma(idioma)
    if codigo == "en":
        return _numeros_en(texto)
    if codigo == "es":
        return _numeros_es(texto)
    if codigo == "fr":
        return _numeros_fr(texto)
    if codigo == "zh":
        return _numeros_zh(texto)
    return _numeros_pt(texto, com_biliao=(codigo == "pt-PT"))


_ABRE_INTERVALO = re.compile(r"\b(entre|de)\s+$")
_MEIO_DO_INTERVALO = re.compile(r"\s+(e|a)\s+")


def _intervalos(texto: str, achados: list[Numero]) -> list[Numero]:
    """No intervalo "entre quinze e dezesseis bilhões", "de 3 a 5 milhões" ou "entre quinze e vinte por cento", a escala
    (ou o "por cento") dita no último número vale para os dois (decisão de 07/11/2026): o texto da pauta traz "US$ 15 bilhões
    e US$ 16 bilhões", e o "quinze" lido sozinho não tem fonte. Só vale para um número de 10 ou mais, o que o QA cobra: abaixo
    disso ele continua fora da conta, em vez de passar a ser cobrado na escala."""
    for i in range(len(achados) - 1):
        a, b = achados[i], achados[i + 1]
        if a.percentual or a.escala != 1 or a.valor < MENOR_NUMERO_COM_FONTE or a.valor >= 1000:
            continue
        if not (b.percentual or b.escala >= 1000):
            continue
        if not (_ABRE_INTERVALO.search(dobrar(texto[:a.inicio])) and _MEIO_DO_INTERVALO.fullmatch(texto[a.fim:b.inicio])):
            continue
        if b.percentual:
            achados[i] = Numero(a.valor, True, a.trecho, a.inicio, a.fim, 1)
        elif a.valor * b.escala <= b.valor:
            achados[i] = Numero(a.valor * b.escala, False, a.trecho, a.inicio, a.fim, b.escala)
    return achados


def _nos_nomes(texto: str, nomes) -> list[tuple[int, int]]:
    """Onde os nomes que têm algarismo aparecem em `texto`: (início, fim) de cada ocorrência.

    Compara parte a parte (letras e algarismos são partes separadas), sem acento nem caixa, com só
    espaço ou nada entre as partes: "Poder360" e "Poder 360" são o mesmo nome. Do nome vale o que vem
    antes de um slogan (" - ", " | ").
    """
    lidos = tokens(texto)
    trechos = []
    for nome in nomes:
        partes = tokens(re.split(r"\s[-–—|]\s", str(nome))[0])
        if not any(p.numerico for p in partes):
            continue
        normas = [p.norm for p in partes]
        for i in range(len(lidos) - len(partes) + 1):
            janela = lidos[i:i + len(partes)]
            if [t.norm for t in janela] == normas and all(texto[a.fim:b.inicio].strip(" \t") == ""
                                                          for a, b in zip(janela, janela[1:])):
                trechos.append((janela[0].inicio, janela[-1].fim))
    return trechos


def numeros_fora_dos_nomes(texto: str, nomes) -> list[Numero]:
    """Os números de `texto` que não fazem parte de um dos `nomes`: o "360" de "Poder360" e o "247" de "Brasil 247",
    quando o veículo é da pauta, não são dados (decisão de 25/10/2026)."""
    nos_nomes = _nos_nomes(texto, nomes)
    return [n for n in numeros(texto) if not any(inicio <= n.inicio and n.fim <= fim for inicio, fim in nos_nomes)]


def formatar(valor: float, percentual: bool = False) -> str:
    inteiro = valor == int(valor)
    texto = f"{int(valor):,}".replace(",", ".") if inteiro else f"{valor:.6g}".replace(".", ",")
    return texto + ("%" if percentual else "")


# ── A fonte de um número ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Valores:
    """Os números que um conjunto de textos traz. Percentual só casa com percentual."""
    numeros: frozenset[float]
    percentuais: frozenset[float]

    def de(self, n: Numero) -> frozenset[float]:
        return self.percentuais if n.percentual else self.numeros


def valores_dos_textos(textos, idioma: str | None = None) -> Valores:
    """Os números que `textos` trazem. Sem `idioma`, cada texto é lido no idioma detectado nele (`detectar_idioma`)."""
    achados: list[Numero] = []
    for texto in textos:
        normalizado = unicodedata.normalize("NFC", str(texto))
        achados += numeros(normalizado, idioma=detectar_idioma(normalizado) if idioma is None else idioma)
    return Valores(frozenset(n.valor for n in achados), frozenset(n.valor for n in achados if n.percentual))


def pede_fonte(n: Numero) -> bool:
    """Se o QA cobra fonte para o número: todo percentual, e os demais a partir de MENOR_NUMERO_COM_FONTE."""
    return n.percentual or n.valor >= MENOR_NUMERO_COM_FONTE


def qualificador(texto: str, n: Numero) -> str:
    """O qualificador logo antes do número ("cerca de", "aproximadamente", "quase", "mais de"), ou vazio."""
    achado = _QUALIFICADOR.search(dobrar(texto[:n.inicio]))
    return achado.group(1) if achado else ""


def _perto(dito: float, da_fonte: float) -> bool:
    return da_fonte != 0 and abs(da_fonte - dito) / abs(da_fonte) <= TOLERANCIA


def _igual(dito: float, da_fonte: float) -> bool:
    """O mesmo valor, sem o ruído do ponto flutuante: "R$ 8,55 bilhões" dá 8.550.000.000,000001."""
    return math.isclose(dito, da_fonte, rel_tol=1e-9, abs_tol=1e-9)


def tem_fonte(n: Numero, qualificado_por: str, valores: Valores) -> bool:
    """Se os textos sustentam o número dito.

    Sem qualificador, vale só o número igual ao de um texto, escrito de qualquer forma (44,8 milhões é
    44.800.000): o episódio dá o valor exato (decisão do dono de 20/11/2026; antes, valia também o
    inteiro que truncava ou arredondava o decimal da fonte, e 37,72% podia ser dito "trinta e sete por
    cento"). Com "cerca de" ou "aproximadamente", vale o que fica a até 5% de um número da fonte; com
    "quase", o da fonte tem de estar abaixo do dito e, com "mais de", acima, sempre a até 5%: o ouvinte
    sabe que o número é aproximado.
    """
    da_fonte = valores.de(n)
    if any(_igual(n.valor, v) for v in da_fonte):
        return True
    if qualificado_por in ("cerca de", "aproximadamente"):
        return any(_perto(n.valor, v) for v in da_fonte)
    if qualificado_por == "quase":
        return any(v < n.valor and _perto(n.valor, v) for v in da_fonte)
    if qualificado_por == "mais de":
        return any(v > n.valor and _perto(n.valor, v) for v in da_fonte)
    return False


def mais_proximo(n: Numero, valores: Valores, ate: float = 0.10) -> float | None:
    """O número da fonte mais perto do dito, se algum fica a até `ate` dele (para dizer na mensagem do QA)."""
    candidatos = [v for v in valores.de(n) if v and abs(v - n.valor) / abs(v) <= ate]
    return min(candidatos, key=lambda v: abs(v - n.valor), default=None)
