import datetime
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeVar, cast
from urllib.parse import parse_qs, urlsplit

from techdigest.ai.elenco import nomes_dos_analistas
from techdigest.ai.llm import get_provider
from techdigest.ai.maquina import ExecucaoInterrompida, ProviderVigiado
from techdigest.ai.summarizer import QAReprovado, Summarizer
from techdigest.audio.tts import atribuir_vozes, gerar_podcast
from techdigest.collectors.rss import ColetaRSS, collect_rss
from techdigest.config import Settings
from techdigest.delivery import deliver_aviso, deliver_footer, deliver_item
from techdigest.models import Article, ItemEntregue
from techdigest.processing import agrupamento as ag
from techdigest.processing import classificacao as cl
from techdigest.processing import filtro
from techdigest.processing.extractor import extrair, extrair_em_lote
from techdigest.registro import RegistroDaExecucao, limpar_antigas
from techdigest.storage.dedup import SeenStore, dia_em_brasilia
from techdigest.trava import TravaOcupada, trava_do_modelo
import logging

logger = logging.getLogger("techdigest.pipeline")
settings = Settings()


class FalhasDeEntregaSeguidas(RuntimeError):
    """MAX_FALHAS_ENTREGA entregas seguidas falharam: o canal está fora do ar, e a execução para."""


class _Andamento:
    """O que a execução já fez, para o aviso de parada dizer quantos itens saíram e o rodapé, quantos em cada pasta."""

    def __init__(self):
        self.entregues = 0
        self.por_pasta: dict[str, int] = {}    # as entregas desta execução por pasta ("" = sem pasta)


def run(sem_audio: bool = False):
    """Uma execução, com a trava do modelo (ver `trava.py`): UMA por vez em tudo o que chama o modelo.

    Duas execuções simultâneas poderiam processar e entregar a mesma notícia (o mark_seen só vem
    após a entrega), disputar o Ollama e sobrescrever os mesmos mp3. Com a trava ocupada, registra
    quem a tem e levanta TravaOcupada; uma trava da máquina que dispara levanta ExecucaoInterrompida
    (ver `ai/maquina.py`). Nos dois casos o motivo já está no log, e `main` sai com status 1.
    `sem_audio` só vem da simulação (`techdigest --simular --sem-audio`).

    Quando a execução não começa, para numa trava da máquina ou termina com um erro inesperado, o
    processo avisa antes de sair (ajuste 8 e decisão do dono de 25/10/2026; ver `_avisar`): pelo
    Telegram, em produção, e no `AVISO.txt` da pasta, na simulação. O `OnFailure=` da
    `techdigest.service` (`deploy/systemd/`) dispara o `aviso_de_falha.py`, que avisa o que o
    processo não consegue avisar (tempo esgotado, OOM, sinal, core dump, erro antes de começar).
    """
    andamento = _Andamento()
    try:
        with trava_do_modelo():
            _executar(sem_audio, andamento)
    except TravaOcupada as e:
        logger.error("Execução não começou: %s", e)
        _avisar(f"TechDigest não começou às {_agora()}: {e}.")
        raise
    except ExecucaoInterrompida as e:   # o "Execução interrompida" já está no log, com o motivo
        _avisar(f"TechDigest parou às {_agora()}: {e}. Entregues: {_entregues(andamento)}; o resto volta na próxima execução.")
        raise
    except Exception as e:              # o traceback vai para o log pelo `main` ("Falha fatal no pipeline")
        _avisar(f"TechDigest parou às {_agora()} por um erro inesperado ({type(e).__name__}). "
                f"Entregues: {_entregues(andamento)}; o resto volta na próxima execução. O detalhe está no log.")
        raise


def _agora() -> str:
    return f"{datetime.datetime.now():%H:%M}"


def _entregues(andamento: _Andamento) -> str:
    return f"{andamento.entregues} de {settings.max_news}"


def _avisar(texto: str) -> None:
    """O aviso de parada: uma linha de texto fixo no log (o `resumo_lotes.py` a mostra) e a mensagem no canal.

    Se o próprio aviso falhar, fica o log e o status 1. A mensagem não leva URL nem token: no Telegram ela
    passa pelo mesmo `_post` que já esconde o token dos erros.
    """
    logger.warning("Aviso de parada: %s", texto)
    try:
        deliver_aviso(texto)
    except Exception as e:
        logger.error("Aviso de parada não enviado (%s: %s)", type(e).__name__, str(e)[:200])


def _rotulo_do_feed(url: str) -> str:
    """O feed para uma mensagem curta: o endereço do site, e a busca quando é uma busca do Google Notícias."""
    partes = urlsplit(url)
    busca = parse_qs(partes.query).get("q")
    return f"{partes.netloc} ({busca[0]})" if busca else (partes.netloc or url)


def _coletar(registro: RegistroDaExecucao | None) -> list:
    """Coleta os feeds (com as novas tentativas de `collect_rss`), grava o que ficou de fora no registro e avisa.

    Com algum feed fora depois das tentativas: uma mensagem curta no canal (texto simples, sem URL com token, o mesmo
    caminho do aviso de parada) e a execução segue com os outros. Com todos fora: a execução para (status 1, aviso de
    parada), porque sem feed não há o que entregar e, com o timer, ninguém veria uma execução vazia com status 0.

    Com a classificação desligada (`CLASSIFICACAO_ATIVA=false`), os feeds `auto` ficam fora da coleta: sem a
    classificação eles não têm pasta, e os G1 por UF trazem quase só o que não serve (crime, clima, trânsito; 104 de 123
    no gabarito de 03/12/2026). Revisão da branch, 04/12/2026.
    """
    coleta = ColetaRSS()
    feeds = settings.lista_de_feeds
    if not settings.classificacao_ativa and (sem_pasta := [f for f in feeds if f.pasta == "auto"]):
        logger.info("Classificação desligada: %d feed(s) `auto` fora da coleta (%s); CLASSIFICACAO_ATIVA=true os traz de "
                    "volta", len(sem_pasta), ", ".join(dict.fromkeys(f.nome or _rotulo_do_feed(f.url) for f in sem_pasta)))
        feeds = [f for f in feeds if f.pasta != "auto"]
    artigos = collect_rss(feeds, coleta=coleta)
    _anotar(registro, "feeds_da_coleta", coleta)
    if coleta.total and len(coleta.fora) == coleta.total:
        raise ExecucaoInterrompida(
            f"todos os {coleta.total} feeds ficaram fora da coleta depois de {settings.feed_tentativas} tentativa(s) "
            "(a rede, provavelmente)")
    if coleta.fora:
        texto = (f"TechDigest às {_agora()}: {len(coleta.fora)} de {coleta.total} feed(s) ficaram fora da coleta depois de "
                 f"{settings.feed_tentativas} tentativa(s): {'; '.join(_rotulo_do_feed(f['url']) for f in coleta.fora)}. "
                 "A execução segue com os outros.")
        logger.warning("Aviso de feeds: %s", texto)
        try:
            deliver_aviso(texto)
        except Exception as e:
            logger.error("Aviso de feeds não enviado (%s: %s)", type(e).__name__, str(e)[:200])
    return artigos


def _abrir_registro() -> RegistroDaExecucao | None:
    """O registro desta execução (ver `registro.py`), depois de apagar os de mais de EXECUCOES_DIAS dias. Uma falha
    aqui não impede a execução: ela segue sem registro, com o aviso no log."""
    try:
        for pasta in limpar_antigas(settings.execucoes_dir, settings.execucoes_dias):
            logger.info("Registro de execução apagado (mais de %d dias): %s", settings.execucoes_dias, pasta.name)
        registro = RegistroDaExecucao(settings.execucoes_dir, num_ctx=settings.ollama_num_ctx)
    except Exception as e:
        logger.warning("Execução sem registro (%s: %s)", type(e).__name__, str(e)[:200])
        return None
    logger.info("Registro da execução: %s", registro.pasta)
    return registro


def _anotar(registro: RegistroDaExecucao | None, metodo: str, *args, **kwargs):
    """Chama um método do registro; uma falha ao gravar fica no log e nunca derruba a execução."""
    if registro is None:
        return None
    try:
        return getattr(registro, metodo)(*args, **kwargs)
    except Exception as e:
        logger.warning("Registro da execução: falha ao gravar (%s: %s)", type(e).__name__, str(e)[:200])
        return None


@dataclass
class _Item:
    """O que vira um episódio: um artigo, com o agrupamento desligado, ou uma pauta, com ele ligado.

    `principal` e `relacionados` vão para o Summarizer e `artigos` para o registro (o principal primeiro). O texto
    entregue leva o link do principal (o do feed) e, numa pauta, o de cada relacionado (`outras_fontes`) e a lista das
    duplicatas e dos excedentes (`tambem`). Depois da entrega, os links de `vistos` são marcados de uma vez; na
    reprovação pelo QA, a conta vale para cada link de `reprovaveis` (o artigo, ou os artigos gerados e as duplicatas).
    """
    titulo: str
    url: str
    source: str
    principal: dict
    relacionados: list[dict] = field(default_factory=list)
    artigos: list[dict] = field(default_factory=list)
    outras_fontes: list[dict] = field(default_factory=list)
    tambem: list[dict] = field(default_factory=list)
    vistos: list[str] = field(default_factory=list)
    reprovaveis: list[tuple[str, str]] = field(default_factory=list)   # (link, título)
    outros: dict[str, list[dict]] = field(default_factory=dict)        # duplicatas e excedentes, para o registro
    pasta: str = ""     # a pasta do episódio: a do artigo, ou a da pauta (`ag.pasta_da_pauta`); "" ou "auto" = sem pasta
    url_canonica: str = ""   # a URL canônica do principal no veículo, quando difere do link do feed (vai para `entregues`)
    pauta: "ag.Pauta | None" = None   # a pauta de origem (agrupamento ligado): a etapa 3 do "já noticiado" roda na vez dela


def _canonica_se_difere(url: str, url_veiculo: str) -> str:
    """A URL canônica da matéria no veículo (`ag.url_canonica` da resolvida, ou do link do feed quando a extração não
    resolveu nada) quando ela difere do link do feed; vazio quando é a mesma. Vale também para o feed direto cujo link tem
    barra final ou `utm_*`: a canônica vai para o `seen` com ele (revisão da branch, 04/12/2026)."""
    canonica = ag.url_canonica(url_veiculo or url)
    return "" if canonica == url else canonica


def _ja_visto(seen: SeenStore, url: str) -> bool:
    """Se a URL, ou a canônica dela (sem `utm_*`, fragmento e barra final), já está no `seen`: a mesma matéria por outro
    link (o do Google Notícias e o do feed direto, com e sem barra final) não volta."""
    return any(not seen.is_new(u) for u in dict.fromkeys((url, ag.url_canonica(url))))


def _item_do_artigo(art, extracao) -> _Item:
    """Um artigo, com o agrupamento desligado: o episódio de uma fonte só, como sempre. A pasta é a do artigo."""
    artigo = {"veiculo": art.source, "titulo": art.title, "url": art.url, "url_resolvida": extracao.url_resolvida,
              "texto": extracao.texto, "data": art.published, "feed": art.feed, "categorias": art.categorias,
              "pasta": art.pasta}
    canonica = _canonica_se_difere(art.url, extracao.url_resolvida)
    return _Item(art.title, art.url, art.source, {"source": art.source, "title": art.title, "text": extracao.texto, "data": art.published},
                 artigos=[artigo], vistos=[art.url, *([canonica] if canonica else [])],
                 reprovaveis=[(art.url, art.title)], pasta=art.pasta, url_canonica=canonica)


def _item_da_pauta(pauta: ag.Pauta) -> _Item:
    """Uma pauta final do agrupamento: o principal e os relacionados vão para a geração; as duplicatas e os excedentes
    são listados no texto e marcados como vistos com ela (decisões de 16/10/2026)."""
    def artigo(c: ag.Candidato, relacao: str | None) -> dict:
        return {"veiculo": c.veiculo, "titulo": c.titulo, "url": c.url, "url_resolvida": c.url_veiculo, "texto": c.texto,
                "data": c.data, "feed": c.feed, "categorias": c.categorias, "pasta": c.pasta, "relacao": relacao}

    def fonte(c: ag.Candidato) -> dict:
        relacao = pauta.relacoes.get(c)
        return {"source": c.veiculo, "title": c.titulo, "text": c.texto, "data": c.data, **({"relacao": relacao} if relacao else {})}

    p = pauta.principal
    fora = (*pauta.duplicatas, *pauta.excedentes)
    # além do link do feed de cada artigo, a canônica do veículo (quando difere): o mesmo link pelo Google Notícias e pelo feed
    # direto, em outra execução, sai antes de agrupar (`_pautas_da_execucao`)
    canonicas = [k for c in (*pauta.artigos, *fora) if (k := _canonica_se_difere(c.url, c.url_veiculo))]
    return _Item(
        p.titulo, p.url, p.veiculo, fonte(p), [fonte(c) for c in pauta.relacionados],
        artigos=[artigo(p, "principal"), *(artigo(c, pauta.relacoes.get(c)) for c in pauta.relacionados)],
        outras_fontes=[{"source": c.veiculo, "url": c.url} for c in pauta.relacionados],
        tambem=[{"source": c.veiculo, "titulo": c.titulo, "url": c.url} for c in fora],
        vistos=[*(c.url for c in (*pauta.artigos, *fora)), *canonicas],
        reprovaveis=[(c.url, c.titulo) for c in (*pauta.artigos, *pauta.duplicatas)],
        outros={"duplicatas": [artigo(c, None) for c in pauta.duplicatas], "excedentes": [artigo(c, None) for c in pauta.excedentes]},
        pasta=pauta.pasta, url_canonica=_canonica_se_difere(p.url, p.url_veiculo), pauta=pauta,
    )


T = TypeVar("T")


class _Vagas:
    """As vagas por pasta e por dia (frente 12, seção D): decide se um item cabe agora. Sem rede, sem modelo, sem banco.

    Parte da contagem do dia (`SeenStore.entregues_por_pasta`, que soma as execuções de hoje em Brasília), dos tetos por
    pasta (`MAX_POR_PASTA`) e do teto do dia (`MAX_NEWS_DIA`, 0 = sem teto). O teto de UMA execução (`MAX_NEWS`) segue em
    `_sem_vaga`. Duas voltas, em `_percorrer`:
    - 1ª: o item cuja pasta ainda tem vaga (`tem_vaga`) é tentado, em rodízio entre as pastas (`rodizio`; cada pasta na
      ordem da intercalação); o de pasta cheia fica para outro dia (adiado);
    - 2ª: sobrando vaga no dia e na execução, os itens sem teto próprio são tentados.

    A pasta "auto" ou vazia (o item de feed sem pasta, como os do `RSS_FEEDS`) não tem teto próprio: só entra na 2ª
    volta. Com a classificação ligada, o item de feed `auto` que o modelo não classificou nem chega aqui
    (`_classificar_novos`). O mesmo vale para uma pasta que ficou fora do `MAX_POR_PASTA` escrito. A pasta com teto nunca
    passa dele, nem na 2ª volta. Até 04/12/2026, a 2ª volta também redistribuía a vaga que uma pasta não usou para os
    itens das pastas cheias, porque o teto do dia era o total (40); desde então o teto é de cada pasta (20) e não do total,
    a pedido do dono. Um teto 0 desliga a pasta (`desligada`). Com `tetos` vazio, toda pasta tem vaga e a 1ª volta é o laço
    de antes. A vaga só é gasta pela entrega (`consumir`): o item que falha na extração, no QA ou na entrega não gasta
    vaga.
    """

    def __init__(self, tetos: dict[str, int], max_dia: int, entregues_hoje: dict[str, int]):
        self.tetos, self.max_dia, self.hoje = dict(tetos), max_dia, dict(entregues_hoje)

    @property
    def total_hoje(self) -> int:
        return sum(self.hoje.values())

    def dia_cheio(self) -> bool:
        return self.max_dia > 0 and self.total_hoje >= self.max_dia

    def tem_vaga(self, pasta: str) -> bool:
        """Se a pasta tem vaga na 1ª volta: o teto menos os entregues hoje. Sem tetos, sempre."""
        if not self.tetos:
            return True
        return pasta in self.tetos and self.hoje.get(pasta, 0) < self.tetos[pasta]

    def desligada(self, pasta: str) -> bool:
        return self.tetos.get(pasta) == 0

    def motivo_do_adiamento(self, pasta: str) -> str:
        if self.desligada(pasta):
            return "pasta desligada (teto 0)"
        return "pasta cheia" if pasta in self.tetos else "pasta sem teto próprio (auto, vazia ou fora do MAX_POR_PASTA)"

    def consumir(self, pasta: str) -> None:
        self.hoje[pasta] = self.hoje.get(pasta, 0) + 1

    def rodizio(self, itens: Iterable[T], pasta_de: Callable[[T], str]) -> list[T]:
        """Os itens um de cada pasta por vez, as pastas na ordem em que apareceram e cada uma na sua ordem."""
        grupos: dict[str, list[T]] = {}
        for item in itens:
            grupos.setdefault(pasta_de(item), []).append(item)
        return [g[i] for i in range(max((len(g) for g in grupos.values()), default=0)) for g in grupos.values() if i < len(g)]

    def resumo(self) -> dict:
        """As vagas no começo da execução, para o log e o registro."""
        return {"dia": {"teto": self.max_dia, "entregues": self.total_hoje},
                "pastas": {p: {"teto": t, "entregues": self.hoje.get(p, 0), "vagas": max(t - self.hoje.get(p, 0), 0)}
                           for p, t in self.tetos.items()}}


class _Lote:
    """O que os itens de uma execução compartilham: o banco, o registro, o Summarizer e a contagem das entregas."""

    def __init__(self, seen: SeenStore, registro: RegistroDaExecucao | None, summarizer, sem_audio: bool, andamento: _Andamento,
                 vagas: _Vagas | None = None):
        self.seen, self.registro, self.summarizer, self.sem_audio, self.andamento = seen, registro, summarizer, sem_audio, andamento
        self.vagas = vagas or _Vagas({}, 0, {})
        self.falhas_seguidas = 0

    def gerar_e_entregar(self, item: _Item) -> bool:
        """Gera o episódio do item, entrega e só então marca como visto. Devolve False quando as falhas de entrega
        seguidas chegam a MAX_FALHAS_ENTREGA e a execução tem de parar."""
        # 1) Gera o episódio. Guarda de resiliência nº 1: um item ruim é pulado com log e o digest sobrevive.
        inicio_do_item = time.monotonic()
        result = None
        try:
            self.summarizer.ultimo_diagnostico = {}
            if item.relacionados:
                logger.info("Pauta de %d textos (%s): %r", 1 + len(item.relacionados),
                            ", ".join(a["veiculo"] for a in item.artigos), item.titulo)
                result = self.summarizer.process(item.principal, item.relacionados)
            else:
                result = self.summarizer.process(item.principal)
            # O cast vem antes das atribuições, porque o pyright não deixa pôr num Episodio as chaves do ItemEntregue. É
            # o mesmo dict, como antes: o registro e o diagnóstico continuam vendo url, source e vozes. Até a linha das
            # vozes, o tipo diz que `vozes` já existe; nesse meio, o código só lê `personagens`, que é do episódio.
            result = cast(ItemEntregue, result)
            result["url"], result["source"] = item.url, item.source
            if item.pasta:
                result["pasta"] = item.pasta
            if item.outras_fontes:
                result["outras_fontes"] = item.outras_fontes
            if item.tambem:
                result["tambem_noticiaram"] = item.tambem
            # A voz de cada personagem (a Helena com a voz fixa, cada analista com a da vaga do nome dele): vai para
            # o log e para o episódio, para a simulação conferir.
            result["vozes"] = atribuir_vozes(result["personagens"])
            logger.info("Vozes: %s", "; ".join(f"{nome} → {voz}" for nome, voz in result["vozes"].items()))

            if self.sem_audio:
                path = None
                logger.info("✅ %s — episódio sem áudio (simulação)", result["titulo_reescrito"])
            else:
                slug = re.sub(r"\W+", "-", result["titulo_reescrito"].lower())[:50]
                path, dur_s = gerar_podcast(
                    result["roteiro_podcast"], result["personagens"],
                    f"{settings.audio_dir}/{slug}.mp3",
                )
                logger.info(
                    "✅ %s — episódio: %.1f min", result["titulo_reescrito"], dur_s / 60
                )
        except QAReprovado as e:
            # Rejeição editorial esperada (regras 2, 3 e 6): WARNING sem traceback.
            # O item não é marcado como visto e volta a ser tentado no próximo lote, até o limite de tentativas.
            logger.warning("Item pulado pelo QA: %r — %s ↳ %s", item.titulo, e, item.url)
            self._anotar_item(item, f"reprovado pelo QA ({e})", self.summarizer.ultimo_diagnostico.get("episodio"), inicio_do_item)
            self._contar_reprovacao(item)
            return True
        except Exception as e:
            logger.exception(  # .exception = nível ERROR + traceback COMPLETO (erro inesperado)
                "Item pulado: %r ↳ %s", item.titulo, item.url
            )
            self._anotar_item(item, f"falhou ({type(e).__name__}: {str(e)[:300]})",
                              result or self.summarizer.ultimo_diagnostico.get("episodio"), inicio_do_item)
            return True
        entrada = self._anotar_item(item, "aprovado", result, inicio_do_item)

        # 2) Entrega NA HORA e só então marca como visto. Se o processo for interrompido
        #    (timeout, reboot), o que já foi entregue não se perde nem se repete, e o
        #    que não foi entregue volta na próxima execução.
        try:
            deliver_item(result, path)
        except Exception:
            self.falhas_seguidas += 1
            logger.exception(
                "Falha ao entregar %r — fica para a próxima execução", result["titulo_reescrito"]
            )
            if self.falhas_seguidas >= settings.max_falhas_entrega:
                logger.error(
                    "%d falhas de entrega seguidas: encerrando a execução.", self.falhas_seguidas
                )
                return False
            return True
        self.falhas_seguidas = 0
        self.andamento.entregues += 1
        self.andamento.por_pasta[item.pasta] = self.andamento.por_pasta.get(item.pasta, 0) + 1
        self.vagas.consumir(item.pasta)   # a vaga é gasta pela entrega, antes de gravar: uma falha do banco não a devolve
        if entrada is not None:
            _anotar(self.registro, "entregue", entrada)
        try:
            # a pauta inteira de uma vez (os gerados, as duplicatas e os excedentes), com o registro do episódio entregue
            # na mesma transação: o título e o início do texto do principal, e a pasta, para a contagem do dia
            self.seen.marcar_vistos(item.vistos, {"url": item.url_canonica or item.url, "titulo": item.titulo,
                                                  "texto": item.principal["text"],
                                                  "pasta": item.pasta})
        except Exception:
            logger.exception("Falha ao marcar como visto: %s", item.url)
        return True

    def _anotar_item(self, item: _Item, situacao: str, episodio, inicio: float):
        """Registra um item que passou pela geração: os artigos, o diagnóstico do Summarizer e o episódio, se houver."""
        if self.registro is None:
            return None
        try:
            diagnostico = self.summarizer.ultimo_diagnostico
            analise = diagnostico.get("lados")
            textos = [f"{a['title']}\n{a['text']}" for a in (item.principal, *item.relacionados)]
            nomes = nomes_dos_analistas(analise.lados, textos) if analise else None
        except Exception as e:
            logger.warning("Registro da execução: falha ao montar o item (%s: %s)", type(e).__name__, str(e)[:200])
            return None
        return _anotar(self.registro, "item", item.artigos, situacao, diagnostico, episodio, time.monotonic() - inicio,
                       nomes, (episodio or {}).get("vozes"), item.outros or None, pasta=item.pasta)

    def _contar_reprovacao(self, item: _Item) -> None:
        """Conta a reprovação de cada link do item; na MAX_REPROVACOES-ésima execução reprovada, o link é abandonado.

        Só `QAReprovado` conta (decisão de 16/10/2026): erro de rede ou do Ollama não. O item abandonado não entra em
        `seen`, que continua significando "entregue": a contagem fica na tabela `reprovacoes` (ver `SeenStore`).
        """
        for url, titulo in item.reprovaveis:
            try:
                vezes = self.seen.registrar_reprovacao(url)
            except Exception:
                logger.exception("Falha ao contar a reprovação: %s", url)
                continue
            if vezes >= settings.max_reprovacoes:
                logger.warning("Item abandonado (reprovado pelo QA em %d execuções): %r ↳ %s", vezes, titulo, url)
                _anotar(self.registro, "abandonado", url, titulo, f"reprovado pelo QA em {vezes} execuções")


def _sem_vaga(inicio: float, andamento: _Andamento) -> bool:
    """Se a execução para de começar itens: MAX_NEWS entregues ou o orçamento de tempo esgotado."""
    if andamento.entregues >= settings.max_news:
        return True
    if settings.max_runtime_min and time.monotonic() - inicio >= settings.max_runtime_min * 60:
        logger.warning(
            "Orçamento de tempo (%d min) esgotado: encerrando. "
            "O que sobrou fica para a próxima execução.", settings.max_runtime_min,
        )
        return True
    return False


def _etapa3_para_registro(provisoria: ag.Pauta, veredito: ag.Veredito) -> dict:
    """Uma pauta provisória e o que a etapa 3 fez dela, pelos links do feed."""
    resposta = veredito.resposta if isinstance(veredito.resposta, dict) else {}
    return {
        "artigos": [{"veiculo": c.veiculo, "titulo": c.titulo, "url": c.url} for c in provisoria.artigos],
        "duplicatas": [c.url for c in provisoria.duplicatas], "erro": veredito.erro, "motivo": resposta.get("motivo", ""),
        "finais": [{"principal": f.principal.url, "relacionados": [c.url for c in f.relacionados],
                    "excedentes": [c.url for c in f.excedentes], "duplicatas": [c.url for c in f.duplicatas]}
                   for f in veredito.finais],
    }


def _agrupar(candidatos: list[ag.Candidato], provider, registro) -> list[ag.Pauta]:
    """As etapas 1 a 3 sobre os candidatos da execução: as pautas finais.

    As etapas 1 e 2 formam as pautas provisórias, de até AGRUP_MAX_PROVISORIA artigos; a etapa 3 pede ao LLM o
    veredito de cada provisória de 2 artigos ou mais, e o que ele confirma além de AGRUP_MAX_ARTIGOS textos fica em
    excedentes. A chamada que falha, ou o veredito descartado, deixa os artigos separados.
    """
    if len(candidatos) < 2:
        return [ag.Pauta(principal=c) for c in candidatos]
    titulos = ag.comparar_titulos(candidatos, settings.agrup_chars_texto)
    textos = ag.comparar_textos(candidatos, settings.agrup_chars_texto)
    pares = ag.pontuar_pares(candidatos, titulos, textos, settings.agrup_peso_titulo, settings.agrup_limiar_duplicata)
    provisorias, _ = ag.formar_pautas(candidatos, pares, settings.agrup_limiar, settings.agrup_max_provisoria)
    finais, etapa3 = [], []
    for provisoria in provisorias:
        if not provisoria.relacionados:
            finais.append(provisoria)   # um artigo só, com as suas duplicatas, se houver
            continue
        veredito = ag.confirmar_pauta(provider.chat_json, provisoria, settings.agrup_chars_etapa3, settings.agrup_max_artigos)
        finais += veredito.finais
        etapa3.append(_etapa3_para_registro(provisoria, veredito))
        logger.info("Etapa 3: pauta provisória de %d artigos → %s%s", len(provisoria.artigos), "; ".join(
            f"{len(f.artigos)} texto(s)" + (f" + {len(f.excedentes)} excedente(s)" if f.excedentes else "")
            for f in veredito.finais), f" ({veredito.erro})" if veredito.erro else "")
    _anotar(registro, "agrupamento", etapa3)
    return finais


def _triar_novos(artigos: list[Article], seen: SeenStore, registro) -> list[Article]:
    """Tira repetidos na coleta, já entregues, abandonados e filtrados (link/categoria), mantendo a ordem."""
    vistos: set[str] = set()
    novos: list[Article] = []
    for art in artigos:
        if art.url in vistos or _ja_visto(seen, art.url):
            continue
        vistos.add(art.url)
        if seen.reprovacoes(art.url) >= settings.max_reprovacoes:
            logger.debug("Item já abandonado (reprovado pelo QA em %d execuções): %s", settings.max_reprovacoes, art.url)
            continue
        if motivo := filtro.motivo_do_filtro(art.url, art.categorias):
            logger.info("Item filtrado (%s): %r ↳ %s", motivo, art.title, art.url)
            _anotar(registro, "filtrado", art.url, art.title, motivo, False)
            continue
        novos.append(art)
    return novos


def _classificar_novos(artigos: list[Article], seen: SeenStore, vagas: _Vagas, provider, registro) -> list[Article]:
    """Classifica os artigos novos de pasta `auto` ou vazia (camadas 2 e 3) antes da extração (frente 12, E3b).

    Artigos de pasta fixa seguem como estão. Artigos já gravados na tabela `classificacoes` do banco não voltam ao
    modelo. Os `fora` saem do laço, com o motivo no log e no registro, e os `auto` (sem classificação: o modelo falhou,
    omitiu o item ou deu pasta ou UF inválida, ou o dia estava cheio) também, até a próxima execução; os outros seguem
    com a pasta e a UF decididas (em cópias `replace`, sem mutar a lista recebida). A camada 3 só roda se o dia ainda tiver vaga (`not dia_cheio()`).
    `ExecucaoInterrompida` (SystemExit) passa sem ser engolida.
    """
    alvos = [i for i, art in enumerate(artigos) if not cl.pasta_fixa(art.pasta)]
    if not alvos:
        return artigos

    resultados: dict[int, tuple[cl.Classificacao, bool]] = {}
    pendentes_modelo: list[tuple[int, cl.ItemClassificacao]] = []
    novas_regras: list[tuple[str, str, str, str, str]] = []

    for i in alvos:
        art = artigos[i]
        salva = seen.classificacao(art.url)
        if salva is not None:
            resultados[i] = (
                cl.Classificacao(salva["pasta"], salva["uf"], salva["camada"], salva["motivo"]),
                True,
            )
            continue
        item = cl.ItemClassificacao(
            url=art.url, titulo=art.title, resumo=art.summary, categorias=art.categorias,
            pasta_do_feed=art.pasta, regiao_do_feed=art.regiao,
        )
        res = cl.classificar_sem_modelo(item)
        if res is not None:
            resultados[i] = (res, False)
            if res.pasta != "auto":
                novas_regras.append((art.url, res.pasta, res.uf, res.camada, res.motivo))
        else:
            pendentes_modelo.append((i, item))

    if novas_regras:
        try:
            seen.registrar_classificacoes(novas_regras)
        except Exception:
            logger.exception("Falha ao gravar classificações da camada 2 no banco")

    if pendentes_modelo:
        if vagas.dia_cheio():
            logger.info("Classificação (camada 3): dia cheio, %d item(ns) não enviados ao modelo", len(pendentes_modelo))
            for i, _ in pendentes_modelo:
                resultados[i] = (cl.Classificacao(pasta="auto", uf="", camada="", motivo="dia cheio: modelo não chamado"), False)
        else:
            passo = max(1, settings.classificacao_lote)
            for inicio in range(0, len(pendentes_modelo), passo):
                bloco = pendentes_modelo[inicio:inicio + passo]
                res_bloco = cl.classificar_lote_modelo(
                    provider.chat_json, [item for _, item in bloco],
                    max_saida=settings.classificacao_max_saida, pensar=settings.classificacao_pensar)
                novas_modelo: list[tuple[str, str, str, str, str]] = []
                for (i, item), res in zip(bloco, res_bloco):
                    resultados[i] = (res, False)
                    if res.pasta != "auto":
                        novas_modelo.append((item.url, res.pasta, res.uf, res.camada, res.motivo))
                if novas_modelo:
                    try:
                        seen.registrar_classificacoes(novas_modelo)
                    except Exception:
                        logger.exception("Falha ao gravar classificações da camada 3 no banco")

    seguem: list[Article] = []
    para_registro: list[dict] = []
    for i, art in enumerate(artigos):
        if i not in resultados:
            seguem.append(art)
            continue
        res, do_cache = resultados[i]
        entrada_reg: dict = {
            "url": art.url, "titulo": art.title, "pasta": res.pasta, "uf": res.uf,
            "camada": res.camada, "motivo": res.motivo,
        }
        if do_cache:
            entrada_reg["cache"] = True
        para_registro.append(entrada_reg)
        origem = f"{res.camada}, cache" if do_cache else (res.camada or "sem modelo")
        if res.pasta == "fora":
            logger.info("Item classificado como fora (%s: %s): %r ↳ %s", origem, res.motivo, art.title, art.url)
            continue
        if res.pasta == "auto":
            # Sem classificação (o modelo falhou ou não foi chamado): o item não segue para a geração, que o entregaria
            # sem saber o assunto (04/12/2026, revisão dos 20 por pasta). O "auto" não vai para o cache, e a próxima
            # execução o classifica de novo.
            logger.info("Item sem classificação (%s: %s), fica para a próxima execução: %r ↳ %s",
                        origem, res.motivo, art.title, art.url)
            continue
        destino = f"{res.pasta}/{res.uf}" if res.uf else res.pasta
        logger.info("Item classificado (%s → %s, %s): %r", origem, destino, res.motivo, art.title)
        seguem.append(replace(art, pasta=res.pasta, regiao=res.uf if res.pasta != "auto" else art.regiao))

    if para_registro:
        _anotar(registro, "classificados", para_registro)
    return seguem


def _tirar_ja_noticiados(pautas: list[ag.Pauta], seen: SeenStore, vagas: _Vagas, provider, registro,
                         modelo: bool | None = None) -> list[ag.Pauta]:
    """"Já noticiado" (frente 12, E4): tira das pautas os artigos que contam o mesmo acontecimento de um episódio entregue
    nos últimos JA_NOTICIADO_DIAS dias (`SeenStore.entregues_recentes`). Desligado (`JA_NOTICIADO_ATIVO`), devolve as pautas.

    Cada artigo (principal e relacionados) é comparado só com os entregues, pelas etapas 1 e 2; a mesma URL canônica e a
    republicação saem sem modelo, e um par a partir do AGRUP_LIMIAR vai para a etapa 3 (`ag.decidir_artigo`), que só tira o
    artigo com `mesmo_acontecimento`: desdobramento, pautas separadas e erro do modelo mantêm. `modelo` decide se a etapa 3
    roda (None: só se o dia ainda tiver vaga). No pipeline, a chamada antes das vagas usa `modelo=False` (as regras sem
    modelo, em todas as pautas) e a etapa 3 roda na vez de cada pauta (`_ja_noticiado_na_vez`). A pauta que perde todos os
    artigos sai; a que perde parte segue com o resto (`ag.refazer_pauta`). Os artigos que saem não são marcados como
    vistos. Um erro inesperado aqui deixa as pautas como estão: nunca tira notícia. `ExecucaoInterrompida` (um SystemExit)
    passa e para a execução.
    """
    if not settings.ja_noticiado_ativo:
        return pautas
    saem: dict[ag.Candidato, ag.DecisaoJaNoticiado] = {}
    para_registro: list[dict] = []
    try:
        entregues = [ag.candidato_do_entregue(e) for e in seen.entregues_recentes(settings.ja_noticiado_dias)]
        artigos = [c for p in pautas for c in p.artigos]
        if not entregues or not artigos:
            logger.info("Já noticiado: nada a comparar (%d entregue(s) nos últimos %d dia(s), %d artigo(s) novo(s))",
                        len(entregues), settings.ja_noticiado_dias, len(artigos))
            return pautas
        if modelo is None:
            modelo = not vagas.dia_cheio()
            if not modelo:
                logger.info("Já noticiado: dia cheio, a etapa 3 não roda; só a URL canônica e a republicação valem")
        pares = ag.pontuar_contra_entregues(artigos, entregues, settings.agrup_chars_texto, settings.agrup_peso_titulo,
                                            settings.agrup_limiar_duplicata)
        for c in artigos:
            d = ag.decidir_artigo(provider.chat_json, pares[c], settings.ja_noticiado_limiar, settings.agrup_chars_etapa3,
                                  settings.agrup_max_artigos, modelo)
            if d.ja_noticiado:
                saem[c] = d
            if d.ja_noticiado or d.etapa == "etapa 3":
                assert d.anterior is not None and d.par is not None
                para_registro.append({
                    "url": c.url, "titulo": c.titulo, "saiu": d.ja_noticiado, "etapa": d.etapa, "relacao": d.relacao,
                    "score": round(d.par.score, 4), "entregue": {"url": d.anterior.url, "titulo": d.anterior.titulo},
                    "pauta_saiu": False})
            if d.ja_noticiado:
                logger.info("Já noticiado (%s, %s): %r ↳ %s — mesmo fato de %r", d.etapa, d.relacao, c.titulo, c.url,
                            d.anterior.titulo if d.anterior else "")
            elif d.etapa == "etapa 3":
                logger.info("Já noticiado: mantido (etapa 3: %s): %r — entregue %r", d.relacao, c.titulo,
                            d.anterior.titulo if d.anterior else "")
    except Exception:
        logger.exception("Já noticiado falhou: as pautas seguem como estão")
        return pautas

    if not saem:
        _anotar(registro, "ja_noticiados", para_registro)
        return pautas
    resultado: list[ag.Pauta] = []
    for pauta in pautas:
        fora = [c for c in pauta.artigos if c in saem]
        if not fora:
            resultado.append(pauta)
            continue
        refeita = ag.refazer_pauta(pauta, fora)
        if refeita is None:
            logger.info("Já noticiado: a pauta de %d artigo(s) sai inteira: %r", len(pauta.artigos), pauta.principal.titulo)
            for entrada in para_registro:
                if entrada["url"] in {c.url for c in fora}:
                    entrada["pauta_saiu"] = True
            continue
        logger.info("Já noticiado: a pauta perde %d de %d artigo(s) e segue com o resto (principal: %r)",
                    len(fora), len(pauta.artigos), refeita.principal.titulo)
        resultado.append(refeita)
    _anotar(registro, "ja_noticiados", para_registro)
    return resultado


def _ja_noticiado_na_vez(item: _Item, seen: SeenStore, provider, registro, vagas: _Vagas | None = None) -> _Item | None:
    """A etapa 3 do "já noticiado" só para a pauta que ganhou vaga, logo antes de gerar (decisão da sessão em 04/12/2026).

    Antes das vagas, a comparação com o modelo valeria para todos os candidatos da execução (centenas, até 3 chamadas de
    ~12 s cada); aqui ela fica presa às vagas do dia, e ainda vê o que esta mesma execução já entregou. Devolve o item
    (refeito, se a pauta perdeu parte dos artigos) ou None, se a pauta sai inteira: aí ela não gera nem consome vaga.

    A pauta refeita fica com a pasta que ganhou a vaga, mesmo que a dos artigos que sobraram seja outra: a vaga foi
    decidida antes, e trocar a pasta aqui furaria o teto da outra. Se a pasta dos que sobraram está desligada (teto 0),
    a pauta sai (revisão da branch, 04/12/2026).
    """
    if not settings.ja_noticiado_ativo or item.pauta is None:
        return item
    pautas = _tirar_ja_noticiados([item.pauta], seen, _Vagas({}, 0, {}), provider, registro, modelo=True)
    if not pautas:
        return None
    if pautas[0] is item.pauta:
        return item
    refeito = _item_da_pauta(pautas[0])
    if refeito.pasta == item.pasta:
        return refeito
    if vagas is not None and vagas.desligada(refeito.pasta):
        logger.info("Já noticiado: a pauta refeita é da pasta %r, desligada; sai (principal: %r)", refeito.pasta, refeito.titulo)
        return None
    return replace(refeito, pasta=item.pasta)


def _gerar_se_nao_noticiado(item: _Item, lote: _Lote, seen: SeenStore, provider, registro) -> bool:
    """O `processar` do caminho com o agrupamento ligado: o "já noticiado" na vez da pauta e, se ela segue, gera e entrega."""
    restante = _ja_noticiado_na_vez(item, seen, provider, registro, lote.vagas)
    if restante is None:
        return True   # saiu inteira: não é falha de entrega, a execução segue
    return lote.gerar_e_entregar(restante)


def _pautas_da_execucao(artigos: list, seen: SeenStore, registro, provider, vagas: _Vagas | None = None) -> list[_Item]:
    """Com o agrupamento ligado (ajuste 7 de 17/10/2026): as pautas da execução, na ordem das vagas de MAX_NEWS.

    Tira os já entregues, os abandonados e os filtrados pelo link e pela categoria do feed, classifica os itens de
    pasta `auto` ou vazia quando `CLASSIFICACAO_ATIVA` está ligada (antes da extração), extrai todos os candidatos
    em lote, aplica o filtro na URL resolvida, descarta os textos curtos e agrupa (ver `_agrupar`). Cada pauta ocupa a
    posição do primeiro dos seus artigos na lista intercalada da coleta (contando principal, relacionados, duplicatas e
    excedentes): o boletim duplo continua valendo, e uma pauta de vários feeds ocupa uma vaga só. Se o agrupamento
    falhar por um erro inesperado, os candidatos seguem um por um.
    """
    novos = _triar_novos(artigos, seen, registro)
    posicao = {art.url: i for i, art in enumerate(novos)}
    if settings.classificacao_ativa:
        novos = _classificar_novos(novos, seen, vagas or _Vagas({}, 0, {}), provider, registro)

    logger.info("Agrupamento: extraindo %d candidato(s) em lote", len(novos))
    candidatos = []
    for art, extracao in zip(novos, extrair_em_lote([(a.url, a.summary) for a in novos])):
        if extracao.url_resolvida != art.url and (motivo := filtro.pela_url(extracao.url_resolvida)):
            logger.info("Item filtrado (%s, depois da extração): %r ↳ %s", motivo, art.title, extracao.url_resolvida)
            _anotar(registro, "filtrado", art.url, art.title, motivo, True, extracao.url_resolvida)
            continue
        if len(extracao.texto) < settings.min_texto_chars:
            logger.info(
                "Item descartado (texto insuficiente: %d caracteres, mínimo %d): %r",
                len(extracao.texto), settings.min_texto_chars, art.title,
            )
            continue
        # A mesma matéria já entregue por outro link (o do Google Notícias e o do feed direto, em execuções diferentes): a
        # URL canônica do veículo, ou a própria URL resolvida, já está no `seen`. Sai antes de agrupar, sem modelo.
        resolvida = extracao.url_resolvida or art.url
        if resolvida != art.url and _ja_visto(seen, resolvida):
            logger.info("Item já visto pela URL canônica do veículo: %r ↳ %s (%s)", art.title, art.url, resolvida)
            _anotar(registro, "filtrado", art.url, art.title, "já entregue: a URL canônica do veículo já está vista", True, resolvida)
            continue
        titulo, veiculo = ag.separar_veiculo(art.title, art.source)
        candidatos.append(ag.Candidato(
            titulo=titulo, veiculo=veiculo, url=art.url, url_veiculo=resolvida,
            texto=extracao.texto, data=art.published, feed=art.feed, categorias=art.categorias, pasta=art.pasta,
        ))

    try:
        pautas = _agrupar(candidatos, provider, registro)
    except Exception as e:   # a trava da máquina (ExecucaoInterrompida, um SystemExit) passa e para a execução
        logger.exception("Agrupamento falhou: os %d candidato(s) seguem um por um", len(candidatos))
        _anotar(registro, "falha_do_agrupamento", f"{type(e).__name__}: {str(e)[:300]}; os {len(candidatos)} candidato(s) "
                                                   f"seguiram um por um")
        pautas = [ag.Pauta(principal=c) for c in candidatos]
    # Aqui só as regras sem modelo (mesma URL canônica, republicação), em todas as pautas; a etapa 3 do "já noticiado" roda
    # na vez de cada pauta (`_ja_noticiado_na_vez`), para o custo ficar preso às vagas do dia e não aos candidatos.
    pautas = _tirar_ja_noticiados(pautas, seen, vagas or _Vagas({}, 0, {}), provider, registro, modelo=False)
    pautas.sort(key=lambda p: min(posicao[c.url] for c in (*p.artigos, *p.duplicatas, *p.excedentes)))
    logger.info("Agrupamento: %d candidato(s) em %d pauta(s), %d com várias fontes", len(candidatos), len(pautas),
                sum(1 for p in pautas if p.relacionados))
    return [_item_da_pauta(p) for p in pautas]


def _parou(inicio: float, andamento: _Andamento, vagas: _Vagas) -> bool:
    """Se nenhum item novo começa: MAX_NEWS entregues, o orçamento de tempo esgotado (`_sem_vaga`) ou o dia cheio."""
    if _sem_vaga(inicio, andamento):
        return True
    if vagas.dia_cheio():
        logger.info("Teto do dia (MAX_NEWS_DIA=%d) atingido: %d entregue(s) hoje. O que sobrou fica para a próxima execução.",
                    vagas.max_dia, vagas.total_hoje)
        return True
    return False


def _percorrer(candidatos: Iterable[T], vagas: _Vagas, inicio: float, andamento: _Andamento, registro,
               pasta_de: Callable[[T], str], triar: Callable[[T], bool], processar: Callable[[T], bool],
               rotulo: Callable[[T], tuple[str, str]]) -> bool:
    """As duas voltas das vagas sobre os candidatos (os artigos, ou as pautas). Devolve True se a execução tem de abortar
    por falhas de entrega seguidas (`processar` devolveu False).

    - `triar(c)`: o que vale antes de pedir vaga (já visto, abandonado, filtrado); False tira o candidato do laço.
    - `processar(c)`: extrai (se for o caso), gera e entrega; False = as falhas de entrega seguidas chegaram ao limite.
    - `rotulo(c)`: (url, título), para o registro dos adiados.

    1ª volta, em rodízio entre as pastas (cada uma na ordem dada): a pasta com vaga é tentada; a de pasta cheia, sem teto
    próprio (auto, vazia) ou fora do `MAX_POR_PASTA` é adiada, sem extrair nada. 2ª volta: se a 1ª terminou sem parar
    (MAX_NEWS, tempo, dia cheio), os adiados sem teto próprio são tentados até acabar a vaga do dia ou da execução, na
    ordem em que a 1ª os adiou (que já é o rodízio entre as pastas deles); o de pasta cheia ou desligada fica para outro
    dia. Com `MAX_POR_PASTA` vazio, a 1ª volta é o laço de sempre, na ordem
    dada, e a 2ª não tem o que fazer.

    O rodízio na 1ª volta é de 04/12/2026: na ordem dada, que é a da coleta, por feed, a pasta com mais feeds enchia o
    MAX_NEWS da execução antes de as outras começarem. Na execução real de 04/12, a tecnologia-nacional levou 8 dos 20, e
    a política regional, 1, com 34 itens classificados nela. Com o rodízio, a triagem vem antes: um item já visto ou
    filtrado não gasta a vez da pasta dele. Os adiados (centenas, numa execução de 160) vão ao registro numa gravação só,
    no fim da 1ª volta.
    """
    if vagas.tetos:
        ordem: Iterable[T] = vagas.rodizio([c for c in candidatos if triar(c)], pasta_de)
        triar_no_laco: Callable[[T], bool] = lambda c: True
    else:
        ordem, triar_no_laco = candidatos, triar
    sem_teto_proprio: list[T] = []
    adiados = 0
    try:
        for c in ordem:
            if _parou(inicio, andamento, vagas):
                return False
            if not triar_no_laco(c):
                continue
            pasta = pasta_de(c)
            if not vagas.tem_vaga(pasta):
                url, titulo = rotulo(c)
                motivo = vagas.motivo_do_adiamento(pasta)
                logger.info("Item adiado (%s, pasta %r): %r ↳ %s", motivo, pasta or "(sem pasta)", titulo, url)
                _anotar(registro, "adiado", url, titulo, pasta, motivo)
                adiados += 1
                if pasta not in vagas.tetos:
                    sem_teto_proprio.append(c)
                continue
            if not processar(c):
                return True
    finally:
        if adiados:
            _anotar(registro, "gravar")
    if sem_teto_proprio:
        logger.info("2ª volta: %d item(ns) sem teto próprio (auto, sem pasta ou fora do MAX_POR_PASTA)",
                    len(sem_teto_proprio))
    for c in sem_teto_proprio:
        if _parou(inicio, andamento, vagas):
            break
        if not processar(c):
            return True
    return False


def _processar_artigo(art, lote: _Lote, registro) -> bool:
    """Com o agrupamento desligado: extrai o artigo, aplica o filtro na URL resolvida e o texto mínimo, gera e entrega.
    Devolve False quando as falhas de entrega seguidas obrigam a abortar a execução.

    O `seen` é conferido de novo aqui, pela URL do feed e pela resolvida (com a canônica de cada uma): o item adiado
    para a 2ª volta, ou triado antes de qualquer entrega (com a classificação ligada), não passa outra vez pela
    triagem, e a mesma matéria pode ter sido entregue pelo outro link nesse meio-tempo."""
    if _ja_visto(lote.seen, art.url):
        logger.info("Item já entregue nesta execução por outro link: %r ↳ %s", art.title, art.url)
        return True
    try:
        extracao = extrair(art.url, fallback=art.summary)
    except Exception:
        logger.exception("Item pulado: %r ↳ %s", art.title, art.url)
        return True
    if extracao.url_resolvida != art.url and (motivo := filtro.pela_url(extracao.url_resolvida)):
        logger.info("Item filtrado (%s, depois da extração): %r ↳ %s", motivo, art.title, extracao.url_resolvida)
        _anotar(registro, "filtrado", art.url, art.title, motivo, True, extracao.url_resolvida)
        return True
    if len(extracao.texto) < settings.min_texto_chars:
        logger.info(
            "Item descartado (texto insuficiente: %d caracteres, mínimo %d): %r",
            len(extracao.texto), settings.min_texto_chars, art.title,
        )
        return True
    # A mesma matéria já entregue pelo outro link (Google Notícias e feed direto), nesta execução ou numa anterior.
    resolvida = extracao.url_resolvida or art.url
    if resolvida != art.url and _ja_visto(lote.seen, resolvida):
        logger.info("Item já visto pela URL canônica do veículo: %r ↳ %s (%s)", art.title, art.url, resolvida)
        _anotar(registro, "filtrado", art.url, art.title, "já entregue: a URL canônica do veículo já está vista", True, resolvida)
        return True
    return lote.gerar_e_entregar(_item_do_artigo(art, extracao))


def _vagas_do_dia(seen: SeenStore, registro) -> _Vagas:
    """As vagas desta execução: os tetos de `settings`, descontado o que as execuções de hoje já entregaram. O log diz
    quantas vagas cada pasta tinha no começo, e o registro guarda o mesmo."""
    vagas = _Vagas(settings.tetos_por_pasta, settings.max_news_dia, seen.entregues_por_pasta())
    resumo = vagas.resumo()
    _anotar(registro, "vagas", resumo)
    if vagas.tetos:
        logger.info("Vagas no começo (dia %s): %s; entregues hoje: %d (teto do dia: %s; MAX_NEWS=%d por execução)",
                    dia_em_brasilia(), ", ".join(f"{p} {v['vagas']} de {v['teto']}" for p, v in resumo["pastas"].items()),
                    vagas.total_hoje, vagas.max_dia or "sem teto", settings.max_news)
    elif vagas.max_dia:
        logger.info("Vagas no começo (dia %s): sem tetos por pasta; %d entregue(s) de %d no dia", dia_em_brasilia(),
                    vagas.total_hoje, vagas.max_dia)
    return vagas


def _executar(sem_audio: bool, andamento: _Andamento):
    inicio = time.monotonic()
    Path(settings.audio_dir).mkdir(parents=True, exist_ok=True)
    seen = SeenStore(settings.db_path)
    logger.info("=== TechDigest iniciando ===")
    registro = _abrir_registro()
    abortada = False

    try:
        # As travas da máquina (ai/maquina.py): a GPU antes de carregar o modelo, ainda antes da coleta,
        # e, a cada chamada, memória, temperatura e o Ollama. Uma trava que dispara levanta
        # ExecucaoInterrompida, que herda de SystemExit: nenhum except Exception abaixo a pega.
        provider = ProviderVigiado(get_provider(settings), log_ollama=settings.ollama_log)
        provider.conferir_antes_de_carregar()
        vagas = _vagas_do_dia(seen, registro)
        lote = _Lote(seen, registro, Summarizer(provider=provider), sem_audio, andamento, vagas)

        if vagas.dia_cheio():
            # Nada a coletar: sem isso a execução baixaria os feeds, extrairia e agruparia para não entregar nada.
            logger.info("Teto do dia (MAX_NEWS_DIA=%d) já atingido: %d entregue(s) hoje. A execução não coleta nada.",
                        vagas.max_dia, vagas.total_hoje)
        elif settings.agrupamento_ativo:
            # A pauta chega pronta (classificada quando ativa, extraída, filtrada e agrupada): as vagas só decidem a ordem.
            abortada = _percorrer(
                _pautas_da_execucao(_coletar(registro), seen, registro, provider, vagas), vagas, inicio, andamento, registro,
                pasta_de=lambda item: item.pasta, triar=lambda item: True,
                processar=lambda item: _gerar_se_nao_noticiado(item, lote, seen, provider, registro),
                rotulo=lambda item: (item.url, item.titulo))
        elif settings.classificacao_ativa:
            # Com a classificação ativa: triagem + camadas 2 e 3 antes da extração e do `_percorrer`.
            novos = _classificar_novos(_triar_novos(_coletar(registro), seen, registro), seen, vagas, provider, registro)
            abortada = _percorrer(
                novos, vagas, inicio, andamento, registro,
                pasta_de=lambda art: art.pasta, triar=lambda art: True,
                processar=lambda art: _processar_artigo(art, lote, registro),
                rotulo=lambda art: (art.url, art.title))
        else:
            tentadas: set[str] = set()  # URLs já tentadas nesta execução (não repete o mesmo item)

            def triar(art) -> bool:
                if art.url in tentadas or _ja_visto(seen, art.url):
                    return False
                tentadas.add(art.url)
                if seen.reprovacoes(art.url) >= settings.max_reprovacoes:
                    logger.debug("Item já abandonado (reprovado pelo QA em %d execuções): %s", settings.max_reprovacoes, art.url)
                    return False
                # O filtro de esporte, ofertas e sites de partido (processing/filtro.py): antes da extração, pelo link do
                # feed e pela categoria; depois dela, pela URL resolvida (o link do Google Notícias não mostra o site).
                if motivo := filtro.motivo_do_filtro(art.url, art.categorias):
                    logger.info("Item filtrado (%s): %r ↳ %s", motivo, art.title, art.url)
                    _anotar(registro, "filtrado", art.url, art.title, motivo, False)
                    return False
                return True

            # A pasta cheia adia o artigo ANTES da extração (`_percorrer`): a matéria não é baixada à toa.
            abortada = _percorrer(
                _coletar(registro), vagas, inicio, andamento, registro,
                pasta_de=lambda art: art.pasta, triar=triar, processar=lambda art: _processar_artigo(art, lote, registro),
                rotulo=lambda art: (art.url, art.title))
    except ExecucaoInterrompida as e:
        logger.error("Execução interrompida: %s (%d notícia(s) entregue(s) antes; o que não foi entregue "
                     "fica para a próxima execução).", e, andamento.entregues)
        raise

    minutos = (time.monotonic() - inicio) / 60
    if abortada:
        raise FalhasDeEntregaSeguidas(
            f"Execução encerrada por falhas de entrega seguidas ({andamento.entregues} entregue(s) antes)."
        )
    if andamento.entregues:
        try:
            deliver_footer(andamento.entregues, andamento.por_pasta)
        except Exception:
            logger.warning("Não foi possível enviar o fechamento do digest.", exc_info=True)
        logger.info("Execução concluída: %d notícia(s) entregue(s) em %.0f min.", andamento.entregues, minutos)
    else:
        logger.warning("Nenhuma notícia entregue nesta execução (%.0f min).", minutos)


if __name__ == "__main__":
    run()
