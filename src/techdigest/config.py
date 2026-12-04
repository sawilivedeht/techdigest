import logging
import os
import re
from dataclasses import dataclass
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger("techdigest.config")

BASE_DIR = Path(__file__).resolve().parents[2]
# Fora das pastas do projeto, para a pasta principal e a worktree verem o mesmo arquivo: é o %S/techdigest
# das units de usuário (deploy/systemd), onde a unit do Ollama grava a saída do servidor.
PASTA_DE_ESTADO = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "techdigest"

# A lista de feeds, versionada (frente 6 das melhorias, 09/11/2026). A ordem é a da intercalação do boletim duplo
# (collectors/rss.py). O RSS_FEEDS, se definido, vale no lugar dela (ver Settings.feeds).
CAMINHO_DOS_FEEDS = BASE_DIR / "config" / "feeds.txt"


PASTAS = ("tecnologia-nacional", "tecnologia-mundial", "tecnologia-chinesa", "politica-nacional", "politica-regional",
          "politica-mundial", "politica-chinesa", "esports", "auto")
UFS = ("AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ",
       "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO")
# Os tetos por pasta de um dia (frente 12, seção D): o padrão de MAX_POR_PASTA. Desde 04/12/2026, 20 em cada pasta, a
# pedido do dono ("cada pasta deverá conter 20 ou 15 notícias, caso possível; esse valor não se trata do total"); antes,
# 40 no total (8/8/6/4/4/4/3/3), da discussão entre os agentes. A pasta com pouca oferta entrega o que tiver.
MAX_POR_PASTA_PADRAO = ("tecnologia-nacional=20,politica-nacional=20,politica-regional=20,tecnologia-mundial=20,"
                        "politica-mundial=20,esports=20,tecnologia-chinesa=20,politica-chinesa=20")
_COLUNAS = ("pasta", "região", "nome", "idioma", "url")


@dataclass(frozen=True)
class Feed:
    """Um feed da coleta: a URL e os metadados do `config/feeds.txt` (vazios na linha só com a URL e no RSS_FEEDS)."""
    url: str
    pasta: str = ""      # a categoria editorial (uma de PASTAS), ou "auto" para um feed misto
    regiao: str = ""     # a sigla da UF dos feeds regionais (uma de UFS)
    nome: str = ""       # o nome com que o episódio cita o veículo; vazio no Google Notícias, onde manda o <source>
    idioma: str = ""     # o idioma esperado do texto ("pt-BR", "pt-PT"...); livre


def ler_feeds_com_dados(caminho: str | Path | None = None) -> tuple[Feed, ...]:
    """Os feeds do arquivo, na ordem em que estão, cada URL como está escrita (maiúsculas e codificação mantidas).

    Uma linha é só a URL, ou `pasta | região | nome | idioma | url` (5 colunas separadas por "|", cada uma sem os espaços
    das pontas; as quatro primeiras podem ficar vazias). Linha vazia e linha que começa com "#" ficam de fora; não há
    comentário depois da URL, porque "#" numa URL é o fragmento. Levantam ValueError, com o arquivo e o número da linha:
    uma linha que não é uma URL http(s) com host e sem espaço, um número de colunas diferente de 5, uma pasta fora de
    PASTAS, uma região que não é a sigla de uma UF em maiúsculas, uma URL repetida (o texto exato) e um arquivo sem
    nenhuma URL: um erro de digitação na lista não pode tirar um feed da coleta calado. `caminho` None é o
    CAMINHO_DOS_FEEDS lido na hora da chamada, não na definição da função, para os testes poderem trocá-lo.
    """
    caminho = CAMINHO_DOS_FEEDS if caminho is None else caminho
    if not Path(caminho).exists():
        raise FileNotFoundError(f"{caminho} não existe: copie o config/feeds.example.txt para config/feeds.txt e escolha "
                                "os feeds (ou defina o RSS_FEEDS no ambiente ou no .env)")
    feeds: dict[str, Feed] = {}
    linha_de: dict[str, int] = {}
    for numero, linha in enumerate(Path(caminho).read_text(encoding="utf-8").splitlines(), 1):
        linha = linha.strip()
        if not linha or linha.startswith("#"):
            continue
        if "|" not in linha or re.fullmatch(r"https?://\S+", linha):    # só a URL (que pode ter "|" na consulta)
            colunas = ["", "", "", "", linha]
        else:
            colunas = [c.strip() for c in linha.split("|")]
            if len(colunas) != len(_COLUNAS):
                raise ValueError(f"{caminho}, linha {numero}: {len(colunas)} coluna(s), e a linha com colunas tem "
                                 f"{len(_COLUNAS)} ({' | '.join(_COLUNAS)}): {linha!r}")
        pasta, regiao, nome, idioma, url = colunas
        partes = urlsplit(url)
        if partes.scheme not in ("http", "https") or not partes.netloc or any(c.isspace() for c in url):
            raise ValueError(f"{caminho}, linha {numero}: {url!r} não é uma URL http(s) "
                             "(uma por linha, sem espaço e sem comentário depois dela)")
        if pasta and pasta not in PASTAS:
            raise ValueError(f"{caminho}, linha {numero}: pasta {pasta!r} fora da lista ({', '.join(PASTAS)})")
        if regiao and regiao not in UFS:
            raise ValueError(f"{caminho}, linha {numero}: região {regiao!r} não é a sigla de uma UF em maiúsculas")
        if url in linha_de:
            raise ValueError(f"{caminho}, linha {numero}: {url!r} repete a linha {linha_de[url]}")
        linha_de[url] = numero
        feeds[url] = Feed(url=url, pasta=pasta, regiao=regiao, nome=nome, idioma=idioma)
    if not feeds:
        raise ValueError(f"{caminho}: nenhuma URL (uma por linha; a linha que começa com # é comentário)")
    return tuple(feeds.values())


def ler_feeds(caminho: str | Path | None = None) -> tuple[str, ...]:
    """As URLs do arquivo de feeds, na ordem em que estão (as regras são as de `ler_feeds_com_dados`)."""
    return tuple(f.url for f in ler_feeds_com_dados(caminho))


def ler_max_por_pasta(texto: str) -> dict[str, int]:
    """O `MAX_POR_PASTA`, `pasta=n,pasta=n,...`, como dicionário, na ordem em que está escrito.

    A pasta tem de estar em PASTAS, menos "auto" (um feed misto não tem teto: ver `pipeline._Vagas`), e aparecer uma vez
    só; o `n` é um inteiro >= 0. Os espaços das pontas de cada parte não contam. O texto vazio (ou só com espaços) é
    `{}`: sem tetos por pasta. Qualquer outro erro levanta ValueError com o trecho errado.
    """
    if not texto.strip():
        return {}
    tetos: dict[str, int] = {}
    for trecho in texto.split(","):
        trecho = trecho.strip()
        pasta, igual, n = (parte.strip() for parte in trecho.partition("="))
        if not igual:
            raise ValueError(f"MAX_POR_PASTA: {trecho!r} não é pasta=n")
        if pasta not in PASTAS or pasta == "auto":
            validas = ", ".join(p for p in PASTAS if p != "auto")
            raise ValueError(f"MAX_POR_PASTA: pasta {pasta!r} (em {trecho!r}) fora da lista ({validas})")
        if not re.fullmatch(r"\d+", n):
            raise ValueError(f"MAX_POR_PASTA: {n!r} (em {trecho!r}) não é um inteiro >= 0")
        if pasta in tetos:
            raise ValueError(f"MAX_POR_PASTA: a pasta {pasta!r} aparece mais de uma vez (em {trecho!r})")
        tetos[pasta] = int(n)
    return tetos


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Logging
    log_level: str = "INFO"
    log_dir: str = str(BASE_DIR / "data" / "logs")

    # LLM
    llm_provider: str = "ollama"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "gemma4:26b"
    ollama_num_ctx: int = 8192
    ollama_num_predict: int = 4096
    ollama_temperature: float = 0.5
    ollama_keep_alive: str = "30m"
    ollama_think: str = ""             # "" = padrão do modelo | "true"/"false" liga/desliga o raciocínio (thinking)
    ollama_log: str = str(PASTA_DE_ESTADO / "ollama_serve.log")   # a saída do `ollama serve` da unit ollama.service, onde
                                       # as conferências da GPU (ai/gpu.py) leem a placa e a carga do modelo
    tokens_fixos: str = str(PASTA_DE_ESTADO / "tokens_fixos.json")   # a parte fixa de cada prompt em tokens exatos,
                                       # pelo hash do modelo e do prompt (ai/janela.py)
    openai_model: str = ""
    openai_api_key: str = ""
    openai_base_url: str = ""          #ex.: https://api.groq.com/openai/v1
    openai_reasoning_effort: str = ""  #ex.: "low"/"medium"/"high" p/ modelos reasoning
    llm_max_tokens: int = 153600
    llm_max_prompt_chars: int = 4096
    llm_reserva_saida: int = 3000      # tokens da janela guardados para a resposta no orçamento da entrada (vale o menor entre isto e OLLAMA_NUM_PREDICT)


    #Telegram
    delivery_channel: str = "telegram"
    telegram_token: str = ""
    telegram_chat_id: str = ""
    telegram_tentativas_audio: int = 3     # tentativas de upload do áudio em falha de rede (o texto não é reenviado)
    telegram_pausa_s: int = 10             # pausa entre as tentativas
    telegram_forcar_ipv4: bool = True      # a rota IPv6 até o Telegram trava neste host (3 MB: ~2 s via IPv4, 15-120 s via IPv6)
    arquivo_dir: str = str(BASE_DIR / "data" / "entregas")   # DELIVERY_CHANNEL=arquivo, o canal da simulação: onde
                                       # ficam as entregas (techdigest --simular aponta para <pasta>/entregas)

    # SMTP / e-mail
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    email_user: str = ""
    email_password: str = ""
    email_to: str = ""

    # Pipeline
    # Com a execução única do dia (o timer da 01:00), o teto de uma execução e o do dia são a soma dos tetos por pasta.
    max_news: int = 160                # o teto de entregas de UMA execução
    max_news_dia: int = 160            # o teto de entregas do dia (fuso de Brasília), somando as execuções; 0 = sem teto do dia
    max_por_pasta: str = MAX_POR_PASTA_PADRAO   # `pasta=n,...`: o teto de entregas de cada pasta no dia; vazio = sem tetos por pasta
    min_texto_chars: int = 1200        # abaixo disso o item é descartado (não gera episódio a partir de manchete/snippet)
    feed_timeout_s: int = 30           # timeout de download de cada feed RSS (evita travar a execução)
    feed_tentativas: int = 4           # tentativas por feed (1 = uma só); só erro de rede, tempo esgotado e 408/429/5xx repetem
    feed_espera_s: int = 20            # espera antes da 1ª nova tentativa dos feeds que falharam; dobra a cada rodada (20, 40, 80)
    max_por_feed: int = 15             # entradas lidas por feed
    max_por_feed_auto: int = 10        # entradas lidas por feed `auto` (no lugar do MAX_POR_FEED, mesmo com a classificação desligada)
    max_idade_dias: int = 7            # só notícias publicadas há no máximo N dias (data do feed); 0 = sem limite
    gnews_resolver: bool = True        # resolve links do Google Notícias para a URL do veículo (False = desliga)
    # Uns 2,3 min por episódio na execução real de 04/12 (com as reprovações do QA): os 160 cabem em umas 6 a 7 h.
    max_runtime_min: int = 420         # não inicia novos itens depois desse tempo (0 = sem limite); o systemd mata em 8h
    max_falhas_entrega: int = 3        # falhas de entrega SEGUIDAS que encerram a execução (canal fora do ar)
    max_reprovacoes: int = 2           # execuções em que o QA reprovou o item até ele ser abandonado (só QAReprovado conta)
    execucoes_dir: str = str(BASE_DIR / "data" / "execucoes")   # o registro de cada execução (registro.py): os textos usados
                                       # e os episódios, no formato que checar_fidelidade.py e refazer_qa.py leem
    execucoes_dias: int = 30           # dias que o registro de uma execução fica guardado (0 = guarda todos)

    # Extração em lote (extractor.extrair_em_lote)
    extracao_workers: int = 6          # itens extraídos em paralelo
    extracao_workers_gnews: int = 2    # no máximo N resolvendo links do Google Notícias ao mesmo tempo (evita bloqueio)

    # Classificação dos feeds `auto` antes da extração (processing/classificacao.py, frente 12, E3b).
    # Desligada por padrão até a medida contra o gabarito regional.
    classificacao_ativa: bool = False
    classificacao_lote: int = 25       # máximo de itens por chamada ao modelo na camada 3
    classificacao_pensar: bool = False  # raciocínio do modelo na camada 3 (ligado, o Gemma esgota a saída num lote de 25)
    classificacao_max_saida: int = 2048  # tokens de saída por lote na camada 3 (prompt + saída cabem no OLLAMA_NUM_CTX)

    # "Já noticiado" (frente 12, E4): com o agrupamento ligado, cada artigo novo é comparado com os episódios entregues nos
    # últimos N dias (tabela `entregues`); o mesmo acontecimento sai da fila. Regra que rejeita: desligada até o gabarito.
    ja_noticiado_ativo: bool = False
    ja_noticiado_dias: int = 3         # dias de entregas comparados, contando hoje (em Brasília)
    # Score mínimo de um par novo × entregue para ir à etapa 3. Mais alto que o AGRUP_LIMIAR: na medida de 04/12/2026
    # (227 pares do gabarito, sem raciocínio), no 0,12 saíam 13 de 210 que deviam ficar; no 0,20, 1 (13 de 17 certos).
    ja_noticiado_limiar: float = 0.20

    # Agrupamento de notícias em pautas (processing/agrupamento.py). Desligado, o pipeline gera um episódio por artigo;
    # ligado, agrupa os candidatos da execução em pautas antes de gerar (decisões de 16, 17 e 25/10/2026). Os scripts de
    # diagnóstico usam os mesmos AGRUP_*
    agrupamento_ativo: bool = False
    agrup_chars_texto: int = 1500      # caracteres iniciais do texto extraído que entram no TF-IDF
    agrup_peso_titulo: float = 0.4     # score = peso × título + (1 − peso) × texto
    agrup_limiar: float = 0.12         # score mínimo da pauta provisória; quem confirma é o LLM. Era 0,18 desde 12/10/2026;
                                       # a frente 12 (04/12/2026) mediu nas 6 amostras com gabarito: no 0,18 só 25 de 39 pares
                                       # "mesmo acontecimento" chegavam juntos à etapa 3, no 0,12 chegam 36, e a etapa 3 acertou
                                       # 98 de 115 pares no 0,12, estável em 2 repetições
    agrup_limiar_duplicata: float = 0.95   # similaridade de texto a partir da qual é republicação, não outra fonte
    agrup_max_artigos: int = 3         # textos por pauta final (principal + 2 relacionados, o limite do _montar_entrada)
    agrup_max_provisoria: int = 6      # artigos por pauta provisória (etapas 1 e 2); o que a etapa 3 confirma além de
                                       # AGRUP_MAX_ARTIGOS fica em excedentes. Foi 3 até a condição do teto passar (25/10/2026)
    agrup_chars_etapa3: int = 900      # caracteres iniciais de cada texto que o LLM recebe para confirmar a pauta

    # Disputa na fonte única (decisão de 04/11/2026, 22h20, para o merge). Falso, a análise de lados de uma pauta de um
    # artigo só continua rodando e indo para o registro, mas o episódio usa o lado neutro, sem ressalvas, mesmo que o
    # LLM ache dois lados ou mais: o que a análise teria feito fica em `Analise.medida`. As pautas de várias fontes não
    # mudam. Verdadeiro, a disputa na fonte única vale como antes.
    disputa_fonte_unica: bool = False

    # QA editorial (regras 2, 3 e 6). Os padrões são os valores em vigor; ajuste no .env (QA_*)
    qa_min_por_personagem: int = 240
    qa_min_helena_com_debate: int = 180   # o mínimo de Helena em episódio com dois analistas ou mais
    qa_min_lado_fino: int = 120        # o mínimo do analista de um lado fino (atores em no máximo uma frase dos textos)
    qa_max_lado_fino: int = 200        # o teto que o prompt pede a ele: só diagnóstico, o QA não cobra
    qa_max_por_personagem: int = 650   # o teto do QA; os prompts pedem até 480, como margem (como as 8 a 9 frases
                                       # do resumo contra as 7 a 10 que o QA cobra). Era o valor do .env até a fase 4
    qa_min_total: int = 600
    qa_max_total: int = 1300
    qa_min_frases: int = 7
    qa_max_frases: int = 10
    db_path: str = str(BASE_DIR / "data" / "digest.db")
    audio_dir: str = str(BASE_DIR / "data" / "audio")

    # Os feeds ficam em config/feeds.txt. O RSS_FEEDS (separado por vírgula), definido no ambiente ou no .env, mesmo
    # vazio, vale no lugar do arquivo: o teste da simulação o põe vazio para nada ser coletado. O padrão nunca vira lista:
    # sem o RSS_FEEDS, quem manda é o arquivo
    rss_feeds: str = ""

    @field_validator("max_por_pasta")
    @classmethod
    def _conferir_max_por_pasta(cls, texto: str) -> str:
        ler_max_por_pasta(texto)    # só confere: um erro de digitação derruba a leitura da configuração
        return texto

    @property
    def tetos_por_pasta(self) -> dict[str, int]:
        """O `max_por_pasta` como dicionário (vazio quando o texto é vazio: sem tetos por pasta)."""
        return ler_max_por_pasta(self.max_por_pasta)

    @property
    def lista_de_feeds(self) -> list[Feed]:
        """Os feeds da coleta, com os metadados, na ordem da intercalação do boletim duplo.

        O RSS_FEEDS, se definido no ambiente ou no .env (mesmo vazio; o pydantic-settings o põe em `model_fields_set`),
        com um aviso no log quando o arquivo também existe; senão, `ler_feeds()`, que levanta erro com o arquivo ausente,
        sem URL ou com uma linha inválida. Lido a cada acesso, sem cache: a coleta lê uma vez por execução (collect_rss).
        """
        if "rss_feeds" in self.model_fields_set:
            if CAMINHO_DOS_FEEDS.exists():
                logger.warning("RSS_FEEDS definido no ambiente ou no .env: a coleta usa ele, não o %s", CAMINHO_DOS_FEEDS)
            return [Feed(url=f.strip()) for f in self.rss_feeds.split(",") if f.strip()]    # o RSS_FEEDS não tem colunas
        return list(ler_feeds_com_dados())

    @property
    def feeds(self) -> list[str]:
        """As URLs de `lista_de_feeds`, na mesma ordem."""
        return [f.url for f in self.lista_de_feeds]


settings = Settings()