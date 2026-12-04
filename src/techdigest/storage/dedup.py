from collections.abc import Iterable
import datetime
import sqlite3, hashlib
from zoneinfo import ZoneInfo

import logging
logger = logging.getLogger("techdigest.storage.dedup")

FUSO = ZoneInfo("America/Sao_Paulo")   # o dia das entregas é o de Brasília; o CURRENT_TIMESTAMP do SQLite é UTC
CHARS_DO_TEXTO_ENTREGUE = 1500         # quanto do texto do principal a tabela `entregues` guarda (a E4 compara com ele)


def dia_em_brasilia(agora: datetime.datetime | None = None) -> str:
    """O dia `AAAA-MM-DD` de um instante no fuso de Brasília. Sem `agora`, o de agora; um `agora` sem fuso vale como UTC."""
    if agora is None:
        agora = datetime.datetime.now(datetime.timezone.utc)
    elif agora.tzinfo is None:
        agora = agora.replace(tzinfo=datetime.timezone.utc)
    return agora.astimezone(FUSO).strftime("%Y-%m-%d")


def _hash(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()


class SeenStore:
    """O que já foi entregue (`seen`) e quantas execuções reprovaram cada item no QA (`reprovacoes`).

    `seen` só tem o que foi entregue. As reprovações ficam numa tabela à parte, criada aqui se não existir (decisão do
    dono de 16/10/2026: a mudança no banco é aditiva, e a `master` antiga continua lendo e escrevendo `seen` como antes,
    sem saber da tabela nova). O item que chega a MAX_REPROVACOES não é mais tentado, e continua fora de `seen`.
    """

    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS seen "
            "(hash TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS reprovacoes "
            "(hash TEXT PRIMARY KEY, vezes INTEGER NOT NULL, primeira_em TEXT DEFAULT CURRENT_TIMESTAMP, "
            "ultima_em TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        # O que cada execução entregou, para o teto por pasta e por dia (e, na E4, o "já noticiado"). Também aditiva.
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS entregues "
            "(id INTEGER PRIMARY KEY AUTOINCREMENT, url TEXT NOT NULL, titulo TEXT NOT NULL, texto_inicio TEXT NOT NULL, "
            "pasta TEXT NOT NULL, dia TEXT NOT NULL, entregue_em TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS entregues_por_dia ON entregues (dia)")
        # Classificação dos itens de feeds `auto` (frente 12, E3b): evita mandar de novo ao modelo na execução seguinte.
        # Também aditiva: a master antiga a ignora.
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS classificacoes "
            "(hash TEXT PRIMARY KEY, pasta TEXT NOT NULL, uf TEXT NOT NULL, camada TEXT NOT NULL, "
            "motivo TEXT NOT NULL, classificado_em TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self.conn.commit()

    def is_new(self, url: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM seen WHERE hash = ?", (_hash(url),)).fetchone()
        return row is None

    def mark_seen(self, url: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO seen (hash) VALUES (?)", (_hash(url),))
        self.conn.commit()

    def marcar_vistos(self, urls, entregue: dict | None = None, agora: datetime.datetime | None = None) -> None:
        """Marca vários links como entregues numa transação só: a pauta inteira (os artigos gerados, as duplicatas e os
        excedentes) entra junta, ou nada entra.

        `entregue`, se vier, é o registro do episódio entregue (`url`, `titulo`, `texto`, `pasta`; só `url` e `titulo` são
        obrigatórios) e vai para a tabela `entregues` NA MESMA transação: ou o episódio conta nos dois lugares, ou em
        nenhum. O texto fica cortado nos primeiros CHARS_DO_TEXTO_ENTREGUE caracteres. O dia é o de Brasília de `agora`
        (sem ele, o de agora; o argumento existe para os testes). Sem `entregue`, só o `seen`, como sempre.
        """
        with self.conn:
            self.conn.executemany("INSERT OR IGNORE INTO seen (hash) VALUES (?)", [(_hash(url),) for url in dict.fromkeys(urls)])
            if entregue is not None:
                self.conn.execute(
                    "INSERT INTO entregues (url, titulo, texto_inicio, pasta, dia) VALUES (?, ?, ?, ?, ?)",
                    (entregue["url"], entregue["titulo"], (entregue.get("texto") or "")[:CHARS_DO_TEXTO_ENTREGUE],
                     entregue.get("pasta") or "", dia_em_brasilia(agora)))

    def entregues_por_pasta(self, dia: str | None = None, agora: datetime.datetime | None = None) -> dict[str, int]:
        """Quantos episódios foram entregues em cada pasta num dia (`AAAA-MM-DD`, de Brasília), somando as execuções.

        Sem `dia`, o dia de `agora` (sem ele, o de hoje em Brasília). Um episódio sem pasta conta na chave "".
        """
        dia = dia or dia_em_brasilia(agora)
        linhas = self.conn.execute("SELECT pasta, COUNT(*) FROM entregues WHERE dia = ? GROUP BY pasta", (dia,)).fetchall()
        return {pasta: n for pasta, n in linhas}

    def entregues_recentes(self, dias: int, agora: datetime.datetime | None = None) -> list[dict]:
        """Os episódios entregues nos últimos `dias` dias, contando o de hoje em Brasília (`dias=3`: hoje e os dois
        anteriores), do mais antigo para o mais novo. É o que o "já noticiado" (frente 12, E4) compara com os artigos novos.

        Cada um traz `url`, `titulo`, `texto_inicio`, `pasta`, `dia` e `entregue_em` (UTC, como o SQLite grava). Com
        `dias` menor que 1 a lista é vazia.
        """
        if dias < 1:
            return []
        if agora is None:
            agora = datetime.datetime.now(datetime.timezone.utc)
        elif agora.tzinfo is None:
            agora = agora.replace(tzinfo=datetime.timezone.utc)
        primeiro = dia_em_brasilia(agora.astimezone(FUSO) - datetime.timedelta(days=dias - 1))
        linhas = self.conn.execute(
            "SELECT url, titulo, texto_inicio, pasta, dia, entregue_em FROM entregues WHERE dia >= ? ORDER BY id",
            (primeiro,)).fetchall()
        return [{"url": u, "titulo": t, "texto_inicio": x, "pasta": p, "dia": d, "entregue_em": e}
                for u, t, x, p, d, e in linhas]

    def reprovacoes(self, url: str) -> int:
        """Em quantas execuções o QA reprovou o item (0 se nunca)."""
        row = self.conn.execute("SELECT vezes FROM reprovacoes WHERE hash = ?", (_hash(url),)).fetchone()
        return row[0] if row else 0

    def registrar_reprovacao(self, url: str) -> int:
        """Conta mais uma execução em que o QA reprovou o item e devolve o total."""
        self.conn.execute(
            "INSERT INTO reprovacoes (hash, vezes) VALUES (?, 1) "
            "ON CONFLICT(hash) DO UPDATE SET vezes = vezes + 1, ultima_em = CURRENT_TIMESTAMP",
            (_hash(url),),
        )
        self.conn.commit()
        return self.reprovacoes(url)

    def classificacao(self, url: str) -> dict[str, str] | None:
        """A classificação gravada para a URL (`pasta`, `uf`, `camada`, `motivo`, `data`), ou None se não existe."""
        row = self.conn.execute(
            "SELECT pasta, uf, camada, motivo, classificado_em FROM classificacoes WHERE hash = ?",
            (_hash(url),),
        ).fetchone()
        if row is None:
            return None
        return {"pasta": row[0], "uf": row[1], "camada": row[2], "motivo": row[3], "data": row[4]}

    def registrar_classificacao(self, url: str, pasta: str, uf: str, camada: str, motivo: str) -> None:
        """Grava (ou atualiza) a classificação de uma URL na tabela `classificacoes`."""
        self.conn.execute(
            "INSERT INTO classificacoes (hash, pasta, uf, camada, motivo) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(hash) DO UPDATE SET pasta = excluded.pasta, uf = excluded.uf, "
            "camada = excluded.camada, motivo = excluded.motivo, classificado_em = CURRENT_TIMESTAMP",
            (_hash(url), pasta, uf, camada, motivo),
        )
        self.conn.commit()

    def registrar_classificacoes(self, itens: Iterable[tuple[str, str, str, str, str]]) -> None:
        """Grava várias classificações `(url, pasta, uf, camada, motivo)` numa transação só."""
        linhas = [(_hash(url), pasta, uf, camada, motivo) for url, pasta, uf, camada, motivo in itens]
        if not linhas:
            return
        with self.conn:
            self.conn.executemany(
                "INSERT INTO classificacoes (hash, pasta, uf, camada, motivo) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(hash) DO UPDATE SET pasta = excluded.pasta, uf = excluded.uf, "
                "camada = excluded.camada, motivo = excluded.motivo, classificado_em = CURRENT_TIMESTAMP",
                linhas,
            )
