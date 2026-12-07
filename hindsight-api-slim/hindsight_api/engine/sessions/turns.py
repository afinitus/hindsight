"""Where a session's turns live: one row per message, read by ``seq`` and searched by text.

``TurnStore`` is the seam another engine plugs into (an S3-native one is planned), like
``engine/memories/base.py`` for memories. ``PostgresTurnStore`` is the default: the
``session_turns`` table, laid out like the knowledge-bank passages (``kb_passages``): a few fixed
columns, the message body in ``data``, the searchable words in ``text`` and ``search_vector``
written for them on the configured text-search backend. The whole layout is in ``_row`` /
``_turn`` and ``_search_vector_sql`` below, so changing it stays one file.

Nothing is stored twice. A turn's content is in ``text`` when it is searchable, else in ``data``
(a tool output with ``index_tool_output`` off): a NULL ``text`` is in no index on any backend.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import TypeAdapter

from ..._text_search import session_turns_indexed_text, text_search_index_name
from ...config import get_config
from ...knowledge.store import idf_term_ctes
from ..db.ops_postgresql import pg_search_vector_expr
from ..db_utils import acquire_with_retry, as_connection
from ..schema import fq_table
from ..search.retrieval import tokenize_query
from ..sql import create_sql_dialect
from ..sql.postgresql import page_bm25_arm
from .models import SessionSearchHit, SessionTurn

_TURN = TypeAdapter(SessionTurn)
# Words around a hit, as Hatchery's sessions_search shows them (~32 tokens).
_SNIPPET_WORDS = 32
_SNIPPET_CHARS = 240
# The most matches native search ranks, newest first (see PostgresTurnStore.search).
RANK_POOL = 2000


@dataclass
class TurnSearch:
    query: str
    limit: int
    session_ids: list[str] | None = None
    start: datetime | None = None
    end: datetime | None = None
    role: Literal["user", "assistant"] | None = None


@dataclass
class TurnSearchResult:
    hits: list[SessionSearchHit]
    more: bool


class TurnStore(ABC):
    """A session's turns. Bank-scoped: every call names the bank."""

    @abstractmethod
    async def append(
        self, conn: Any, bank_id: str, session_id: str, turns: list[SessionTurn], *, index_tool_output: bool
    ) -> None:
        """Store new turns; their ``seq`` values are new in the session. ``conn`` is the caller's open
        transaction (the session row's lock), which a store in the same database joins so the turns and
        the session's ``last_seq`` commit together; a store elsewhere ignores it."""

    @abstractmethod
    async def read(
        self, bank_id: str, session_id: str, *, from_seq: int, to_seq: int | None, limit: int
    ) -> list[SessionTurn]:
        """Turns with ``from_seq <= seq <= to_seq``, in ``seq`` order, at most ``limit``."""

    @abstractmethod
    async def search(self, bank_id: str, search: TurnSearch) -> TurnSearchResult:
        """Turns whose text matches, best (BM25) first."""

    @abstractmethod
    async def delete_up_to(self, bank_id: str, session_id: str, seq: int) -> None: ...

    @abstractmethod
    async def delete_session(self, bank_id: str, session_id: str) -> None: ...

    @abstractmethod
    async def bank_deleted(self, bank_id: str) -> None:
        """The bank is gone: drop all its turns."""


def _search_vector_sql(text_sql: str) -> str | None:
    """What a turn's ``search_vector`` is written as on the configured backend, or None where nothing is
    written (pg_textsearch and pgroonga index ``text`` itself; pg_search's column is generated). The
    same 'simple' words as the knowledge passages (knowledge/store.py), over the capped text
    (``session_turns_indexed_text``: a long turn's first and last 4 KB).

    Stored, not an expression index: ranking then reads the vector instead of recomputing it for every
    match, which measured 45x slower at 1M turns."""
    config = get_config()
    capped = session_turns_indexed_text(text_sql)
    if config.text_search_extension == "native":
        return f"to_tsvector('simple', {capped})"
    return pg_search_vector_expr(
        config, text_col=f"({capped})", context_col=None, signals_col=None, native_inline=False
    )


@dataclass
class _TurnRow:
    text: str | None
    data: str


def _to_row(turn: SessionTurn, index_tool_output: bool) -> _TurnRow:
    """A turn as stored: its content in ``text`` when searchable, else in ``data``."""
    data = turn.model_dump(mode="json", exclude={"seq", "at", "role", "content"}, exclude_defaults=True)
    data["id"] = turn.id
    if turn.role == "tool" and not index_tool_output:
        data["content"] = turn.content
        return _TurnRow(text=None, data=json.dumps(data))
    return _TurnRow(text=turn.content, data=json.dumps(data))


def _from_row(conn: Any, r: Any) -> SessionTurn:
    data = conn.parse_json(r["data"]) or {}
    content = r["text"] if r["text"] is not None else data.pop("content", "")
    data.pop("content", None)
    return _TURN.validate_python(
        {**data, "seq": int(r["seq"]), "role": r["role"], "at": r["created_at"], "content": content}
    )


class PostgresTurnStore(TurnStore):
    def __init__(self, backend_getter: Any) -> None:
        self._backend = backend_getter

    async def append(
        self, conn: Any, bank_id: str, session_id: str, turns: list[SessionTurn], *, index_tool_output: bool
    ) -> None:
        if not turns:
            return
        columns = "bank_id, session_id, seq, role, created_at, text, data"
        values = "$1, $2, $3, $4, $5, $6, $7::jsonb"
        # Oracle has no search_vector: its Oracle Text index reads ``text`` itself.
        # Typed: the capped-text expression names the bind three times, and octet_length is overloaded.
        vector = None if conn.backend_type == "oracle" else _search_vector_sql("$6::text")
        if vector:
            columns += ", search_vector"
            values += f", {vector}"
        rows = []
        for t in turns:
            row = _to_row(t, index_tool_output)
            rows.append((bank_id, session_id, t.seq, t.role, t.at, row.text, row.data))
        await conn.executemany(f"INSERT INTO {fq_table('session_turns')} ({columns}) VALUES ({values})", rows)

    async def read(
        self, bank_id: str, session_id: str, *, from_seq: int, to_seq: int | None, limit: int
    ) -> list[SessionTurn]:
        backend = await self._backend()
        args: list[Any] = [bank_id, session_id, from_seq]
        upper = ""
        if to_seq is not None:
            args.append(to_seq)
            upper = f" AND seq <= ${len(args)}"
        args.append(limit)
        async with acquire_with_retry(backend) as conn:
            rows = await conn.fetch(
                f"""
                SELECT seq, role, created_at, text, data FROM {fq_table("session_turns")}
                WHERE bank_id = $1 AND session_id = $2 AND seq >= $3{upper}
                ORDER BY seq LIMIT ${len(args)}
                """,
                *args,
            )
            return [_from_row(conn, r) for r in rows]

    async def search(self, bank_id: str, search: TurnSearch) -> TurnSearchResult:
        tokens = tokenize_query(search.query)
        if not tokens:
            return TurnSearchResult(hits=[], more=False)
        config = get_config()
        backend = await self._backend()
        async with acquire_with_retry(backend) as conn:
            backend_type = conn.backend_type
            dialect = create_sql_dialect(backend_type)
            args: list[Any] = [bank_id]
            ctes: list[str] = []
            if backend_type != "oracle" and config.text_search_extension == "native":
                # Native ranks by BM25's IDF, as the knowledge passages do (knowledge/store.py,
                # idf_term_ctes): each matching word counts by its rarity in the bank, and a word much
                # commoner than the query's rarest is left out. ts_rank_cd alone has no IDF: on a live
                # bank (312k turns) "sankey labels" ranked turns holding only "labels" first, and the
                # ones about sankey never surfaced. ts_rank_cd only breaks ties. N is the bank's turns
                # by the sessions' last seq: a count of the turns themselves grows with the bank.
                args.append(search.query)
                ctes = idf_term_ctes(
                    table=fq_table("session_turns"),
                    bank_param="$1",
                    query_param=f"${len(args)}",
                    n_sql=f"SELECT coalesce(sum(last_seq), 0)::float8 FROM {fq_table('sessions')} WHERE bank_id = $1",
                )
                order_by = (
                    "(SELECT coalesce(sum(w.idf), 0) FROM terms w "
                    "WHERE t.search_vector @@ to_tsquery('simple', quote_literal(w.w))) DESC, "
                    "ts_rank_cd(t.search_vector, (SELECT q FROM tq)) DESC, t.created_at DESC, t.session_id, t.seq DESC"
                )
                # No word rare enough leaves tq.q NULL, and `@@ NULL` matches nothing.
                match_filter = "AND t.search_vector @@ (SELECT q FROM tq)"
            else:
                args.append(
                    dialect.prepare_bm25_text(
                        tokens,
                        search.query,
                        text_search_extension=config.text_search_extension,
                        max_query_terms=config.bm25_max_query_terms,
                    )
                )
                bm25 = page_bm25_arm(
                    config.text_search_extension,
                    table_alias="t",
                    text_param=f"${len(args)}",
                    pg_search_function_schema=config.text_search_extension_pg_search_function_schema,
                    pg_search_tokenizer=config.text_search_extension_pg_search_tokenizer,
                    max_query_terms=config.bm25_max_query_terms,
                    backend_type=backend_type,
                    table="session_turns",
                    index_name=fq_table(text_search_index_name("session_turns")),
                )
                order_by, match_filter = bm25.order_by, bm25.match_filter
            where = ""
            if search.session_ids:
                args.append(search.session_ids)
                where += f" AND t.session_id = ANY(${len(args)}::text[])"
            if search.start is not None:
                args.append(search.start)
                where += f" AND t.created_at >= ${len(args)}"
            if search.end is not None:
                args.append(search.end)
                where += f" AND t.created_at < ${len(args)}"
            if search.role is not None:
                args.append(search.role)
                where += f" AND t.role = ${len(args)}"
            if backend_type == "oracle":
                snippet = f"DBMS_LOB.SUBSTR(t.text, {_SNIPPET_CHARS}, 1)"
            else:
                # Whatever the backend matched with, the snippet is cut around the query's plain words, from
                # the indexed (capped) text: the words a hit can come from, and cutting from the whole
                # text cost +170 ms p50 on long tool outputs.
                args.append(" | ".join(tokens))
                snippet = (
                    f"ts_headline('simple', {session_turns_indexed_text('t.text')}, to_tsquery('simple', ${len(args)}), "
                    f'\'MaxWords={_SNIPPET_WORDS}, MinWords={_SNIPPET_WORDS // 2}, StartSel="", StopSel=""\')'
                )
            args.append(search.limit + 1)
            # Two steps: the page's keys, best first, then the snippet for those rows only. ts_headline
            # in the ranking query ran on every match before the LIMIT. The score is the rank, not the
            # raw one: each backend's BM25 has its own scale (an IDF sum, a negated distance,
            # paradedb.score), as in the page search.
            source = f"{fq_table('session_turns')} t WHERE t.bank_id = $1{where} {match_filter}"
            if ctes:
                # Native: rank only the newest RANK_POOL matches. Ranking reads each match's stored
                # tsvector from TOAST: a common word matched ~190k of a bank's 850k turns, and ranking
                # them all took 15-19 s; ranking a pool of 2,000 took 29 ms warm, 280 ms cold. The pool
                # reads only heap columns (no search_vector), newest first: GIN hands matches back in
                # storage order, oldest first, and a cut there would miss the recent turns. Filters
                # stay fast as they drop rows before ranking. The other backends rank in their own
                # BM25 index, with the LIMIT, and need no pool.
                ctes.append(
                    f"""pool AS (
                        SELECT t.session_id, t.seq FROM {source}
                        ORDER BY t.created_at DESC LIMIT {RANK_POOL})"""
                )
                source = (
                    f"pool p JOIN {fq_table('session_turns')} t "
                    "ON t.bank_id = $1 AND t.session_id = p.session_id AND t.seq = p.seq"
                )
            ctes.append(
                f"""page AS (
                    SELECT t.session_id, t.seq, ROW_NUMBER() OVER (ORDER BY {order_by}) AS rnk
                    FROM {source}
                    ORDER BY {order_by}
                    LIMIT ${len(args)})"""
            )
            rows = await conn.fetch(
                f"""
                WITH {", ".join(ctes)}
                SELECT t.session_id, t.seq, t.role, t.created_at, {snippet} AS snippet, 1.0 / (60 + p.rnk) AS score
                FROM page p
                JOIN {fq_table("session_turns")} t ON t.bank_id = $1 AND t.session_id = p.session_id AND t.seq = p.seq
                ORDER BY p.rnk
                """,
                *args,
            )
        hits = [
            SessionSearchHit(
                session_id=r["session_id"],
                seq=int(r["seq"]),
                role=r["role"],
                at=r["created_at"],
                snippet=(r["snippet"] or "").strip(),
                score=round(float(r["score"]), 6),
            )
            for r in rows
        ]
        return TurnSearchResult(hits=hits[: search.limit], more=len(hits) > search.limit)

    async def delete_up_to(self, bank_id: str, session_id: str, seq: int) -> None:
        backend = await self._backend()
        async with acquire_with_retry(backend) as conn:
            await conn.execute(
                f"DELETE FROM {fq_table('session_turns')} WHERE bank_id = $1 AND session_id = $2 AND seq <= $3",
                bank_id,
                session_id,
                seq,
            )

    async def delete_session(self, bank_id: str, session_id: str) -> None:
        backend = await self._backend()
        async with acquire_with_retry(backend) as conn:
            await conn.execute(
                f"DELETE FROM {fq_table('session_turns')} WHERE bank_id = $1 AND session_id = $2", bank_id, session_id
            )

    async def bank_deleted(self, bank_id: str) -> None:
        # Nothing to do: session_turns references banks ON DELETE CASCADE.
        return None


async def index_restored_turns(conn_or_backend: Any, bank_id: str) -> None:
    """Write ``search_vector`` for turns a bank import inserted straight into ``session_turns``: an
    archive carries none (it is the source backend's), and the target writes its own."""
    vector = _search_vector_sql("text")
    if not vector:
        return
    async with as_connection(conn_or_backend) as conn:
        if conn.backend_type == "oracle":
            return
        await conn.execute(
            f"UPDATE {fq_table('session_turns')} SET search_vector = {vector} "
            "WHERE bank_id = $1 AND text IS NOT NULL AND search_vector IS NULL",
            bank_id,
        )
