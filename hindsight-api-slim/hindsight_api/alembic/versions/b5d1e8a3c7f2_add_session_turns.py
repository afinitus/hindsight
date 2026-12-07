"""Sessions keep their turns in a table: one row per message, searchable.

A session used to buffer only the lines its next save would write (what was said, one line per tool
call) in its own row, and dropped them once saved: the conversation could be read back only from the
document. Now every message the client sends is a row of ``session_turns``, numbered by ``seq`` in
the session, with tool outputs kept. A save reads the turns after ``sessions.saved_seq`` instead of a
buffer, so ``buffer`` goes; ``last_seq`` numbers the next turn.

The layout copies the knowledge-bank passages (``kb_passages``): a few fixed columns, the message
body in ``data``, and the searchable words in ``text`` with ``search_vector`` written for it. The
text-search reconcile (``migrations.ensure_text_search_extension``) moves ``search_vector`` and its
index to the configured backend at startup, as it does for the passages; this creates the native
shape: a stored ``tsvector`` of the first and last 4 KB of a long turn, with a GIN index over
``(bank_id, search_vector)`` (``_text_search.create_session_turns_native_index`` has the measurements).
Oracle gets an Oracle Text index over ``text`` instead.

No backfill: the lines a live session still buffers are not carried over.

Revision ID: b5d1e8a3c7f2
Revises: f3a9c2d7e4b1
Create Date: 2026-12-07
"""

from collections.abc import Sequence

from alembic import context, op

from hindsight_api._text_search import create_session_turns_native_index
from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "b5d1e8a3c7f2"
down_revision: str | Sequence[str] | None = "f3a9c2d7e4b1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _pg_schema_prefix() -> str:
    """Schema-qualifier for raw SQL on PG (multi-tenant search_path)."""
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _pg_upgrade() -> None:
    schema = _pg_schema_prefix()
    op.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema}session_turns (
            bank_id       TEXT NOT NULL,
            session_id    TEXT NOT NULL,
            seq           BIGINT NOT NULL,
            role          TEXT NOT NULL,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            text          TEXT,
            data          JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            search_vector tsvector,
            PRIMARY KEY (bank_id, session_id, seq),
            FOREIGN KEY (bank_id) REFERENCES {schema}banks(bank_id) ON DELETE CASCADE
        )
        """
    )
    # GIN over (bank_id, search_vector) with btree_gin when it can be installed, fastupdate off: the
    # numbers are on create_session_turns_native_index, which the text-search reconcile uses too.
    create_session_turns_native_index(op.get_bind(), schema)
    op.execute(f"ALTER TABLE {schema}sessions ADD COLUMN IF NOT EXISTS last_seq BIGINT NOT NULL DEFAULT 0")
    op.execute(f"ALTER TABLE {schema}sessions ADD COLUMN IF NOT EXISTS saved_seq BIGINT NOT NULL DEFAULT 0")
    op.execute(f"ALTER TABLE {schema}sessions DROP COLUMN IF EXISTS buffer")


def _pg_downgrade() -> None:
    schema = _pg_schema_prefix()
    op.execute(f"ALTER TABLE {schema}sessions ADD COLUMN IF NOT EXISTS buffer JSONB NOT NULL DEFAULT '[]'::jsonb")
    op.execute(f"ALTER TABLE {schema}sessions DROP COLUMN IF EXISTS saved_seq")
    op.execute(f"ALTER TABLE {schema}sessions DROP COLUMN IF EXISTS last_seq")
    op.execute(f"DROP TABLE IF EXISTS {schema}session_turns")


def _oracle_execute_ignoring(sql: str, *codes: int) -> None:
    """Run a DDL statement and swallow the given ORA- codes (already exists / already gone)."""
    checks = " OR ".join(f"SQLCODE = {c}" for c in codes)
    block = f"BEGIN EXECUTE IMMEDIATE :stmt; EXCEPTION WHEN OTHERS THEN IF {checks} THEN NULL; ELSE RAISE; END IF; END;"
    op.get_bind().exec_driver_sql(block, {"stmt": sql.strip()})


def _oracle_upgrade() -> None:
    # Same shape as PG, minus search_vector: Oracle Text indexes ``text`` itself (CONTAINS), as on
    # memory_units and mental_models. SYNC (ON COMMIT) keeps it current without a maintenance job.
    _oracle_execute_ignoring(
        """
        CREATE TABLE session_turns (
            bank_id    VARCHAR2(256) NOT NULL,
            session_id VARCHAR2(256) NOT NULL,
            seq        NUMBER(19) NOT NULL,
            role       VARCHAR2(32) NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT SYSTIMESTAMP NOT NULL,
            text       CLOB,
            data       CLOB DEFAULT '{}' NOT NULL CONSTRAINT session_turns_data_json CHECK (data IS JSON),
            CONSTRAINT pk_session_turns PRIMARY KEY (bank_id, session_id, seq),
            CONSTRAINT fk_session_turns_bank FOREIGN KEY (bank_id) REFERENCES banks(bank_id) ON DELETE CASCADE
        )
        """,
        -955,
    )
    _oracle_execute_ignoring(
        "CREATE INDEX idx_session_turns_text_search ON session_turns(text) "
        "INDEXTYPE IS CTXSYS.CONTEXT PARAMETERS ('SYNC (ON COMMIT)')",
        -955,
    )
    _oracle_execute_ignoring("ALTER TABLE sessions ADD (last_seq NUMBER(19) DEFAULT 0 NOT NULL)", -1430)
    _oracle_execute_ignoring("ALTER TABLE sessions ADD (saved_seq NUMBER(19) DEFAULT 0 NOT NULL)", -1430)
    _oracle_execute_ignoring("ALTER TABLE sessions DROP COLUMN buffer", -904)


def _oracle_downgrade() -> None:
    _oracle_execute_ignoring(
        "ALTER TABLE sessions ADD (buffer CLOB DEFAULT '[]' NOT NULL CONSTRAINT sessions_buffer_json CHECK (buffer IS JSON))",
        -1430,
    )
    _oracle_execute_ignoring("ALTER TABLE sessions DROP COLUMN saved_seq", -904)
    _oracle_execute_ignoring("ALTER TABLE sessions DROP COLUMN last_seq", -904)
    _oracle_execute_ignoring("DROP TABLE session_turns", -942)


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
