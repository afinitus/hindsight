"""Sessions: a live conversation a client streams in, and the memory watcher's side of it.

The protocol is plain request/response, so any server instance can take any request:

- **append** (``POST .../sessions/{id}/events``): the client sends what happened since its last
  append, each message with its own id. One transaction updates the session's single row: new
  messages (a retried one is found by its id and skipped) go into the watcher's state and, as
  transcript lines, into the buffer of turns not saved yet; the response carries the notes the client
  has not acknowledged. When the messages make a moment worth checking, a ``session_check``
  operation is queued; the append never waits for it.
- **check** (worker): takes the session's pending moment, asks reflect with ``abstain``, and when it
  writes a note asks the decision model whether the note is worth interrupting the agent for. One
  check runs per session at a time (the operation's serialization key); a check that finds new
  moments when it finishes takes them too, the latest and heaviest first.
- **save** (worker): moves the buffered turns into the session's document, as an append to it, every
  ``session_save_every_turns`` turns (``retain: turns``) and when the session goes idle. Memories are
  extracted from the document as from any retained one.
- **idle** (worker): a timer, not a save. Queued by an append that leaves turns unsaved, it waits in
  the queue until the session has been quiet for ``session_idle_ms`` and then queues a save. There is
  no "close": a client that stops sending (finished, or crashed mid-turn) is the same thing, and its
  last turns are saved either way.

The row keeps no log: tool output and code are never stored, saved turns leave the buffer, and a
check only counts its outcome. A per-event log came first; in beta it grew to 1.4 GB in six weeks,
two thirds of it diff snapshots nothing but the UI read, and the UI could no longer load a long
session. Everything a request needs is still in the database: no server remembers a session between
requests, and a check that dies mid-way is retried by the next worker that claims its operation.

Check, save and idle are async operations run by the worker (``_submit_async_operation``), never
threads inside the API process.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ...config import get_config
from ...extensions import BankReadOperation, BankWriteOperation
from ...worker.exceptions import DeferOperation
from ..db_utils import acquire_with_retry
from ..llm_wrapper import sanitize_value
from ..schema import fq_table
from . import watch as W
from .models import (
    MAX_EVENT_TEXT,
    CheckRecord,
    ContentPart,
    FileChange,
    NoteFeedback,
    NoteLog,
    NoteTrace,
    SavedTurn,
    SessionAppendRequest,
    SessionAppendResponse,
    SessionDetail,
    SessionListResponse,
    SessionMessage,
    SessionNote,
    SessionNoteSource,
    SessionOptions,
    SessionSettings,
    SessionSummary,
    SessionTranscriptResponse,
    TraceMemory,
    TraceStep,
    TranscriptLine,
)

if TYPE_CHECKING:
    from ...models import RequestContext
    from ..memory_engine import MemoryEngine

logger = logging.getLogger(__name__)

CHECK_TASK = "session_check"
SAVE_TASK = "session_save"
IDLE_TASK = "session_idle"
# Moments one check takes before it hands over: a session that keeps producing moments still gets
# its notes written, and the next queued check carries on.
MAX_ROUNDS = 4
# A check that started longer ago than this is taken for dead (its worker crashed): the session no
# longer reports itself as checking. The operation itself is retried by the worker poller.
CHECKING_STALE_S = 300
REFLECT_MAX_TOKENS = 600
# A check that has not answered by then gives up: its note would reach an agent that has long moved
# on. Reflect's own limit is 300 s; in beta checks on a loaded machine took p90 97 s, p99 209 s, and
# four ran the full 300 s.
CHECK_TIMEOUT_S = 60
# A turn that buffers this many lines without ending is saved anyway: in beta an agent working for
# hours in one turn saved nothing until it ended (and the idle timer never fires while messages keep
# coming), so a crash lost it all and the eventual save was one huge retain.
SAVE_AT_LINES = 300
# The ids of the latest messages, kept so a retried append stores nothing twice. A client resends
# at most its last unacknowledged batch (the coding-agents plugin: 200 messages), so this covers it.
SEEN_IDS_KEPT = 2000
# The notes a session keeps: at most MAX_NOTES per request, so this spans hundreds of requests.
NOTES_KEPT = 500
# The moments a session keeps a short record of (checked or set aside, how each ended), newest last.
RECENT_CHECKS = 200
# How the agent tells the user about a note (the clients ask for these exact lines, naming the note
# by its number): one it used, and one it did not need. Read from the assistant messages the client
# streams in, so every client that asks for the same lines is counted the same way.
# One line can name several notes ("live session #10 / #21"): in beta reading only the first left
# the other counted as not needed.
# The coding-agents plugin has the agent name notes as thoughts: "**Thanks to Hindsight thought #12**"
# only when it changed the work, else one plain "🧠 Hindsight thought #12 — ..." (not needed; the
# earlier ", already done" / ", set aside" lines still count so). The note lines stay counted too.
# Short requests ("go on", "fix it") repeat across unrelated sessions: only a longer one names a job.
INHERIT_MIN_GOAL_CHARS = 40
CREDIT_RE = re.compile(
    r"From Hindsight memory \(live session (#\d+[^)]*)\)|Hindsight thought (#\d+(?:\s*(?:/|,|and)\s*#\d+)*)\*\*"
)
DISMISS_RE = re.compile(
    r"Hindsight note \(live session (#\d+[^)]*)\)|Hindsight thought (#\d+(?:\s*(?:/|,|and)\s*#\d+)*), (?:set aside|already done)"
    # Agents drift from the asked "#N — ...; no change:": beta also had "#N: ... . No change:", and
    # live "#N said <it>. Wrong: <why>" with nothing after the number, which matched nothing: 26 lines
    # over two weeks lost their verdict, wrong ones among them (2026-11-13). Any 🧠 line naming a
    # thought counts; a credit line is read above and wins.
    r"|🧠 Hindsight thought (#\d+(?:\s*(?:/|,|and)\s*#\d+)*)(?!\d)\s*[—–:-]?"
)
NOTE_NUMBER_RE = re.compile(r"#(\d+)")
NOTE_SEARCH_RE = re.compile(r"#?(\d+)")
# The verdict after a not-needed line's "<what it said>;": "wrong:" when the agent found the note
# false or outdated, else not needed ("no change:", or the older ", already done" / ", set aside").
_WRONG_RE = re.compile(r"[;.]\s*wrong:\s*", re.I)
_NO_CHANGE_RE = re.compile(r"[;.]\s*no change:\s*", re.I)
MAX_FEEDBACK_REASON = 500


def note_feedback(text: str) -> dict[int, NoteFeedback]:
    """The verdict and reason an agent's message gives each note it names, by note number.

    Bound to the lines the agent is asked to write (coding-agents ``live.ts``): "**Thanks to
    Hindsight thought #N**, <what changed>" is used; "Hindsight thought #N — <what it said>; no
    change: <why>" is not needed, and "...; wrong: <why>" is wrong. Used wins within one message.
    """
    out: dict[int, NoteFeedback] = {}
    for line in text.splitlines():
        for m in CREDIT_RE.finditer(line):
            reason = line[m.end() :].strip(" ,—:*-")
            for n in NOTE_NUMBER_RE.findall(next(g for g in m.groups() if g)):
                out[int(n)] = NoteFeedback(verdict="used", reason=reason[:MAX_FEEDBACK_REASON])
        for m in DISMISS_RE.finditer(line):
            rest = line[m.end() :]
            wrong = _WRONG_RE.search(rest)
            no_change = _NO_CHANGE_RE.search(rest)
            if wrong:
                fb = NoteFeedback(verdict="wrong", reason=rest[wrong.end() :].strip()[:MAX_FEEDBACK_REASON])
            else:
                why = rest[no_change.end() :] if no_change else rest
                fb = NoteFeedback(verdict="not_needed", reason=why.strip(" ,—:*-")[:MAX_FEEDBACK_REASON])
            for n in NOTE_NUMBER_RE.findall(next(g for g in m.groups() if g)):
                if int(n) not in out:
                    out[int(n)] = fb
    return out


# How the saved conversation reads to extraction when the client does not say: who is speaking.
DEFAULT_SAVE_CONTEXT = (
    "conversation between a user and an assistant: user turns are the user's words and decisions, "
    "assistant turns are the assistant's. When an assistant turn says something is done or works, "
    "record it as the assistant's claim, not as an established fact."
)
# A tool call saved as one compact line (the tool and its main target), as the coding-agents plugin
# has always saved its transcripts: tool output is mechanical noise for extraction.
_ACTION_TARGET_KEYS = ("file_path", "path", "notebook_path", "command", "cmd", "pattern", "query", "url", "name", "id")
_ACTION_TARGET_CAP = 100


def _text_of(content: str | list[ContentPart] | None) -> str:
    if isinstance(content, list):
        content = "\n".join(p.text for p in content if p.type == "text" and p.text)
    return (content or "")[:MAX_EVENT_TEXT]


def _arguments(raw: str | dict[str, Any]) -> dict[str, Any]:
    """OpenAI sends a tool's arguments as a JSON string; anything that is not an object is kept whole."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    return parsed if isinstance(parsed, dict) else {"arguments": raw[:MAX_EVENT_TEXT]}


class _Event(BaseModel):
    """One thing a message holds, as the watcher reads it: what was said, a tool call, a tool result."""

    kind: str
    payload: dict[str, Any]


def _events_of(m: SessionMessage) -> list[_Event]:
    """A message as the watcher reads it: what was said, each tool call, each tool result."""
    text = _text_of(m.content)
    if m.role == "tool":
        payload: dict[str, Any] = {"role": "tool", "call_id": m.tool_call_id or "", "text": text}
        if m.is_error:
            payload["is_error"] = True
        return [_Event(kind="tool_result", payload=payload)]
    out: list[_Event] = []
    if text.strip():
        out.append(_Event(kind="message", payload={"role": m.role, "text": text}))
    for c in m.tool_calls or []:
        out.append(
            _Event(
                kind="tool_call",
                payload={
                    "role": "assistant",
                    "tool": c.function.name,
                    "call_id": c.id,
                    "input": _arguments(c.function.arguments),
                },
            )
        )
    return out


def default_document_id(session_id: str) -> str:
    return f"session:{session_id}"


def _settings_of(opts: SessionOptions | None, stored: Any = None) -> SessionSettings:
    """The session's settings: what is stored (the `settings` column, parsed), with the options an
    append carries merged over it; the defaults where neither sets a field."""
    current = SessionSettings.model_validate(stored or {})
    if opts is None:
        return current
    update = {
        k: v
        for k in ("live", "retain", "tags", "context", "strategy", "observation_scopes")
        if (v := getattr(opts, k)) is not None
    }
    return current.model_copy(update=update)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _next_command_check(state: W.WatchState, now: datetime) -> datetime | None:
    """When this session may check its next command or plan, or None when it may now."""
    if not state.last_command_check:
        return None
    at = datetime.fromisoformat(state.last_command_check) + timedelta(seconds=W.COMMAND_CHECK_EVERY_S)
    return at if at > now else None


def _checking(pending: bool, checking_since: datetime | None) -> bool:
    if pending:
        return True
    return checking_since is not None and (_now() - checking_since).total_seconds() < CHECKING_STALE_S


def _action_line(tool: str, data: dict[str, Any]) -> str:
    target = ""
    for key in _ACTION_TARGET_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            target = value.strip().split("\n")[0]
            break
    if len(target) > _ACTION_TARGET_CAP:
        target = f"{target[:_ACTION_TARGET_CAP]}…"
    return f"{tool} {target}".strip()


def _without_note_lines(text: str) -> str:
    """The agent's reply without the lines where it tells the user about a note. Saved, they came back
    as rules: "cleanup must leave ~/.cache/huggingface untouched, as required by Hindsight note #129" was
    an observation built from the agent repeating a note, and it then wrote the next note (beta)."""
    if "Hindsight" not in text:
        return text
    return "\n".join(line for line in text.split("\n") if not (CREDIT_RE.search(line) or DISMISS_RE.search(line)))


def _turns_of(kind: str, payload: dict[str, Any], at: datetime) -> SavedTurn | None:
    """One watched event as a saved transcript line, or None when it is not saved: what was said,
    and one compact line per tool call. Tool output is left out."""
    role = payload.get("role")
    text = payload.get("text") or ""
    if kind == "message" and role == "assistant":
        text = _without_note_lines(text)
    if kind == "message" and role in ("user", "assistant") and text.strip():
        return SavedTurn(role=role, content=text, timestamp=at.isoformat())
    if kind == "tool_call" and payload.get("tool"):
        inp = payload.get("input")
        return SavedTurn(
            role="action",
            content=_action_line(payload["tool"], inp if isinstance(inp, dict) else {}),
            timestamp=at.isoformat(),
        )
    return None


def _seen_at(m: W.Moment) -> datetime | None:
    return datetime.fromisoformat(m.seen_at) if m.seen_at else None


def _notes_after(notes: list[NoteLog], after: int) -> list[SessionNote]:
    return [SessionNote(seq=n.seq, number=n.number, text=n.text, source=n.source) for n in notes if n.seq > after]


def _notes_of(conn: Any, raw: Any) -> list[NoteLog]:
    return [NoteLog.model_validate(n) for n in (conn.parse_json(raw) or [])]


def _dump(items: list[Any]) -> str:
    return json.dumps([i.model_dump(mode="json", exclude_none=True) for i in items])


class SourcePick(BaseModel):
    """A note's source and how well its quote matches the note (None: no sentence matched)."""

    source: SessionNoteSource
    score: float | None = None


class GateAnswer(BaseModel):
    """The decision model's send-or-drop on a note."""

    send: bool
    probability: float | None = None
    ms: int | None = None


def _trace_steps(result: Any) -> list[TraceStep]:
    """Reflect's searches and model calls, in the order they started."""
    steps: list[tuple[int, TraceStep]] = []
    for t in result.tool_trace:
        found = sum(len(v) for v in (t.output or {}).values() if isinstance(v, list))
        query = str((t.input or {}).get("query") or "")[:200]
        steps.append((t.started_at_ms, TraceStep(kind=t.tool, ms=t.duration_ms, detail=f"{query} -> {found} found")))
    for c in result.llm_trace:
        steps.append((c.started_at_ms, TraceStep(kind=c.scope, ms=c.duration_ms, detail=(c.detail or "")[:300])))
    return [step for _, step in sorted(steps, key=lambda x: x[0])]


class FeedbackCounts(BaseModel):
    """What the agent's verdicts in one append change in the session's counts."""

    credits: int = 0
    dismissed: int = 0


class SavePlan(BaseModel):
    """A save in flight: how many buffered lines it covers and the retain operation it submits."""

    count: int
    operation_id: str


class SessionNotFoundError(LookupError):
    pass


class SessionService:
    def __init__(self, engine: MemoryEngine) -> None:
        self._engine = engine

    async def _authorize(
        self,
        bank_id: str,
        request_context: RequestContext,
        *,
        read: BankReadOperation | None = None,
        write: BankWriteOperation | None = None,
    ) -> None:
        """Tenant, then the operation validator's read or write hook, then refuse a tag-scoped caller.

        Refused rather than narrowed: the watcher's reflect searches the whole bank, so a note could
        carry a memory outside the caller's tags, and the log holds whatever the client sent.
        """
        engine = self._engine
        await engine._authenticate_tenant(request_context)
        validator = engine._operation_validator
        if validator is not None and read is not None:
            from ...extensions import BankReadContext

            ctx = BankReadContext(bank_id=bank_id, operation=read, request_context=request_context)
            await engine._validate_operation(validator.validate_bank_read(ctx))
        if validator is not None and write is not None:
            from ...extensions import BankWriteContext

            wctx = BankWriteContext(bank_id=bank_id, operation=write, request_context=request_context)
            await engine._validate_operation(validator.validate_bank_write(wctx))
        await engine._refuse_bank_wide_if_scoped(bank_id, request_context, "use sessions")

    # ------------------------------------------------------------------ append

    async def append(
        self,
        bank_id: str,
        session_id: str,
        request: SessionAppendRequest,
        *,
        request_context: RequestContext,
    ) -> SessionAppendResponse:
        engine = self._engine
        await self._authorize(bank_id, request_context, write=BankWriteOperation.APPEND_SESSION_EVENTS)
        backend = await engine._get_backend()
        opts = request.session
        if not request.messages and not request.turn_end and opts is None and request.state is None:
            return await self._poll(bank_id, session_id, request.ack)
        async with acquire_with_retry(backend) as conn:
            async with conn.transaction():
                created_bank = await engine._ensure_bank_exists(bank_id, request_context, conn=conn)
                # Create on first sight, then lock: concurrent first appends both insert-or-skip,
                # and the row lock serializes everything after (the buffer, the watcher state).
                await conn.execute(
                    f"""
                    INSERT INTO {fq_table("sessions")}
                        (bank_id, session_id, document_id, settings, metadata)
                    VALUES ($1, $2, $3, $4::jsonb, $5::jsonb)
                    ON CONFLICT DO NOTHING
                    """,
                    bank_id,
                    session_id,
                    (opts.document_id if opts and opts.document_id else default_document_id(session_id)),
                    _settings_of(opts).model_dump_json(),
                    json.dumps(opts.metadata if opts and opts.metadata else {}),
                )
                row = await conn.fetchrow(
                    f"""
                    SELECT settings, metadata, watch_state, buffer, seen_ids, notes, acked_note, checking_since,
                           last_turn_end, turns_since_save
                    FROM {fq_table("sessions")}
                    WHERE bank_id = $1 AND session_id = $2
                    FOR UPDATE
                    """,
                    bank_id,
                    session_id,
                )
                settings = _settings_of(opts, conn.parse_json(row["settings"]))
                metadata = {
                    **(conn.parse_json(row["metadata"]) or {}),
                    **(opts.metadata if opts and opts.metadata else {}),
                }
                state = W.WatchState.model_validate(conn.parse_json(row["watch_state"]) or {})
                buffer = [SavedTurn.model_validate(t) for t in (conn.parse_json(row["buffer"]) or [])]
                seen_ids: list[str] = conn.parse_json(row["seen_ids"]) or []
                notes = _notes_of(conn, row["notes"])
                at = _now()

                # A retried append resends messages already taken: find them by id.
                seen = set(seen_ids)
                fresh: list[SessionMessage] = []
                for m in request.messages:
                    if m.id not in seen:
                        seen.add(m.id)
                        fresh.append(m)
                feedback: dict[int, NoteFeedback] = {}
                passed: list[W.Passed] = []
                for m in fresh:
                    for event in _events_of(m):
                        kind = event.kind
                        # Tool output can carry a NUL (or a lone surrogate), which jsonb rejects: one such
                        # message failed the whole append, and the client resent it on every append after.
                        payload = sanitize_value(event.payload)
                        if settings.live and (step := W.step_of(kind, payload["role"], payload)) is not None:
                            passed += W.read_step(state, step, at=at.isoformat())
                        if kind == "message" and payload["role"] == "assistant":
                            for n, fb in note_feedback(payload["text"]).items():
                                if n not in feedback or fb.verdict == "used":
                                    feedback[n] = fb
                        # Nothing is buffered for a session that never saves: kept, it would grow forever.
                        if settings.retain != "off" and (turn := _turns_of(kind, payload, at)) is not None:
                            buffer.append(turn)
                if settings.live and request.state is not None and request.state.files is not None:
                    W.read_files(state, request.state.files)
                # A turn end is named after the last message it ends, so one sent again with nothing new
                # in between (a retry, two hooks at the end of one turn) counts once.
                turns_since_save = int(row["turns_since_save"])
                last_turn_end = row["last_turn_end"]
                if request.turn_end:
                    ended = request.messages[-1].id if request.messages else (seen_ids[-1] if seen_ids else "")
                    if ended != last_turn_end:
                        last_turn_end = ended
                        turns_since_save += 1
                        if settings.live:
                            passed += W.read_step(state, W.Step(kind="end"), at=at.isoformat())
                counts = self._apply_feedback(state, notes, feedback)
                await self._inherit(conn, bank_id, session_id, settings, state)
                acked = max(int(row["acked_note"]), request.ack or 0)
                # After the highest ack ever sent, not the one in this request: a client whose state
                # was wiped (a reboot clears the temp dir it lives in) sends 0 and was handed every
                # note of the session again (live, 2026-11-18). A lost response loses nothing: its
                # ack never reached the server, so the note is still after `acked`.
                out = _notes_after(notes, acked)
                for n in notes:
                    if n.seq > acked and n.handed_at is None:
                        n.handed_at = at
                await conn.execute(
                    f"""
                    UPDATE {fq_table("sessions")}
                    SET watch_state = $3::jsonb, settings = $4::jsonb, metadata = $5::jsonb,
                        buffer = $6::jsonb, seen_ids = $7::jsonb, notes = $8::jsonb,
                        message_count = message_count + $9, acked_note = $10,
                        credit_count = credit_count + $11, dismissed_count = dismissed_count + $12,
                        turns_since_save = $13, last_turn_end = $14,
                        last_event_at = CASE WHEN $9 > 0 THEN now() ELSE last_event_at END,
                        pending_since = CASE WHEN $15 THEN COALESCE(pending_since, now()) ELSE NULL END,
                        updated_at = now()
                    WHERE bank_id = $1 AND session_id = $2
                    """,
                    bank_id,
                    session_id,
                    state.model_dump_json(),
                    settings.model_dump_json(),
                    json.dumps(metadata),
                    _dump(buffer),
                    json.dumps((seen_ids + [m.id for m in fresh])[-SEEN_IDS_KEPT:]),
                    _dump(notes),
                    len(fresh),
                    acked,
                    counts.credits,
                    counts.dismissed,
                    turns_since_save,
                    last_turn_end,
                    state.pending is not None,
                )
                if passed:
                    await self._record(
                        conn,
                        bank_id,
                        session_id,
                        [
                            CheckRecord(
                                at=at,
                                seen_at=datetime.fromisoformat(p.at) if p.at else at,
                                trigger=p.trigger,
                                moment=W.moment_label(p.trigger, p.text),
                                outcome=f"not checked: {p.reason}",
                            )
                            for p in passed
                        ],
                        checked=False,
                    )
                checking = settings.live and _checking(state.pending is not None, row["checking_since"])
        if created_bank:
            await engine._apply_default_bank_template(bank_id, request_context)
        # Only when this append brought something: the moment was queued by the append that made it.
        if fresh and settings.live and state.pending is not None:
            await self._queue(CHECK_TASK, "session", bank_id, session_id, request_context)
        due = turns_since_save >= get_config().session_save_every_turns or len(buffer) >= SAVE_AT_LINES
        if settings.retain == "turns" and buffer and due:
            await self._queue_save(bank_id, session_id, request_context)
        elif fresh and settings.retain != "off":
            # At most one idle timer waits per session (dedupe): it covers every append after it.
            await self._queue(IDLE_TASK, "session-idle", bank_id, session_id, request_context)
        return SessionAppendResponse(notes=out, checking=checking)

    @staticmethod
    def _apply_feedback(state: W.WatchState, notes: list[NoteLog], feedback: dict[int, NoteFeedback]) -> FeedbackCounts:
        """The agent's verdicts onto its notes (by number), and the counts they change.

        The verdict and reason go onto the note itself, so the session shows each note with what the
        agent made of it. Used wins: in beta an agent first called a note not needed, then worked by
        it and credited it. A note once used is never counted as not needed.
        """
        by_number = {n.number: n for n in notes}
        counts = FeedbackCounts()
        for number, fb in feedback.items():
            note = by_number.get(number)
            if note is None:  # another session's note, or one from before this session kept notes
                continue
            if note.feedback is not None and note.feedback.verdict == "used":
                continue
            before = note.feedback
            note.feedback = fb
            if fb.verdict == "used":
                counts.credits += 1
                if before is not None:  # it was counted as not needed
                    counts.dismissed -= 1
                    state.dismissed = [s for s in state.dismissed if s != note.seq]
                state.credited.append(note.seq)
                state.set_aside = [t for t in state.set_aside if t != note.text]
                state.found_wrong = [t for t in state.found_wrong if t != note.text]
                continue
            if before is None:
                counts.dismissed += 1
                state.dismissed.append(note.seq)
                state.set_aside = [*state.set_aside, note.text][-W.SET_ASIDE_KEPT :]
            if fb.verdict == "wrong" and note.text not in state.found_wrong:
                state.found_wrong = [*state.found_wrong, note.text][-W.SET_ASIDE_KEPT :]
        return counts

    async def _inherit(
        self, conn: Any, bank_id: str, session_id: str, settings: SessionSettings, state: W.WatchState
    ) -> None:
        """A scheduled job runs as a new session each time, with the same request word for word, so its
        runs kept hearing the note their earlier runs had set aside (beta: disk-guard was told six runs
        in a row that one folder is outside its rules). Take over what the last runs of the same request
        set aside, once. "Same" ignores numbers: each run's request names its own run folder
        (".../20261031-040756.139/"), and an exact match never hit a single earlier run.

        Only from runs that used none of their notes: a run that used memory set a note aside because
        it already did it, not because it does not apply. On sdebench seqledger (2026-11-23) one such
        "already done" muted all six right notes of the next attempt, though three earlier attempts had
        used that rule. What a run called wrong still carries.
        """
        if not settings.live or state.inherited or len(state.goal) < INHERIT_MIN_GOAL_CHARS:
            return
        state.inherited = True
        earlier = await conn.fetch(
            f"""
            SELECT watch_state->'set_aside' AS set_aside, watch_state->'found_wrong' AS found_wrong, credit_count
            FROM {fq_table("sessions")}
            WHERE bank_id = $1 AND session_id <> $2
              AND regexp_replace(watch_state->>'goal', '[0-9]+', '#', 'g') = regexp_replace($3, '[0-9]+', '#', 'g')
            ORDER BY updated_at DESC LIMIT 5
            """,
            bank_id,
            session_id,
            state.goal,
        )
        taken = [t for r in earlier if not r["credit_count"] for t in (conn.parse_json(r["set_aside"]) or [])]
        state.set_aside = list(dict.fromkeys(state.set_aside + taken))[-W.SET_ASIDE_KEPT :]
        wrong = [t for r in earlier for t in (conn.parse_json(r["found_wrong"]) or [])]
        state.found_wrong = list(dict.fromkeys(state.found_wrong + wrong))[-W.SET_ASIDE_KEPT :]

    async def _poll(self, bank_id: str, session_id: str, ack: int | None) -> SessionAppendResponse:
        """An append with nothing in it: what a client sends to fetch notes. No lock unless a note goes
        out for the first time or the ack moves, and a session that does not exist yet is not created."""
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            row = await conn.fetchrow(
                f"""
                SELECT acked_note, settings, notes, watch_state->'pending' AS pending, checking_since
                FROM {fq_table("sessions")} WHERE bank_id = $1 AND session_id = $2
                """,
                bank_id,
                session_id,
            )
            if row is None:
                return SessionAppendResponse(notes=[], checking=False)
            acked = max(int(row["acked_note"]), ack or 0)  # the highest ack: see append
            notes = _notes_of(conn, row["notes"])
            if acked != int(row["acked_note"]) or any(n.seq > acked and n.handed_at is None for n in notes):
                async with conn.transaction():
                    raw = await conn.fetchval(
                        f"SELECT notes FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2 FOR UPDATE",
                        bank_id,
                        session_id,
                    )
                    notes = _notes_of(conn, raw)
                    at = _now()
                    for n in notes:
                        if n.seq > acked and n.handed_at is None:
                            n.handed_at = at
                    await conn.execute(
                        f"""
                        UPDATE {fq_table("sessions")} SET notes = $3::jsonb, acked_note = GREATEST(acked_note, $4)
                        WHERE bank_id = $1 AND session_id = $2
                        """,
                        bank_id,
                        session_id,
                        _dump(notes),
                        acked,
                    )
            settings = _settings_of(None, conn.parse_json(row["settings"]))
            pending = conn.parse_json(row["pending"]) is not None
            return SessionAppendResponse(
                notes=_notes_after(notes, acked),
                checking=settings.live and _checking(pending, row["checking_since"]),
            )

    async def _queue(self, task: str, key: str, bank_id: str, session_id: str, request_context: RequestContext) -> None:
        payload: dict[str, Any] = {"session_id": session_id}
        if request_context.tenant_id:
            payload["_tenant_id"] = request_context.tenant_id
        if request_context.api_key_id:
            payload["_api_key_id"] = request_context.api_key_id
        # An async operation the worker runs, at most one waiting per session (a waiting one reads the
        # session when it runs, so it covers everything since it was queued), and one running at a time.
        #
        # A failure here does not fail the request: what the client sent is already stored, and the
        # work is queued again by the session's next append (a pending moment, or turns not yet saved,
        # stay in the session until a check or save takes them).
        try:
            await self._engine._submit_async_operation(
                bank_id=bank_id,
                operation_type=task,
                task_type=task,
                task_payload=payload,
                dedupe_in_flight_payload_key="session_id",
                dedupe_in_flight_includes_processing=False,
                serialization_key=f"{key}:{session_id}",
            )
        except Exception as e:
            logger.warning(f"could not queue {task} for {bank_id}/{session_id}: {e}")

    async def _queue_save(self, bank_id: str, session_id: str, request_context: RequestContext) -> None:
        # Its own serialization key: a save does not wait behind a check's reflect, nor a check
        # behind a save.
        await self._queue(SAVE_TASK, "session-save", bank_id, session_id, request_context)

    async def run_idle(self, task: dict[str, Any]) -> None:
        """Queue a save once the session has gone quiet with turns not yet saved.

        Not a save itself: a save queued every few turns must not wait behind this timer, so the timer
        is its own operation and hands over to the save job. Measured by the database's clock, like
        the check's settle wait."""
        bank_id: str = task["bank_id"]
        session_id: str = task["session_id"]
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            row = await conn.fetchrow(
                f"""
                SELECT last_event_at, jsonb_array_length(buffer) AS unsaved, now() AS db_now
                FROM {fq_table("sessions")} WHERE bank_id = $1 AND session_id = $2
                """,
                bank_id,
                session_id,
            )
        if row is None or not row["unsaved"] or row["last_event_at"] is None:
            return
        idle_at = row["last_event_at"] + timedelta(milliseconds=get_config().session_idle_ms)
        if idle_at > row["db_now"]:
            if not self._engine._task_backend.can_defer:
                return  # the in-process test backend: turn-count saves still happen
            raise DeferOperation(exec_date=idle_at, reason="waiting for the session to go idle")
        await self._queue_save(bank_id, session_id, self._task_context(task))

    @staticmethod
    def _task_context(task: dict[str, Any]) -> RequestContext:
        from ...models import RequestContext

        return RequestContext(
            internal=True,
            tenant_id=task.get("_tenant_id"),
            api_key_id=task.get("_api_key_id"),
            retry_count=task.get("_retry_count", 0),
        )

    # ------------------------------------------------------------------ check (worker)

    async def run_check(self, task: dict[str, Any]) -> None:
        bank_id: str = task["bank_id"]
        session_id: str = task["session_id"]
        rc = self._task_context(task)
        backend = await self._engine._get_backend()
        for _ in range(MAX_ROUNDS):
            # Take the moment under the session's lock; the slow part runs without it.
            async with acquire_with_retry(backend) as conn:
                async with conn.transaction():
                    row = await conn.fetchrow(
                        f"""
                        SELECT document_id, watch_state, pending_since, last_event_at, now() AS db_now
                        FROM {fq_table("sessions")}
                        WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                        """,
                        bank_id,
                        session_id,
                    )
                    if row is None:
                        return
                    state = W.WatchState.model_validate(conn.parse_json(row["watch_state"]) or {})
                    settle = self._settle_at(row)
                    if state.pending is not None and state.pending.trigger in ("command", "plan"):
                        settle = max(filter(None, [settle, _next_command_check(state, row["db_now"])]), default=None)
                    if (
                        settle is None
                        and state.pending is not None
                        and state.pending.trigger in ("command", "plan", "failure")
                        # Across banks on purpose: a count of running checks, no bank's rows read. The
                        # reranker they queue on is one per process, shared by every bank.
                        and await conn.fetchval(
                            f"""
                            SELECT count(*) FROM {fq_table("sessions")}
                            WHERE checking_since > now() - make_interval(secs => $1)
                            """,
                            float(CHECK_TIMEOUT_S),
                        )
                        >= W.MAX_RUNNING_CHECKS
                    ):
                        settle = row["db_now"] + timedelta(seconds=W.BUSY_RETRY_S)
                    # A loaded host waits it out instead of dropping the moment: skipped as "host busy",
                    # 227 of 331 checks in one hour were lost (beta, 2026-11-06). The wait holds the
                    # session's latest moment, so a newer one replaces this one. Capped: under a load that
                    # never dropped, no check ran for two hours and 29 waited (beta, 2026-11-09); past the
                    # cap the check runs anyway, and may time out, rather than never.
                    waited = (row["db_now"] - row["pending_since"]).total_seconds() if row["pending_since"] else 0.0
                    busy_ok = waited >= W.BUSY_HOST_MAX_WAIT_S
                    if settle is None and state.pending is not None and not busy_ok and W.host_busy():
                        settle = row["db_now"] + timedelta(seconds=W.BUSY_HOST_RETRY_S)
                    if state.pending is not None and settle is not None and self._engine._task_backend.can_defer:
                        # Not yet: back in the queue until the session settles. A deferral is not a
                        # failed attempt, and appends meanwhile fold into this same operation.
                        raise DeferOperation(exec_date=settle, reason="waiting for the session to settle")
                    moment = W.take_moment(state)
                    skip = W.skip_reason(state, moment, busy_ok=busy_ok) if moment else None
                    if moment and not skip and moment.trigger in ("command", "plan"):
                        state.last_command_check = row["db_now"].isoformat()
                    await conn.execute(
                        f"""
                        UPDATE {fq_table("sessions")}
                        SET watch_state = $3::jsonb, checking_since = $4, pending_since = NULL
                        WHERE bank_id = $1 AND session_id = $2
                        """,
                        bank_id,
                        session_id,
                        state.model_dump_json(),
                        _now() if moment and not skip else None,
                    )
                    if moment and skip:
                        await self._record(
                            conn,
                            bank_id,
                            session_id,
                            [
                                CheckRecord(
                                    at=_now(),
                                    seen_at=_seen_at(moment),
                                    trigger=moment.trigger,
                                    moment=W.moment_label(moment.trigger, moment.text),
                                    outcome=f"skipped: {skip}",
                                )
                            ],
                            checked=False,
                        )
            if moment is None:
                return
            if skip:
                continue
            await self._check(bank_id, session_id, row["document_id"], moment, state, rc)

    @staticmethod
    def _settle_at(row: Any) -> datetime | None:
        """When the pending moment may be checked, by the database's clock, or None when it may be now:
        once the session has been quiet for a while, and at the latest a while after the moment
        appeared. Database time because the append and the check may run on different machines."""
        cfg = get_config()
        if row["pending_since"] is None or row["last_event_at"] is None:
            return None
        at = min(
            row["last_event_at"] + timedelta(milliseconds=cfg.session_check_quiet_ms),
            row["pending_since"] + timedelta(milliseconds=cfg.session_check_max_wait_ms),
        )
        return at if at > row["db_now"] else None

    @staticmethod
    async def _record(conn: Any, bank_id: str, session_id: str, records: list[CheckRecord], *, checked: bool) -> None:
        """Moments into the session: each outcome's count, and their short records among the latest ones.
        Needs the session row locked."""
        raw = await conn.fetchval(
            f"SELECT recent_checks FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
            bank_id,
            session_id,
        )
        recent = [*(conn.parse_json(raw) or []), *(r.model_dump(mode="json", exclude_none=True) for r in records)]
        counts: dict[str, int] = {}
        for r in records:
            counts[r.outcome] = counts.get(r.outcome, 0) + 1
        await conn.execute(
            f"""
            UPDATE {fq_table("sessions")}
            SET checks = checks || (
                    SELECT COALESCE(jsonb_object_agg(k, COALESCE((checks->>k)::int, 0) + v::int), '{{}}'::jsonb)
                    FROM jsonb_each_text($3::jsonb) AS e(k, v)
                ),
                recent_checks = $4::jsonb, check_count = check_count + $5
            WHERE bank_id = $1 AND session_id = $2
            """,
            bank_id,
            session_id,
            json.dumps(counts),
            json.dumps(recent[-RECENT_CHECKS:]),
            len(records) if checked else 0,
        )

    async def _check(
        self,
        bank_id: str,
        session_id: str,
        document_id: str,
        m: W.Moment,
        state: W.WatchState,
        rc: RequestContext,
    ) -> None:
        from ..memory_engine import Budget

        goal = state.goal or m.text
        context = W.situation(
            goal, m, list(state.sent), list(state.set_aside), state.request_file, list(state.earlier_goals)
        )
        queries = W.search_queries(m)
        text, error = "", None
        memories: list[TraceMemory] = []
        steps: list[TraceStep] = []
        started_at = _now()
        t0 = time.monotonic()
        try:
            # Observations only: a bank's mental models are long synthesized pages, written for
            # people, that the check never needed.
            result = await asyncio.wait_for(
                self._engine.reflect_async(
                    bank_id=bank_id,
                    query=W.question(m),
                    context=context,
                    budget=Budget.LOW,
                    max_tokens=REFLECT_MAX_TOKENS,
                    fact_types=["observation"],
                    exclude_mental_models=True,
                    abstain=True,
                    search_queries=queries,
                    abstain_at=W.HEADSUP_ABSTAIN_AT if m.trigger == "task" else None,
                    request_context=rc,
                ),
                timeout=CHECK_TIMEOUT_S,
            )
            text = W.strip_refs(result.text or "")
            memories = [
                TraceMemory(id=str(f.id), text=str(getattr(f, "text", "") or "")[:500])
                for kind, facts in result.based_on.items()
                if kind not in ("directives", "mental-models")
                for f in facts
            ]
            steps = _trace_steps(result)
        except TimeoutError:
            logger.warning(f"session check timed out for {bank_id}/{session_id} after {CHECK_TIMEOUT_S}s")
            error = "timeout"
        except Exception as e:  # a failed check is counted and the session goes on: notes are best-effort
            logger.warning(f"session check failed for {bank_id}/{session_id}: {e}")
            error = "failed"
        reflect_ms = int((time.monotonic() - t0) * 1000)
        memory_ids = [x.id for x in memories]

        outcome = "error" if error else "silent"
        source: SourcePick | None = None
        gate: GateAnswer | None = None
        if text and not error:
            if W.carries_secret(text):
                # A note must never carry a credential: in beta a memory handed the agent an app password.
                outcome = "dropped"
            elif W.is_repeat(state, m, text, memory_ids):
                outcome = "repeat"
            else:
                source = await self._source_of(bank_id, memory_ids, text, rc)
                gate = await self._gate(bank_id, document_id, goal, m, text, source, state)
                outcome = "note" if gate.send else "dropped"
        record = CheckRecord(
            at=_now(),
            seen_at=_seen_at(m),
            started_at=started_at,
            trigger=m.trigger,
            moment=W.moment_label(m.trigger, m.text),
            outcome=outcome,
            gate=gate.probability if gate else None,
            ms=int((time.monotonic() - t0) * 1000),
        )

        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    f"""
                    SELECT watch_state, notes FROM {fq_table("sessions")}
                    WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                    """,
                    bank_id,
                    session_id,
                )
                if row is None:
                    return
                state = W.WatchState.model_validate(conn.parse_json(row["watch_state"]) or {})
                notes = _notes_of(conn, row["notes"])
                number = 0
                if outcome == "note":
                    W.record_note(state, m, text, memory_ids)
                    # A note's number counts the bank's notes, so "#123" names one note in the bank.
                    # The bank row lock keeps two sessions from taking the same number at once.
                    # ponytail: deleting the session that holds the highest number lets it be given
                    # again; keep a counter on the bank if numbers must never repeat.
                    await conn.fetchval(
                        f"SELECT bank_id FROM {fq_table('banks')} WHERE bank_id = $1 FOR UPDATE", bank_id
                    )
                    number = int(
                        await conn.fetchval(
                            f"SELECT COALESCE(MAX(last_note_number), 0) + 1 FROM {fq_table('sessions')} WHERE bank_id = $1",
                            bank_id,
                        )
                    )
                    record.note_number = number
                    notes.append(
                        NoteLog(
                            seq=(notes[-1].seq + 1) if notes else 1,
                            number=number,
                            text=text,
                            trigger=m.trigger,
                            moment=record.moment,
                            gate=record.gate,
                            memory_ids=memory_ids,
                            source=source.source if source else None,
                            # Every step that made the note, so a reader can follow it (notes are few).
                            trace=NoteTrace(
                                question="headsup" if m.trigger == "task" else "conflict",
                                context=context[:4000],
                                search_queries=queries,
                                steps=steps,
                                memories=memories,
                                answer=text,
                                quote_score=source.score if source else None,
                                reflect_ms=reflect_ms,
                                gate_ms=gate.ms if gate else None,
                            ),
                            created_at=_now(),
                        )
                    )
                await conn.execute(
                    f"""
                    UPDATE {fq_table("sessions")}
                    SET watch_state = $3::jsonb, notes = $4::jsonb, checking_since = NULL,
                        note_count = note_count + $5, last_note_number = GREATEST(last_note_number, $6),
                        updated_at = now()
                    WHERE bank_id = $1 AND session_id = $2
                    """,
                    bank_id,
                    session_id,
                    state.model_dump_json(),
                    _dump(notes[-NOTES_KEPT:]),
                    1 if number else 0,
                    number,
                )
                await self._record(conn, bank_id, session_id, [record], checked=True)

    async def _gate(
        self,
        bank_id: str,
        document_id: str,
        goal: str,
        m: W.Moment,
        text: str,
        source: SourcePick | None,
        state: W.WatchState,
    ) -> GateAnswer:
        """The decision model's send-or-drop on a written note (see watch.GATE_QUESTION). Without a
        decision model the note goes out: reflect already chose to write it. A failed call drops it: a
        note that cannot be judged is not worth the agent's attention."""
        model = self._engine._reflect_decision_model()
        if model is None:
            return GateAnswer(send=True)
        note_source = source.source if source else None
        context = W.gate_context(
            goal,
            m,
            text,
            note_source.quote if note_source else "",
            note_source is not None and note_source.document_id == document_id,
            list(state.sent),
            list(dict.fromkeys([*state.set_aside, *state.found_wrong])),
        )
        t0 = time.monotonic()
        try:
            probabilities = await model.choose(context, W.GATE_QUESTION, W.GATE_OPTIONS, "session_note_gate")
        except Exception as e:
            logger.warning(f"session note gate failed for {bank_id}: {e}")
            return GateAnswer(send=False, ms=int((time.monotonic() - t0) * 1000))
        p = probabilities.get("send", 0.0)
        return GateAnswer(send=p >= W.GATE_SEND_AT, probability=round(p, 3), ms=int((time.monotonic() - t0) * 1000))

    async def _source_of(self, bank_id: str, memory_ids: list[str], note: str, rc: RequestContext) -> SourcePick | None:
        """Where the note comes from, so the reader can check it: the sentence that backs the note best
        (verbatim) among the chunks the note's memories were extracted from; the newest on a tie.

        Read from those chunks only. It used to load each source's whole document (up to ~20 per note,
        a session's own document runs to megabytes) and, when no sentence matched well, search the bank
        again for the note; the chunk a memory points to holds the words it was extracted from.
        """
        if not memory_ids:
            return None
        try:
            used = [
                m for m in [await self._engine.get_memory_unit(bank_id, i, request_context=rc) for i in memory_ids] if m
            ]

            def backing(m: dict[str, Any]) -> float:
                score = W.quote_score(str(m.get("text") or ""), note)
                return float("-inf") if score is None else score

            # The memory whose words back the note best, not the first one used: on sdebench
            # dedupe-amended (2026-11-23) the first was "merge_records concatenates disjoint lists", so a
            # rule from a past chat was cited as the commit that added the module.
            memory = max(used, key=backing, default=None)
            if memory is None:
                return None
            # An observation has no chunk of its own: its source memories do (up to 12, one per chunk).
            units = [memory]
            for sid in (memory.get("source_memory_ids") or [])[:12]:
                unit = await self._engine.get_memory_unit(bank_id, sid, request_context=rc)
                if unit and unit.get("chunk_id") and all(u.get("chunk_id") != unit["chunk_id"] for u in units):
                    units.append(unit)
            units.sort(key=lambda u: str(u.get("mentioned_at") or ""), reverse=True)
            best: SourcePick | None = None
            for unit in units:
                if not unit.get("chunk_id") or not unit.get("document_id"):
                    continue
                chunk = await self._engine.get_chunk(unit["chunk_id"], request_context=rc)
                quote = W.best_sentence(W.readable((chunk or {}).get("chunk_text") or ""), note)
                score = W.quote_score(quote, note) if quote else None
                if score is not None and (best is None or best.score is None or score > best.score):
                    best = SourcePick(
                        source=SessionNoteSource(
                            document_id=unit["document_id"], quote=quote, mentioned_at=unit.get("mentioned_at")
                        ),
                        score=score,
                    )
            if best:
                return best
            first = next((u for u in units if u.get("document_id")), None)
            if first:
                return SourcePick(
                    source=SessionNoteSource(document_id=first["document_id"], mentioned_at=first.get("mentioned_at"))
                )
        except Exception as e:  # the note stands without its source
            logger.warning(f"session note source lookup failed for {bank_id}: {e}")
        return None

    # ------------------------------------------------------------------ save (worker)

    async def run_save(self, task: dict[str, Any]) -> None:
        """Move the buffered turns into the session's document.

        Three steps, each safe to repeat. (1) Under the session lock, plan the save: how many buffered
        lines it covers and the retain operation id it will use, stored in ``save_plan``. A plan already
        there (an earlier attempt that died) is reused as is: appends only add to the buffer's end, so
        its head is still the same lines. (2) Submit the retain as an append to the document, with that
        operation id: the server turns a resubmission of a known id into a no-op, so a retried save
        never writes a turn twice. (3) Drop those lines from the buffer and clear the plan.
        """
        bank_id: str = task["bank_id"]
        session_id: str = task["session_id"]
        rc = self._task_context(task)
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    f"""
                    SELECT document_id, settings, metadata, created_at, buffer, saved_turns, save_plan
                    FROM {fq_table("sessions")} WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                    """,
                    bank_id,
                    session_id,
                )
                if row is None:
                    return
                buffer = [SavedTurn.model_validate(t) for t in (conn.parse_json(row["buffer"]) or [])]
                stored = conn.parse_json(row["save_plan"])
                if stored:
                    plan = SavePlan.model_validate(stored)
                else:
                    if not buffer:
                        return
                    plan = SavePlan(count=len(buffer), operation_id=str(uuid.uuid4()))
                    await conn.execute(
                        f"UPDATE {fq_table('sessions')} SET save_plan = $3::jsonb WHERE bank_id = $1 AND session_id = $2",
                        bank_id,
                        session_id,
                        plan.model_dump_json(),
                    )
            settings = _settings_of(None, conn.parse_json(row["settings"]))
            metadata = conn.parse_json(row["metadata"]) or {}
        turns = buffer[: plan.count]
        document_id: str = row["document_id"]
        if turns:
            if int(row["saved_turns"]) == 0:
                # The document names itself, as the coding-agents transcripts always have: a reader of
                # a memory's source can find the session it came from.
                turns = [
                    SavedTurn(role="system", content=f"REF-ID: {document_id}", timestamp=turns[0].timestamp),
                    *turns,
                ]
            item: dict[str, Any] = {
                "content": "\n".join(json.dumps(t.model_dump(), ensure_ascii=False) for t in turns),
                "context": settings.context or DEFAULT_SAVE_CONTEXT,
                "document_id": document_id,
                "timestamp": row["created_at"].isoformat(),
                "update_mode": "append",
                # The session's own metadata, as the client set it, plus which session wrote it.
                "metadata": {**{k: str(v) for k, v in metadata.items()}, "session_id": session_id},
            }
            if settings.tags:
                item["tags"] = settings.tags
            if settings.observation_scopes is not None:
                item["observation_scopes"] = settings.observation_scopes
            await self._engine.submit_async_retain(
                bank_id,
                [item],
                request_context=rc,
                strategy=settings.strategy,
                operation_id=plan.operation_id,
            )
        async with acquire_with_retry(backend) as conn:
            async with conn.transaction():
                current = await conn.fetchrow(
                    f"""
                    SELECT save_plan, buffer FROM {fq_table("sessions")}
                    WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                    """,
                    bank_id,
                    session_id,
                )
                stored = conn.parse_json(current["save_plan"]) if current else None
                if not stored or SavePlan.model_validate(stored).operation_id != plan.operation_id:
                    return
                rest = (conn.parse_json(current["buffer"]) or [])[plan.count :]
                await conn.execute(
                    f"""
                    UPDATE {fq_table("sessions")}
                    SET buffer = $3::jsonb, saved_turns = saved_turns + $4, turns_since_save = 0, save_plan = NULL
                    WHERE bank_id = $1 AND session_id = $2
                    """,
                    bank_id,
                    session_id,
                    json.dumps(rest),
                    plan.count,
                )
                # All saved: the idle timer waiting on this session has nothing left to do. Left in the
                # queue it reads as unfinished work for ten minutes after every save (a bank that never
                # settles), so it goes now. Under the session lock: an append that brings new turns
                # either committed before (they are unsaved, the timer stays) or queues a new timer after.
                if not rest:
                    await conn.execute(
                        f"""
                        DELETE FROM {fq_table("async_operations")}
                        WHERE bank_id = $1 AND operation_type = '{IDLE_TASK}' AND status = 'pending'
                          AND task_payload->>'session_id' = $2
                        """,
                        bank_id,
                        session_id,
                    )

    # ------------------------------------------------------------------ reads

    # The list reads only small columns: the buffer, notes and seen ids stay on disk.
    _SUMMARY_COLUMNS = (
        "session_id, document_id, settings, metadata, watch_state->'pending' AS pending, message_count, "
        "check_count, note_count, credit_count, dismissed_count, saved_turns, "
        "jsonb_array_length(buffer) AS unsaved_turns, acked_note, checking_since, created_at, last_event_at"
    )

    def _summary(self, conn: Any, r: Any) -> SessionSummary:
        settings = _settings_of(None, conn.parse_json(r["settings"]))
        return SessionSummary(
            session_id=r["session_id"],
            document_id=r["document_id"],
            live=settings.live,
            retain=settings.retain,
            message_count=int(r["message_count"]),
            check_count=int(r["check_count"]),
            note_count=int(r["note_count"]),
            credit_count=int(r["credit_count"]),
            dismissed_count=int(r["dismissed_count"]),
            saved_turns=int(r["saved_turns"]),
            unsaved_turns=int(r["unsaved_turns"]),
            acked_note=int(r["acked_note"]),
            checking=settings.live and _checking(conn.parse_json(r["pending"]) is not None, r["checking_since"]),
            created_at=r["created_at"],
            last_event_at=r["last_event_at"],
            metadata=conn.parse_json(r["metadata"]) or {},
        )

    async def get(self, bank_id: str, session_id: str, *, request_context: RequestContext) -> SessionDetail:
        await self._authorize(bank_id, request_context, read=BankReadOperation.GET_SESSION)
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            r = await conn.fetchrow(
                f"""
                SELECT {self._SUMMARY_COLUMNS}, watch_state->>'goal' AS goal, watch_state->'files' AS files, checks, notes,
                       recent_checks, turns_since_save
                FROM {fq_table("sessions")} WHERE bank_id = $1 AND session_id = $2
                """,
                bank_id,
                session_id,
            )
            if r is None:
                raise SessionNotFoundError(session_id)
            return SessionDetail(
                **self._summary(conn, r).model_dump(),
                request=r["goal"] or "",
                files=[FileChange.model_validate(f) for f in (conn.parse_json(r["files"]) or [])],
                checks=conn.parse_json(r["checks"]) or {},
                notes=_notes_of(conn, r["notes"]),
                recent_checks=[CheckRecord.model_validate(c) for c in (conn.parse_json(r["recent_checks"]) or [])],
                turns_since_save=int(r["turns_since_save"]),
                save_every_turns=get_config().session_save_every_turns,
            )

    async def transcript(
        self,
        bank_id: str,
        session_id: str,
        *,
        limit: int = 200,
        offset: int = 0,
        until: datetime | None = None,
        request_context: RequestContext,
    ) -> SessionTranscriptResponse:
        """The conversation as saved: the session's document, then the lines waiting for the next save.
        Newest first, so the first page is where the session is now. Read on demand: the session keeps
        no copy of what it saved. ``until`` keeps only the lines up to that time: what was happening
        when a moment was seen or a thought written."""
        engine = self._engine
        await self._authorize(bank_id, request_context, read=BankReadOperation.GET_SESSION)
        backend = await engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            row = await conn.fetchrow(
                f"SELECT document_id, buffer FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
                bank_id,
                session_id,
            )
            if row is None:
                raise SessionNotFoundError(session_id)
            buffer = [SavedTurn.model_validate(t) for t in (conn.parse_json(row["buffer"]) or [])]
        doc = await engine.get_document(row["document_id"], bank_id, request_context=request_context)
        lines: list[TranscriptLine] = []
        for raw in ((doc or {}).get("original_text") or "").split("\n"):
            try:
                turn = SavedTurn.model_validate_json(raw)
            except ValueError:  # a line the save did not write (the document was retained some other way)
                continue
            if turn.role != "system":  # the document's own REF-ID line
                lines.append(TranscriptLine(role=turn.role, content=turn.content, timestamp=turn.timestamp, saved=True))
        lines += [TranscriptLine(role=t.role, content=t.content, timestamp=t.timestamp, saved=False) for t in buffer]
        if until is not None:
            until = until if until.tzinfo else until.replace(tzinfo=timezone.utc)
            lines = [x for x in lines if x.timestamp <= until]
        lines.reverse()
        return SessionTranscriptResponse(
            items=lines[offset : offset + limit], total=len(lines), limit=limit, offset=offset
        )

    async def list(
        self, bank_id: str, *, limit: int = 50, offset: int = 0, q: str | None = None, request_context: RequestContext
    ) -> SessionListResponse:
        engine = self._engine
        await self._authorize(bank_id, request_context, read=BankReadOperation.LIST_SESSIONS)
        await engine._require_bank_exists(bank_id)  # 404, not an empty page, like the other bank reads
        backend = await engine._get_backend()
        where = "bank_id = $1"
        args: list[Any] = [bank_id]
        if q:
            args.append(f"%{q.lower()}%")
            where += f" AND (LOWER(session_id) LIKE ${len(args)}"
            # "#123" (or "123") also finds the session that got note 123: a note the agent showed
            # the user leads back to its conversation.
            if number := NOTE_SEARCH_RE.fullmatch(q.strip()):
                args.append(json.dumps([{"number": int(number.group(1))}]))
                where += f" OR notes @> ${len(args)}::jsonb"
            where += ")"
        async with acquire_with_retry(backend) as conn:
            total = int(await conn.fetchval(f"SELECT COUNT(*) FROM {fq_table('sessions')} WHERE {where}", *args))
            rows = await conn.fetch(
                f"""
                SELECT {self._SUMMARY_COLUMNS} FROM {fq_table("sessions")} WHERE {where}
                ORDER BY updated_at DESC LIMIT ${len(args) + 1} OFFSET ${len(args) + 2}
                """,
                *args,
                limit,
                offset,
            )
            return SessionListResponse(
                items=[self._summary(conn, r) for r in rows], total=total, limit=limit, offset=offset
            )

    async def delete(self, bank_id: str, session_id: str, *, request_context: RequestContext) -> None:
        """Delete the session: its notes and the turns not saved yet. The document it saved stays: that
        is memory now, and is deleted as a document. A check or save still queued for it finds no
        session and does nothing."""
        engine = self._engine
        await self._authorize(bank_id, request_context, write=BankWriteOperation.DELETE_SESSION)
        backend = await engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            status = await conn.execute(
                f"DELETE FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2", bank_id, session_id
            )
        if status.endswith(" 0"):
            raise SessionNotFoundError(session_id)
