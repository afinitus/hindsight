"""Request and response shapes of the sessions API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MessageRole = Literal["user", "assistant", "tool", "system"]

MAX_MESSAGES_PER_APPEND = 500
MAX_EVENT_TEXT = 100_000


class ToolCallFunction(BaseModel):
    # Its own title: the Rust client names types by title, and "Name" was already a bank-search
    # trace's enum, so the CLI rejected every tool name ("unknown variant `edit_file`").
    name: str = Field(max_length=256, title="ToolName")
    arguments: str | dict[str, Any] = Field(
        description="The tool's arguments: a JSON object, or the JSON string OpenAI sends."
    )


class ToolCall(BaseModel):
    id: str = Field(min_length=1, max_length=256, description="Matched by the `tool` message that answers it.")
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ContentPart(BaseModel):
    """A part of a message's content, as in the OpenAI format. Only text parts are read."""

    type: str
    text: str | None = None


class SessionMessage(BaseModel):
    """One message of the conversation, in the OpenAI chat format most agents already keep, plus the
    client's own `id`. Unknown keys (a name, reasoning, ...) are ignored, so a client can send the
    messages it already has as they are."""

    id: str = Field(
        min_length=1,
        max_length=256,
        description="The client's id for this message, unique in the session. Sending it again is a no-op: "
        "an append that is retried after a lost response stores nothing twice.",
    )
    role: MessageRole
    content: str | list[ContentPart] | None = Field(
        default=None, description="What was said: a string, or a list of parts whose text parts are read."
    )
    tool_calls: list[ToolCall] | None = Field(default=None, description="The tools an assistant message calls.")
    tool_call_id: str | None = Field(
        default=None, max_length=256, description="On a `tool` message: the call it answers."
    )
    is_error: bool = Field(default=False, description="On a `tool` message: the tool failed.")


class SessionOptions(BaseModel):
    """How the session is set up. Applied when an append creates the session; later appends that
    carry options update the fields they set."""

    document_id: str | None = Field(
        default=None,
        max_length=512,
        description="The document the conversation is saved into. Defaults to `session:<session_id>`. "
        "Fixed once the session exists.",
    )
    live: bool | None = Field(
        default=None,
        description="Hindsight follows the session live and may send notes back when memory records a decision "
        "the work goes against. Off by default: the session is only saved.",
    )
    retain: Literal["turns", "idle", "off"] | None = Field(
        default=None,
        description="When the conversation is saved into its document: every few turns (the server's "
        "`HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS`, 10 by default) and when the session goes idle (`turns`, the "
        "default), only when the session goes idle (`idle`: one extraction for the whole session), or never (`off`).",
    )
    tags: list[str] | None = Field(default=None, description="Tags the saved document gets.")
    context: str | None = Field(
        default=None,
        max_length=2000,
        description="How extraction should read the saved conversation (who is speaking). A generic "
        "user/assistant description by default.",
    )
    strategy: str | None = Field(default=None, max_length=256, description="The retain strategy saves use.")
    observation_scopes: Literal["per_tag", "combined", "all_combinations", "shared"] | list[list[str]] | None = Field(
        default=None,
        description="How observations built from the saved conversation are scoped, as on retain. The bank's "
        "default when unset.",
    )
    metadata: dict[str, str] | None = Field(
        default=None,
        description="Free-form labels, merged across appends and copied onto the saved document. "
        "`harness` names the client (e.g. `claude-code`): the UI shows its logo.",
    )


class FileChange(BaseModel):
    """One file the work changed, by name and size of change: never its code."""

    path: str = Field(min_length=1, max_length=1024)
    added: int = Field(default=0, ge=0, description="Lines added.")
    removed: int = Field(default=0, ge=0, description="Lines removed.")


class SessionState(BaseModel):
    files: list[FileChange] | None = Field(
        default=None,
        max_length=500,
        description="For a coding agent: the files it changed so far, with lines added and removed (as "
        "`git diff --numstat` prints them). Names and counts only, no code: a check reads which files the "
        "work touches.",
    )


class SessionAppendRequest(BaseModel):
    messages: list[SessionMessage] = Field(default_factory=list, max_length=MAX_MESSAGES_PER_APPEND)
    state: SessionState | None = Field(
        default=None,
        description="What the work looks like after these messages, said by no one. Never saved into memory.",
    )
    turn_end: bool = Field(
        default=False,
        description="The assistant finished its turn after these messages: the turn is saved into memory "
        "(with `retain: turns`). Sent again with nothing new in between, it is the same turn end.",
    )
    ack: int | None = Field(
        default=None,
        ge=0,
        description="The `seq` of the last note this client delivered. The response carries the notes after it. "
        "Omit it to get every note the session has not had acknowledged.",
    )
    session: SessionOptions | None = None


class SessionNoteSource(BaseModel):
    """Where a note comes from, so the agent can check it before acting on it."""

    document_id: str
    quote: str = Field(default="", description="The source's own sentence closest to the note, verbatim.")
    mentioned_at: datetime | None = None


class SessionNote(BaseModel):
    """A note for the agent."""

    seq: int = Field(description="Its position among the session's notes: acknowledge it by sending it back as `ack`.")
    number: int = Field(
        description="Its number in the bank: what the agent is shown and names in its reply, and what "
        "finds the session again."
    )
    text: str
    source: SessionNoteSource | None = None


class SessionAppendResponse(BaseModel):
    notes: list[SessionNote] = Field(description="Notes after `ack`, oldest first.")
    checking: bool = Field(description="A check is queued or running: another note may still come.")


class SessionSummary(BaseModel):
    session_id: str
    document_id: str
    live: bool
    retain: str
    message_count: int = Field(description="Messages the client sent.")
    check_count: int = Field(description="Moments the watcher checked against memory.")
    note_count: int
    credit_count: int = Field(
        description="Notes the agent told the user it used, each counted once: assistant lines carrying "
        "`**Thanks to Hindsight thought #<note number>**`."
    )
    dismissed_count: int = Field(
        description="Notes the agent told the user it did not need or found wrong, each counted once: "
        "assistant lines carrying `🧠 Hindsight thought #<note number> — ...`."
    )
    saved_turns: int = Field(description="Lines of the conversation saved into its document so far.")
    unsaved_turns: int = Field(description="Lines waiting for the next save.")
    acked_note: int = Field(description="The `seq` of the last note the client delivered.")
    checking: bool
    created_at: datetime
    last_event_at: datetime | None = Field(default=None, description="When the client last sent something.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionListResponse(BaseModel):
    items: list[SessionSummary]
    total: int
    limit: int
    offset: int


class SessionSettings(BaseModel):
    """What a session keeps of its options (the `settings` column): the defaults applied, later
    appends' options merged over it."""

    live: bool = False
    retain: Literal["turns", "idle", "off"] = "turns"
    tags: list[str] | None = None
    context: str | None = None
    strategy: str | None = None
    observation_scopes: Literal["per_tag", "combined", "all_combinations", "shared"] | list[list[str]] | None = None


class SavedTurn(BaseModel):
    """One line of the transcript a save writes into the session's document."""

    role: str
    content: str
    timestamp: str


NoteVerdict = Literal["used", "not_needed", "wrong"]


class NoteFeedback(BaseModel):
    """What the agent said a note did for its work, read from the line it writes about the note."""

    verdict: NoteVerdict = Field(
        description="used: it changed the work; not_needed: the agent already did it or it does not "
        "apply; wrong: its source does not say it, or it is outdated"
    )
    reason: str = Field(default="", description="The agent's own words: what it did, or why not")


class TraceStep(BaseModel):
    """One step reflect took for the check: a search it ran, or a model call and what it decided."""

    kind: str = Field(description="search, or the model call's scope (e.g. decision_pick, final).")
    ms: int
    detail: str = Field(default="", description="The search's query and how many memories it found, or the decision.")


class TraceMemory(BaseModel):
    id: str
    text: str


class NoteTrace(BaseModel):
    """How the server made a note, step by step. Kept for notes only: they are few."""

    question: str = Field(description="headsup (a new request) or conflict (a step of the work).")
    context: str = Field(description="What reflect was told about the work, as sent (cut at 4000 characters).")
    search_queries: list[str]
    steps: list[TraceStep] = Field(description="Reflect's searches and model calls, in order.")
    memories: list[TraceMemory] = Field(description="The memories the note was written from.")
    answer: str = Field(description="What reflect wrote, before the note went out.")
    quote_score: float | None = Field(default=None, description="How well the source sentence matches the note.")
    reflect_ms: int
    gate_ms: int | None = None


class NoteLog(BaseModel):
    """A note as the session keeps it (the ``notes`` column)."""

    seq: int = Field(description="Its position among the session's notes, from 1.")
    number: int = Field(description="Its number in the bank.")
    text: str
    trigger: str = Field(description="What it answered: task, plan, command, edit or failure.")
    moment: str = Field(default="", description="The moment the check judged, in short (never code).")
    gate: float | None = Field(
        default=None, description="The decision model's probability that the note was worth sending."
    )
    memory_ids: list[str]
    source: SessionNoteSource | None = None
    trace: NoteTrace | None = None
    created_at: datetime
    handed_at: datetime | None = Field(default=None, description="When it first went back to the client.")
    # Set once the agent writes its line about the note (see sessions.service.note_feedback).
    feedback: NoteFeedback | None = None


class CheckRecord(BaseModel):
    """One moment the watcher saw, as the session keeps its latest ones (``recent_checks``): checked or
    not, and how it ended. Enough to see why a moment got a thought or not, never what memory said."""

    at: datetime = Field(description="When it ended: the check's answer, or when the moment was set aside.")
    seen_at: datetime | None = Field(default=None, description="When the watcher saw the moment.")
    started_at: datetime | None = Field(default=None, description="When the check began (after the settle wait).")
    trigger: str
    moment: str = Field(description="The moment in short: the request or command, or the file an edit touched.")
    outcome: str = Field(
        description="note, silent, repeat, dropped, error, `skipped: <why>` (taken but not checked), or "
        "`not checked: <why>` (set aside before a check: replaced by a newer moment, the request's thoughts used up)."
    )
    gate: float | None = Field(default=None, description="The decision model's send probability, when it was asked.")
    ms: int | None = Field(default=None, description="How long the check took.")
    note_number: int | None = None


class SessionDetail(SessionSummary):
    """One session: its summary, what the agent is working on, and every note with the agent's verdict."""

    request: str = Field(default="", description="The user's latest request, as the watcher reads it.")
    files: list[FileChange] = Field(default_factory=list, description="The files the work changed so far.")
    checks: dict[str, int] = Field(
        default_factory=dict,
        description="How the checks ended, by outcome: `note`, `silent` (memory had nothing), `dropped` (the "
        "decision model held the note back), `repeat`, `error`, and `skipped: <why>`.",
    )
    notes: list[NoteLog] = Field(description="Oldest first.")
    recent_checks: list[CheckRecord] = Field(description="The latest checks, oldest first.")
    turns_since_save: int = Field(description="Turns ended since the last save.")
    save_every_turns: int = Field(description="The save comes once this many turns have ended (`retain: turns`).")


class TranscriptLine(BaseModel):
    role: str = Field(description="user, assistant, or action (one line per tool call: the tool and its target).")
    content: str
    timestamp: datetime
    saved: bool = Field(description="Already in the session's document; false while it waits for the next save.")


class SessionTranscriptResponse(BaseModel):
    """The conversation as the session saves it: what was said, and one line per tool call (never its
    output). Read from the session's document plus the lines not saved yet."""

    items: list[TranscriptLine] = Field(description="Newest first.")
    total: int
    limit: int
    offset: int
