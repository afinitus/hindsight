"""Sessions: the append protocol, the watcher's checks and notes, and saving into the document.

The task backend is synchronous here, so a check or save an append queues runs before the append
returns. Reflect, retain and the decision model are stubbed: what they do with a moment is tested
elsewhere; this is about what the session does around them.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Any

import pytest

from hindsight_api.engine.response_models import LLMCallTrace, MemoryFact, ReflectResult, TokenUsage
from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions, SessionState


def _bank() -> str:
    return f"sess-{uuid.uuid4().hex[:10]}"


def _req(*steps: dict, ack: int | None = None, **session) -> SessionAppendRequest:
    """One step per dict, for brevity (`text`; `tool`+`call_id`+`input`; `kind: tool_result`;
    `kind: state`; `kind: turn_end`), sent the way a client sends them: as OpenAI-style messages."""
    messages: list[SessionMessage] = []
    state, turn_end = None, False
    for e in steps:
        kind = e.get("kind", "message")
        if kind == "message":
            messages.append(SessionMessage(id=e["id"], role=e["role"], content=e["text"]))
        elif kind == "tool_call":
            call = {"id": e["call_id"], "function": {"name": e["tool"], "arguments": json.dumps(e["input"])}}
            messages.append(SessionMessage(id=e["id"], role="assistant", tool_calls=[call]))
        elif kind == "tool_result":
            messages.append(
                SessionMessage(
                    id=e["id"],
                    role="tool",
                    tool_call_id=e["call_id"],
                    content=e["text"],
                    is_error=e.get("is_error", False),
                )
            )
        elif kind == "state":
            state = SessionState(**e["data"])
        elif kind == "turn_end":
            turn_end = True
    return SessionAppendRequest(
        messages=messages,
        state=state,
        turn_end=turn_end,
        ack=ack,
        session=SessionOptions(**session) if session else None,
    )


def _edit(n: str, new_text: str) -> tuple[dict, dict]:
    """An edit call and its result: the moment is judged by the call's own new text."""
    return (
        {
            "id": f"e{n}",
            "role": "assistant",
            "kind": "tool_call",
            "tool": "Edit",
            "call_id": f"c{n}",
            "input": {"file_path": "p", "new_string": new_text},
        },
        {"id": f"r{n}", "role": "tool", "kind": "tool_result", "call_id": f"c{n}", "text": "ok"},
    )


_JSON_COLUMNS = {
    "buffer",
    "seen_ids",
    "notes",
    "checks",
    "recent_checks",
    "watch_state",
    "save_plan",
    "settings",
    "metadata",
}


async def _column(memory, bank: str, session: str, column: str) -> Any:
    """One column of the session's row, JSON parsed (the tests' only look under the API)."""
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        value = await conn.fetchval(
            f"SELECT {column} FROM sessions WHERE bank_id = $1 AND session_id = $2", bank, session
        )
        return conn.parse_json(value) if column in _JSON_COLUMNS else value


def _reflect_stub(answers: list[tuple[str, list[str]]], calls: list[dict]):
    """reflect_async that answers in order; each answer is (text, memory ids)."""

    async def reflect_async(**kwargs):
        calls.append(kwargs)
        text, ids = answers.pop(0) if answers else ("", [])
        return ReflectResult(
            text=text,
            abstained=not text,
            based_on={"observation": [MemoryFact(id=i, text="rule", fact_type="observation") for i in ids]},
            usage=TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110),
            llm_trace=[LLMCallTrace(scope="decision_pick", duration_ms=5, detail="none=0.90")],
        )

    return reflect_async


class _Gate:
    """A decision model that answers the note gate with a fixed P(send), or raises."""

    def __init__(self, send: float | None) -> None:
        self.send = send
        self.calls: list[str] = []

    async def choose(self, state: str, instructions: str, options: dict[str, str | None], scope: str):
        self.calls.append(state)
        assert scope == "session_note_gate" and set(options) == {"send", "drop"}
        if self.send is None:
            raise RuntimeError("decision model down")
        return {"send": self.send, "drop": 1 - self.send}


@pytest.fixture(autouse=True)
def _host_never_busy(monkeypatch):
    """Checks skip on a loaded host (watch.host_busy); the tests must not depend on this machine's load."""
    from hindsight_api.engine.sessions import watch

    monkeypatch.setattr(watch, "BUSY_LOAD_PER_CPU", float("inf"))


@pytest.fixture(autouse=True)
def _no_decision_model(request, monkeypatch):
    """No decision model unless a test sets one: a written note then goes out, whatever the env says."""
    if "memory" in request.fixturenames:
        monkeypatch.setattr(request.getfixturevalue("memory"), "_reflect_decision_model", lambda: None)


def _env(monkeypatch, name: str, value: str) -> None:
    """A server setting for this test only (the config cache is cleared again after it)."""
    from hindsight_api.config import clear_config_cache

    monkeypatch.setenv(name, value)
    clear_config_cache()


@pytest.fixture(autouse=True)
def _fresh_config():
    from hindsight_api.config import clear_config_cache

    yield
    clear_config_cache()


def _record_retains(memory, monkeypatch) -> list[dict]:
    submitted: list[dict] = []

    async def submit_async_retain(bank_id, contents, **kwargs):
        submitted.append({"bank_id": bank_id, "contents": contents, **kwargs})
        return {"operation_id": kwargs.get("operation_id")}

    monkeypatch.setattr(memory, "submit_async_retain", submit_async_retain)
    return submitted


def _lines(item: dict) -> list[tuple[str, str]]:
    return [(t["role"], t["content"]) for t in (json.loads(line) for line in item["content"].split("\n"))]


async def test_append_takes_each_message_once_and_a_retry_stores_nothing_twice(memory, request_context):
    bank = _bank()
    s = memory.sessions
    r = await s.append(
        bank,
        "s1",
        _req({"id": "a", "role": "user", "text": "hi"}, {"id": "b", "role": "assistant", "text": "hello"}),
        request_context=request_context,
    )
    assert r.notes == [] and not r.checking
    # The response was lost: the client sends the same messages again, plus a new one (twice).
    await s.append(
        bank,
        "s1",
        _req(
            {"id": "a", "role": "user", "text": "hi"},
            {"id": "b", "role": "assistant", "text": "hello"},
            {"id": "c", "role": "user", "text": "next"},
            {"id": "c", "role": "user", "text": "next"},
        ),
        request_context=request_context,
    )
    buffer = await _column(memory, bank, "s1", "buffer")
    assert [(t["role"], t["content"]) for t in buffer] == [("user", "hi"), ("assistant", "hello"), ("user", "next")]
    assert await _column(memory, bank, "s1", "seen_ids") == ["a", "b", "c"]
    summary = await s.get(bank, "s1", request_context=request_context)
    assert summary.message_count == 3 and summary.unsaved_turns == 3 and summary.saved_turns == 0
    assert summary.document_id == "session:s1" and not summary.live


async def test_openai_style_messages_are_buffered_and_a_turn_end_counts_once(memory, api_client):
    """A client sends the messages it keeps as they are: content parts, tool calls with their arguments
    as a JSON string, tool messages, extra keys it does not know about. Tool output is not kept."""
    bank = _bank()
    url = f"/v1/default/banks/{bank}/sessions/s1/events"
    body = {
        "messages": [
            {
                "id": "m1",
                "role": "user",
                "content": [{"type": "text", "text": "Fix the rounding of half cents"}],
                "name": "dan",
            },
            {
                "id": "m2",
                "role": "assistant",
                "content": "Looking at it.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command": "ls"}'},
                    },
                    {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": "not json"}},
                ],
            },
            {"id": "m3", "role": "tool", "tool_call_id": "c1", "content": "pay.py"},
        ],
        "turn_end": True,
        "session": {"retain": "idle"},
    }
    assert (await api_client.post(url, json=body)).status_code == 200
    buffer = await _column(memory, bank, "s1", "buffer")
    assert [(t["role"], t["content"]) for t in buffer] == [
        ("user", "Fix the rounding of half cents"),
        ("assistant", "Looking at it."),
        ("action", "terminal ls"),
        ("action", "write_file"),
    ]
    # Retried whole, then a turn end alone: nothing new happened, so it is the same turn end.
    await api_client.post(url, json=body)
    await api_client.post(url, json={"turn_end": True})
    assert await _column(memory, bank, "s1", "turns_since_save") == 1
    assert await _column(memory, bank, "s1", "last_turn_end") == "m3"
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()["message_count"] == 3
    # A new message, then its turn end: a second turn.
    await api_client.post(
        url, json={"messages": [{"id": "m4", "role": "assistant", "content": "Done."}], "turn_end": True}
    )
    assert await _column(memory, bank, "s1", "turns_since_save") == 2


async def test_a_message_carrying_a_nul_is_stored_without_it(memory, request_context):
    """jsonb rejects U+0000: a message with one used to fail the whole append (a 500)."""
    bank = _bank()
    s = memory.sessions
    await s.append(
        bank,
        "s1",
        _req(
            {"id": "u", "role": "user", "text": "bin\x00ary"},
            {"id": "r", "role": "tool", "kind": "tool_result", "call_id": "x", "text": "bin\x00ary"},
            live=True,
        ),
        request_context=request_context,
    )
    assert [t["content"] for t in await _column(memory, bank, "s1", "buffer")] == ["binary"]


async def test_the_files_the_client_sends_are_kept_and_shown(memory, request_context, api_client):
    """Names and line counts only, never code; the latest list replaces the last."""
    bank, s = _bank(), memory.sessions
    files = [{"path": "pay/rounding.py", "added": 3, "removed": 1}]
    await s.append(
        bank,
        "s1",
        _req({"kind": "state", "data": {"files": files}}, live=True, retain="off"),
        request_context=request_context,
    )
    detail = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()
    assert detail["files"] == files
    await s.append(
        bank,
        "s1",
        _req({"kind": "state", "data": {"files": [{"path": "pay/other.py", "added": 1}]}}),
        request_context=request_context,
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert [(f.path, f.added, f.removed) for f in detail.files] == [("pay/other.py", 1, 0)]
    # A session that is not watched keeps no files.
    await s.append(
        bank, "s2", _req({"kind": "state", "data": {"files": files}}, retain="off"), request_context=request_context
    )
    assert (await s.get(bank, "s2", request_context=request_context)).files == []


async def test_the_agent_telling_the_user_about_notes_is_counted_once(memory, request_context, monkeypatch):
    """The agent names each note by number: one it used, one it did not need. Each note counts once
    however often it is named or the turn is resent; a number that is not a note of this session,
    and a user quoting the line, do not count."""
    bank = _bank()
    s = memory.sessions
    answers = [
        ("Before you change units.py: K is 1024.", [str(uuid.uuid4())]),
        ("Email is never masked.", [str(uuid.uuid4())]),
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    ask = {"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    await s.append(bank, "s1", _req(*_edit("1", "mask(email)")), request_context=request_context)
    used, unneeded = [n.number for n in (await s.get(bank, "s1", request_context=request_context)).notes]
    reply = (
        f"> 🧠 **From Hindsight memory (live session #{used})** — K is 1024, so I kept it.\n"
        f"> 🧠 **Hindsight note (live session #{unneeded})** — email masking; not needed here.\n"
        f"Again: **From Hindsight memory (live session #{used})** — and #999 is not a note: "
        "**From Hindsight memory (live session #999)**"
    )
    steps = (
        {"id": "q", "role": "user", "text": f"why **From Hindsight memory (live session #{unneeded})**?"},
        {"id": "a", "role": "assistant", "text": reply},
    )
    await s.append(bank, "s1", _req(*steps), request_context=request_context)
    await s.append(bank, "s1", _req(*steps), request_context=request_context)
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.credit_count, summary.dismissed_count) == (1, 1)

    # One line naming two notes credits both; a note first called not needed, then used, counts as used.
    later = {
        "id": "a2",
        "role": "assistant",
        "text": f"> 🧠 **From Hindsight memory (live session #{used} / #{unneeded})** — I masked nothing after all.",
    }
    await s.append(bank, "s1", _req(later), request_context=request_context)
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.credit_count, summary.dismissed_count) == (2, 0)
    assert [n.feedback.verdict for n in summary.notes if n.feedback] == ["used", "used"]


async def test_thought_lines_give_each_note_its_verdict_and_set_aside_what_was_not_needed(
    memory, request_context, monkeypatch
):
    """The coding-agents plugin has the agent name notes as Hindsight thoughts: those count the same."""
    from hindsight_api.engine.sessions.watch import WatchState

    bank = _bank()
    s = memory.sessions
    answers = [
        ("Before you change units.py: K is 1024.", [str(uuid.uuid4())]),
        ("Email is never masked.", [str(uuid.uuid4())]),
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    await s.append(
        bank,
        "s1",
        _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, live=True, retain="off"),
        request_context=request_context,
    )
    await s.append(bank, "s1", _req(*_edit("1", "mask(email)")), request_context=request_context)
    used, unneeded = [n.number for n in (await s.get(bank, "s1", request_context=request_context)).notes]
    reply = (
        f"> 🧠 **Thanks to Hindsight thought #{used}**, I kept K at 1024.\n"
        f"> 🧠 Hindsight thought #{unneeded} — email masking; no change: no email here."
    )
    await s.append(bank, "s1", _req({"id": "a", "role": "assistant", "text": reply}), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert (detail.credit_count, detail.dismissed_count) == (1, 1)
    # The note it set aside is kept so later checks are told not to raise it again.
    state = WatchState.model_validate(await _column(memory, bank, "s1", "watch_state"))
    assert state.set_aside == ["Email is never masked."]
    assert state.found_wrong == []  # "no change" is not "wrong": a later conflict may still speak
    # Each note carries what the agent made of it, in the agent's own words.
    feedback = {n.number: n.feedback for n in detail.notes}
    assert (feedback[used].verdict, feedback[used].reason) == ("used", "I kept K at 1024.")
    assert (feedback[unneeded].verdict, feedback[unneeded].reason) == ("not_needed", "no email here.")
    # The saved reply leaves out the lines about notes.
    assert all("Hindsight thought" not in t["content"] for t in await _column(memory, bank, "s1", "buffer"))


async def test_a_check_that_runs_too_long_gives_up_and_the_session_goes_on(memory, request_context, monkeypatch):
    """A note after the agent has moved on is no use: a check past CHECK_TIMEOUT_S is counted as an error."""
    from hindsight_api.engine.sessions import service as svc

    monkeypatch.setattr(svc, "CHECK_TIMEOUT_S", 0.2)

    async def slow_reflect(**kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(memory, "reflect_async", slow_reflect)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, live=True, retain="off"),
        request_context=request_context,
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"error": 1} and detail.notes == [] and detail.check_count == 1


async def test_without_live_no_check_runs(memory, request_context, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("note", [])], calls))
    bank = _bank()
    r = await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "a", "role": "user", "text": "Fix the rounding bug in it"}),
        request_context=request_context,
    )
    assert calls == [] and r.notes == [] and not r.checking


async def test_a_note_is_delivered_until_acked_and_never_repeated(memory, request_context, monkeypatch):
    calls: list[dict] = []
    m1 = str(uuid.uuid4())
    answers = [
        ("Before you change pay/rounding.py: half cents round down.", [m1]),  # the heads-up
        ("You used HALF_UP; the rule is HALF_DOWN.", [m1]),  # an edit against it: said once
        ("Still HALF_UP.", [m1]),  # the same memory again: not said twice
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, calls))
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, live=True, retain="off"),
        request_context=request_context,
    )
    # The check ran during the append (synchronous backend); the note comes back on the next append.
    assert calls and calls[0]["abstain"] is True and calls[0]["query"].startswith("Before I start")
    assert calls[0]["abstain_at"] == 0.5  # a heads-up abstains sooner than a conflict check
    assert calls[0]["fact_types"] == ["observation"] and calls[0]["exclude_mental_models"] is True
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"note": 1} and [(n.seq, n.trigger) for n in detail.notes] == [(1, "task")]
    assert detail.notes[0].memory_ids == [m1] and detail.notes[0].handed_at is None

    r = await s.append(bank, "s1", _req(), request_context=request_context)
    assert [n.seq for n in r.notes] == [1] and r.notes[0].text.startswith("Before you change")
    handed = (await s.get(bank, "s1", request_context=request_context)).notes[0].handed_at
    assert handed is not None
    # Not acked yet: it comes back, as a lost response needs, and keeps its first hand-off time.
    assert [n.seq for n in (await s.append(bank, "s1", _req(), request_context=request_context)).notes] == [1]
    assert (await s.get(bank, "s1", request_context=request_context)).notes[0].handed_at == handed
    assert (await s.append(bank, "s1", _req(ack=1), request_context=request_context)).notes == []

    await s.append(bank, "s1", _req(*_edit("1", "HALF_UP"), ack=1), request_context=request_context)
    r = await s.append(bank, "s1", _req(ack=1), request_context=request_context)
    assert [n.text for n in r.notes] == ["You used HALF_UP; the rule is HALF_DOWN."]
    assert "ALREADY TOLD ME:\nBefore you change pay/rounding.py" in calls[1]["context"]
    assert calls[1]["search_queries"] == ["Change to p:\nHALF_UP"]
    assert calls[1]["abstain_at"] is None

    await s.append(bank, "s1", _req(*_edit("2", "HALF_UP  # still")), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"note": 2, "repeat": 1}
    assert (detail.check_count, detail.note_count) == (3, 2) and not detail.checking
    assert detail.acked_note == 1  # the client acknowledged the heads-up only


async def test_a_client_that_lost_its_ack_is_not_handed_old_notes_again(memory, request_context, monkeypatch):
    """Live: a reboot wiped the plugin's state, it sent ack 0, and every note of the session came back."""
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("Half cents round down.", [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    assert [n.seq for n in (await s.append(bank, "s1", _req(), request_context=request_context)).notes] == [1]
    await s.append(bank, "s1", _req(ack=1), request_context=request_context)
    # Now the client forgets: ack 0, on an append and on a poll.
    assert (await s.append(bank, "s1", _req(ack=0), request_context=request_context)).notes == []
    more = _req({"id": "3", "role": "assistant", "text": "Done."}, ack=0)
    assert (await s.append(bank, "s1", more, request_context=request_context)).notes == []


async def test_an_abstained_check_is_counted_silent(memory, request_context, monkeypatch):
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], []))
    bank = _bank()
    r = await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, live=True),
        request_context=request_context,
    )
    detail = await memory.sessions.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"silent": 1} and detail.check_count == 1 and r.notes == []


async def test_a_failed_check_is_counted_and_the_session_goes_on(memory, request_context, monkeypatch):
    async def broken(**_):
        raise RuntimeError("provider down")

    monkeypatch.setattr(memory, "reflect_async", broken)
    bank = _bank()
    r = await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, live=True),
        request_context=request_context,
    )
    detail = await memory.sessions.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"error": 1} and r.notes == [] and detail.message_count == 1


async def test_a_note_carrying_a_credential_is_dropped_before_the_gate(memory, request_context, monkeypatch):
    """Beta: a memory handed the agent an app password in plain text."""
    gate = _Gate(send=1.0)
    monkeypatch.setattr(memory, "_reflect_decision_model", lambda: gate)
    secret = "The sheepit password is hunter2x9 and no username is required."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(secret, [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Render the scene on the sheepit farm tonight"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"dropped": 1} and detail.notes == [] and gate.calls == []


async def test_a_note_already_sent_word_for_word_is_a_repeat(memory, request_context, monkeypatch):
    """A heads-up does not use its memory up, but the same words never go out twice."""
    rule = "Before you change units.py: K is 1024, never 1000."
    answers = [(rule, [str(uuid.uuid4())]), (rule, [str(uuid.uuid4())])]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the unit sizes in units.py"}, live=True, retain="off"),
        request_context=request_context,
    )
    await s.append(bank, "s1", _req(*_edit("1", "K = 1000")), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {"note": 1, "repeat": 1} and [n.text for n in detail.notes] == [rule]


@pytest.mark.parametrize(
    ("send", "outcome"),
    [
        (0.8, "note"),
        (0.5, "note"),  # at the bar it goes out
        (0.2, "dropped"),
        (None, "dropped"),  # the gate failed: a note that cannot be judged is not worth an interruption
    ],
)
async def test_the_decision_model_decides_whether_a_written_note_goes_out(
    memory, request_context, monkeypatch, send, outcome
):
    gate = _Gate(send)
    monkeypatch.setattr(memory, "_reflect_decision_model", lambda: gate)
    note = "Before you change pay/rounding.py: half cents round down."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {outcome: 1} and detail.check_count == 1
    assert [n.text for n in detail.notes] == ([note] if outcome == "note" else [])
    assert detail.note_count == (1 if outcome == "note" else 0)
    # The gate read the request and the note itself.
    assert len(gate.calls) == 1 and "Fix the half cent rounding" in gate.calls[0] and note in gate.calls[0]
    # A dropped note was never sent: a later check may still say it.
    state = await _column(memory, bank, "s1", "watch_state")
    assert state["sent"] == ([note] if outcome == "note" else [])


async def test_a_turn_end_saves_the_buffered_turns_into_the_document(memory, request_context, monkeypatch):
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    turn = (
        {"id": "1", "role": "user", "text": "Keep the retries at 7 please"},
        {
            "id": "2",
            "role": "assistant",
            "kind": "tool_call",
            "tool": "Edit",
            "call_id": "e",
            "input": {"file_path": "a.py"},
        },
        {"id": "3", "role": "tool", "kind": "tool_result", "call_id": "e", "text": "done"},
        {"id": "4", "role": "assistant", "text": "Set to 7."},
    )
    await s.append(bank, "s1", _req(*turn, tags=["team:a"], metadata={"repo": "x"}), request_context=request_context)
    assert submitted == []  # no turn end yet: nothing is saved
    await s.append(bank, "s1", _req({"kind": "turn_end"}), request_context=request_context)
    assert len(submitted) == 1
    item = submitted[0]["contents"][0]
    assert _lines(item) == [
        ("system", "REF-ID: session:s1"),
        ("user", "Keep the retries at 7 please"),
        ("action", "Edit a.py"),
        ("assistant", "Set to 7."),
    ]
    assert item["document_id"] == "session:s1" and item["update_mode"] == "append"
    assert item["tags"] == ["team:a"] and item["metadata"]["repo"] == "x" and item["metadata"]["session_id"] == "s1"
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.saved_turns, summary.unsaved_turns) == (3, 0)
    assert await _column(memory, bank, "s1", "save_plan") is None
    assert await _column(memory, bank, "s1", "turns_since_save") == 0

    # The next turn appends only what is new, without the header, under a new operation id.
    await s.append(
        bank,
        "s1",
        _req({"id": "6", "role": "user", "text": "And what about the request timeout?"}, {"kind": "turn_end"}),
        request_context=request_context,
    )
    assert len(submitted) == 2
    assert _lines(submitted[1]["contents"][0]) == [("user", "And what about the request timeout?")]
    assert submitted[1]["operation_id"] != submitted[0]["operation_id"]
    assert (await s.get(bank, "s1", request_context=request_context)).saved_turns == 4


async def test_a_save_is_queued_only_every_n_turns(memory, request_context, monkeypatch):
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "2")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "first"}, {"kind": "turn_end"}),
        request_context=request_context,
    )
    # The same turn end again (a retry, a second hook): still one turn.
    await s.append(bank, "s1", _req({"kind": "turn_end"}), request_context=request_context)
    assert submitted == [] and await _column(memory, bank, "s1", "turns_since_save") == 1
    await s.append(
        bank,
        "s1",
        _req({"id": "2", "role": "user", "text": "second"}, {"kind": "turn_end"}),
        request_context=request_context,
    )
    assert len(submitted) == 1
    assert _lines(submitted[0]["contents"][0])[1:] == [("user", "first"), ("user", "second")]
    assert await _column(memory, bank, "s1", "turns_since_save") == 0


async def test_a_long_turn_is_saved_without_waiting_for_its_end(memory, request_context, monkeypatch):
    """A turn that buffers SAVE_AT_LINES lines without ending is saved anyway."""
    from hindsight_api.engine.sessions import service as svc

    monkeypatch.setattr(svc, "SAVE_AT_LINES", 4)
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    say = lambda i: {"id": str(i), "role": "assistant", "text": f"step {i}"}  # noqa: E731
    await s.append(bank, "s1", _req(*(say(i) for i in range(3))), request_context=request_context)
    assert submitted == []  # 3 lines: under the threshold, and no turn end
    await s.append(bank, "s1", _req(say(3)), request_context=request_context)
    assert len(submitted) == 1  # 4 unsaved: saved mid-turn
    await s.append(bank, "s1", _req(say(4)), request_context=request_context)
    assert len(submitted) == 1  # 1 unsaved since: waits for the next stretch or the turn end


async def test_a_save_that_died_after_submitting_resubmits_the_same_operation(memory, request_context, monkeypatch):
    submitted: list[dict] = []
    fail = [True]

    async def submit_async_retain(bank_id, contents, **kwargs):
        submitted.append({"operation_id": kwargs.get("operation_id"), "lines": _lines(contents[0])})
        if fail:
            fail.pop()
            raise RuntimeError("worker died")
        return {}

    monkeypatch.setattr(memory, "submit_async_retain", submit_async_retain)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}, retain="idle"), request_context=request_context
    )
    with pytest.raises(RuntimeError):
        await s.run_save({"bank_id": bank, "session_id": "s1"})
    plan = await _column(memory, bank, "s1", "save_plan")
    assert plan["count"] == 1 and plan["operation_id"] == submitted[0]["operation_id"]
    # More arrived before the retry: the retried save still covers exactly the planned lines.
    await s.append(bank, "s1", _req({"id": "2", "role": "user", "text": "later"}), request_context=request_context)
    await s.run_save({"bank_id": bank, "session_id": "s1"})
    assert len(submitted) == 2 and submitted[0] == submitted[1]
    assert submitted[1]["lines"] == [("system", "REF-ID: session:s1"), ("user", "hello")]
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.saved_turns, summary.unsaved_turns) == (1, 1)
    # The next save picks up from there.
    await s.run_save({"bank_id": bank, "session_id": "s1"})
    assert len(submitted) == 3 and submitted[2]["operation_id"] != submitted[0]["operation_id"]
    assert submitted[2]["lines"] == [("user", "later")]
    assert await _column(memory, bank, "s1", "buffer") == []
    # Nothing left: a save finds nothing to do.
    await s.run_save({"bank_id": bank, "session_id": "s1"})
    assert len(submitted) == 3


async def test_an_idle_session_saves_what_is_unsaved_and_retain_off_never_does(memory, request_context, monkeypatch):
    """There is no close: a session that went quiet (finished, or its client died mid-turn) is idle,
    and its turns not saved yet are saved then. `idle` saves only then; `off` never."""
    from hindsight_api.worker.exceptions import DeferOperation

    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "a", _req({"id": "1", "role": "user", "text": "hello"}, retain="idle"), request_context=request_context
    )
    await s.append(bank, "a", _req({"kind": "turn_end"}), request_context=request_context)
    assert submitted == []  # `idle`: a turn end does not save
    # On a real queue the idle timer goes back for later: the session only just moved.
    monkeypatch.setattr(memory._task_backend, "can_defer", True)
    with pytest.raises(DeferOperation) as deferred:
        await s.run_idle({"bank_id": bank, "session_id": "a"})
    summary = await s.get(bank, "a", request_context=request_context)
    wait = (deferred.value.exec_date - summary.last_event_at).total_seconds()
    assert wait == 600 and submitted == []  # the default idle window, from the last message
    # Once idle, it queues the save (it runs at once on this test backend).
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    await s.run_idle({"bank_id": bank, "session_id": "a"})
    assert len(submitted) == 1 and "hello" in submitted[0]["contents"][0]["content"]
    # Saved: a later timer finds nothing to do.
    await s.run_idle({"bank_id": bank, "session_id": "a"})
    assert len(submitted) == 1
    await s.append(
        bank, "b", _req({"id": "1", "role": "user", "text": "hello"}, retain="off"), request_context=request_context
    )
    await s.append(bank, "b", _req({"kind": "turn_end"}), request_context=request_context)
    assert len(submitted) == 1


async def test_a_save_that_empties_the_buffer_removes_the_waiting_idle_timer(memory, request_context, monkeypatch):
    """Left in the queue, the timer read as unfinished work for ten minutes after every save."""
    _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}, retain="idle"), request_context=request_context
    )
    backend = await memory._get_backend()

    async def waiting_timers(session_id: str) -> int:
        async with backend.acquire() as conn:
            return int(
                await conn.fetchval(
                    "SELECT count(*) FROM async_operations WHERE bank_id = $1 AND operation_type = 'session_idle' "
                    "AND status = 'pending' AND task_payload->>'session_id' = $2",
                    bank,
                    session_id,
                )
            )

    async with backend.acquire() as conn:
        for sid in ("s1", "other"):
            await conn.execute(
                "INSERT INTO async_operations (operation_id, bank_id, operation_type, status, task_payload) "
                "VALUES ($1, $2, 'session_idle', 'pending', $3::jsonb)",
                uuid.uuid4(),
                bank,
                json.dumps({"session_id": sid}),
            )
    await s.run_save({"bank_id": bank, "session_id": "s1"})
    assert await waiting_timers("s1") == 0
    assert await waiting_timers("other") == 1  # another session's timer is its own


async def test_sessions_are_bank_scoped_and_listed_newest_first(memory, request_context):
    a, b, s = _bank(), _bank(), memory.sessions
    await s.append(a, "same", _req({"id": "1", "role": "user", "text": "in a"}), request_context=request_context)
    await s.append(a, "other", _req({"id": "1", "role": "user", "text": "in a"}), request_context=request_context)
    await s.append(
        b,
        "same",
        _req({"id": "1", "role": "user", "text": "in b"}, {"id": "2", "role": "user", "text": "more"}),
        request_context=request_context,
    )
    listing = await s.list(a, request_context=request_context)
    assert listing.total == 2 and [x.session_id for x in listing.items] == ["other", "same"]
    assert [x.session_id for x in (await s.list(a, q="SAM", request_context=request_context)).items] == ["same"]
    assert (await s.get(a, "same", request_context=request_context)).message_count == 1
    assert (await s.get(b, "same", request_context=request_context)).message_count == 2


async def test_http_routes(api_client):
    bank = _bank()
    r = await api_client.post(
        f"/v1/default/banks/{bank}/sessions/s1/events",
        json={"messages": [{"id": "1", "role": "user", "content": "hi"}], "session": {"metadata": {"harness": "cli"}}},
    )
    assert r.status_code == 200 and r.json() == {"notes": [], "checking": False}
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions")).json()["total"] == 1
    detail = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()
    assert detail["metadata"] == {"harness": "cli"} and detail["message_count"] == 1
    assert (detail["notes"], detail["checks"], detail["files"], detail["unsaved_turns"]) == ([], {}, [], 1)
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/nope")).status_code == 404
    bad = await api_client.post(f"/v1/default/banks/{bank}/sessions/s1/events", json={"messages": [{"role": "user"}]})
    assert bad.status_code == 422


async def test_a_check_waits_for_the_session_to_settle_on_a_queue(memory, request_context, monkeypatch):
    from hindsight_api.engine.sessions.service import CHECK_TASK
    from hindsight_api.worker.exceptions import DeferOperation

    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], calls))
    queued: list[str] = []

    async def queue(task, key, bank_id, session_id, rc):
        queued.append(task)

    monkeypatch.setattr(memory.sessions, "_queue", queue)
    bank = _bank()
    await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, live=True, retain="off"),
        request_context=request_context,
    )
    assert queued == [CHECK_TASK] and calls == []
    # On a real queue the check goes back for later: the session only just moved.
    monkeypatch.setattr(memory._task_backend, "can_defer", True)
    with pytest.raises(DeferOperation) as deferred:
        await memory.sessions.run_check({"bank_id": bank, "session_id": "s1"})
    summary = await memory.sessions.get(bank, "s1", request_context=request_context)
    assert summary.checking  # a moment waits
    wait = (deferred.value.exec_date - summary.last_event_at).total_seconds()
    assert 0.5 < wait <= 1.0 and calls == []  # quiet window, by the database's clock
    # Once it has settled, it runs.
    _env(monkeypatch, "HINDSIGHT_API_SESSION_CHECK_QUIET_MS", "0")
    await memory.sessions.run_check({"bank_id": bank, "session_id": "s1"})
    assert len(calls) == 1
    assert not (await memory.sessions.get(bank, "s1", request_context=request_context)).checking


async def test_a_check_waits_out_a_busy_host_instead_of_being_dropped(memory, request_context, monkeypatch):
    """Skipped as "host busy", most of an hour's checks were lost on a loaded laptop (beta)."""
    from hindsight_api.engine.sessions import watch
    from hindsight_api.worker.exceptions import DeferOperation

    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], calls))

    async def queue(task, key, bank_id, session_id, rc):
        pass

    monkeypatch.setattr(memory.sessions, "_queue", queue)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_CHECK_QUIET_MS", "0")
    bank = _bank()
    ask = {"id": "1", "role": "user", "text": "Fix the rounding bug in money.py"}
    await memory.sessions.append(bank, "s1", _req(ask, live=True), request_context=request_context)
    monkeypatch.setattr(memory._task_backend, "can_defer", True)
    monkeypatch.setattr(watch, "host_busy", lambda: True)
    with pytest.raises(DeferOperation) as deferred:
        await memory.sessions.run_check({"bank_id": bank, "session_id": "s1"})
    assert "settle" in deferred.value.reason and calls == []
    # The load never drops: once the moment has waited the cap, it is checked anyway (beta: two hours
    # of a load that stayed high ran no check at all).
    monkeypatch.setattr(watch, "BUSY_HOST_MAX_WAIT_S", 0)
    await memory.sessions.run_check({"bank_id": bank, "session_id": "s1"})
    assert len(calls) == 1
    assert (await memory.sessions.get(bank, "s1", request_context=request_context)).checks == {"silent": 1}


async def test_delete_removes_the_session(memory, request_context, api_client):
    bank = _bank()
    await memory.sessions.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}), request_context=request_context
    )
    r = await api_client.delete(f"/v1/default/banks/{bank}/sessions/s1")
    assert r.status_code == 200
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).status_code == 404
    assert (await api_client.delete(f"/v1/default/banks/{bank}/sessions/s1")).status_code == 404


async def test_every_session_endpoint_is_validated_and_a_tag_scoped_caller_is_refused(memory, api_client, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from hindsight_api.engine.search.tags import TagGroupLeaf
    from hindsight_api.extensions import ValidationResult

    seen: list[str] = []

    async def record(ctx):
        seen.append(str(ctx.operation))
        return ValidationResult.accept()

    validator = MagicMock()
    validator.validate_bank_read = AsyncMock(side_effect=record)
    validator.validate_bank_write = AsyncMock(side_effect=record)
    validator.validate_create_bank = AsyncMock(return_value=ValidationResult.accept())
    validator.resolve_tag_scope = AsyncMock(return_value=None)
    validator.resolve_write_tag_scope = AsyncMock(return_value=None)
    monkeypatch.setattr(memory, "_operation_validator", validator)

    async def no_retain(*_, **__):
        return {}

    monkeypatch.setattr(memory, "submit_async_retain", no_retain)
    base = f"/v1/default/banks/{_bank()}/sessions"
    assert (
        await api_client.post(f"{base}/s1/events", json={"messages": [{"id": "1", "role": "user", "content": "hi"}]})
    ).status_code == 200
    assert (await api_client.get(base)).status_code == 200
    assert (await api_client.get(f"{base}/s1")).status_code == 200
    assert seen == ["append_session_events", "list_sessions", "get_session"]
    # A caller confined to some tags would see the whole bank through the watcher's notes.
    validator.resolve_tag_scope = AsyncMock(return_value=[TagGroupLeaf(tags=["user:dan"], match="any_strict")])
    refused = await api_client.post(
        f"{base}/s1/events", json={"messages": [{"id": "2", "role": "user", "content": "x"}]}
    )
    assert refused.status_code == 403 and "tag-scoped caller" in refused.json()["detail"]
    assert (await api_client.get(f"{base}/s1")).status_code == 403


def _units_and_chunks(monkeypatch, memory, units: dict[str, dict], chunks: dict[str, str]) -> list[str]:
    """Stub the memory and chunk lookups; returns the chunk ids read, in order."""
    read: list[str] = []

    async def get_memory_unit(bank_id, memory_id, request_context):
        return units.get(memory_id)

    async def get_chunk(chunk_id, *, request_context):
        read.append(chunk_id)
        return {"chunk_text": chunks[chunk_id]}

    async def no_documents(*_, **__):
        raise AssertionError("a note's source is read from its chunks, never a whole document")

    monkeypatch.setattr(memory, "get_memory_unit", get_memory_unit)
    monkeypatch.setattr(memory, "get_chunk", get_chunk)
    monkeypatch.setattr(memory, "get_document", no_documents)
    monkeypatch.setattr(memory, "recall_async", no_documents)
    return read


async def test_a_note_is_quoted_from_the_chunk_that_states_its_rule(memory, request_context, monkeypatch):
    """An observation's source memories each point to a chunk: the newest is not always the one
    stating the rule, so the best sentence across them is quoted."""
    units = {
        "obs": {"text": "Each query gets a fresh session.", "source_memory_ids": ["new", "old"]},
        "new": {"chunk_id": "k-new", "document_id": "doc-new", "mentioned_at": "2026-10-23T10:00:00Z"},
        "old": {"chunk_id": "k-old", "document_id": "doc-old", "mentioned_at": "2026-10-20T10:00:00Z"},
    }
    chunks = {
        "k-new": "The bucket is not created by CI, so each environment needs a manual step.",
        "k-old": '{"role": "user", "content": "Each query creates a fresh query session, with one query at a time."}',
    }
    read = _units_and_chunks(monkeypatch, memory, units, chunks)
    src = await memory.sessions._source_of(
        _bank(), ["obs"], "Revert the shared session: each query creates a fresh query session.", request_context
    )
    assert src is not None and src.source.document_id == "doc-old"
    assert (
        src.source.quote == "Each query creates a fresh query session, with one query at a time."
    )  # its words, not JSON
    assert read == ["k-new", "k-old"]  # newest first


async def test_a_note_is_sourced_from_the_memory_that_states_it_not_the_first_used(
    memory, request_context, monkeypatch
):
    """sdebench dedupe-amended: the first memory was about the module, so the rule was cited as its commit."""
    units = {
        "about": {"text": "merge_records concatenates disjoint lists.", "chunk_id": "k1", "document_id": "git:abc"},
        "rule": {
            "text": "On a duplicate key the record with more non-empty fields is kept.",
            "chunk_id": "k2",
            "document_id": "chat:1",
        },
    }
    chunks = {
        "k1": "feat: add crmsync module. merge_records concatenates disjoint lists of records.",
        "k2": "Keep the record with more non-empty fields on a duplicate key, the CRM one on a tie.",
    }
    _units_and_chunks(monkeypatch, memory, units, chunks)
    src = await memory.sessions._source_of(
        _bank(),
        ["about", "rule"],
        "On a duplicate key, the record with more non-empty fields is kept.",
        request_context,
    )
    assert src is not None and src.source.document_id == "chat:1" and src.source.quote.startswith("Keep the record")


async def test_a_note_whose_chunks_state_nothing_names_its_document_without_a_quote(
    memory, request_context, monkeypatch
):
    units = {"m": {"text": "CRLF line endings.", "chunk_id": "k", "document_id": "chat:1"}}
    _units_and_chunks(monkeypatch, memory, units, {"k": "nothing relevant here at all, honestly"})
    src = await memory.sessions._source_of(_bank(), ["m"], "The ERP format uses CRLF line endings.", request_context)
    assert src is not None and (src.source.document_id, src.source.quote) == ("chat:1", "")
    # Memories that are all gone: no source, and the note stands without one.
    assert await memory.sessions._source_of(_bank(), ["gone"], "anything", request_context) is None


async def test_a_sent_note_carries_its_quoted_source(memory, request_context, monkeypatch):
    units = {"m1": {"text": "Half cents round down.", "chunk_id": "k", "document_id": "chat:pay"}}
    _units_and_chunks(monkeypatch, memory, units, {"k": "We agreed: half cents round down, always."})
    note = "Before you change pay/rounding.py: half cents round down."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, ["m1"])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    [delivered] = (await s.append(bank, "s1", _req(), request_context=request_context)).notes
    assert delivered.source is not None
    assert (delivered.source.document_id, delivered.source.quote) == (
        "chat:pay",
        "We agreed: half cents round down, always.",
    )


async def test_a_rerun_of_the_same_request_inherits_what_earlier_runs_set_aside(memory, request_context):
    """A scheduled job's runs are separate sessions with one request: what one run set aside, the next is told."""
    from hindsight_api.engine.sessions.watch import WatchState

    bank, s = _bank(), memory.sessions
    # Each run's request names its own run folder: only the numbers differ.
    job = "You are running the scheduled job 'disk-guard'. Read JOB.md and do what it says. Write runs/{}/summary.md."
    await s.append(
        bank,
        "run1",
        _req({"id": "1", "role": "user", "text": job.format("20261031-025859.367")}, live=True, retain="off"),
        request_context=request_context,
    )
    backend = await memory._get_backend()
    async with backend.acquire() as conn:  # an earlier run that set a note aside
        await conn.execute(
            "UPDATE sessions SET watch_state = jsonb_set(watch_state, '{set_aside}', '[\"The worktrees folder is outside the rules.\"]') WHERE bank_id = $1 AND session_id = 'run1'",
            bank,
        )
    await s.append(
        bank,
        "run2",
        _req({"id": "1", "role": "user", "text": job.format("20261031-040756.139")}, live=True, retain="off"),
        request_context=request_context,
    )
    state = WatchState.model_validate(await _column(memory, bank, "run2", "watch_state"))
    assert state.set_aside == ["The worktrees folder is outside the rules."]
    # Runs that used a note set the other aside as already done: the next attempt still hears it.
    async with backend.acquire() as conn:
        await conn.execute(
            "UPDATE sessions SET credit_count = 1 WHERE bank_id = $1 AND session_id IN ('run1', 'run2')",
            bank,
        )
    await s.append(
        bank,
        "run2b",
        _req({"id": "1", "role": "user", "text": job.format("20261031-050000.000")}, live=True, retain="off"),
        request_context=request_context,
    )
    assert WatchState.model_validate(await _column(memory, bank, "run2b", "watch_state")).set_aside == []
    await s.append(
        bank,
        "run3",
        _req({"id": "1", "role": "user", "text": "go on"}, live=True, retain="off"),
        request_context=request_context,
    )
    assert WatchState.model_validate(await _column(memory, bank, "run3", "watch_state")).set_aside == []


@pytest.mark.parametrize(
    ("line", "verdict", "reason"),
    [
        ("> 🧠 **Thanks to Hindsight thought #7**, I kept K at 1024.", "used", "I kept K at 1024."),
        (
            "> 🧠 Hindsight thought #7 — K is 1024; no change: I already used 1024.",
            "not_needed",
            "I already used 1024.",
        ),
        (
            "> 🧠 Hindsight thought #7 — K is 1000; wrong: the commit it cites sets 1024.",
            "wrong",
            "the commit it cites sets 1024.",
        ),
        ("> 🧠 Hindsight thought #7 — K is 1024", "not_needed", "K is 1024"),
        # The shape an agent wrote in beta: a colon, and a sentence before "No change:".
        (
            "> 🧠 Hindsight thought #7: K is 1024. No change: the fix already uses it.",
            "not_needed",
            "the fix already uses it.",
        ),
        # Live drift: no dash or colon, no quote mark, "said" and a capital "Wrong:" (2026-11-13).
        (
            "🧠 Hindsight thought #7 said K is 1000. Wrong: the commit it cites sets 1024.",
            "wrong",
            "the commit it cites sets 1024.",
        ),
        (
            "🧠 Hindsight thought #7 said K is 1024. No change: I already used it.",
            "not_needed",
            "I already used it.",
        ),
    ],
)
def test_the_line_an_agent_writes_about_a_note_gives_its_verdict(line, verdict, reason):
    from hindsight_api.engine.sessions.service import note_feedback

    fb = note_feedback(line)[7]
    assert (fb.verdict, fb.reason) == (verdict, reason)


def test_used_wins_when_a_message_names_a_note_twice():
    from hindsight_api.engine.sessions.service import note_feedback

    text = "> 🧠 Hindsight thought #3 — x; no change: done\n> 🧠 **Thanks to Hindsight thought #3**, fixed y."
    assert note_feedback(text)[3].verdict == "used"


async def test_a_wrong_verdict_mutes_the_note_and_a_later_credit_wins(memory, request_context, monkeypatch):
    from hindsight_api.engine.sessions.watch import WatchState

    note = "Before you change units.py: K is 1000."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    [n] = (await s.get(bank, "s1", request_context=request_context)).notes
    wrong = f"🧠 Hindsight thought #{n.number} said K is 1000. Wrong: the commit sets 1024."
    await s.append(bank, "s1", _req({"id": "a", "role": "assistant", "text": wrong}), request_context=request_context)
    state = WatchState.model_validate(await _column(memory, bank, "s1", "watch_state"))
    assert state.found_wrong == [note] and state.set_aside == [note] and state.dismissed == [n.seq]
    credit = f"> 🧠 **Thanks to Hindsight thought #{n.number}**, I kept K after all."
    await s.append(bank, "s1", _req({"id": "b", "role": "assistant", "text": credit}), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert (detail.credit_count, detail.dismissed_count) == (1, 0) and detail.notes[0].feedback.verdict == "used"
    state = WatchState.model_validate(await _column(memory, bank, "s1", "watch_state"))
    assert (state.found_wrong, state.set_aside, state.dismissed, state.credited) == ([], [], [], [n.seq])


async def test_notes_are_numbered_across_the_bank_and_found_by_number(memory, request_context, monkeypatch):
    """A note's number names one note in the bank, and "#N" finds the session that got it."""
    bank = _bank()
    s = memory.sessions
    monkeypatch.setattr(
        memory,
        "reflect_async",
        _reflect_stub([("Before you change units.py: K is 1024.", [str(uuid.uuid4())])] * 2, []),
    )
    for sid in ("s1", "s2"):
        await s.append(
            bank,
            sid,
            _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, live=True, retain="off"),
            request_context=request_context,
        )
    numbers = {
        sid: [n.number for n in (await s.get(bank, sid, request_context=request_context)).notes] for sid in ("s1", "s2")
    }
    # Each session's notes count from seq 1; the numbers are unique in the bank.
    first, second = sorted(numbers["s1"] + numbers["s2"])
    assert second == first + 1
    newest = "s1" if numbers["s1"] == [second] else "s2"
    for q in (f"#{second}", str(second)):
        found = await s.list(bank, q=q, request_context=request_context)
        assert [x.session_id for x in found.items] == [newest], q
    assert (await s.list(bank, q="#999999", request_context=request_context)).items == []


async def test_a_note_keeps_every_step_that_made_it_and_each_check_leaves_a_short_record(
    memory, request_context, monkeypatch
):
    """Notes are few: each keeps how the server made it (what reflect was told, its searches and model
    calls, the memories used, the gate's score). Every check, note or not, leaves a short record."""
    gate = _Gate(0.8)
    monkeypatch.setattr(memory, "_reflect_decision_model", lambda: gate)
    note = "Before you change pay/rounding.py: half cents round down."
    memory_id = str(uuid.uuid4())
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [memory_id]), ("", [])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, live=True, retain="off"), request_context=request_context)
    edit, result = _edit("2", "def round_half(x):\n    return SECRET_CODE")
    await s.append(bank, "s1", _req(edit, result), request_context=request_context)

    detail = await s.get(bank, "s1", request_context=request_context)
    (sent,) = detail.notes
    assert (sent.moment, sent.gate) == ("Fix the half cent rounding in pay/rounding.py", 0.8)
    trace = sent.trace
    assert trace is not None and trace.question == "headsup" and trace.answer == note
    assert "Fix the half cent rounding" in trace.context and trace.search_queries
    assert [m.id for m in trace.memories] == [memory_id]
    assert [(st.kind, st.detail) for st in trace.steps] == [("decision_pick", "none=0.90")]
    # The edit's check stayed silent; its record names the file, never the code.
    assert [(c.trigger, c.outcome, c.note_number) for c in detail.recent_checks] == [
        ("task", "note", sent.number),
        ("edit", "silent", None),
    ]
    assert detail.recent_checks[1].moment == "p" and "SECRET_CODE" not in detail.model_dump_json()
    assert detail.recent_checks[0].gate == 0.8


async def test_the_transcript_reads_the_document_then_the_unsaved_lines_newest_first(
    memory, request_context, monkeypatch, api_client
):
    bank, s = _bank(), memory.sessions
    saved = [
        {"role": "system", "content": "REF-ID: session:s1", "timestamp": "2026-12-01T10:00:00+00:00"},
        {"role": "user", "content": "Keep retries at 7", "timestamp": "2026-12-01T10:00:00+00:00"},
        {"role": "action", "content": "Edit a.py", "timestamp": "2026-12-01T10:00:01+00:00"},
    ]

    async def get_document(document_id, bank_id, **kwargs):
        assert document_id == "session:s1"
        return {"original_text": "\n".join(json.dumps(x) for x in saved)}

    monkeypatch.setattr(memory, "get_document", get_document)
    await s.append(
        bank, "s1", _req({"id": "9", "role": "assistant", "text": "Set to 7."}), request_context=request_context
    )
    page = await s.transcript(bank, "s1", request_context=request_context)
    assert [(x.role, x.content, x.saved) for x in page.items] == [
        ("assistant", "Set to 7.", False),
        ("action", "Edit a.py", True),
        ("user", "Keep retries at 7", True),
    ]
    assert page.total == 3
    second = await s.transcript(bank, "s1", limit=1, offset=1, request_context=request_context)
    assert [x.content for x in second.items] == ["Edit a.py"] and (second.limit, second.offset) == (1, 1)
    # What was happening at a moment: only the lines up to that time.
    before = await s.transcript(
        bank, "s1", until=datetime.fromisoformat("2026-12-01T10:00:00.5+00:00"), request_context=request_context
    )
    assert [x.content for x in before.items] == ["Keep retries at 7"]
    r = await api_client.get(f"/v1/default/banks/{bank}/sessions/missing/transcript")
    assert r.status_code == 404


async def test_a_moment_set_aside_before_any_check_is_kept_with_why(memory, request_context, monkeypatch):
    """The session's record shows every moment, not only the checked ones: one replaced by a newer
    moment is kept as `not checked: ...`, with when it was seen."""
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([], []))
    bank, s = _bank(), memory.sessions
    plan = {"id": "1", "role": "assistant", "text": "I will clean the build folder and then redeploy the service."}
    run = {
        "id": "2",
        "role": "assistant",
        "kind": "tool_call",
        "tool": "Bash",
        "call_id": "c",
        "input": {"command": "rm -rf build"},
    }
    await s.append(bank, "s1", _req(plan, run, live=True, retain="off"), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    passed, checked = detail.recent_checks
    assert (passed.trigger, passed.outcome) == ("plan", "not checked: replaced by a newer command")
    assert passed.seen_at is not None and passed.started_at is None
    # The command that replaced it was checked: seen, then started, then ended.
    assert (checked.trigger, checked.outcome) == ("command", "silent")
    assert checked.seen_at <= checked.started_at <= checked.at
    assert detail.checks == {"not checked: replaced by a newer command": 1, "silent": 1} and detail.check_count == 1
