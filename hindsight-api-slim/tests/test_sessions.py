"""Sessions: the append protocol, the watcher's checks and notes, and saving into the document.

The task backend is synchronous here, so a check or save an append queues runs before the append
returns. Reflect, retain and the decision model are stubbed: what they do with a moment is tested
elsewhere; this is about what the session does around them.
"""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from hindsight_api.engine.response_models import LLMCallTrace, MemoryFact, ReflectResult, TokenUsage
from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions, SessionState
from hindsight_api.engine.sessions.turns import TurnSearch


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


async def _turns(memory, bank: str, session: str, request_context) -> list[tuple[str, str]]:
    """The session's stored turns, as (role, content)."""
    page = await memory.sessions.read_turns(bank, session, limit=1000, request_context=request_context)
    return [(t.role, t.content) for t in page.items]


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
    assert await _turns(memory, bank, "s1", request_context) == [
        ("user", "hi"),
        ("assistant", "hello"),
        ("user", "next"),
    ]
    assert await _column(memory, bank, "s1", "seen_ids") == ["a", "b", "c"]
    summary = await s.get(bank, "s1", request_context=request_context)
    assert summary.message_count == 3 and summary.unsaved_turns == 3 and summary.saved_turns == 0
    assert summary.turn_count == 3
    assert summary.document_id == "session:s1" and not summary.thoughts and summary.document


async def test_openai_style_messages_are_stored_as_typed_turns_and_a_turn_end_counts_once(memory, api_client):
    """A client sends the messages it keeps as they are: content parts, tool calls with their arguments
    as a JSON string, tool messages, extra keys it does not know about. Each is one turn, read back
    typed by its role; the tool's output is kept."""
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
    }
    assert (await api_client.post(url, json=body)).status_code == 200
    turns = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1/turns")).json()
    at = [t.pop("at") for t in turns["items"]]
    assert len(set(at)) == 1 and not turns["more"]
    assert turns["items"] == [
        {"seq": 1, "id": "m1", "role": "user", "content": "Fix the rounding of half cents"},
        {
            "seq": 2,
            "id": "m2",
            "role": "assistant",
            "content": "Looking at it.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}},
                {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": "not json"}},
            ],
        },
        {"seq": 3, "id": "m3", "role": "tool", "content": "pay.py", "tool_call_id": "c1", "is_error": False},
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
            thoughts=True,
        ),
        request_context=request_context,
    )
    assert await _turns(memory, bank, "s1", request_context) == [("user", "binary"), ("tool", "binary")]


async def test_the_files_the_client_sends_are_kept_and_shown(memory, request_context, api_client):
    """Names and line counts only, never code; the latest list replaces the last."""
    bank, s = _bank(), memory.sessions
    files = [{"path": "pay/rounding.py", "added": 3, "removed": 1}]
    await s.append(
        bank,
        "s1",
        _req({"kind": "state", "data": {"files": files}}, thoughts=True, document=False),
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
        bank, "s2", _req({"kind": "state", "data": {"files": files}}, document=False), request_context=request_context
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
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
        _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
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
    # The turn keeps the reply as sent; the lines a save writes leave out the lines about notes.
    from hindsight_api.engine.sessions.service import _saved_lines

    turns = (await s.read_turns(bank, "s1", request_context=request_context)).items
    assert "Hindsight thought" in turns[-1].content
    assert all("Hindsight thought" not in line.content for t in turns for line in _saved_lines(t))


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
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, thoughts=True, document=False),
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
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, thoughts=True, document=False),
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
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
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, thoughts=True),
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
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, thoughts=True),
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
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
        _req({"id": "1", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.checks == {outcome: 1} and detail.check_count == 1
    assert [n.text for n in detail.notes] == ([note] if outcome == "note" else [])
    assert detail.note_count == (1 if outcome == "note" else 0)
    # The gate read the request and the note itself.
    assert len(gate.calls) == 1 and "Fix the half cent rounding" in gate.calls[0] and note in gate.calls[0]
    # A dropped note was never sent: a later check may still say it.
    state = await _column(memory, bank, "s1", "watch_state")
    assert state["sent"] == ([note] if outcome == "note" else [])


async def test_a_turn_end_saves_the_unsaved_turns_into_the_document(memory, request_context, monkeypatch):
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
    assert (summary.saved_turns, summary.unsaved_turns) == (4, 0)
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
    assert (await s.get(bank, "s1", request_context=request_context)).saved_turns == 5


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
    """A turn that leaves SAVE_AT_TURNS turns unsaved without ending is saved anyway."""
    from hindsight_api.engine.sessions import service as svc

    monkeypatch.setattr(svc, "SAVE_AT_TURNS", 4)
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    say = lambda i: {"id": str(i), "role": "assistant", "text": f"step {i}"}  # noqa: E731
    await s.append(bank, "s1", _req(*(say(i) for i in range(3))), request_context=request_context)
    assert submitted == []  # 3 turns: under the threshold, and no turn end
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
        bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}, document=True), request_context=request_context
    )
    with pytest.raises(RuntimeError):
        await s.run_save({"bank_id": bank, "session_id": "s1"})
    plan = await _column(memory, bank, "s1", "save_plan")
    assert plan["to_seq"] == 1 and plan["operation_id"] == submitted[0]["operation_id"]
    # More arrived before the retry: the retried save still covers exactly the planned turns.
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
    assert (await s.get(bank, "s1", request_context=request_context)).unsaved_turns == 0
    # Nothing left: a save finds nothing to do.
    await s.run_save({"bank_id": bank, "session_id": "s1"})
    assert len(submitted) == 3


async def test_an_idle_session_saves_what_is_unsaved_and_document_off_never_does(memory, request_context, monkeypatch):
    """There is no close: a session that went quiet (finished, or its client died mid-turn) is idle,
    and its turns not saved yet are saved then. With `document` off, never."""
    from hindsight_api.worker.exceptions import DeferOperation

    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "a", _req({"id": "1", "role": "user", "text": "hello"}, document=True), request_context=request_context
    )
    await s.append(bank, "a", _req({"kind": "turn_end"}), request_context=request_context)
    assert submitted == []  # one turn end: under the server's every-10-turns save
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
        bank, "b", _req({"id": "1", "role": "user", "text": "hello"}, document=False), request_context=request_context
    )
    await s.append(bank, "b", _req({"kind": "turn_end"}), request_context=request_context)
    assert len(submitted) == 1


async def test_a_save_that_saves_everything_removes_the_waiting_idle_timer(memory, request_context, monkeypatch):
    """Left in the queue, the timer read as unfinished work for ten minutes after every save."""
    _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}, document=True), request_context=request_context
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
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, thoughts=True, document=False),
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
    await memory.sessions.append(bank, "s1", _req(ask, thoughts=True), request_context=request_context)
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
    # Its turns went with it: a new session under the same id starts empty.
    await memory.sessions.append(
        bank, "s1", _req({"id": "2", "role": "user", "text": "again"}), request_context=request_context
    )
    assert await _turns(memory, bank, "s1", request_context) == [("user", "again")]
    assert (await api_client.delete(f"/v1/default/banks/{bank}/sessions/s1")).status_code == 200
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
    assert (await api_client.get(f"{base}/s1/turns")).status_code == 200
    assert (await api_client.get(f"{base}/search", params={"q": "hi"})).status_code == 200
    assert (await api_client.patch(f"{base}/s1", json={"thoughts": True})).status_code == 200
    assert seen == [
        "append_session_events",
        "list_sessions",
        "get_session",
        "get_session",
        "search_sessions",
        "update_session",
    ]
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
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
        _req({"id": "1", "role": "user", "text": job.format("20261031-025859.367")}, thoughts=True, document=False),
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
        _req({"id": "1", "role": "user", "text": job.format("20261031-040756.139")}, thoughts=True, document=False),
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
        _req({"id": "1", "role": "user", "text": job.format("20261031-050000.000")}, thoughts=True, document=False),
        request_context=request_context,
    )
    assert WatchState.model_validate(await _column(memory, bank, "run2b", "watch_state")).set_aside == []
    await s.append(
        bank,
        "run3",
        _req({"id": "1", "role": "user", "text": "go on"}, thoughts=True, document=False),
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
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
            _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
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
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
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


async def test_turns_are_read_by_seq_in_pages(memory, request_context, api_client):
    bank, s = _bank(), memory.sessions
    say = lambda i: {"id": str(i), "role": "user" if i % 2 else "assistant", "text": f"line {i}"}  # noqa: E731
    await s.append(bank, "s1", _req(*(say(i) for i in range(1, 6))), request_context=request_context)
    page = await s.read_turns(bank, "s1", from_seq=2, limit=2, request_context=request_context)
    assert [(t.seq, t.content) for t in page.items] == [(2, "line 2"), (3, "line 3")] and page.more
    rest = await s.read_turns(bank, "s1", from_seq=4, request_context=request_context)
    assert [t.seq for t in rest.items] == [4, 5] and not rest.more
    window = await s.read_turns(bank, "s1", from_seq=2, to_seq=3, limit=2, request_context=request_context)
    assert [t.seq for t in window.items] == [2, 3] and not window.more
    r = await api_client.get(f"/v1/default/banks/{bank}/sessions/s1/turns", params={"from_seq": 5})
    assert [t["content"] for t in r.json()["items"]] == ["line 5"]
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/missing/turns")).status_code == 404


async def test_search_finds_turns_by_their_words_with_hatchery_filters(memory, request_context, api_client):
    """BM25 best first, with the words around the match; filtered by session, role and time; one bank only."""
    bank, other, s = _bank(), _bank(), memory.sessions
    await s.append(
        bank,
        "a",
        _req(
            {"id": "1", "role": "user", "text": "Why does the invoice rounding drop half cents?"},
            {
                "id": "2",
                "role": "assistant",
                "text": "The invoice rounding uses floor, so half cents drop. Rounding rounding.",
            },
            {
                "id": "3",
                "role": "assistant",
                "kind": "tool_call",
                "tool": "Bash",
                "call_id": "c",
                "input": {"command": "ls"},
            },
            {"id": "4", "role": "tool", "kind": "tool_result", "call_id": "c", "text": "files: invoice and rounding"},
        ),
        request_context=request_context,
    )
    await s.append(
        bank,
        "b",
        _req({"id": "1", "role": "user", "text": "Deploy the invoice service"}),
        request_context=request_context,
    )
    await s.append(
        other,
        "a",
        _req({"id": "1", "role": "user", "text": "invoice rounding elsewhere"}),
        request_context=request_context,
    )

    found = await s.search(bank, TurnSearch(query="invoice rounding", limit=10), request_context=request_context)
    hits = [(h.session_id, h.seq, h.role) for h in found.hits]
    assert set(hits) == {("a", 1, "user"), ("a", 2, "assistant"), ("a", 4, "tool"), ("b", 1, "user")}
    assert hits[0] == ("a", 2, "assistant")  # the turn that says it most ranks first
    assert hits[-1] == ("b", 1, "user")  # one of the two words
    assert not found.more and all(h.score > 0 for h in found.hits)
    assert found.hits[0].snippet.startswith("The invoice rounding uses floor")

    only = lambda **kw: s.search(
        bank, TurnSearch(**{"query": "invoice rounding", "limit": 10, **kw}), request_context=request_context
    )  # noqa: E731
    assert {(h.session_id, h.seq) for h in (await only(session_ids=["b"])).hits} == {("b", 1)}
    assert {(h.session_id, h.seq) for h in (await only(role="user")).hits} == {("a", 1), ("b", 1)}
    assert (await only(start=datetime.now(timezone.utc) + timedelta(minutes=1))).hits == []
    assert len((await only(end=datetime.now(timezone.utc) + timedelta(minutes=1))).hits) == 4
    capped = await only(limit=1)
    assert len(capped.hits) == 1 and capped.more

    r = await api_client.get(
        f"/v1/default/banks/{bank}/sessions/search", params={"q": "invoice", "role": "user", "session_ids": ["a", "b"]}
    )
    assert r.status_code == 200 and {(h["session_id"], h["seq"]) for h in r.json()["hits"]} == {("a", 1), ("b", 1)}
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/search", params={"q": "zzzz"})).json() == {
        "hits": [],
        "more": False,
    }


@pytest.mark.parametrize(
    "extension,match,order",
    [
        (
            "native",
            "AND t.search_vector @@ to_tsquery('simple', $2)",
            "ts_rank_cd(t.search_vector, to_tsquery('simple', $2)) DESC",
        ),
        ("pg_search", "AND t.search_vector @@@ paradedb.boolean(", "paradedb.score(t.search_vector) DESC"),
        (
            "pg_textsearch",
            "AND t.text <@> to_bm25query($2, 'idx_session_turns_text_search') < 0",
            "t.text <@> to_bm25query($2, 'idx_session_turns_text_search') ASC",
        ),
        ("pgroonga", "AND t.text &@~ ", "pgroonga_score(t.tableoid, t.ctid) DESC, t.session_id, t.seq"),
        ("vchord", "to_bm25query('idx_session_turns_text_search', tokenize($2, 'llmlingua2'))", "DESC"),
    ],
)
def test_session_search_uses_each_backends_bm25_over_the_text_column(extension, match, order):
    """The same BM25 clauses as the knowledge passages (one plain `text` column), native included."""
    from hindsight_api.engine.sql.postgresql import page_bm25_arm

    arm = page_bm25_arm(extension, table_alias="t", text_param="$2", table="session_turns")
    assert match in arm.match_filter and arm.order_by.endswith(order)
    oracle = page_bm25_arm(extension, table_alias="t", text_param="$2", table="session_turns", backend_type="oracle")
    assert "CONTAINS(t.text," in oracle.match_filter


async def test_a_tool_output_kept_without_index_is_read_but_not_searched(memory, request_context):
    bank, s = _bank(), memory.sessions
    tool = {"id": "2", "role": "tool", "kind": "tool_result", "call_id": "c", "text": "secret-ish build log"}
    await s.append(
        bank,
        "quiet",
        _req({"id": "1", "role": "user", "text": "build it"}, tool, index_tool_output=False),
        request_context=request_context,
    )
    await s.append(bank, "loud", _req(dict(tool)), request_context=request_context)
    assert await _turns(memory, bank, "quiet", request_context) == [
        ("user", "build it"),
        ("tool", "secret-ish build log"),
    ]
    found = await s.search(bank, TurnSearch(query="log", limit=10), request_context=request_context)
    assert [(h.session_id, h.seq) for h in found.hits] == [("loud", 1)]


async def test_drop_saved_turns_deletes_them_once_saved(memory, request_context, monkeypatch):
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "hello"}, {"kind": "turn_end"}, drop_saved_turns=True),
        request_context=request_context,
    )
    assert _lines(submitted[0]["contents"][0])[1:] == [("user", "hello")]
    assert await _turns(memory, bank, "s1", request_context) == []
    await s.append(bank, "s1", _req({"id": "2", "role": "user", "text": "after"}), request_context=request_context)
    page = await s.read_turns(bank, "s1", request_context=request_context)
    assert [(t.seq, t.content) for t in page.items] == [(2, "after")]  # numbering goes on
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.turn_count, summary.saved_turns, summary.unsaved_turns) == (2, 1, 1)


async def test_thoughts_work_without_a_document(memory, request_context, monkeypatch):
    """The watcher reads the bank's memories, not this session's: with `document` off it still checks
    and sends a thought, and nothing is saved."""
    submitted = _record_retains(memory, monkeypatch)
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("K is 1024 here.", [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the unit sizes in units.py"}
    r = await s.append(
        bank, "s1", _req(ask, {"kind": "turn_end"}, thoughts=True, document=False), request_context=request_context
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert [n.text for n in detail.notes] == ["K is 1024 here."] and detail.notes[0].turn_seq == 1
    await s.run_idle({"bank_id": bank, "session_id": "s1"})
    assert submitted == [] and r.notes == []
    assert (await s.append(bank, "s1", _req(), request_context=request_context)).notes[0].text == "K is 1024 here."


async def test_flags_come_from_the_bank_and_change_with_patch(memory, request_context, monkeypatch, api_client):
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "first", _req({"id": "0", "role": "user", "text": "make the bank"}), request_context=request_context
    )
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    r = await api_client.patch(
        f"/v1/default/banks/{bank}/config", json={"updates": {"session_document": False, "session_thoughts": True}}
    )
    assert r.status_code == 200
    await s.append(bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}), request_context=request_context)
    summary = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()
    flags = ("document", "thoughts", "drop_saved_turns", "index_tool_output")
    assert [summary[f] for f in flags] == [False, True, False, True]
    # An existing session keeps the flags it was created with.
    assert (await s.get(bank, "first", request_context=request_context)).document
    # PATCH changes only what it names; turning `document` on saves the turns kept so far.
    r = await api_client.patch(f"/v1/default/banks/{bank}/sessions/s1", json={"document": True, "thoughts": False})
    assert r.status_code == 200 and [r.json()[f] for f in flags] == [True, False, False, True]
    assert len(submitted) == 1 and _lines(submitted[0]["contents"][0])[1:] == [("user", "hello")]
    # The options an append carries change the flags too.
    await s.append(bank, "s1", _req(index_tool_output=False), request_context=request_context)
    assert not (await s.get(bank, "s1", request_context=request_context)).index_tool_output
    assert (
        await api_client.patch(f"/v1/default/banks/{bank}/sessions/nope", json={"thoughts": True})
    ).status_code == 404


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
    await s.append(bank, "s1", _req(plan, run, thoughts=True, document=False), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    passed, checked = detail.recent_checks
    assert (passed.trigger, passed.outcome) == ("plan", "not checked: replaced by a newer command")
    assert (passed.turn_seq, checked.turn_seq) == (1, 2)  # the turns that made the moments
    assert passed.seen_at is not None and passed.started_at is None
    # The command that replaced it was checked: seen, then started, then ended.
    assert (checked.trigger, checked.outcome) == ("command", "silent")
    assert checked.seen_at <= checked.started_at <= checked.at
    assert detail.checks == {"not checked: replaced by a newer command": 1, "silent": 1} and detail.check_count == 1


@pytest.mark.parametrize("multi_bank", [True, False])
async def test_mcp_session_tools_list_search_and_read_within_hatchery_limits(memory, request_context, multi_bank):
    from fastmcp import FastMCP

    from hindsight_api.api.mcp import _get_mcp_tools
    from hindsight_api.mcp_tools import MCPToolsConfig, register_mcp_tools

    bank, s = _bank(), memory.sessions
    long_output = "x" * 40_000
    await s.append(
        bank,
        "s1",
        _req(
            {"id": "1", "role": "user", "text": "Why is the deploy slow?"},
            {"id": "2", "role": "tool", "kind": "tool_result", "call_id": "c", "text": long_output},
            {"id": "3", "role": "assistant", "text": "The deploy waits on the cache warmup."},
        ),
        request_context=request_context,
    )
    mcp = FastMCP("test")
    register_mcp_tools(
        mcp,
        memory,
        MCPToolsConfig(
            bank_id_resolver=lambda: bank,
            include_bank_id_param=multi_bank,
            tools={"sessions_list", "sessions_search", "sessions_read"},
        ),
    )
    tools = _get_mcp_tools(mcp)
    assert set(tools) == {"sessions_list", "sessions_search", "sessions_read"}
    assert ("bank_id" in tools["sessions_read"].parameters["properties"]) is multi_bank

    async def use_tool(name: str, **args) -> dict:
        result = await tools[name].fn(**args)
        return json.loads(result) if multi_bank else result

    listed = await use_tool("sessions_list", limit=500)
    assert [x["session_id"] for x in listed["sessions"]] == ["s1"] and listed["next_cursor"] is None
    found = await use_tool("sessions_search", query="deploy warmup", role="assistant")
    assert [(h["session_id"], h["seq"]) for h in found["hits"]] == [("s1", 3)]
    read = await use_tool("sessions_read", session_id="s1", limit=500)
    assert [t["seq"] for t in read["turns"]] == [1, 2, 3] and not read["more"] and read["truncated"]
    # The long output is cut to the budget left; the turn after it still gets its minimum share.
    assert read["turns"][1]["truncated"] and len(read["turns"][1]["content"]) < 32768
    assert read["turns"][2]["content"] == "The deploy waits on the cache warmup."
    assert "not found" in (await use_tool("sessions_read", session_id="nope"))["error"]
    # A bad date or cursor is the caller's mistake, named in the error, never silently ignored.
    bad_date = await use_tool("sessions_list", from_date="last tuesday")
    assert bad_date["error"].startswith("from_date: Invalid timestamp format 'last tuesday'")
    bad_end = await use_tool("sessions_search", query="deploy", to_date="2026-13-45")
    assert bad_end["error"].startswith("to_date: Invalid timestamp format")
    bad_cursor = await use_tool("sessions_list", cursor="page-2")
    assert bad_cursor["error"] == "cursor: 'page-2' is not a cursor; pass the next_cursor of the previous page"


async def test_a_long_turn_is_indexed_by_its_first_and_last_4kb(memory, request_context):
    """The cap keeps the index small and ranking fast (_text_search.session_turns_indexed_text): a word
    only in the middle of a long tool output is not found, its head and tail are, and the turn reads
    back whole."""
    bank, s = _bank(), memory.sessions
    output = "headword " + "filler " * 2000 + "middleword " + "filler " * 2000 + "tailword"
    tool = {"id": "1", "role": "tool", "kind": "tool_result", "call_id": "c", "text": output}
    await s.append(bank, "s1", _req(tool), request_context=request_context)

    async def seqs(q: str) -> list[int]:
        found = await s.search(bank, TurnSearch(query=q, limit=5), request_context=request_context)
        return [h.seq for h in found.hits]

    assert await seqs("headword") == [1] and await seqs("tailword") == [1]
    assert await seqs("middleword") == []
    assert await _turns(memory, bank, "s1", request_context) == [("tool", output)]


async def test_the_native_turn_index_is_bank_scoped_with_no_pending_list(memory):
    """GIN over (bank_id, search_vector) with btree_gin, fastupdate off: see
    _text_search.create_session_turns_native_index for why."""
    from hindsight_api.config import get_config

    if get_config().text_search_extension != "native":
        pytest.skip("the native index only")
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        indexdef = await conn.fetchval(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'idx_session_turns_text_search' "
            "AND schemaname = current_schema()"
        )
    assert "USING gin (bank_id, search_vector)" in indexdef and "fastupdate=off" in indexdef


async def test_a_rare_word_ranks_above_a_common_one(memory, request_context):
    """Native search weights words by rarity (BM25 IDF): a turn with the rare word of the query beats
    turns that say only its common word, however often. ts_rank_cd alone ranked the common word first."""
    from hindsight_api.config import get_config

    if get_config().text_search_extension != "native":
        pytest.skip("the native ranking only")
    bank, s = _bank(), memory.sessions
    common = [{"id": str(i), "role": "assistant", "text": "labels labels labels on every chart"} for i in range(30)]
    await s.append(bank, "busy", _req(*common), request_context=request_context)
    await s.append(
        bank, "rare", _req({"id": "1", "role": "user", "text": "the sankey chart"}), request_context=request_context
    )
    found = await s.search(bank, TurnSearch(query="sankey labels", limit=3), request_context=request_context)
    assert [(h.session_id, h.seq) for h in found.hits] == [("rare", 1)]
    assert found.hits[0].snippet == "the sankey chart" and not found.more
    # The common word alone still finds its turns.
    only_common = await s.search(bank, TurnSearch(query="labels", limit=3), request_context=request_context)
    assert len(only_common.hits) == 3 and only_common.more


async def test_native_search_ranks_the_newest_matches_only(memory, request_context, monkeypatch):
    """Ranking reads each match's vector, so native search ranks a pool of the newest RANK_POOL
    matches (850k turns: 15-19 s for a common word, 29 ms with a pool of 2,000). Newest, not the
    index's storage order, which hands back the oldest first."""
    from hindsight_api.config import get_config
    from hindsight_api.engine.sessions import turns as T

    if get_config().text_search_extension != "native":
        pytest.skip("the native ranking only")
    monkeypatch.setattr(T, "RANK_POOL", 3)
    bank, s = _bank(), memory.sessions
    for i in range(1, 7):
        await s.append(
            bank,
            "s1",
            _req({"id": str(i), "role": "user", "text": f"deploy step {i}"}),
            request_context=request_context,
        )
    found = await s.search(bank, TurnSearch(query="deploy", limit=10), request_context=request_context)
    assert [h.seq for h in found.hits] == [6, 5, 4] and not found.more


async def test_the_summary_counts_saved_and_waiting_turns_by_seq(memory, request_context, monkeypatch):
    """saved = the last saved turn's seq, waiting = the turns after it: turns, not document lines. A
    session from before the turn table counted lines in its `saved_turns` column (19121 "saved" for
    18153 turns on a live server), forged here with SQL since no API writes it."""
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    turn = (
        {"id": "1", "role": "user", "text": "hi"},
        {"id": "2", "role": "assistant", "text": "hello"},
        {"kind": "turn_end"},
    )
    await s.append(bank, "s1", _req(*turn), request_context=request_context)
    await s.append(bank, "s1", _req({"id": "3", "role": "user", "text": "more"}), request_context=request_context)
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        await conn.execute("UPDATE sessions SET saved_turns = 999 WHERE bank_id = $1", bank)
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.turn_count, summary.saved_turns, summary.unsaved_turns) == (3, 2, 1)
