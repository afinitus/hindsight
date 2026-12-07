#!/usr/bin/env python3
"""
Sessions API examples for Hindsight (live sessions).
Run: python examples/api/sessions.py
"""
import asyncio
import os
import uuid

from hindsight_client import Hindsight
from hindsight_client_api.models import SessionAppendRequest, SessionUpdateRequest

HINDSIGHT_URL = os.getenv("HINDSIGHT_API_URL", "http://localhost:8888")

# =============================================================================
# Setup (not shown in docs)
# =============================================================================
client = Hindsight(base_url=HINDSIGHT_URL)
session_id = f"chat-{uuid.uuid4().hex[:8]}"


async def main() -> None:
    # [docs:sessions-append]
    # Send the messages since the last append, in the OpenAI chat format your agent likely
    # keeps already, each with your own id: sending one again (a retry after a lost response)
    # stores nothing twice. The first append creates the session.
    r = await client.sessions.append_session_events(
        "my-bank",
        session_id,
        SessionAppendRequest.from_dict({
            "session": {"thoughts": True, "document": True},
            "messages": [
                {"id": "1", "role": "user", "content": "Half cents round the wrong way."},
                {"id": "2", "role": "assistant", "tool_calls": [{
                    "id": "t1", "type": "function",
                    "function": {"name": "edit_file", "arguments": '{"path": "pay/rounding.py"}'},
                }]},
                {"id": "3", "role": "tool", "tool_call_id": "t1", "content": "updated"},
            ],
        }),
    )
    print(r.notes, r.checking)
    # [/docs:sessions-append]

    # [docs:sessions-notes]
    # Notes come back with every append. `ack` is the seq of the last note you delivered:
    # the response carries the notes after it, so a note is handed over until you confirm it.
    delivered = 0
    r = await client.sessions.append_session_events(
        "my-bank", session_id, SessionAppendRequest(ack=delivered)
    )
    for note in r.notes:
        source = note.source.document_id if note.source else "memory"
        print(f"#{note.seq} {note.text} (source: {source})")
        delivered = note.seq
    # [/docs:sessions-notes]

    # [docs:sessions-turn-end]
    # The end of a turn saves the conversation into the session's document
    # (`session:<id>` unless you named one), where memories are extracted from it.
    await client.sessions.append_session_events(
        "my-bank",
        session_id,
        SessionAppendRequest.from_dict({
            "messages": [{"id": "4", "role": "assistant", "content": "Fixed: half cents round down."}],
            "turn_end": True,
            "ack": delivered,
        }),
    )
    # [/docs:sessions-turn-end]

    # [docs:sessions-get]
    # One session: its counts, what the agent is working on, and every note with what the agent
    # said it did with it (used, not needed, or wrong).
    s = await client.sessions.get_session("my-bank", session_id)
    print(s.request, [f"{f.path} +{f.added} -{f.removed}" for f in s.files], s.checks)
    for note in s.notes:
        print(f"#{note.number} [{note.trigger}] {note.text}", note.feedback.verdict if note.feedback else "-")
    # [/docs:sessions-get]

    # [docs:sessions-turns]
    # The turns in order, each typed by its role: what was said, the tools the assistant called,
    # and each tool's output. Read on from the last seq + 1 while `more` is true.
    page = await client.sessions.list_session_turns("my-bank", session_id, from_seq=1, limit=100)
    for item in page.items:
        turn = item.actual_instance
        calls = [c.function.name for c in turn.tool_calls or []] if turn.role == "assistant" else []
        print(turn.seq, turn.role, turn.content, calls)

    # Why each moment did or did not get a note: the latest checks (with the seq of the turn that
    # made the moment), and the steps behind each note.
    s = await client.sessions.get_session("my-bank", session_id)
    for check in s.recent_checks:
        print(check.at, check.turn_seq, check.trigger, check.moment, check.outcome, check.gate)
    for note in s.notes:
        print(f"#{note.number} at {note.moment!r} (turn {note.turn_seq}), gate {note.gate}")
        for step in note.trace.steps if note.trace else []:
            print(f"  {step.kind} ({step.ms}ms): {step.detail}")
    # [/docs:sessions-turns]

    # [docs:sessions-search]
    # The turns of the bank's sessions whose words match, best first, with the words around each
    # match. Filter by session, by time (`var_from` / `to`) and by role.
    found = await client.sessions.search_sessions("my-bank", q="half cents rounding", role="user", limit=25)
    for hit in found.hits:
        print(hit.session_id, hit.seq, hit.role, hit.snippet)
    # [/docs:sessions-search]

    # [docs:sessions-update]
    # Change a session's flags later: here, stop the thoughts and keep saving the conversation.
    s = await client.sessions.update_session("my-bank", session_id, SessionUpdateRequest(thoughts=False))
    print(s.document, s.thoughts, s.drop_saved_turns, s.index_tool_output)
    # [/docs:sessions-update]

    # [docs:sessions-list]
    sessions = await client.sessions.list_sessions("my-bank", limit=20)
    for s in sessions.items:
        print(s.session_id, s.last_event_at, s.note_count)
    # [/docs:sessions-list]


    # [docs:sessions-delete]
    # Deletes the session. The document it saved stays: that is memory now.
    await client.sessions.delete_session("my-bank", session_id)
    # [/docs:sessions-delete]

    # Cleanup (not shown in docs)
    await client.adelete_bank(bank_id="my-bank")
    await client.aclose()


asyncio.run(main())
