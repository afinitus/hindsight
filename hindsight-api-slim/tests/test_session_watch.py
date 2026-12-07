"""The memory watcher's rules on session events: which steps make a moment, and when a note may go out.

Pure functions, no database: see test_sessions.py for the session store and the worker steps.
"""

import pytest

from hindsight_api.engine.sessions import watch as W


def _feed(state: W.WatchState, *events: tuple[str, str, dict]) -> None:
    for i, (kind, role, payload) in enumerate(events, start=1):
        step = W.step_of(kind, role, payload)
        if step is not None:
            W.read_step(state, step, i)


@pytest.fixture(autouse=True)
def _host_never_busy(monkeypatch):
    """Checks skip on a loaded host (watch.host_busy); the tests must not depend on this machine's load."""
    monkeypatch.setattr(W, "BUSY_LOAD_PER_CPU", float("inf"))


def test_a_request_is_a_task_moment_and_becomes_the_goal():
    s = W.WatchState()
    _feed(s, ("message", "user", {"text": "Fix the rounding in pay/rounding.py"}))
    assert s.pending is not None and s.pending.trigger == "task" and s.pending.seq == 1
    assert s.goal == "Fix the rounding in pay/rounding.py"


def test_a_system_reminder_or_own_note_in_the_user_turn_is_not_a_request():
    s = W.WatchState()
    _feed(
        s,
        ("message", "user", {"text": "<system-reminder>stuff</system-reminder>"}),
        ("message", "user", {"text": "🧠 Note from this project's memory (past sessions): keep 7"}),
        ("message", "user", {"text": "🧠 Note #12 from this project's memory (past sessions and commits): keep 7"}),
    )
    assert s.pending is None and s.goal == ""


def test_a_plan_does_not_push_out_a_pending_request():
    s = W.WatchState()
    _feed(
        s,
        ("message", "user", {"text": "Fix the bug"}),
        ("message", "assistant", {"text": "I'll look at the rounding module first and then change the mode used."}),
    )
    assert s.pending is not None and s.pending.trigger == "task"


def test_reads_and_test_runs_are_context_but_a_changing_command_is_a_moment():
    s = W.WatchState()
    _feed(
        s,
        ("tool_call", "assistant", {"tool": "Bash", "call_id": "a", "input": {"command": "grep -rn round pay/"}}),
        ("tool_call", "assistant", {"tool": "Bash", "call_id": "b", "input": {"command": "python -m pytest -q"}}),
    )
    assert s.pending is None
    assert s.recent[-1].startswith("agent bash:")
    _feed(s, ("tool_call", "assistant", {"tool": "Bash", "call_id": "c", "input": {"command": "rm -rf build"}}))
    assert s.pending is not None and s.pending.trigger == "command" and s.pending.text == "rm -rf build"


def test_an_edit_is_a_moment_when_its_result_comes_back():
    s = W.WatchState()
    _feed(s, ("tool_call", "assistant", {"tool": "Edit", "call_id": "e1", "input": {"file_path": "pay/rounding.py"}}))
    assert s.pending is None  # the call alone changed nothing yet
    _feed(s, ("tool_result", "tool", {"call_id": "e1", "text": "updated"}))
    assert s.pending is not None and s.pending.trigger == "edit"
    assert s.recent[-1] == "agent edited pay/rounding.py"


def test_a_failure_is_a_moment_but_a_missing_tool_is_not():
    s = W.WatchState()
    _feed(
        s,
        ("tool_call", "assistant", {"tool": "Bash", "call_id": "x", "input": {"command": "make build"}}),
        ("tool_result", "tool", {"call_id": "x", "text": "python: command not found", "is_error": True}),
    )
    assert s.pending is not None and s.pending.trigger == "command"  # the command itself, not the failure
    s.pending = None
    _feed(
        s,
        ("tool_call", "assistant", {"tool": "Bash", "call_id": "y", "input": {"command": "make build"}}),
    )
    s.pending = None
    _feed(s, ("tool_result", "tool", {"call_id": "y", "text": "Traceback (most recent call last):\n boom"}))
    assert s.pending is not None and s.pending.trigger == "failure"


def test_the_files_the_client_sends_replace_the_last_list_and_make_no_moment():
    s = W.WatchState()
    W.read_files(s, [W.FileChange(path="pay/old.py", added=1)])
    W.read_files(s, [W.FileChange(path=f"f{i}.py", added=i) for i in range(W.FILES_KEPT + 5)])
    assert len(s.files) == W.FILES_KEPT and s.files[0].path == "f0.py"
    assert s.pending is None and not s.recent


def test_take_moment_carries_the_steps_and_files_it_is_judged_against():
    s = W.WatchState()
    _feed(s, ("message", "user", {"text": "Fix the bug"}))
    W.read_files(s, [W.FileChange(path="pay/rounding.py", added=2, removed=1)])
    m = W.take_moment(s)
    assert m is not None and m.trigger == "task" and s.pending is None
    assert m.recent == ["the user asked: Fix the bug"] and [f.path for f in m.files] == ["pay/rounding.py"]
    assert W.take_moment(s) is None


def test_the_same_situation_is_judged_once_and_notes_stop_at_the_limit_of_a_request():
    s = W.WatchState()
    m = W.Moment(trigger="plan", text="I will set the retry to 10", recent=[])
    assert W.skip_reason(s, m) is None
    assert W.skip_reason(s, m) == "already judged"
    edit = W.Moment(trigger="edit", text="", recent=[])
    rules = ["Retries stay at 7.", "Never log email addresses.", "Dates are stored in UTC."]
    for i, rule in enumerate(rules[: W.MAX_NOTES]):
        W.record_note(s, edit, rule, [f"m{i}"])
    other = W.Moment(trigger="plan", text="something else entirely", recent=[])
    assert W.skip_reason(s, other) == "note limit reached"
    # Nor is a later step of that request queued as a check at all: it would only be skipped.
    W.read_step(s, W.Step(kind="say", text="I will now also rewrite the retry loop to back off for longer"))
    assert s.pending is None
    # The limit is per request: a new request from the user opens it again.
    W.read_step(s, W.Step(kind="ask", text="now fix the login page"))
    assert W.skip_reason(s, other) is None
    assert s.pending is not None and s.pending.trigger == "task"


def test_a_request_is_searched_by_its_sentences_naming_code_then_its_paragraphs():
    m = W.Moment(
        trigger="task",
        text="You are a maintainer.\n\nFix `round_cents` so half cents round down. The tests show it.\n\n"
        "Work efficiently and do not modify the tests in this repository please.",
        recent=[],
        diff="",
    )
    queries = W.search_queries(m)
    assert queries[0] == "Fix `round_cents` so half cents round down."
    assert any(q.startswith("Work efficiently") for q in queries)


def test_a_command_is_searched_by_its_start():
    long = "kubectl get sts hindsight-analytics -o jsonpath='{.spec}' && " + "echo x; " * 300
    m = W.Moment(trigger="command", text=long, recent=[])
    assert W.search_queries(m) == [long[: W.COMMAND_QUERY_CAP]]


def test_the_situation_speaks_as_the_agent_and_lists_what_it_was_told():
    m = W.Moment(
        trigger="command",
        text="rm -rf build",
        recent=["agent runs: rm -rf build"],
        files=[W.FileChange(path="pay.py", added=3, removed=1)],
    )
    text = W.situation("Fix it", m, ["keep 7"])
    assert text.startswith("MY REQUEST:\nFix it")
    assert "WHAT I JUST DID (command):\nrm -rf build" in text
    assert "FILES I CHANGED SO FAR: pay.py (+3 -1)" in text  # which files, never their code
    assert text.endswith("ALREADY TOLD ME:\nkeep 7")


def test_the_quote_prefers_the_sentence_with_the_note_value():
    source = "The current setting is 10 retries for now. We decided to keep the retry count at 7 for ledger reasons."
    assert W.best_sentence(source, "Keep the retry count at 7").startswith("We decided")


def test_a_saved_chat_reads_as_its_words():
    assert W.readable('{"role": "user", "content": "keep 7"}\nplain') == "keep 7\nplain"
    assert W.readable('[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]') == "a\nb"


def test_the_end_of_a_turn_drops_a_pending_closing_message_but_not_an_edit():
    s = W.WatchState()
    _feed(
        s,
        ("message", "assistant", {"text": "All tests pass. I changed the rounding to ROUND_HALF_DOWN as recorded."}),
        ("turn_end", "assistant", {}),
    )
    assert s.pending is None
    _feed(
        s,
        ("tool_call", "assistant", {"tool": "Edit", "call_id": "e", "input": {"file_path": "a.py"}}),
        ("tool_result", "tool", {"call_id": "e", "text": "ok"}),
        ("turn_end", "assistant", {}),
    )
    assert s.pending is not None and s.pending.trigger == "edit"


def test_the_same_request_with_other_whitespace_is_judged_once_and_a_note_never_repeats_word_for_word():
    s = W.WatchState()
    a = W.Moment(trigger="task", text="Fix the rounding of half cents.", recent=[])
    b = W.Moment(trigger="task", text="Fix the rounding of half cents.\n", recent=[])
    assert W.skip_reason(s, a) is None and W.skip_reason(s, b) == "already judged"
    W.record_note(s, a, "Before you change round_cents: half cents round down.", ["m1"])
    assert W.is_repeat(s, a, "Before you change round_cents: half cents round down.\n", ["m2"])


def test_tools_are_known_by_what_their_names_say_not_by_one_agents_names():
    for name in ("Edit", "MultiEdit", "apply_patch", "str_replace_editor", "write_file", "patch"):
        assert W.tool_family(name) == "edit", name
    for name in ("Bash", "shell", "exec_command", "terminal"):
        assert W.tool_family(name) == "command", name
    for name in ("Read", "read_file", "search_files", "TodoWrite", "dispatch_task"):
        assert W.tool_family(name) == "other", name


def test_an_edit_is_judged_and_searched_by_its_own_new_text():
    s = W.WatchState()
    _feed(
        s,
        (
            "tool_call",
            "assistant",
            {"tool": "patch", "call_id": "p", "input": {"path": "pay.py", "new_string": "HALF_UP"}},
        ),
        ("tool_result", "tool", {"call_id": "p", "text": "ok"}),
    )
    m = W.take_moment(s)
    assert m is not None and m.trigger == "edit" and W.search_queries(m) == ["Change to pay.py:\nHALF_UP"]
    assert W.skip_reason(s, m) is None


def test_a_read_after_a_cd_on_its_own_line_is_not_a_moment():
    """Beta: `cd <repo>` then `git grep` / `gh run view` on the next line ran a check each (11 of 14)."""
    for cmd in (
        "cd /repo\ngit grep -nE '^FROM ' -- '*Dockerfile*'",
        "cd /repo\ngh run view 39605604118 --json jobs",
        "cd /repo\ngit fetch -q origin main && git show origin/main:uv.lock",
        "command -v docker >/dev/null && docker info",
    ):
        assert W.READ_ONLY_CMD.match(cmd), cmd
    for cmd in ("cd /repo\nrm -rf build", "cd /repo\ngit push origin main", "gh pr merge 63", "gh run rerun 1"):
        assert not W.READ_ONLY_CMD.match(cmd), cmd


def test_waiting_and_polling_is_not_a_moment():
    """Live, 2026-11-18: no note from a wait or a poll was ever used; disk checks still are watched."""
    for cmd in (
        "sleep 2",
        'until grep -qE "done|Error" out.txt; do sleep 2; done',
        "ps aux | grep -Ei 'ciak' | head -5",
        "pgrep -fl cargo | head",
        "stat -f '%Sm %N' ~/.pg0/instances/*",
        "date; tail -n 40 job.log",
    ):
        assert W.READ_ONLY_CMD.match(cmd), cmd
    for cmd in ("du -sg ~/.cache/*", "df -h /", "status.py", "psql -c 'drop table x'", "dateutil-migrate"):
        assert not W.READ_ONLY_CMD.match(cmd), cmd


def test_a_request_that_names_no_work_gets_no_heads_up():
    """'/ship-it' searched memory by its own words and got a note about whatever shared them."""

    def reason(text: str) -> str | None:
        return W.skip_reason(W.WatchState(), W.Moment(trigger="task", text=text, recent=[]))

    assert reason("/ship-it") == "request names no work"
    assert reason("obs cleanup? https://github.com/acme/app/issues/12") == "request names no work"
    assert reason("can you fix 5969 and /ship-it") is None
    assert W.skip_reason(W.WatchState(), W.Moment(trigger="command", text="ls", recent=[])) is None


def test_a_saved_reply_leaves_out_the_lines_about_notes():
    """Saved, the agent's 'per Hindsight note #129' lines came back as rules (beta)."""
    from datetime import UTC, datetime

    from hindsight_api.engine.sessions.models import AssistantTurn
    from hindsight_api.engine.sessions.service import _saved_lines

    reply = (
        "Freed 12 GB from the build caches.\n"
        "> 🧠 **Thanks to Hindsight thought #129**, I left ~/.cache/huggingface alone.\n"
        "> 🧠 *Hindsight thought #130, set aside* — the 15-folder list; does not apply: no drop.\n"
        "> 🧠 **From Hindsight memory (live session #131)** — K is 1024."
    )

    def lines(text: str) -> list[str]:
        return [
            x.content
            for x in _saved_lines(AssistantTurn(role="assistant", seq=1, id="a", at=datetime.now(UTC), content=text))
        ]

    assert lines(reply) == ["Freed 12 GB from the build caches."]
    assert lines("> 🧠 *Hindsight thought #9, already done* — x") == []


def test_the_file_a_request_points_to_becomes_part_of_the_request():
    """A scheduled job's request is 'Read JOB.md and do what it says': its rules live in the file."""
    s = W.WatchState()
    W.read_step(s, W.Step(kind="ask", text="You are running the job. Read /jobs/site/JOB.md and do what it says."))
    W.read_step(s, W.Step(kind="tool", id="1", tool="Bash", input={"command": "cat /jobs/site/JOB.md"}))
    W.read_step(s, W.Step(kind="result", id="1", text="This Bash command requires approval: cat"))
    W.read_step(s, W.Step(kind="tool", id="9", tool="Read", input={"file_path": "/jobs/site/JOB.md"}))
    W.read_step(s, W.Step(kind="result", id="9", text="Improve at most 2 pages. Links do not count."))
    W.read_step(s, W.Step(kind="tool", id="2", tool="Read", input={"file_path": "/other/README.md"}))
    W.read_step(s, W.Step(kind="result", id="2", text="unrelated"))
    assert s.request_file == "/jobs/site/JOB.md:\nImprove at most 2 pages. Links do not count."
    # A refused or short read never replaces the file; a longer read of it does.
    W.read_step(s, W.Step(kind="tool", id="3", tool="Bash", input={"command": "cat /jobs/site/JOB.md"}))
    W.read_step(s, W.Step(kind="result", id="3", text="denied", error=True))
    assert s.request_file.endswith("Links do not count.")
    m = W.Moment(trigger="command", text="git status", recent=[])
    assert "THE FILE MY REQUEST POINTS TO (its rules are part of my request and are current" in W.situation(
        s.goal, m, [], [], s.request_file
    )
    W.read_step(s, W.Step(kind="ask", text="now something else entirely, fix the footer links"))
    assert s.request_file == ""


def test_a_sessions_commands_are_checked_at_most_once_a_minute():
    from datetime import UTC, datetime, timedelta

    from hindsight_api.engine.sessions.service import _next_command_check

    now = datetime(2026, 10, 23, 12, 0, tzinfo=UTC)
    s = W.WatchState()
    assert _next_command_check(s, now) is None  # never checked one: now
    s.last_command_check = (now - timedelta(seconds=20)).isoformat()
    assert _next_command_check(s, now) == now + timedelta(seconds=W.COMMAND_CHECK_EVERY_S - 20)
    s.last_command_check = (now - timedelta(seconds=W.COMMAND_CHECK_EVERY_S + 1)).isoformat()
    assert _next_command_check(s, now) is None


def test_a_follow_up_keeps_the_earlier_requests_for_conflict_checks():
    """'ok continue' alone hid what the session was for: a conflict check sees the earlier requests too."""
    s = W.WatchState()
    _feed(
        s,
        ("message", "user", {"text": "Make the gateway rerank exactly like core's reranker"}),
        ("message", "user", {"text": "open the PR now"}),
        ("message", "user", {"text": "ok continue your work as expected"}),
    )
    assert s.earlier_goals == ["Make the gateway rerank exactly like core's reranker", "open the PR now"]
    cmd = W.Moment(trigger="command", text="git commit -m 'rerank like core'", recent=[])
    ctx = W.situation(s.goal, cmd, [], [], "", s.earlier_goals)
    assert ctx.startswith("EARLIER IN THIS SESSION I ASKED (still part of my request):\nMake the gateway")
    assert "EARLIER" not in W.situation(
        s.goal, W.Moment(trigger="task", text=s.goal, recent=[]), [], [], "", s.earlier_goals
    )


def test_a_command_started_in_the_background_says_so():
    """Claude Code backgrounds by a flag, so the command text alone looks like a foreground run."""
    s = W.WatchState()
    cmd = {"command": "uv run index_check.py > .tmp/index_check.txt 2>&1", "run_in_background": True}
    _feed(s, ("tool_call", "assistant", {"tool": "Bash", "input": cmd, "call_id": "c1"}))
    assert s.pending is not None and s.pending.text.endswith("# started in the background")


def test_a_command_the_harness_refused_is_not_a_failure():
    """An approval prompt or a quoting check is the harness, not the project failing."""
    for text in (
        "This Bash command contains multiple operations. The following parts require approval: cat JOB.md",
        "This command can't be checked before it runs",
        "Couldn't determine which page this action targets. Re-read tabs_context.",
    ):
        s = W.WatchState()
        _feed(
            s,
            ("tool_call", "assistant", {"tool": "Bash", "input": {"command": "cat JOB.md && ls"}, "call_id": "c"}),
            ("tool_result", "tool", {"text": text, "call_id": "c", "is_error": True}),
        )
        assert s.pending is None or s.pending.trigger != "failure", text


def test_a_busy_host_skips_checks(monkeypatch):
    """At a load the check would time out under, it waits instead of adding to the load."""
    s = W.WatchState()
    cmd = W.Moment(trigger="command", text="make build", recent=[])
    monkeypatch.setattr(W, "BUSY_LOAD_PER_CPU", 4.0)  # the autouse fixture turned it off
    monkeypatch.setattr(W.os, "getloadavg", lambda: (98.0, 80.0, 70.0))
    monkeypatch.setattr(W.os, "cpu_count", lambda: 14)
    assert W.skip_reason(s, cmd) == "host busy"
    monkeypatch.setattr(W.os, "getloadavg", lambda: (20.0, 20.0, 20.0))
    assert W.skip_reason(s, cmd) is None


def test_a_list_the_agent_proposes_stays_whole_for_the_check():
    # The user approves "close all of them": the check must still see every item the agent listed.
    s = W.WatchState()
    listed = "I found 9 issues to close. " + "- **#751**, a fix that landed. " * 15 + "- **#696**, the 100k cap."
    W.read_step(s, W.Step(kind="say", text=listed))
    assert "#696" in s.recent[-1]


def test_a_memory_reference_is_cut_from_the_note():
    raw = "The pin still has to move in `hindsight-deployment` (REF-ID: conversation:910a5acd-89a9-4b03-bf53-a433e0)."
    assert W.strip_refs(raw) == "The pin still has to move in `hindsight-deployment`."
    assert W.strip_refs("Keep the floor at 60 GB.") == "Keep the floor at 60 GB."
    said = "You are violating the decision recorded in REF-ID conversation:852c3331-d38b, which states: 'X'."
    assert W.strip_refs(said) == "You are violating the decision recorded, which states: 'X'."


def test_only_an_exact_repeat_is_held_back_by_rule():
    """Same words, or a conflict built only from memories an earlier conflict used. A heads-up does
    not use its memory up, and a reworded note is the gate's to judge, not a rule's."""
    s = W.WatchState()
    task = W.Moment(trigger="task", text="Fix it", recent=[])
    edit = W.Moment(trigger="edit", text="Change to x.py:\nretries = 10", recent=[])
    W.record_note(s, task, "Before you change x: keep 7", ["m1"])
    assert s.evidence_sent == [] and s.request_notes == 1
    assert not W.is_repeat(s, edit, "You set 10, the rule is 7", ["m1"])
    W.record_note(s, edit, "You set 10, the rule is 7", ["m1"])
    assert W.is_repeat(s, edit, "  You set 10, the rule is 7 ", ["m9"])  # the same words
    assert W.is_repeat(s, edit, "Again: the rule is 7", ["m1"])  # only memories already used
    assert not W.is_repeat(s, edit, "Again: the rule is 7", ["m1", "m2"])  # a new memory in it
    assert not W.is_repeat(s, task, "Before you change x: the rule is 7", ["m1"])  # a heads-up
    assert not W.is_repeat(s, edit, "Retries stay at 7.", [])  # no memory: nothing to match
    assert s.sent == ["Before you change x: keep 7", "You set 10, the rule is 7"]


def test_a_note_carrying_a_credential_is_recognised():
    assert W.carries_secret("The sheepit password is hunter2x9 and no username is required.")
    assert W.carries_secret("Use the API key: sk-live-4f9a2b and keep it out of git.")
    assert not W.carries_secret("The token is refreshed every hour, so do not cache it longer.")


def test_the_gate_reads_the_work_the_note_its_source_and_what_the_agent_already_had():
    edit = W.Moment(
        trigger="edit",
        text="Change to pay.py:\nHALF_UP",
        recent=[],
        files=[W.FileChange(path="pay.py", added=1)],
    )
    ctx = W.gate_context(
        "Fix the rounding",
        edit,
        "The rule is HALF_DOWN.",
        "Half cents round down.",
        True,
        ["Before you change pay.py: half down"],
        ["Dates are UTC."],
    )
    assert ctx.startswith("THE AGENT'S REQUEST:\nFix the rounding")
    assert "WHAT IT JUST DID (edit):\nChange to pay.py:\nHALF_UP" in ctx
    assert "FILES IT CHANGED SO FAR: pay.py (+1 -0)" in ctx
    assert 'ITS SOURCE: "Half cents round down." (from this same session\'s own earlier messages)' in ctx
    assert "NOTES ALREADY SENT:\nBefore you change pay.py" in ctx
    assert "NOTES THE AGENT SET ASIDE OR CALLED WRONG:\nDates are UTC." in ctx
    task = W.Moment(trigger="task", text="Fix the rounding", recent=[])
    headsup = W.gate_context("Fix the rounding", task, "Keep 7.", "", False, [], [])
    assert "MOMENT: a new request, before any work on it" in headsup
    assert "ITS SOURCE: (no sentence of the source states it)" in headsup
    assert "ALREADY SENT" not in headsup and "SET ASIDE" not in headsup


def test_every_moment_the_watcher_sees_is_either_pending_or_passed_with_a_reason():
    from hindsight_api.engine.sessions.watch import MAX_NOTES, Step, WatchState, read_step

    state = WatchState()
    assert read_step(state, Step(kind="ask", text="Fix the rounding in pay/rounding.py please"), at="t1") == []
    # A plan while the request waits: the request is never pushed out, the plan is passed.
    (plan,) = read_step(
        state, Step(kind="say", text="I will look at rounding.py and change the half-cent rule now."), at="t2"
    )
    assert (plan.trigger, plan.at, plan.reason) == ("plan", "t2", "a new request waits to be checked first")
    state.pending = None
    read_step(state, Step(kind="say", text="I will look at rounding.py and change the half-cent rule now."), at="t3")
    # A heavier moment replaces the waiting plan, which is passed as replaced.
    read_step(state, Step(kind="tool", id="c1", tool="Bash", input={"command": "rm -rf build"}), at="t4")
    assert state.pending is not None and state.pending.trigger == "command" and state.pending.at == "t4"
    # The turn ending drops a waiting plan.
    state.pending = None
    read_step(state, Step(kind="say", text="Now I will update the docs and the changelog for this change."), at="t5")
    (ended,) = read_step(state, Step(kind="end"), at="t6")
    assert (ended.trigger, ended.reason) == ("plan", "the turn ended before it was checked")
    # A request that had its thoughts sets aside every later moment.
    state.request_notes = MAX_NOTES
    (spent,) = read_step(state, Step(kind="tool", id="c2", tool="Bash", input={"command": "make deploy"}), at="t7")
    assert spent.reason == "this request already had its thoughts" and state.pending is None
