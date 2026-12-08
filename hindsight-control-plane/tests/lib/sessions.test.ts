import { describe, expect, it } from "vitest";
import type { SessionCheckRecord, SessionDetail, SessionNoteLog, SessionTurn } from "@/lib/api";
import {
  buildTimeline,
  busiestColumn,
  checkSummary,
  dayRange,
  deliveryRows,
  firstRange,
  highlightParts,
  isActive,
  layoutCheckSpans,
  mergeTurns,
  momentContext,
  pipelineCounts,
  reachedStart,
  relativeTime,
  sessionConfigSlice,
  sessionFlow,
  thoughtSummary,
  toolChip,
  toolNames,
} from "@/lib/sessions";

// A turn at 19:<minute>:00, its seq the minute.
const turn = (content: string, minute: number, role: "user" | "tool" = "user"): SessionTurn => ({
  seq: minute,
  id: `m${minute}`,
  at: `2026-10-19T19:${String(minute).padStart(2, "0")}:00Z`,
  content,
  role,
});

const agent = (
  minute: number,
  calls: Array<[string, string, string | Record<string, unknown>]>
): SessionTurn => ({
  ...turn("", minute),
  role: "assistant",
  tool_calls: calls.map(([id, name, args]) => ({
    id,
    type: "function",
    function: { name, arguments: args },
  })),
});

const range = (lo: number, hi: number, start = false, end = true) => ({ lo, hi, start, end });

const check = (minute: number, outcome = "silent"): SessionCheckRecord => ({
  at: `2026-10-19T19:${String(minute).padStart(2, "0")}:30Z`,
  trigger: "edit",
  moment: "pay/rounding.py",
  outcome,
});

const note = (minute: number, verdict?: "used" | "wrong"): SessionNoteLog => ({
  seq: minute,
  number: 100 + minute,
  text: "note",
  trigger: "edit",
  memory_ids: [],
  source: null,
  created_at: `2026-10-19T19:${String(minute).padStart(2, "0")}:40Z`,
  handed_at: null,
  feedback: verdict ? { verdict, reason: "" } : null,
});

const all = { checks: true, tools: true, notesOnly: false };

describe("sessions", () => {
  it("is live only when recently written, otherwise idle", () => {
    const now = Date.parse("2026-10-19T19:10:00Z");
    expect(isActive({ last_event_at: "2026-10-19T19:09:00Z" }, now)).toBe(true);
    expect(isActive({ last_event_at: "2026-10-19T19:00:00Z" }, now)).toBe(false);
    expect(isActive({ last_event_at: null }, now)).toBe(false);
  });

  it("says how long ago in the page's language", () => {
    const now = Date.parse("2026-10-19T19:10:00Z");
    expect(relativeTime("2026-10-19T19:07:00Z", "en", now)).toBe("3 minutes ago");
    expect(relativeTime("2026-10-17T19:10:00Z", "en", now)).toBe("2 days ago");
  });

  it("merges a poll and an older page newest first, one turn per seq", () => {
    let turns = mergeTurns([], [turn("d", 4), turn("e", 5)]);
    turns = mergeTurns(turns, [turn("e", 5), turn("f", 6)]);
    turns = mergeTurns(turns, [turn("b", 2), turn("c", 3)]);
    expect(turns.map((t) => t.content)).toEqual(["f", "e", "d", "c", "b"]);
  });

  it("reads the newest page first, or a page with the hit in the middle", () => {
    expect(firstRange(250, 100, null)).toEqual({ from: 151, to: 250 });
    expect(firstRange(30, 100, null)).toEqual({ from: 1, to: 30 });
    expect(firstRange(0, 100, null)).toEqual({ from: 1, to: 0 });
    expect(firstRange(1000, 100, 400)).toEqual({ from: 350, to: 449 });
    expect(firstRange(1000, 100, 990)).toEqual({ from: 940, to: 1000 });
    expect(firstRange(1000, 100, 10)).toEqual({ from: 1, to: 100 });
    // A hit past the session's turns (it changed since) reads the newest page.
    expect(firstRange(50, 100, 80)).toEqual({ from: 1, to: 50 });
  });

  it("knows nothing older is left when saves dropped the turns below", () => {
    expect(reachedStart(1, [turn("a", 1)])).toBe(true);
    expect(reachedStart(3, [turn("c", 3)])).toBe(false);
    // Saves delete the oldest turns: a page that starts late or is empty is the start.
    expect(reachedStart(3, [turn("e", 5)])).toBe(true);
    expect(reachedStart(3, [])).toBe(true);
  });

  it("merges turns, checks and notes newest first, within the loaded turns", () => {
    const turns = [turn("ran tests", 5, "tool"), turn("fix rounding", 4)];
    const at4 = { ...check(4), turn_seq: 4 };
    const at1 = { ...check(4), turn_seq: 1 };
    const items = buildTimeline(turns, [at1, at4], [{ ...note(4), turn_seq: 4 }], range(4, 5), all);
    expect(items.map((i) => i.kind)).toEqual(["turn", "note", "check", "turn"]);

    // Once every older turn is loaded, the check on turn 1 shows too.
    expect(buildTimeline(turns, [at1], [], range(4, 5, true), all)).toHaveLength(3);
    // Opened around a hit: a check on a turn newer than the loaded ones waits for them.
    expect(buildTimeline(turns, [{ ...check(9), turn_seq: 9 }], [], range(4, 5, false, false), all))
      .toHaveLength(2);
    // Records from before turn_seq was kept fall back to their time.
    expect(buildTimeline(turns, [check(1), check(4)], [note(1)], range(4, 5), all)).toHaveLength(3);
  });

  it("filters tool turns, checks, or everything but notes", () => {
    const turns = [turn("ran tests", 5, "tool"), turn("fix rounding", 4)];
    const kinds = (f: typeof all) =>
      buildTimeline(turns, [check(4)], [note(4)], range(1, 5, true), f).map((i) => i.kind);
    expect(kinds({ ...all, tools: false })).toEqual(["note", "check", "turn"]);
    expect(kinds({ ...all, checks: false })).toEqual(["turn", "note", "turn"]);
    expect(kinds({ ...all, notesOnly: true })).toEqual(["note"]);
  });

  it("leaves out a user turn with no words", () => {
    const turns = [turn("  ", 5), turn("fix rounding", 4)];
    expect(buildTimeline(turns, [], [], range(4, 5, true), all)).toHaveLength(1);
  });

  it("counts each stage of the pipeline from the detail", () => {
    const counts = pipelineCounts({
      message_count: 40,
      check_count: 12,
      note_count: 2,
      credit_count: 1,
      checks: {
        note: 2,
        repeat: 1,
        dropped: 1,
        silent: 8,
        "skipped: host busy": 3,
        "skipped: note limit reached": 5,
        "not checked: replaced by a newer edit": 4,
      },
      notes: [note(1, "used"), note(2, "wrong")],
    } as unknown as SessionDetail);
    expect(counts.skippedTotal).toBe(8);
    expect(counts.notChecked).toBe(4);
    expect(counts.skipped[0]).toEqual({ reason: "note limit reached", count: 5 });
    expect(counts).toMatchObject({ sent: 2, used: 1, wrong: 1, notNeeded: 0 });
  });

  const counts = {
    messages: 40,
    checked: 12,
    silent: 8,
    errors: 0,
    skipped: [],
    skippedTotal: 8,
    notChecked: 0,
    repeat: 1,
    dropped: 1,
    sent: 2,
    used: 1,
    notNeeded: 0,
    wrong: 0,
  };
  const edges = (c: typeof counts) => {
    const flow = sessionFlow(c);
    return flow.links.map(
      (l) => `${flow.nodes[l.source].key}>${flow.nodes[l.target].key}=${l.value}`
    );
  };

  it("builds the flow from the counts, leaving out what is zero", () => {
    expect(edges(counts)).toEqual([
      "messages>checked=20",
      "messages>notMoment=20",
      "checked>spoke=4",
      "checked>silent=8",
      "checked>skipped=8",
      "spoke>sent=2",
      "spoke>repeat=1",
      "spoke>dropped=1",
      "sent>used=1",
      "sent>noAnswer=1",
    ]);
    // Columns: messages | checked, notMoment | spoke, silent, skipped | sent, repeat, dropped | used, noAnswer.
    expect(busiestColumn(sessionFlow(counts).nodes)).toBe(3);
    // Moments set aside before a check count as seen, not as checked.
    expect(edges({ ...counts, notChecked: 3 })).toEqual(
      expect.arrayContaining(["messages>checked=23", "checked>notChecked=3"])
    );
    // No node without a link ("failed", "wrong", "notNeeded" had nothing).
    expect(sessionFlow(counts).nodes.map((n) => n.key)).not.toContain("failed");
  });

  it("never draws a negative band when the counters disagree", () => {
    // More moments than messages, more answers than thoughts sent: history mixed in.
    const flow = sessionFlow({ ...counts, messages: 5, used: 9, sent: 2, checked: -3 });
    expect(flow.links.every((l) => l.value > 0)).toBe(true);
    expect(edges({ ...counts, messages: 5, used: 9 })).not.toContain("messages>notMoment");
    expect(edges({ ...counts, messages: 5, used: 9 })).not.toContainEqual(
      expect.stringContaining("noAnswer")
    );
    expect(
      sessionFlow({
        ...counts,
        messages: 0,
        checked: 0,
        skippedTotal: 0,
        silent: 0,
        repeat: 0,
        dropped: 0,
        sent: 0,
        used: 0,
      })
    ).toEqual({ nodes: [], links: [] });
  });

  it("places a thought at the first turn after it was handed over", () => {
    const turns = [turn("c", 6), turn("b", 5), turn("a", 3)];
    const handed = (n: SessionNoteLog, minute: number) => ({
      ...n,
      handed_at: `2026-10-19T19:0${minute}:10Z`,
    });
    const rows = deliveryRows(turns, [handed(note(1), 4), handed(note(2), 7), note(3)]);
    // #101 handed at 19:04:10 goes in with turn 5; #102 is after every turn.
    expect([...rows]).toEqual([[5, [101]]]);
  });
});

describe("check spans", () => {
  // Rows newest first, one per minute from 19:05 down to 19:01.
  const rows = [5, 4, 3, 2, 1].map((m) => Date.parse(`2026-10-19T19:0${m}:00Z`));
  const span = (seen: number, end: number, started?: number): SessionCheckRecord => ({
    at: `2026-10-19T19:0${end}:30Z`,
    seen_at: `2026-10-19T19:0${seen}:10Z`,
    started_at: started === undefined ? null : `2026-10-19T19:0${started}:20Z`,
    trigger: "edit",
    moment: `${seen}-${end}`,
    outcome: "silent",
  });

  it("runs from the row it was seen at up to the row it ended at", () => {
    const { spans } = layoutCheckSpans(rows, [span(2, 4, 3)]);
    expect(spans[0]).toMatchObject({ top: 1, bottom: 3, startRow: 2, column: 0, columns: 1 });
  });

  it("puts overlapping spans side by side and reuses a freed column", () => {
    const { spans } = layoutCheckSpans(rows, [span(1, 3), span(2, 4), span(4, 5)]);
    const byMoment = Object.fromEntries(spans.map((s) => [s.check.moment, s]));
    expect(byMoment["1-3"]).toMatchObject({ column: 0, columns: 2 });
    expect(byMoment["2-4"]).toMatchObject({ column: 1, columns: 2 });
    // 4-5 overlaps 2-4 only: column 0 is free again.
    expect(byMoment["4-5"].column).toBe(0);
  });

  it("starts a new group once nothing overlaps", () => {
    const { spans } = layoutCheckSpans(rows, [span(1, 2), span(4, 5)]);
    expect(spans.map((s) => s.columns)).toEqual([1, 1]);
  });

  it("clamps to the loaded rows and falls back to a one-row span without seen_at", () => {
    const old = { ...span(1, 1), seen_at: "2026-10-19T18:00:00Z" };
    const legacy = { ...span(3, 3), seen_at: undefined };
    const { spans } = layoutCheckSpans(rows, [old, legacy]);
    expect(spans.find((s) => s.check === old)).toMatchObject({ top: 4, bottom: 4 });
    expect(spans.find((s) => s.check === legacy)).toMatchObject({
      top: 2,
      bottom: 2,
      startRow: null,
    });
  });

  it("hides spans past the column cap and counts them", () => {
    const many = [1, 1, 1, 1, 1].map(() => span(1, 5));
    const { spans, hidden } = layoutCheckSpans(rows, many, 4);
    expect(spans).toHaveLength(4);
    expect(hidden).toBe(1);
    expect(layoutCheckSpans([], many).spans).toEqual([]);
  });
});

describe("the moment", () => {
  const turns = [
    turn("round the totals to cents", 1),
    { ...turn("I'll change the rounding helper.", 2), role: "assistant" as const },
    turn("pay/rounding.py edited", 3, "tool"),
    { ...turn("Tests pass.", 5), role: "assistant" as const },
    { ...turn("Used thought #7.", 6), role: "assistant" as const },
  ];

  it("is the turn the thought judged, by its seq", () => {
    expect(momentContext(turns, 2).moment?.content).toBe("I'll change the rounding helper.");
    expect(momentContext(turns, 9).moment).toBeNull();
    // A thought from before turn_seq was kept has no moment turn.
    expect(momentContext(turns, null).moment).toBeNull();
  });

  it("says where the thought arrived and what the agent said after it", () => {
    const ctx = momentContext(turns, 1, "2026-10-19T19:04:00Z");
    expect(ctx.arrives).toBe(5);
    expect(ctx.agentAfter.map((t) => t.seq)).toEqual([5, 6]);
    // Never handed over: nothing arrived.
    expect(momentContext(turns, 1, null)).toMatchObject({ arrives: null, agentAfter: [] });
  });
});

describe("tool calls", () => {
  it("names the tool and what it acts on", () => {
    const [read, bash, odd, empty] = (
      agent(1, [
        ["a", "Read", JSON.stringify({ file_path: "src/app.ts", limit: 20 })],
        ["b", "Bash", { command: "npm test", description: "run tests" }],
        ["c", "lookup", "not json"],
        ["d", "TodoWrite", { todos: [] }],
      ]) as Extract<SessionTurn, { role: "assistant" }>
    ).tool_calls!;
    expect(toolChip(read)).toEqual({ tool: "Read", target: "src/app.ts" });
    expect(toolChip(bash)).toEqual({ tool: "Bash", target: "npm test" });
    expect(toolChip(odd)).toEqual({ tool: "lookup", target: "not json" });
    expect(toolChip(empty)).toEqual({ tool: "TodoWrite", target: null });
  });

  it("finds the tool a tool turn answers", () => {
    const names = toolNames([agent(1, [["call_1", "Bash", {}]]), turn("ok", 2, "tool")]);
    expect(names.get("call_1")).toBe("Bash");
  });
});

describe("search", () => {
  it("marks the matched words, and words that start with them", () => {
    expect(highlightParts("The runner runs; rerun it", "run")).toEqual([
      { text: "The ", hit: false },
      { text: "runner", hit: true },
      { text: " ", hit: false },
      { text: "runs", hit: true },
      { text: "; rerun it", hit: false },
    ]);
    expect(highlightParts("Rounding to cents", "ROUNDING cents")).toEqual([
      { text: "Rounding", hit: true },
      { text: " to ", hit: false },
      { text: "cents", hit: true },
    ]);
    // Regex characters in the query are not a pattern; one-letter words are not marked.
    expect(highlightParts("a (bb) c.*", "(bb) a .*")).toEqual([
      { text: "a (", hit: false },
      { text: "bb", hit: true },
      { text: ") c.*", hit: false },
    ]);
  });

  it("turns the date filter's days into a range that covers the last day", () => {
    const r = dayRange("2026-12-01", "2026-12-03");
    expect(r.from).toBe(new Date("2026-12-01T00:00:00").toISOString());
    expect(r.to).toBe(new Date("2026-12-04T00:00:00").toISOString());
    expect(dayRange("", "")).toEqual({ from: undefined, to: undefined });
  });
});

describe("bank session defaults", () => {
  it("reads only the bank's own on/off overrides", () => {
    expect(sessionConfigSlice({ session_thoughts: true, session_document: "yes" })).toEqual({
      session_document: null,
      session_thoughts: true,
      session_drop_saved_turns: null,
      session_index_tool_output: null,
    });
  });
});

describe("summary sentences", () => {
  it("says what the moment was and what the agent made of the thought", () => {
    expect(
      thoughtSummary(
        {
          trigger: "task",
          moment: "",
          feedback: { verdict: "not_needed", reason: "  already done " },
        },
        "Don't care if you break my codex"
      )
    ).toEqual({
      kind: "task",
      text: "Don't care if you break my codex",
      verdict: "not_needed",
      reason: "already done",
    });
    const s = thoughtSummary({ trigger: "odd", moment: "x".repeat(200), feedback: null }, null);
    expect(s.kind).toBe("other");
    expect(s.verdict).toBe("none");
    expect(s.reason).toBeNull();
    expect(s.text).toHaveLength(90);
    expect(thoughtSummary({ trigger: "plan", moment: "", feedback: null }, null).text).toBeNull();
  });

  it("says how a check ended, with its reason", () => {
    expect(checkSummary({ trigger: "command", moment: "rm -rf build", outcome: "silent" })).toEqual(
      { kind: "command", text: "rm -rf build", result: "silent", reason: null }
    );
    expect(
      checkSummary({
        trigger: "command",
        moment: "ls",
        outcome: "not checked: replaced by a newer command",
      })
    ).toMatchObject({ result: "notChecked", reason: "replaced by a newer command" });
    expect(
      checkSummary({ trigger: "edit", moment: "a.py", outcome: "skipped: host busy" })
    ).toMatchObject({ result: "skipped", reason: "host busy" });
  });
});
