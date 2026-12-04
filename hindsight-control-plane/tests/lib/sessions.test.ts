import { describe, expect, it } from "vitest";
import type { SessionCheckRecord, SessionDetail, SessionNoteLog } from "@/lib/api";
import {
  buildTimeline,
  busiestColumn,
  checkSummary,
  deliveryRows,
  findMomentLine,
  isActive,
  layoutCheckSpans,
  mergeTranscriptPage,
  olderOffset,
  pipelineCounts,
  relativeTime,
  sessionFlow,
  thoughtSummary,
} from "@/lib/sessions";

const line = (content: string, minute: number, role = "user", saved = true) => ({
  role,
  content,
  timestamp: `2026-10-19T19:${String(minute).padStart(2, "0")}:00Z`,
  saved,
});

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

  it("merges a poll and an older page without duplicates, refreshing saved", () => {
    // 5 lines in all; page 0 holds the newest 2 (the newest one not saved yet).
    let lines = mergeTranscriptPage([], {
      items: [line("e", 5, "user", false), line("d", 4)],
      total: 5,
      limit: 2,
      offset: 0,
    });
    expect(olderOffset(lines, 5)).toBe(2);
    // A new line arrived, then a poll of page 0 and a load of the older page.
    lines = mergeTranscriptPage(lines, {
      items: [line("f", 6), line("e", 5)],
      total: 6,
      limit: 2,
      offset: 0,
    });
    expect(olderOffset(lines, 6)).toBe(3);
    lines = mergeTranscriptPage(lines, {
      items: [line("c", 3), line("b", 2)],
      total: 6,
      limit: 2,
      offset: 3,
    });
    expect(lines.map((l) => l.content)).toEqual(["f", "e", "d", "c", "b"]);
    expect(lines[1].saved).toBe(true);
  });

  it("merges lines, checks and notes newest first, within the loaded range", () => {
    const lines = mergeTranscriptPage([], {
      items: [line("ran tests", 5, "action"), line("fix rounding", 4)],
      total: 10,
      limit: 2,
      offset: 0,
    });
    const items = buildTimeline(lines, [check(1), check(4)], [note(4), note(1)], false, all);
    expect(items.map((i) => i.kind)).toEqual(["line", "note", "check", "line"]);

    // Once the whole transcript is loaded, older checks and notes show too.
    expect(buildTimeline(lines, [check(1)], [note(1)], true, all)).toHaveLength(4);
  });

  it("filters tool lines, checks, or everything but notes", () => {
    const lines = mergeTranscriptPage([], {
      items: [line("ran tests", 5, "action"), line("fix rounding", 4)],
      total: 2,
      limit: 2,
      offset: 0,
    });
    const kinds = (f: typeof all) =>
      buildTimeline(lines, [check(4)], [note(4)], true, f).map((i) => i.kind);
    expect(kinds({ ...all, tools: false })).toEqual(["note", "check", "line"]);
    expect(kinds({ ...all, checks: false })).toEqual(["line", "note", "line"]);
    expect(kinds({ ...all, notesOnly: true })).toEqual(["note"]);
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

  it("places a thought at the first conversation line after it was handed over", () => {
    const lines = mergeTranscriptPage([], {
      items: [line("c", 6), line("b", 5), line("a", 3)],
      total: 3,
      limit: 3,
      offset: 0,
    });
    const handed = (n: SessionNoteLog, minute: number) => ({
      ...n,
      handed_at: `2026-10-19T19:0${minute}:10Z`,
    });
    const rows = deliveryRows(lines, [handed(note(1), 4), handed(note(2), 7), note(3)]);
    // #101 handed at 19:04:10 goes in with line "b" (19:05); #102 is after every line.
    expect([...rows]).toEqual([[1, [101]]]);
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

describe("the moment's line", () => {
  const at = (sec: number) =>
    new Date(Date.parse("2026-10-21T18:34:36Z") + sec * 1000).toISOString();
  const anchor = Date.parse("2026-10-21T18:34:36Z");
  const convo = [
    { role: "user", content: "round the totals to cents", timestamp: at(-300) },
    { role: "assistant", content: "I'll change the rounding helper.", timestamp: at(-200) },
    { role: "action", content: "Edit pay/rounding.py", timestamp: at(-100) },
    { role: "action", content: "Bash pytest tests/", timestamp: at(-50) },
    { role: "assistant", content: "Tests pass.", timestamp: at(-10) },
  ];

  it("finds a recorded moment by its text, even cut off", () => {
    expect(findMomentLine(convo, "Bash pytest", "command", anchor)).toEqual({
      index: 3,
      inferred: false,
    });
    expect(findMomentLine(convo, "pay/rounding.py", "edit", anchor)).toEqual({
      index: 2,
      inferred: false,
    });
    expect(findMomentLine(convo, "round the totals…", "task", anchor)).toEqual({
      index: 0,
      inferred: false,
    });
  });

  it("infers the line from the trigger when the moment was not kept", () => {
    expect(findMomentLine(convo, "", "task", anchor)).toEqual({ index: 0, inferred: true });
    expect(findMomentLine(convo, "", "plan", anchor)).toEqual({ index: 4, inferred: true });
    expect(findMomentLine(convo, "", "edit", anchor)).toEqual({ index: 2, inferred: true });
    expect(findMomentLine(convo, "", "command", anchor)).toEqual({ index: 3, inferred: true });
    expect(findMomentLine(convo, "", "failure", anchor)).toEqual({ index: 3, inferred: true });
    // A moment that matches nothing falls back to the trigger too.
    expect(findMomentLine(convo, "something else", "task", anchor)).toEqual({
      index: 0,
      inferred: true,
    });
  });

  it("takes a line saved a few seconds after the anchor (thought #8329)", () => {
    // The request reached the saved conversation 4 s after Hindsight saw it.
    const lines = [
      { role: "user", content: "an older request", timestamp: at(-120) },
      { role: "assistant", content: "Ready to switch.", timestamp: at(-34) },
      { role: "user", content: "Don't care if you break my codex", timestamp: at(4) },
      { role: "assistant", content: "Then I'll copy your login.", timestamp: at(8) },
      { role: "user", content: "much later", timestamp: at(90) },
    ];
    expect(findMomentLine(lines, "", "task", anchor)).toEqual({ index: 2, inferred: true });
  });

  it("finds nothing outside the window or when no line fits", () => {
    expect(findMomentLine([], "", "task", anchor)).toBeNull();
    expect(
      findMomentLine([{ role: "user", content: "hi", timestamp: at(-3600) }], "", "task", anchor)
    ).toBeNull();
    expect(
      findMomentLine([{ role: "user", content: "hi", timestamp: at(0) }], "", "command", anchor)
    ).toBeNull();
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
