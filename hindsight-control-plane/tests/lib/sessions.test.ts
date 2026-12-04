import { describe, expect, it } from "vitest";
import type { SessionCheckRecord, SessionDetail, SessionNoteLog } from "@/lib/api";
import {
  buildTimeline,
  isActive,
  mergeTranscriptPage,
  olderOffset,
  pipelineCounts,
  relativeTime,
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
      checks: {
        note: 2,
        repeat: 1,
        dropped: 1,
        silent: 8,
        "skipped: host busy": 3,
        "skipped: note limit reached": 5,
      },
      notes: [note(1, "used"), note(2)],
    } as unknown as SessionDetail);
    expect(counts.spoke).toBe(4);
    expect(counts.skippedTotal).toBe(8);
    expect(counts.skipped[0]).toEqual({ reason: "note limit reached", count: 5 });
    expect(counts.verdicts).toEqual({ used: 1, not_needed: 0, wrong: 0, none: 1 });
  });
});
