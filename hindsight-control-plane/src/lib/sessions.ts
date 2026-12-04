/** Small rules shared by the Sessions list and a session's page (tests/lib/sessions.test.ts). */
import type {
  SessionCheckRecord,
  SessionDetail,
  SessionNoteLog,
  SessionTranscriptLine,
  SessionTranscriptPage,
  SessionSummary,
} from "@/lib/api";

/**
 * A session is "live" (green, pulsing) while its client wrote within this window, otherwise
 * idle. There is no "closed": a session that stopped is idle, and the server saves its
 * last turns once it has been idle a while (HINDSIGHT_API_SESSION_IDLE_MS).
 */
const ACTIVE_WINDOW_MS = 2 * 60 * 1000;

export function isActive(session: Pick<SessionSummary, "last_event_at">, now: number) {
  if (!session.last_event_at) return false;
  return now - Date.parse(session.last_event_at) < ACTIVE_WINDOW_MS;
}

/** "3 minutes ago" in the page's locale. */
export function relativeTime(dateStr: string, locale: string, now = Date.now()): string {
  const sec = Math.round((Date.parse(dateStr) - now) / 1000);
  const rtf = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
  const abs = Math.abs(sec);
  if (abs < 60) return rtf.format(sec, "second");
  if (abs < 3600) return rtf.format(Math.round(sec / 60), "minute");
  if (abs < 86_400) return rtf.format(Math.round(sec / 3600), "hour");
  return rtf.format(Math.round(sec / 86_400), "day");
}

/**
 * A transcript line with its position from the start of the conversation. The API pages
 * newest first, so a line's offset shifts every time a new line arrives; its position from
 * the start does not (the transcript only grows). Keying on it lets a poll of page 0 and a
 * "load older" page merge without duplicates, and lets the poll refresh a line's `saved`.
 */
export interface TranscriptLine extends SessionTranscriptLine {
  index: number;
}

/** Merge one page into the loaded lines, newest first. */
export function mergeTranscriptPage(
  lines: TranscriptLine[],
  page: SessionTranscriptPage
): TranscriptLine[] {
  const byIndex = new Map(lines.map((l) => [l.index, l]));
  page.items.forEach((item, i) => {
    const index = page.total - 1 - page.offset - i;
    byIndex.set(index, { ...item, index });
  });
  return [...byIndex.values()].sort((a, b) => b.index - a.index);
}

/** The offset of the next older page: how many lines are newer than the oldest one loaded. */
export function olderOffset(lines: TranscriptLine[], total: number): number {
  return lines.length ? total - lines[lines.length - 1].index : 0;
}

export type TimelineItem =
  | { kind: "line"; at: number; line: TranscriptLine }
  | { kind: "check"; at: number; check: SessionCheckRecord }
  | { kind: "note"; at: number; note: SessionNoteLog };

export interface TimelineFilters {
  checks: boolean;
  tools: boolean;
  notesOnly: boolean;
}

// At the same instant the newest-first order still reads as cause before effect from the
// bottom up: the line, then the check it triggered, then the note that check wrote.
const KIND_RANK = { note: 0, check: 1, line: 2 } as const;

/**
 * One stream, newest first: the conversation, the checks and the notes. When only part of
 * the transcript is loaded (`complete` false), checks and notes older than the oldest loaded
 * line are left out, so the page never shows a check next to a gap where its lines would be.
 */
export function buildTimeline(
  lines: TranscriptLine[],
  checks: SessionCheckRecord[],
  notes: SessionNoteLog[],
  complete: boolean,
  filters: TimelineFilters
): TimelineItem[] {
  const items: TimelineItem[] = [];
  const lineTimes = lines.map((l) => Date.parse(l.timestamp));
  const from = complete || !lines.length ? -Infinity : Math.min(...lineTimes);
  for (const note of notes) {
    const at = Date.parse(note.created_at);
    if (at >= from) items.push({ kind: "note", at, note });
  }
  if (!filters.notesOnly) {
    lines.forEach((line, i) => {
      if (filters.tools || line.role !== "action")
        items.push({ kind: "line", at: lineTimes[i], line });
    });
    if (filters.checks) {
      for (const check of checks) {
        const at = Date.parse(check.at);
        if (at >= from) items.push({ kind: "check", at, check });
      }
    }
  }
  return items.sort((a, b) => b.at - a.at || KIND_RANK[a.kind] - KIND_RANK[b.kind]);
}

/** The counts the "How Hindsight followed this session" pipeline shows, from the detail. */
export function pipelineCounts(session: SessionDetail) {
  const skipped: Array<{ reason: string; count: number }> = [];
  let spoke = 0;
  for (const [outcome, count] of Object.entries(session.checks)) {
    if (outcome.startsWith("skipped")) {
      skipped.push({ reason: outcome.slice("skipped".length).replace(/^:\s*/, ""), count });
    } else if (outcome === "note" || outcome === "repeat" || outcome === "dropped") {
      spoke += count;
    }
  }
  const verdicts = { used: 0, not_needed: 0, wrong: 0, none: 0 };
  for (const n of session.notes) verdicts[n.feedback?.verdict ?? "none"] += 1;
  return {
    messages: session.message_count,
    checked: session.check_count,
    silent: session.checks.silent ?? 0,
    errors: session.checks.error ?? 0,
    skipped: skipped.sort((a, b) => b.count - a.count),
    skippedTotal: skipped.reduce((sum, s) => sum + s.count, 0),
    spoke,
    repeat: session.checks.repeat ?? 0,
    dropped: session.checks.dropped ?? 0,
    sent: session.note_count,
    verdicts,
  };
}
