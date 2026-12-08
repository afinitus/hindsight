/** Small rules shared by the Sessions list and a session's page (tests/lib/sessions.test.ts). */
import type {
  SessionCheckRecord,
  SessionDetail,
  SessionNoteLog,
  SessionSummary,
  SessionTurn,
} from "@/lib/api";

/**
 * The bank's defaults for new sessions, edited in the bank config's Sessions section, each
 * with its message-key prefix (`${key}Label`, `${key}Description`). Tri-state like the
 * recall fields: null inherits the server default, true/false overrides it for this bank. A
 * session's own flags (set on its first append, or changed on its page) win over them.
 */
export const SESSION_CONFIG_FIELDS = [
  ["session_document", "sessionDocument"],
  ["session_thoughts", "sessionThoughts"],
  ["session_drop_saved_turns", "sessionDropSavedTurns"],
  ["session_index_tool_output", "sessionIndexToolOutput"],
] as const;

export type SessionConfigEdits = Record<(typeof SESSION_CONFIG_FIELDS)[number][0], boolean | null>;

/** The bank's own session overrides; a field it does not override is null (inherit). */
export function sessionConfigSlice(overrides: Record<string, unknown>): SessionConfigEdits {
  const edits = {} as SessionConfigEdits;
  for (const [field] of SESSION_CONFIG_FIELDS) {
    const value = overrides[field];
    edits[field] = typeof value === "boolean" ? value : null;
  }
  return edits;
}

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

/** Merge a page of turns into the loaded ones, newest first, one per `seq` (turns never change). */
export function mergeTurns(turns: SessionTurn[], page: SessionTurn[]): SessionTurn[] {
  const bySeq = new Map(turns.map((t) => [t.seq, t]));
  for (const t of page) bySeq.set(t.seq, t);
  return [...bySeq.values()].sort((a, b) => b.seq - a.seq);
}

/**
 * The first turns a session page reads: the newest page, or, when a search hit opened it, a
 * page with `focus` in the middle (so the turns before and after the hit both show).
 */
export function firstRange(turnCount: number, pageSize: number, focus: number | null) {
  if (focus === null || focus > turnCount) {
    return { from: Math.max(1, turnCount - pageSize + 1), to: turnCount };
  }
  const from = Math.max(1, focus - Math.floor(pageSize / 2));
  return { from, to: Math.min(turnCount, from + pageSize - 1) };
}

/**
 * Whether a page read from `from` reached the session's first kept turn. Saves with
 * `drop_saved_turns` delete the oldest turns (always a prefix), so a page that starts later
 * than asked, or comes back empty, means nothing older is left to read.
 */
export function reachedStart(from: number, page: SessionTurn[]): boolean {
  return from <= 1 || page.length === 0 || page[0].seq > from;
}

/** Which turns are loaded: `lo`..`hi` by seq, and whether nothing is older / newer. */
export interface LoadedRange {
  lo: number;
  hi: number;
  /** Nothing older than `lo` is left to read. */
  start: boolean;
  /** `hi` is the session's newest turn. */
  end: boolean;
}

export type TimelineItem =
  | { kind: "turn"; at: number; turn: SessionTurn }
  | { kind: "check"; at: number; check: SessionCheckRecord }
  | { kind: "note"; at: number; note: SessionNoteLog };

export interface TimelineFilters {
  checks: boolean;
  tools: boolean;
  notesOnly: boolean;
}

// At the same instant the newest-first order still reads as cause before effect from the
// bottom up: the turn, then the check it triggered, then the note that check wrote.
const KIND_RANK = { note: 0, check: 1, turn: 2 } as const;

/**
 * One stream, newest first: the turns, the checks and the notes. A check or note is shown
 * only when the moment it judged (`turn_seq`) is among the loaded turns, so it never sits
 * next to a gap where its turns would be. Records from before `turn_seq` was kept fall back
 * to their time against the loaded turns' times.
 */
export function buildTimeline(
  turns: SessionTurn[],
  checks: SessionCheckRecord[],
  notes: SessionNoteLog[],
  range: LoadedRange,
  filters: TimelineFilters
): TimelineItem[] {
  const turnTimes = turns.map((t) => Date.parse(t.at));
  const from = range.start || !turns.length ? -Infinity : Math.min(...turnTimes);
  const to = range.end || !turns.length ? Infinity : Math.max(...turnTimes);
  const within = (seq: number | null | undefined, at: number) =>
    seq != null
      ? (range.start || seq >= range.lo) && (range.end || seq <= range.hi)
      : at >= from && at <= to;
  const items: TimelineItem[] = [];
  for (const note of notes) {
    const at = Date.parse(note.created_at);
    if (within(note.turn_seq, at)) items.push({ kind: "note", at, note });
  }
  if (!filters.notesOnly) {
    turns.forEach((turn, i) => {
      // A user turn with no words was only text Hindsight injected (older plugins sent those):
      // it would show as an empty bubble.
      if (turn.role === "user" && !turn.content.trim()) return;
      if (filters.tools || turn.role !== "tool")
        items.push({ kind: "turn", at: turnTimes[i], turn });
    });
    if (filters.checks) {
      for (const check of checks) {
        const at = Date.parse(check.at);
        if (within(check.turn_seq, at)) items.push({ kind: "check", at, check });
      }
    }
  }
  return items.sort((a, b) => b.at - a.at || KIND_RANK[a.kind] - KIND_RANK[b.kind]);
}

/** The counts the "How Hindsight followed this session" chart shows, from the detail. */
export function pipelineCounts(session: SessionDetail) {
  const skipped: Array<{ reason: string; count: number }> = [];
  let notChecked = 0;
  for (const [outcome, count] of Object.entries(session.checks)) {
    if (outcome.startsWith("skipped")) {
      skipped.push({ reason: outcome.slice("skipped".length).replace(/^:\s*/, ""), count });
    } else if (outcome.startsWith("not checked")) {
      notChecked += count;
    }
  }
  const verdicts = { not_needed: 0, wrong: 0 };
  for (const n of session.notes) {
    const v = n.feedback?.verdict;
    if (v === "not_needed" || v === "wrong") verdicts[v] += 1;
  }
  return {
    messages: session.message_count,
    checked: session.check_count,
    silent: session.checks.silent ?? 0,
    errors: session.checks.error ?? 0,
    skipped: skipped.sort((a, b) => b.count - a.count),
    skippedTotal: skipped.reduce((sum, s) => sum + s.count, 0),
    // Moments set aside before any check: not in check_count, like the skipped ones.
    notChecked,
    repeat: session.checks.repeat ?? 0,
    dropped: session.checks.dropped ?? 0,
    sent: session.checks.note ?? 0,
    used: session.credit_count,
    notNeeded: verdicts.not_needed,
    wrong: verdicts.wrong,
  };
}

export type PipelineCounts = ReturnType<typeof pipelineCounts>;

export type FlowKey =
  | "messages"
  | "notMoment"
  | "checked"
  | "skipped"
  | "notChecked"
  | "silent"
  | "failed"
  | "spoke"
  | "repeat"
  | "dropped"
  | "sent"
  | "used"
  | "notNeeded"
  | "wrong"
  | "noAnswer";

/** What a stage means, for its color: the main flow, a good end, a held one, a bad one, nothing. */
export type FlowTone = "flow" | "good" | "warn" | "bad" | "quiet";

const TONE: Record<FlowKey, FlowTone> = {
  messages: "flow",
  notMoment: "quiet",
  checked: "flow",
  skipped: "quiet",
  notChecked: "quiet",
  silent: "quiet",
  failed: "bad",
  spoke: "flow",
  repeat: "quiet",
  dropped: "warn",
  sent: "flow",
  used: "good",
  notNeeded: "warn",
  wrong: "bad",
  noAnswer: "quiet",
};

/**
 * The session as a flow, for a Sankey chart: each link's width is a count. A live session's
 * counters can disagree (they mix in history from before some were kept, e.g. fewer notes
 * than checks that ended "note"), so every value is clamped at 0, the remainders ("not a
 * moment", "no answer yet") never go negative, and links and nodes with nothing are left out
 * (the chart cannot draw a zero-width band). The chart sizes a node by the larger of what
 * flows in and out, so a mismatch makes a node taller, never breaks it.
 */
export function sessionFlow(c: PipelineCounts) {
  const pos = (n: number) => Math.max(0, Number.isFinite(n) ? n : 0);
  const moments = c.checked + c.skippedTotal + c.notChecked;
  const spoke = c.sent + c.repeat + c.dropped;
  // The order is the drawing order (the chart keeps it): within each column the node that
  // carries the flow onward comes first, so no band crosses another.
  const edges: Array<[FlowKey, FlowKey, number]> = [
    ["messages", "checked", moments],
    ["messages", "notMoment", c.messages - moments],
    ["checked", "spoke", spoke],
    ["checked", "silent", c.silent],
    ["checked", "skipped", c.skippedTotal],
    ["checked", "failed", c.errors],
    ["checked", "notChecked", c.notChecked],
    ["spoke", "sent", c.sent],
    ["spoke", "repeat", c.repeat],
    ["spoke", "dropped", c.dropped],
    ["sent", "used", c.used],
    ["sent", "notNeeded", c.notNeeded],
    ["sent", "wrong", c.wrong],
    ["sent", "noAnswer", c.sent - c.used - c.notNeeded - c.wrong],
  ];
  const kept = edges.map(([a, b, v]) => [a, b, pos(v)] as const).filter(([, , v]) => v > 0);
  const keys: FlowKey[] = [];
  const at = (k: FlowKey) => (keys.includes(k) ? keys.indexOf(k) : keys.push(k) - 1);
  const links = kept.map(([a, b, value]) => ({ source: at(a), target: at(b), value }));
  return { nodes: keys.map((key) => ({ key, tone: TONE[key] })), links };
}

/** The column each stage sits in, left to right. */
const FLOW_COLUMN: Record<FlowKey, number> = {
  messages: 0,
  checked: 1,
  notMoment: 1,
  spoke: 2,
  silent: 2,
  skipped: 2,
  failed: 2,
  notChecked: 2,
  sent: 3,
  repeat: 3,
  dropped: 3,
  used: 4,
  notNeeded: 4,
  wrong: 4,
  noAnswer: 4,
};

/** How many stages the fullest column holds: the chart's height grows with it. */
export function busiestColumn(nodes: Array<{ key: FlowKey }>): number {
  const counts = new Map<number, number>();
  for (const n of nodes) counts.set(FLOW_COLUMN[n.key], (counts.get(FLOW_COLUMN[n.key]) ?? 0) + 1);
  return Math.max(0, ...counts.values());
}

/**
 * Where each thought went into the agent's work: the first turn at or after it was handed
 * over (the agent's next step). Keyed by the turn's seq; a thought handed after the newest
 * loaded turn, or never handed, has no row. `turns` are newest first.
 */
export function deliveryRows(turns: SessionTurn[], notes: SessionNoteLog[]) {
  const rows = new Map<number, number[]>();
  for (const note of notes) {
    if (!note.handed_at) continue;
    const handed = Date.parse(note.handed_at);
    let hit: SessionTurn | undefined;
    for (const turn of turns) {
      if (Date.parse(turn.at) >= handed) hit = turn;
      else break;
    }
    if (hit) rows.set(hit.seq, [...(rows.get(hit.seq) ?? []), note.number]);
  }
  return rows;
}

/** One check drawn as a span over the timeline's rows, and where it sits among overlapping ones. */
interface CheckSpan {
  check: SessionCheckRecord;
  /** The row it ended at (newest first, so the upper row). */
  top: number;
  /** The row it was seen at (the lower row). */
  bottom: number;
  /** The row its check began at; null when it was never checked. */
  startRow: number | null;
  /** Its sub-column, and how many sub-columns its group of overlapping spans uses. */
  column: number;
  columns: number;
}

/**
 * Lays the checks out over the timeline's rows, calendar style. `rows` are the rows' times,
 * newest first; a time maps to the first row at or before it (clamped to the loaded rows), so a
 * span runs from the row where the moment was seen up to the row where its check ended. A
 * record from before `seen_at` was kept is a one-row span at `at`. Overlapping spans take the
 * first free sub-column; spans past `maxColumns` are left out and counted in `hidden`.
 */
export function layoutCheckSpans(rows: number[], checks: SessionCheckRecord[], maxColumns = 4) {
  if (!rows.length) return { spans: [] as CheckSpan[], hidden: 0 };
  const rowOf = (iso: string) => {
    const t = Date.parse(iso);
    const i = rows.findIndex((r) => r <= t);
    return i === -1 ? rows.length - 1 : i;
  };
  const placed = checks.map((check) => {
    const top = rowOf(check.at);
    const bottom = Math.max(top, rowOf(check.seen_at ?? check.at));
    const startRow = check.started_at
      ? Math.min(Math.max(rowOf(check.started_at), top), bottom)
      : null;
    return { check, top, bottom, startRow, column: 0, columns: 1 };
  });
  // Oldest start first; a column is free when its last span ended on a newer row.
  placed.sort((a, b) => b.bottom - a.bottom || b.top - a.top);
  const columnTop: number[] = [];
  let group: typeof placed = [];
  let groupTop = Infinity;
  const closeGroup = () => {
    const used = Math.max(0, ...group.map((s) => s.column)) + 1;
    for (const s of group) s.columns = used;
  };
  for (const span of placed) {
    if (span.bottom < groupTop) {
      // Nothing still open reaches this span's rows: a new group of overlaps starts.
      closeGroup();
      group = [];
      columnTop.length = 0;
    }
    let column = columnTop.findIndex((top) => top > span.bottom);
    if (column === -1) column = columnTop.push(span.top) - 1;
    else columnTop[column] = span.top;
    span.column = column;
    group.push(span);
    groupTop = Math.min(...columnTop);
  }
  closeGroup();
  const spans = placed
    .filter((s) => s.column < maxColumns)
    .map((s) => ({ ...s, columns: Math.min(s.columns, maxColumns) }));
  return { spans, hidden: placed.length - spans.length };
}

/** How many turns a thought or check dialog reads before and after its moment. */
export const MOMENT_BEFORE = 8;
export const MOMENT_AFTER = 6;

/**
 * A thought's or check's moment among the turns read around it (oldest first): the turn that
 * made it (`turn_seq`), where the thought reached the agent (the first turn after it was
 * handed over), and what the agent said next. No moment for records from before `turn_seq`
 * was kept: the dialog then shows the moment's text alone.
 */
export function momentContext(
  turns: SessionTurn[],
  turnSeq: number | null | undefined,
  handedAt?: string | null
) {
  const moment = turnSeq == null ? null : (turns.find((t) => t.seq === turnSeq) ?? null);
  const handed = handedAt ? Date.parse(handedAt) : null;
  const arrives =
    handed === null
      ? null
      : (turns.find((t) => Date.parse(t.at) > handed && (!moment || t.seq > moment.seq))?.seq ??
        null);
  const agentAfter =
    handed === null
      ? []
      : turns
          .filter(
            (t) =>
              t.role === "assistant" &&
              t.content.trim() !== "" &&
              Date.parse(t.at) > handed &&
              (!moment || t.seq > moment.seq)
          )
          .slice(0, 2);
  return { moment, arrives, agentAfter };
}

// The argument that says what a tool call acts on, most telling first.
const TARGET_KEYS = ["file_path", "path", "command", "pattern", "url", "query", "description"];

/** One tool call as a chip: the tool, and what it acts on (a file, a command, a query). */
export function toolChip(call: { function: { name: string; arguments: string | object } }) {
  let args: unknown = call.function.arguments;
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch {
      // Not JSON (some clients send plain text): the text itself is the target.
    }
  }
  let target: string | null = null;
  if (typeof args === "string") target = args;
  else if (args && typeof args === "object") {
    const rec = args as Record<string, unknown>;
    const key =
      TARGET_KEYS.find((k) => typeof rec[k] === "string" && rec[k]) ??
      Object.keys(rec).find((k) => typeof rec[k] === "string" && rec[k]);
    if (key) target = rec[key] as string;
  }
  return { tool: call.function.name, target: target ? clip(target, 60) : null };
}

/** Each tool call's name by its id, so a tool's output can say which tool it came from. */
export function toolNames(turns: SessionTurn[]) {
  const names = new Map<string, string>();
  for (const t of turns)
    if (t.role === "assistant")
      for (const c of t.tool_calls ?? []) names.set(c.id, c.function.name);
  return names;
}

/**
 * A search snippet split into plain and matched parts, so the matched words can be marked.
 * The server's text search stems words ("runs" finds "running"), so a word that starts with
 * a query word counts as matched. Words shorter than 2 letters are not marked.
 */
export function highlightParts(snippet: string, query: string) {
  const words = query
    .toLowerCase()
    .split(/[^\p{L}\p{N}_]+/u)
    .filter((w) => w.length >= 2)
    .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!words.length) return [{ text: snippet, hit: false }];
  // One capturing group: split() puts each match at an odd index.
  const re = new RegExp(`(?<![\\p{L}\\p{N}_])((?:${words.join("|")})[\\p{L}\\p{N}_]*)`, "iu");
  return snippet
    .split(re)
    .map((text, i) => ({ text, hit: i % 2 === 1 }))
    .filter((p) => p.text !== "");
}

/**
 * A date filter's days (`YYYY-MM-DD`, the page's own time zone) as the search's `from`/`to`:
 * from the start of the first day up to the end of the last.
 */
export function dayRange(fromDay: string, toDay: string) {
  const start = (day: string) => new Date(`${day}T00:00:00`);
  let to: string | undefined;
  if (toDay) {
    const end = start(toDay);
    end.setDate(end.getDate() + 1);
    to = end.toISOString();
  }
  return { from: fromDay ? start(fromDay).toISOString() : undefined, to };
}

type MomentKind = "task" | "plan" | "command" | "edit" | "failure" | "other";
const MOMENT_KINDS = new Set(["task", "plan", "command", "edit", "failure"]);

function clip(text: string, max: number): string | null {
  const one = text.replace(/\s+/g, " ").trim();
  if (!one) return null;
  return one.length > max ? `${one.slice(0, max - 1).trimEnd()}…` : one;
}

// The sentence around a reason ends it, so the reason's own full stop would double it.
const stripEnd = (text: string) => text.trim().replace(/[.。!！]+$/, "");

/**
 * The pieces of a thought's one-sentence summary: what the moment was ("You asked: …"), and
 * what the agent made of the thought. The dialog turns them into words in the page's language.
 */
export function thoughtSummary(
  note: Pick<SessionNoteLog, "trigger" | "moment" | "feedback">,
  momentLine: string | null
) {
  return {
    kind: (MOMENT_KINDS.has(note.trigger) ? note.trigger : "other") as MomentKind,
    text: clip(note.moment || momentLine || "", 90),
    verdict: note.feedback?.verdict ?? ("none" as const),
    reason: clip(stripEnd(note.feedback?.reason ?? ""), 140),
  };
}

type CheckResult = "note" | "silent" | "repeat" | "dropped" | "error" | "skipped" | "notChecked";

/** The pieces of a check's one-sentence summary: the moment, and how the check ended (and why). */
export function checkSummary(check: Pick<SessionCheckRecord, "trigger" | "moment" | "outcome">) {
  const colon = check.outcome.indexOf(":");
  const head = (colon === -1 ? check.outcome : check.outcome.slice(0, colon)).trim();
  const result: CheckResult =
    head === "not checked"
      ? "notChecked"
      : ((["note", "silent", "repeat", "dropped", "error", "skipped"] as const).find(
          (r) => r === head
        ) ?? "silent");
  return {
    kind: (MOMENT_KINDS.has(check.trigger) ? check.trigger : "other") as MomentKind,
    text: clip(check.moment, 90),
    result,
    reason: colon === -1 ? null : clip(stripEnd(check.outcome.slice(colon + 1)), 140),
  };
}
