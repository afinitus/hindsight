"use client";

import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useLocale, useTranslations } from "next-intl";
import {
  AlertTriangle,
  ArrowLeft,
  Ban,
  CheckCheck,
  ChevronRight,
  FileText,
  Hand,
  Lightbulb,
  Minus,
  Repeat,
  Search,
  SkipForward,
  Wrench,
} from "lucide-react";
import {
  client,
  type SessionCheckRecord,
  type SessionDetail as Session,
  type SessionFlags,
  type SessionNoteLog,
  type SessionSearchResponse,
  type SessionTurn,
} from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import {
  buildTimeline,
  deliveryRows,
  firstRange,
  mergeTurns,
  momentContext,
  pipelineCounts,
  reachedStart,
  relativeTime,
  busiestColumn,
  layoutCheckSpans,
  sessionFlow,
  checkSummary,
  thoughtSummary,
  toolChip,
  toolNames,
  MOMENT_AFTER,
  MOMENT_BEFORE,
  type FlowKey,
  type FlowTone,
  type LoadedRange,
  type PipelineCounts,
  type TimelineFilters,
  type TimelineItem,
} from "@/lib/sessions";
import { ResponsiveContainer, Sankey, Tooltip } from "recharts";
import type { TooltipContentProps } from "recharts";
import { resolveHarnessLogo } from "@/lib/harness-logo";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { HarnessLogo } from "@/components/ui/harness-logo";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { UnderlineTabs } from "@/components/ui/underline-tabs";
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table";
import { useRouter } from "next/navigation";
import { bankRoute } from "@/lib/bank-url";
import { cn } from "@/lib/utils";
import { HitRow, SessionStatusDot, sessionHarness } from "./sessions-view";
import { Input } from "@/components/ui/input";

// The detail is one GET (summary, notes, the latest checks); turns are read by seq, and a
// re-read only asks for the turns that arrived since. It replaced a page that downloaded the
// full event log before showing anything, then one that re-read the newest 200 transcript
// lines on every refresh.
const REFRESH_MS = 5000;
// A session whose client went quiet this long stops being polled (unless a check is still
// running): it is almost surely over, and a forgotten tab should not poll forever.
const FOLLOW_WINDOW_MS = 10 * 60 * 1000;
const PAGE_SIZE = 100;
// The decision model sends a note when its probability reaches this bar.
const GATE_BAR = 0.5;
// Tool output shown before "show all": most outputs fit, a long log would bury the page.
const OUTPUT_CAP = 2000;

type Translate = ReturnType<typeof useTranslations<"sessionsView">>;
// One tab per feature: the session's own trace, what Hindsight did alongside it, its settings.
type PageTab = "trace" | "thoughts" | "settings";

const TRIGGERS = new Set(["task", "plan", "command", "edit", "failure"]);
const OUTCOMES = new Set(["note", "silent", "dropped", "repeat", "skipped", "error"]);
type Outcome = "note" | "silent" | "dropped" | "repeat" | "skipped" | "error" | "notChecked";
// Reflect's model calls that have a plain-words name; any other kind is shown as is.
const STEP_KINDS = new Set([
  "decision_pick",
  "decision_prune",
  "decision_evidence_sufficiency",
  "reflect",
  "reflect_tool_call",
  "reflect_structured",
  "final_rewrite",
  "closing_done",
]);
type StepKind =
  | "decision_pick"
  | "decision_prune"
  | "decision_evidence_sufficiency"
  | "reflect"
  | "reflect_tool_call"
  | "reflect_structured"
  | "final_rewrite"
  | "closing_done";

function triggerLabel(t: Translate, trigger: string) {
  return TRIGGERS.has(trigger)
    ? t(`trigger.${trigger as "task" | "plan" | "command" | "edit" | "failure"}`)
    : trigger;
}

function outcomeHead(outcome: string): Outcome | null {
  const head = outcome.split(":")[0].trim();
  // "not checked: <why>": a moment set aside before any check.
  if (head === "not checked") return "notChecked";
  return OUTCOMES.has(head) ? (head as Outcome) : null;
}

/** A check outcome as the server counts it; "skipped: host busy" keeps its reason. */
function outcomeLabel(t: Translate, outcome: string) {
  const head = outcomeHead(outcome);
  if (!head) return outcome;
  const colon = outcome.indexOf(":");
  const reason = colon === -1 ? "" : outcome.slice(colon + 1).trim();
  return reason ? `${t(`outcome.${head}`)}: ${reason}` : t(`outcome.${head}`);
}

function stepLabel(t: Translate, kind: string, detail: string) {
  if (STEP_KINDS.has(kind)) return t(`stepKind.${kind as StepKind}`);
  // The server writes a search's detail as "<query> -> <n> found" (sessions/service.py).
  if (/ -> \d+ found$/.test(detail)) return t("stepSearch", { tool: kind });
  return kind;
}

const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

const OUTCOME_COLOR: Record<Outcome, string> = {
  note: "bg-primary",
  silent: "bg-muted-foreground/40",
  repeat: "bg-amber-500",
  dropped: "bg-amber-500",
  skipped: "bg-muted-foreground/20",
  notChecked: "bg-muted-foreground/20",
  error: "bg-red-500",
};

/**
 * One session, read as a story: what was said turn by turn, and, with thoughts on, how
 * Hindsight followed along (each check and each thought, and how every thought was made).
 * `focusSeq` (a search hit) opens it around that turn and marks it.
 */
export function SessionDetail({
  sessionId,
  focusSeq,
  onBack,
}: {
  sessionId: string;
  focusSeq: number | null;
  onBack: () => void;
}) {
  const t = useTranslations("sessionsView");
  const locale = useLocale();
  const { currentBank } = useBank();
  const [session, setSession] = useState<Session | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const router = useRouter();
  // The Documents tab's own dialog (text, chunks, tags, history), not a reduced copy of it.
  // It used to open a chunk-viewer dialog here, which showed only the text.
  const openDocument = (id: string) =>
    currentBank &&
    router.push(bankRoute(currentBank, `?view=documents&document=${encodeURIComponent(id)}`));
  const [opened, setOpened] = useState<Opened | null>(null);
  const [tab, setTab] = useState<PageTab>("trace");
  // The turn to open the page around and mark: the search hit the page was opened at, then the
  // last hit picked in the trace's own search.
  const [focus, setFocus] = useState<number | null>(focusSeq);
  const [turns, setTurns] = useState<SessionTurn[]>([]);
  const [range, setRange] = useState<LoadedRange | null>(null);
  const [turnsError, setTurnsError] = useState<string | null>(null);
  const [loadingMore, setLoadingMore] = useState<"older" | "newer" | null>(null);
  const [filters, setFilters] = useState<TimelineFilters>({
    checks: true,
    tools: true,
    notesOnly: false,
  });
  // The newest request wins: a slow response must not overwrite a newer one.
  const requestRef = useRef(0);
  // The range as of now, for reads that started before the last change to it.
  const rangeRef = useRef<LoadedRange | null>(null);
  const updateRange = (f: (r: LoadedRange | null) => LoadedRange | null) => {
    rangeRef.current = f(rangeRef.current);
    setRange(rangeRef.current);
  };

  const load = useCallback(async () => {
    if (!currentBank) return;
    const req = ++requestRef.current;
    let detail: Session;
    try {
      detail = await client.getSession(currentBank, sessionId);
    } catch (e) {
      if (req !== requestRef.current) return;
      if ((e as { status?: number }).status === 404) setNotFound(true);
      else setError(errorText(e));
      return;
    }
    if (req !== requestRef.current) return;
    setSession(detail);
    setError(null);
    setNow(Date.now());
    // First read: the newest page, or the page around the hit. Later reads: only the turns
    // that arrived since, and only while the newest turns are the ones shown.
    const r = rangeRef.current;
    const count = detail.turn_count;
    let from: number;
    let to: number;
    if (!r) ({ from, to } = firstRange(count, PAGE_SIZE, focus));
    else if (r.end && count > r.hi) {
      from = r.hi + 1;
      to = Math.min(count, r.hi + PAGE_SIZE);
    } else return;
    if (to < from) {
      updateRange(() => ({ lo: 1, hi: 0, start: true, end: true }));
      return;
    }
    try {
      const page = await client.getSessionTurns(currentBank, sessionId, {
        fromSeq: from,
        toSeq: to,
        limit: to - from + 1,
      });
      if (req !== requestRef.current) return;
      setTurns((prev) => mergeTurns(prev, page.items));
      updateRange((cur) =>
        cur
          ? { ...cur, hi: Math.max(cur.hi, to), end: to >= count }
          : { lo: from, hi: to, start: reachedStart(from, page.items), end: to >= count }
      );
      setTurnsError(null);
    } catch (e) {
      if (req === requestRef.current) setTurnsError(errorText(e));
    }
  }, [currentBank, sessionId, focus]);

  const loadMore = async (dir: "older" | "newer") => {
    const r = rangeRef.current;
    if (!currentBank || !session || !r || loadingMore) return;
    const from = dir === "older" ? Math.max(1, r.lo - PAGE_SIZE) : r.hi + 1;
    const to = dir === "older" ? r.lo - 1 : Math.min(session.turn_count, r.hi + PAGE_SIZE);
    if (to < from) return;
    setLoadingMore(dir);
    try {
      const page = await client.getSessionTurns(currentBank, sessionId, {
        fromSeq: from,
        toSeq: to,
        limit: to - from + 1,
      });
      setTurns((prev) => mergeTurns(prev, page.items));
      updateRange((cur) =>
        !cur
          ? cur
          : dir === "older"
            ? { ...cur, lo: Math.min(cur.lo, from), start: reachedStart(from, page.items) }
            : { ...cur, hi: Math.max(cur.hi, to), end: to >= session.turn_count }
      );
    } catch (e) {
      setTurnsError(errorText(e));
    } finally {
      setLoadingMore(null);
    }
  };
  // The scroll watcher below keeps one observer; it calls the newest loadMore through this.
  const loadMoreRef = useRef(loadMore);
  loadMoreRef.current = loadMore;

  useEffect(() => {
    load();
  }, [load]);

  // Re-read only while the tab is visible and the session can still change.
  const follow =
    !!session &&
    (session.checking ||
      (!!session.last_event_at && now - Date.parse(session.last_event_at) < FOLLOW_WINDOW_MS));
  useEffect(() => {
    if (!follow) return;
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, REFRESH_MS);
    const onVisible = () => document.visibilityState === "visible" && load();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [follow, load]);

  // Older turns load by themselves when the end of the list scrolls into view.
  const sentinelRef = useRef<HTMLDivElement>(null);
  const canLoadOlder = !!range && !range.start;
  useEffect(() => {
    const el = sentinelRef.current;
    if (!el || !canLoadOlder || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) loadMoreRef.current("older");
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [canLoadOlder, tab]);

  // Opened from a search hit: scroll to that turn once it is on the page. The narrow and the
  // wide layouts both render it, so the visible copy is the one to scroll to.
  const scrolledRef = useRef(false);
  useEffect(() => {
    if (focus === null || scrolledRef.current || tab !== "trace") return;
    const el = [...document.querySelectorAll<HTMLElement>(`[data-seq="${focus}"]`)].find(
      (e) => e.offsetParent !== null
    );
    if (el) {
      el.scrollIntoView({ block: "center" });
      scrolledRef.current = true;
    }
  }, [focus, turns, tab]);

  // A hit of the trace's search: scroll to it when it is loaded, else read the page around it.
  const jumpTo = (seq: number) => {
    scrolledRef.current = false;
    const r = rangeRef.current;
    if (!r || seq < r.lo || seq > r.hi) {
      updateRange(() => null);
      setTurns([]);
    }
    setFocus(seq);
  };

  const lanes = !!session?.thoughts;
  // Hindsight's column only on the Thoughts tab: the trace is the conversation alone.
  const lanesOn = lanes && tab === "thoughts";
  const delivered = useMemo(
    () => (session && lanes ? deliveryRows(turns, session.notes) : new Map<number, number[]>()),
    [session, lanes, turns]
  );
  const names = useMemo(() => toolNames(turns), [turns]);
  const timeline = useMemo(() => {
    if (!session || !range) return [];
    const f = lanesOn ? filters : { checks: false, tools: filters.tools, notesOnly: false };
    return buildTimeline(
      turns,
      lanesOn ? (session.recent_checks ?? []) : [],
      lanesOn ? session.notes : [],
      range,
      f
    );
  }, [session, lanesOn, turns, range, filters]);

  const back = (
    <button
      type="button"
      onClick={onBack}
      className="mb-3 inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground"
    >
      <ArrowLeft className="h-4 w-4" />
      {t("backToSessions")}
    </button>
  );

  if (notFound || (!session && error)) {
    return (
      <div>
        {back}
        <div className="rounded-xl border border-dashed border-border py-16 text-center text-sm text-muted-foreground">
          {notFound ? t("notFound") : error}
        </div>
      </div>
    );
  }
  if (!session) {
    return (
      <div className="flex justify-center py-16">
        <Spinner size="lg" />
      </div>
    );
  }

  const harness = sessionHarness(session);
  const harnessLabel = resolveHarnessLogo(harness)?.label;
  const checks = Object.entries(session.checks).sort((a, b) => b[1] - a[1]);
  const toggle = (key: keyof TimelineFilters) => setFilters((f) => ({ ...f, [key]: !f[key] }));
  // Saves with drop_saved_turns delete the oldest turns: say so where they would be.
  const oldest = turns.length ? turns[turns.length - 1].seq : null;
  const dropped = !!range?.start && session.turn_count > 0 && (oldest === null || oldest > 1);

  // The trace (conversation alone) and, on the Thoughts tab, the same turns with Hindsight's
  // column beside them: one list, one loader, so switching tabs keeps what is loaded.
  const timelineSection = (
    <Section title={lanesOn ? t("timeline") : t("trace")} id="session-timeline">
      <p className="mb-3 text-xs text-muted-foreground">
        {lanesOn ? t("timelineHint") : t("traceHint")}
      </p>
      <div className="mb-3 flex flex-wrap gap-1.5">
        {lanesOn && (
          <FilterChip on={filters.checks} onClick={() => toggle("checks")}>
            {t("filterChecks")}
          </FilterChip>
        )}
        <FilterChip on={filters.tools} onClick={() => toggle("tools")}>
          {t("filterTools")}
        </FilterChip>
        {lanesOn && (
          <FilterChip on={filters.notesOnly} onClick={() => toggle("notesOnly")}>
            {t("filterNotesOnly")}
          </FilterChip>
        )}
      </div>

      {turnsError && (
        <div className="mb-3 rounded-lg border border-dashed border-border px-3 py-2 text-xs text-muted-foreground">
          {t("turnsError", { message: turnsError })}
        </div>
      )}

      {range && !range.end && (
        <div className="mb-3">
          <Button
            variant="outline"
            size="sm"
            onClick={() => loadMore("newer")}
            disabled={!!loadingMore}
          >
            {loadingMore === "newer" && <Spinner size="sm" />}
            {t("loadNewer")}
          </Button>
        </div>
      )}

      {!range ? (
        <Spinner size="sm" />
      ) : timeline.length === 0 ? (
        <div className="flex flex-col items-center gap-2 py-8 text-center">
          <Lightbulb className="h-6 w-6 text-muted-foreground/60" />
          <div className="text-sm font-medium">{t("timelineEmpty")}</div>
          <p className="max-w-md text-xs text-muted-foreground">
            {session.thoughts ? t("noNotesLive") : t("noNotesOff")}
          </p>
        </div>
      ) : (
        <Lanes
          timeline={timeline}
          delivered={delivered}
          lanes={lanesOn}
          names={names}
          focusSeq={focus}
          t={t}
          locale={locale}
          onOpen={setOpened}
        />
      )}

      <div
        ref={sentinelRef}
        className="mt-3 flex flex-wrap items-center gap-3 text-xs text-muted-foreground"
      >
        {session.turn_count > 0 && (
          <span>{t("turnsShown", { shown: turns.length, total: session.turn_count })}</span>
        )}
        {canLoadOlder && (
          <Button
            variant="outline"
            size="sm"
            onClick={() => loadMore("older")}
            disabled={!!loadingMore}
          >
            {loadingMore === "older" && <Spinner size="sm" />}
            {t("loadOlder")}
          </Button>
        )}
        {dropped && <span>{t("turnsDropped")}</span>}
      </div>
    </Section>
  );

  return (
    <div>
      {back}

      {/* Header */}
      <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0 flex-1">
          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
            <SessionStatusDot session={session} now={now} className="shrink-0" />
            <HarnessLogo harness={harness} size={22} />
            <h1 className="min-w-0 break-all font-mono text-lg font-semibold text-foreground">
              {session.session_id}
            </h1>
            <span
              className={cn(
                "rounded-full px-2.5 py-0.5 text-xs",
                session.thoughts
                  ? "bg-emerald-500/15 font-medium text-emerald-700 dark:text-emerald-400"
                  : "border border-border text-muted-foreground"
              )}
            >
              {session.thoughts ? t("thoughtsOn") : t("thoughtsOff")}
            </span>
            <span className="rounded-full border border-border px-2.5 py-0.5 text-xs text-muted-foreground">
              {session.document ? t("documentOn") : t("documentOff")}
            </span>
            {session.checking && (
              <span className="rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
                {t("checking")}
              </span>
            )}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
            {harnessLabel && <span>{harnessLabel}</span>}
            <span>{t("turnCount", { count: session.turn_count })}</span>
            <span title={new Date(session.created_at).toLocaleString(locale)}>
              {t("startedAt", { when: relativeTime(session.created_at, locale, now) })}
            </span>
            {session.last_event_at && (
              <span title={new Date(session.last_event_at).toLocaleString(locale)}>
                {t("lastActivityAt", {
                  when: relativeTime(session.last_event_at, locale, now),
                })}
              </span>
            )}
          </div>
        </div>
        {session.saved_turns > 0 && (
          <Button
            variant="outline"
            size="sm"
            className="self-start"
            onClick={() => openDocument(session.document_id)}
          >
            <FileText />
            {t("openDocument")}
          </Button>
        )}
      </div>

      {error && (
        <div className="mb-3 text-xs text-amber-700 dark:text-amber-400">
          {t("pollError", { message: error })}
        </div>
      )}

      <UnderlineTabs
        tabs={[
          { id: "trace" as const, label: t("tabTrace") },
          { id: "thoughts" as const, label: t("tabThoughts"), off: !session.thoughts },
          { id: "settings" as const, label: t("tabSettings") },
        ]}
        value={tab}
        onChange={setTab}
        className="mb-4"
      />

      {tab === "trace" && (
        <div className="space-y-4">
          <TurnSearch sessionId={sessionId} locale={locale} t={t} onPick={jumpTo} />
          {timelineSection}
        </div>
      )}

      {tab === "thoughts" &&
        (!session.thoughts ? (
          <div className="rounded-xl border border-dashed border-border px-4 py-12 text-center">
            <div className="text-sm font-medium">{t("thoughtsOffTitle")}</div>
            <p className="mx-auto mt-1 max-w-md text-xs text-muted-foreground">
              {t("thoughtsOffHint")}
            </p>
            <Button variant="outline" size="sm" className="mt-3" onClick={() => setTab("settings")}>
              {t("tabSettings")}
            </Button>
          </div>
        ) : (
          <div className="space-y-4">
            <Pipeline
              session={session}
              t={t}
              locale={locale}
              onOpen={setOpened}
              onJumpToTimeline={() =>
                document.getElementById("session-timeline")?.scrollIntoView({ behavior: "smooth" })
              }
            />
            <div className="grid items-start gap-4 lg:grid-cols-3">
              <Section title={t("request")}>
                {session.request ? (
                  <p className="line-clamp-6 whitespace-pre-wrap break-words text-sm">
                    {session.request}
                  </p>
                ) : (
                  <p className="text-sm text-muted-foreground">{t("noRequest")}</p>
                )}
              </Section>

              <Section title={t("files")}>
                {session.files.length === 0 ? (
                  <p className="text-sm text-muted-foreground">{t("noChanges")}</p>
                ) : (
                  <>
                    <div className="mb-2 text-xs text-muted-foreground">
                      {t("filesChanged", { count: session.files.length })}
                    </div>
                    <ul className="space-y-1 text-xs">
                      {session.files.map((f) => (
                        <li key={f.path} className="flex items-start justify-between gap-2">
                          <span className="min-w-0 break-all font-mono">{f.path}</span>
                          <span className="shrink-0 tabular-nums">
                            <span className="text-emerald-600 dark:text-emerald-400">
                              +{f.added}
                            </span>{" "}
                            <span className="text-red-600 dark:text-red-400">−{f.removed}</span>
                          </span>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
              </Section>

              <Section title={t("checkOutcomes")}>
                {checks.length === 0 ? (
                  <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
                ) : (
                  // Long sessions have a dozen outcomes: the list scrolls instead of making
                  // the row of cards as tall as it.
                  <div className="max-h-72 overflow-y-auto pr-1">
                    <Table className="min-w-0 text-xs">
                      <TableBody>
                        {checks.map(([outcome, count]) => {
                          const head = outcomeHead(outcome);
                          return (
                            <TableRow key={outcome}>
                              <TableCell className="py-1.5">
                                <div className="flex items-center gap-1.5 font-medium">
                                  <span
                                    className={cn(
                                      "h-2 w-2 shrink-0 rounded-full",
                                      head ? OUTCOME_COLOR[head] : "bg-muted-foreground/40"
                                    )}
                                  />
                                  {outcomeLabel(t, outcome)}
                                </div>
                                {head && (
                                  <div className="mt-0.5 text-xs text-muted-foreground">
                                    {t(`outcomeMeaning.${head}`)}
                                  </div>
                                )}
                              </TableCell>
                              <TableCell className="py-1.5 text-right font-semibold tabular-nums">
                                {count}
                              </TableCell>
                            </TableRow>
                          );
                        })}
                      </TableBody>
                    </Table>
                  </div>
                )}
              </Section>
            </div>
            {timelineSection}
          </div>
        ))}

      {tab === "settings" && (
        <div className="space-y-4">
          <FlagsPanel
            session={session}
            t={t}
            onChanged={(summary) => setSession((s) => (s ? { ...s, ...summary } : s))}
          />
          <MetadataPanel metadata={session.metadata} t={t} />
        </div>
      )}

      <ItemDialog
        sessionId={sessionId}
        opened={opened}
        notes={session.notes}
        t={t}
        locale={locale}
        onOpen={setOpened}
        onClose={() => setOpened(null)}
        onOpenDocument={openDocument}
      />
    </div>
  );
}

// The flags in the order shown, with their message keys.
const FLAGS = [
  ["document", "document"],
  ["thoughts", "thoughts"],
  ["drop_saved_turns", "dropSavedTurns"],
  ["index_tool_output", "indexToolOutput"],
] as const;

/** The session's four flags, each a switch with one line on what it does; a change saves at once. */
function FlagsPanel({
  session,
  t,
  onChanged,
}: {
  session: Session;
  t: Translate;
  onChanged: (summary: Partial<Session>) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { currentBank } = useBank();
  const untilSave =
    session.save_every_turns !== undefined && session.turns_since_save !== undefined
      ? Math.max(session.save_every_turns - session.turns_since_save, 0)
      : null;
  const set = async (flag: keyof SessionFlags, value: boolean) => {
    if (!currentBank) return;
    setBusy(true);
    setError(null);
    try {
      onChanged(await client.updateSession(currentBank, session.session_id, { [flag]: value }));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Section title={t("flagsTitle")}>
      <ul className="divide-y divide-border/60">
        {FLAGS.map(([flag, key]) => (
          <li key={flag} className="flex items-start justify-between gap-4 py-3 first:pt-0">
            <div className="min-w-0">
              <label htmlFor={`flag-${flag}`} className="text-sm font-medium">
                {t(`flag.${key}.label`)}
              </label>
              <p className="text-xs text-muted-foreground">{t(`flag.${key}.hint`)}</p>
              {flag === "document" && session.document && (
                <p className="mt-1 text-xs text-muted-foreground">
                  {t("savedTurns", { saved: session.saved_turns, unsaved: session.unsaved_turns })}
                  {untilSave !== null && ` · ${t("nextSave", { count: untilSave })}`}
                </p>
              )}
            </div>
            <Switch
              id={`flag-${flag}`}
              checked={session[flag]}
              disabled={busy}
              onCheckedChange={(v) => set(flag, v)}
            />
          </li>
        ))}
      </ul>
      {error && (
        <p className="mt-2 text-xs text-red-600 dark:text-red-400">
          {t("flagsError", { message: error })}
        </p>
      )}
    </Section>
  );
}

/** Search inside this session: the bank's session search with this session's id as the filter.
 *  A hit scrolls the trace to its turn. */
function TurnSearch({
  sessionId,
  locale,
  t,
  onPick,
}: {
  sessionId: string;
  locale: string;
  t: Translate;
  onPick: (seq: number) => void;
}) {
  const { currentBank } = useBank();
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SessionSearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const q = query.trim();
    if (!currentBank || !q) {
      setHits(null);
      return;
    }
    let live = true;
    const id = window.setTimeout(() => {
      client.searchSessions(currentBank, q, { sessionIds: [sessionId], limit: 25 }).then(
        (r) => {
          if (!live) return;
          setHits(r);
          setError(null);
        },
        (e) => live && setError(errorText(e))
      );
    }, 250);
    return () => {
      live = false;
      window.clearTimeout(id);
    };
  }, [currentBank, sessionId, query]);
  return (
    <div>
      <div className="relative w-full sm:w-96">
        <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
        <Input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={t("traceSearchPlaceholder")}
          aria-label={t("traceSearchPlaceholder")}
          className="pl-8"
        />
      </div>
      {error && <p className="mt-2 text-xs text-red-600 dark:text-red-400">{error}</p>}
      {hits &&
        (hits.hits.length === 0 ? (
          <p className="mt-2 text-xs text-muted-foreground">{t("emptySearch")}</p>
        ) : (
          <ul className="mt-2 max-h-80 space-y-1.5 overflow-y-auto pr-1">
            {hits.hits.map((hit) => (
              <li key={hit.seq}>
                <HitRow
                  hit={hit}
                  query={query.trim()}
                  locale={locale}
                  inSession
                  onOpen={(_, seq) => seq !== undefined && onPick(seq)}
                />
              </li>
            ))}
          </ul>
        ))}
    </div>
  );
}

/** What the client sent with the session (harness, branch, ...), as it was sent. */
function MetadataPanel({ metadata, t }: { metadata: Record<string, unknown>; t: Translate }) {
  const entries = Object.entries(metadata ?? {});
  return (
    <Section title={t("metadataTitle")}>
      {entries.length === 0 ? (
        <p className="text-xs text-muted-foreground">{t("metadataEmpty")}</p>
      ) : (
        <dl className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm">
          {entries.map(([k, v]) => (
            <Fragment key={k}>
              <dt className="truncate text-muted-foreground">{k}</dt>
              <dd className="break-all font-mono text-xs leading-5">
                {typeof v === "string" ? v : JSON.stringify(v)}
              </dd>
            </Fragment>
          ))}
        </dl>
      )}
    </Section>
  );
}

function errorText(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}

// Two moments of one append share a time, trigger and moment text: the turn tells them apart.
function checkKey(check: SessionCheckRecord) {
  return `${check.at}-${check.turn_seq ?? ""}-${check.trigger}-${check.moment}-${check.outcome}`;
}

function Section({ title, id, children }: { title: string; id?: string; children: ReactNode }) {
  return (
    <section id={id} className="min-w-0 scroll-mt-4 rounded-xl border border-border/60 bg-card p-4">
      <h2 className="mb-3 text-xs font-medium uppercase tracking-wider text-muted-foreground">
        {title}
      </h2>
      {children}
    </section>
  );
}

function FilterChip({
  on,
  onClick,
  children,
}: {
  on: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onClick}
      className={cn(
        "shrink-0 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs",
        on
          ? "border-primary/40 bg-primary/10 font-medium text-primary"
          : "border-border text-muted-foreground hover:text-foreground"
      )}
    >
      {children}
    </button>
  );
}

const TONE_COLOR: Record<FlowTone, string> = {
  flow: "var(--primary)",
  good: "#10b981",
  warn: "#f59e0b",
  bad: "var(--destructive)",
  quiet: "var(--muted-foreground)",
};

type FlowNodeData = { key: FlowKey; tone: FlowTone; name: string; caption: string };
// The parts of the props recharts passes a custom Sankey node and band that are read here
// (recharts does not export its own NodeProps/LinkProps from the package root).
type NodeProps = {
  x: number;
  y: number;
  width: number;
  height: number;
  // A SankeyNode, carrying the fields of the node it was built from.
  payload: object;
};
type LinkProps = {
  sourceX: number;
  sourceY: number;
  sourceControlX: number;
  targetX: number;
  targetY: number;
  targetControlX: number;
  linkWidth: number;
  payload: { source: object; target: object };
};

/** How Hindsight followed the session, as a flow chart. */
function Pipeline({
  session,
  t,
  locale,
  onOpen,
  onJumpToTimeline,
}: {
  session: Session;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onJumpToTimeline: () => void;
}) {
  const [hover, setHover] = useState<FlowKey | null>(null);
  const [selected, setSelected] = useState<(FlowNodeData & { value: number }) | null>(null);
  const [chartWidth, setChartWidth] = useState(0);
  const c = pipelineCounts(session);
  const flow = sessionFlow(c);
  const captions: Record<FlowKey, string> = {
    messages: t("flowHint.messages"),
    notMoment: t("flowHint.notMoment"),
    checked: t("flowHint.checked"),
    skipped: t("flowHint.skipped"),
    notChecked: t("flowHint.notChecked"),
    silent: t("flowHint.silent"),
    failed: t("flowHint.failed"),
    spoke: t("flowHint.spoke"),
    repeat: t("flowHint.repeat"),
    dropped: t("flowHint.dropped"),
    sent: t("flowHint.sent"),
    used: t("flowHint.used"),
    notNeeded: t("flowHint.notNeeded"),
    wrong: t("flowHint.wrong"),
    noAnswer: t("flowHint.noAnswer"),
  };
  const data = {
    nodes: flow.nodes.map(
      (n): FlowNodeData => ({ ...n, name: t(`flow.${n.key}`), caption: captions[n.key] })
    ),
    links: flow.links,
  };
  // Each stage needs room for its label chip, so the fullest column sets the height.
  const height = Math.max(240, busiestColumn(flow.nodes) * (CHIP_HEIGHT + NODE_PADDING) + 100);

  return (
    <>
      <Section title={t("pipelineTitle")}>
        {c.skippedTotal > 0 && (
          <details className="mb-2 text-xs text-muted-foreground">
            <summary className="cursor-pointer">
              {t("stageSkipped", { count: c.skippedTotal })}
            </summary>
            <SkippedList skipped={c.skipped} t={t} />
          </details>
        )}
        {data.links.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
        ) : (
          // Narrower than 560px the chart scrolls inside its own frame, never the page.
          <div className="max-w-full overflow-x-auto">
            <div className="min-w-[560px]" style={{ height }}>
              <ResponsiveContainer
                width="100%"
                height="100%"
                onResize={(width) => setChartWidth(width)}
              >
                <Sankey
                  data={data}
                  align="left"
                  verticalAlign="top"
                  // Keep the data order: sessionFlow orders each column so bands don't cross.
                  sort={false}
                  nodeWidth={NODE_WIDTH}
                  nodePadding={NODE_PADDING}
                  margin={{ top: 20, right: 130, bottom: 20, left: 4 }}
                  node={(p: NodeProps) => (
                    <FlowNode
                      {...p}
                      hover={hover}
                      onHover={setHover}
                      onSelect={setSelected}
                      chartWidth={chartWidth}
                    />
                  )}
                  link={(p: LinkProps) => <FlowLink {...p} hover={hover} />}
                >
                  <Tooltip content={<FlowTooltip skipped={c.skipped} t={t} />} />
                </Sankey>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </Section>
      <NodeDialog
        node={selected}
        session={session}
        t={t}
        locale={locale}
        onClose={() => setSelected(null)}
        onOpen={(item) => {
          setSelected(null);
          onOpen(item);
        }}
        onJumpToTimeline={() => {
          setSelected(null);
          onJumpToTimeline();
        }}
      />
    </>
  );
}

function SkippedList({ skipped, t }: { skipped: PipelineCounts["skipped"]; t: Translate }) {
  return (
    <ul className="mt-1 max-w-xs space-y-0.5">
      {skipped.map((s) => (
        <li key={s.reason} className="flex justify-between gap-3">
          <span className="min-w-0 break-words">{s.reason || t("outcome.skipped")}</span>
          <span className="tabular-nums">{s.count}</span>
        </li>
      ))}
    </ul>
  );
}

const NODE_WIDTH = 10;
// A bar never thinner than this, so a tiny flow still has a bar its label attaches to.
const MIN_NODE_HEIGHT = 10;
const CHIP_HEIGHT = 30;
// At least a chip apart, so two chips on thin neighbouring bars never overlap.
const NODE_PADDING = CHIP_HEIGHT + 8;

/**
 * A stage: its bar, and a label chip just right of it (left of it when the chip would run
 * off the chart). The chip has a solid background and a border in the stage's color, so it
 * reads as attached to its bar even where it sits over the bands.
 */
function FlowNode({
  x,
  y,
  width,
  height,
  payload,
  hover,
  onHover,
  onSelect,
  chartWidth,
}: NodeProps & {
  hover: FlowKey | null;
  onHover: (key: FlowKey | null) => void;
  onSelect: (node: FlowNodeData & { value: number }) => void;
  chartWidth: number;
}) {
  const node = payload as FlowNodeData & { value: number };
  const color = TONE_COLOR[node.tone];
  const barHeight = Math.max(height, MIN_NODE_HEIGHT);
  const mid = y + height / 2;
  const count = node.value.toLocaleString();
  // ponytail: chip width estimated from the character count (no text measuring); an 11px
  // character is about 6.5px wide in the app's font.
  const chipWidth = Math.max(node.name.length, count.length) * 6.5 + 16;
  const right = x + width + 4;
  const chipX = chartWidth && right + chipWidth > chartWidth ? x - 4 - chipWidth : right;
  const dim = hover !== null && hover !== node.key;
  return (
    <g
      opacity={dim ? 0.5 : 1}
      role="button"
      tabIndex={0}
      aria-label={`${node.name} ${count}`}
      style={{ cursor: "pointer", outline: "none" }}
      onMouseEnter={() => onHover(node.key)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(node.key)}
      onBlur={() => onHover(null)}
      onClick={() => onSelect(node)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelect(node);
        }
      }}
    >
      <rect x={x} y={mid - barHeight / 2} width={width} height={barHeight} fill={color} rx={2} />
      <rect
        x={chipX}
        y={mid - CHIP_HEIGHT / 2}
        width={chipWidth}
        height={CHIP_HEIGHT}
        rx={4}
        fill="var(--card)"
        stroke="var(--border)"
      />
      <rect
        x={chipX}
        y={mid - CHIP_HEIGHT / 2}
        width={3}
        height={CHIP_HEIGHT}
        rx={1}
        fill={color}
      />
      <text x={chipX + 9} y={mid - 3} fontSize={11} fill="var(--muted-foreground)">
        {node.name}
      </text>
      <text x={chipX + 9} y={mid + 10} fontSize={11} fontWeight={600} fill="var(--foreground)">
        {count}
      </text>
    </g>
  );
}

function FlowLink({
  sourceX,
  sourceY,
  sourceControlX,
  targetX,
  targetY,
  targetControlX,
  linkWidth,
  payload,
  hover,
}: LinkProps & { hover: FlowKey | null }) {
  const source = payload.source as FlowNodeData;
  const target = payload.target as FlowNodeData;
  const lit = hover === null || hover === source.key || hover === target.key;
  return (
    <path
      d={`M${sourceX},${sourceY} C${sourceControlX},${sourceY} ${targetControlX},${targetY} ${targetX},${targetY}`}
      fill="none"
      stroke={TONE_COLOR[target.tone]}
      strokeOpacity={hover === null ? 0.35 : lit ? 0.6 : 0.08}
      strokeWidth={Math.max(linkWidth, 1)}
    />
  );
}

// Which kept check records a stage of the chart holds.
const NODE_RECORDS: Partial<Record<FlowKey, (outcome: string) => boolean>> = {
  checked: () => true,
  spoke: (o) => o === "note" || o === "repeat" || o === "dropped",
  silent: (o) => o === "silent",
  failed: (o) => o === "error",
  skipped: (o) => o.startsWith("skipped"),
  notChecked: (o) => o.startsWith("not checked"),
  repeat: (o) => o === "repeat",
  dropped: (o) => o === "dropped",
  sent: (o) => o === "note",
};

// Which thoughts an answer stage holds.
const NODE_VERDICT: Partial<Record<FlowKey, string | null>> = {
  used: "used",
  notNeeded: "not_needed",
  wrong: "wrong",
  noAnswer: null,
};

/** What one stage of the chart holds: its kept checks, its thoughts, or why there is no list. */
function NodeDialog({
  node,
  session,
  t,
  locale,
  onClose,
  onOpen,
  onJumpToTimeline,
}: {
  node: (FlowNodeData & { value: number }) | null;
  session: Session;
  t: Translate;
  locale: string;
  onClose: () => void;
  onOpen: (item: Opened) => void;
  onJumpToTimeline: () => void;
}) {
  let body: ReactNode = null;
  if (node) {
    const match = NODE_RECORDS[node.key];
    if (match) {
      const records = (session.recent_checks ?? []).filter((c) => match(c.outcome)).reverse();
      body = (
        <>
          <p className="text-xs text-muted-foreground">
            {t("nodeRecords", { shown: records.length, total: node.value })}
          </p>
          {records.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
          ) : (
            <ul className="space-y-1">
              {records.map((c) => (
                <li key={checkKey(c)}>
                  <button
                    type="button"
                    onClick={() => onOpen({ kind: "check", check: c })}
                    className={cn(
                      ROW_BUTTON,
                      "flex items-center gap-2 rounded-md border border-border/40 px-2 py-1.5 text-xs hover:bg-muted/40"
                    )}
                  >
                    <OutcomeIcon outcome={c.outcome} />
                    <span className="shrink-0 text-muted-foreground">
                      {triggerLabel(t, c.trigger)}
                    </span>
                    <span className="min-w-0 flex-1 truncate font-mono">{c.moment}</span>
                    {c.gate != null && (
                      <span className="shrink-0 text-muted-foreground">
                        {t("gateShort", { p: c.gate.toFixed(2) })}
                      </span>
                    )}
                    <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                      {new Date(c.at).toLocaleString(locale)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </>
      );
    } else if (node.key in NODE_VERDICT) {
      const verdict = NODE_VERDICT[node.key];
      const notes = session.notes
        .filter((n) => (n.feedback?.verdict ?? null) === verdict)
        .reverse();
      body =
        notes.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
        ) : (
          <ul className="space-y-1.5">
            {notes.map((n) => (
              <li key={n.seq}>
                <NoteRow note={n} t={t} onOpen={onOpen} />
              </li>
            ))}
          </ul>
        );
    } else {
      body = (
        <>
          <p className="text-sm text-muted-foreground">{t("nodeMessages")}</p>
          <div>
            <Button variant="outline" size="sm" onClick={onJumpToTimeline}>
              {t("jumpTimeline")}
            </Button>
          </div>
        </>
      );
    }
  }
  return (
    <Dialog open={!!node} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="w-[calc(100vw-1rem)] gap-3 p-4 sm:max-w-2xl sm:p-6">
        <DialogHeader>
          <DialogTitle>
            {node?.name} · {node?.value.toLocaleString()}
          </DialogTitle>
          <DialogDescription>{node?.caption}</DialogDescription>
        </DialogHeader>
        {body}
      </DialogContent>
    </Dialog>
  );
}

function FlowTooltip({
  active,
  payload,
  skipped,
  t,
}: Partial<TooltipContentProps<number, string>> & {
  skipped: PipelineCounts["skipped"];
  t: Translate;
}) {
  const entry = payload?.[0];
  if (!active || !entry) return null;
  // A node's tooltip carries the node; a band's carries its source and target nodes.
  const item = (entry.payload as { payload?: unknown })?.payload ?? entry.payload;
  const node = item as Partial<FlowNodeData> & {
    value?: number;
    source?: FlowNodeData;
    target?: FlowNodeData;
  };
  return (
    <div className="max-w-xs rounded-lg border border-border/60 bg-popover/95 px-3 py-2 text-xs shadow-md backdrop-blur-sm">
      {node.key ? (
        <>
          <div className="font-medium text-foreground">
            {node.name} · {node.value?.toLocaleString()}
          </div>
          <div className="mt-0.5 text-muted-foreground">{node.caption}</div>
          {node.key === "skipped" && <SkippedList skipped={skipped} t={t} />}
        </>
      ) : (
        <div className="font-medium text-foreground">
          {node.source?.name} → {node.target?.name}: {entry.value?.toLocaleString()}
        </div>
      )}
    </div>
  );
}

/** What a click on the timeline opens in the dialog. */
type Opened =
  | { kind: "turn"; turn: SessionTurn }
  | { kind: "check"; check: SessionCheckRecord }
  | { kind: "note"; note: SessionNoteLog };

/**
 * The timeline as two lanes aligned by time: the agent's conversation on the left, Hindsight
 * following along on the right, so the checks and thoughts read as a process running beside
 * the agent. Every item is one or two lines; a click opens its details in a dialog. A thought
 * points at the conversation line it went into.
 *
 * From md up, each check is a span over the conversation rows it lasted (seen → ended), with
 * overlapping ones side by side. Below md (and when there is no conversation to align to, or
 * `lanes` is off because thoughts are off) it is one column, each check a one-line row at its
 * end, Hindsight's items indented.
 */
function Lanes({
  timeline,
  delivered,
  lanes,
  names,
  focusSeq,
  t,
  locale,
  onOpen,
}: {
  timeline: TimelineItem[];
  delivered: Map<number, number[]>;
  lanes: boolean;
  names: Map<string, string>;
  focusSeq: number | null;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const hasLines = lanes && timeline.some((i) => i.kind === "turn");
  const row = (turn: SessionTurn) => (
    <TurnRow
      turn={turn}
      toolName={turn.role === "tool" ? names.get(turn.tool_call_id ?? "") : undefined}
      focused={turn.seq === focusSeq}
      t={t}
      locale={locale}
      onOpen={onOpen}
    />
  );
  const { rows, spans, hidden } = useMemo(() => {
    const rows = timeline.filter((i) => i.kind !== "check");
    const checks = timeline.flatMap((i) => (i.kind === "check" ? [i.check] : []));
    return {
      rows,
      ...layoutCheckSpans(
        rows.map((r) => r.at),
        checks
      ),
    };
  }, [timeline]);

  const arrived = (turn: SessionTurn) =>
    delivered.has(turn.seq) && (
      <div className="mt-1 flex justify-end">
        <span className="inline-flex items-center gap-1 rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
          <ArrowLeft className="h-3 w-3" />
          {t("thoughtArrived", {
            numbers: delivered
              .get(turn.seq)!
              .map((n) => `#${n}`)
              .join(", "),
          })}
        </span>
      </div>
    );

  return (
    <div className="relative">
      {/* Orange for the agent, blue for Hindsight, as the earlier session timeline had it. */}
      <div
        className={cn(
          "mb-2 hidden grid-cols-2 gap-6 text-xs font-medium uppercase tracking-wider text-muted-foreground",
          hasLines && "md:grid"
        )}
      >
        <div className="border-b-2 border-orange-500/60 pb-1">{t("laneAgent")}</div>
        <div className="flex justify-between gap-2 border-b-2 border-primary/60 pb-1">
          <span>{t("laneHindsight")}</span>
          {hidden > 0 && (
            <span className="normal-case tracking-normal">
              {t("spansHidden", { count: hidden })}
            </span>
          )}
        </div>
      </div>

      {hasLines && (
        // 12fr for the agent and 12 × 1fr for Hindsight: halves, with Hindsight's half split
        // into 12 sub-columns so 1, 2, 3 or 4 overlapping spans share it evenly.
        <div
          className="relative hidden md:grid"
          style={{
            gridTemplateColumns: "minmax(0,12fr) repeat(12, minmax(0,1fr))",
            rowGap: 6,
          }}
        >
          <div className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-border" />
          {rows.map((item, i) =>
            item.kind === "turn" ? (
              <div
                key={`turn-${item.turn.seq}`}
                data-seq={item.turn.seq}
                className="min-w-0 scroll-mt-24 pr-6"
                style={{ gridRow: i + 1, gridColumn: "1" }}
              >
                {row(item.turn)}
                {arrived(item.turn)}
              </div>
            ) : null
          )}
          {spans.map((span) => (
            <div
              key={`span-${checkKey(span.check)}`}
              className="min-w-0 px-0.5"
              style={{
                gridRow: `${span.top + 1} / ${span.bottom + 2}`,
                gridColumn: `${2 + (span.column * 12) / span.columns} / span ${12 / span.columns}`,
              }}
            >
              <CheckSpanBox check={span.check} t={t} onOpen={onOpen} />
            </div>
          ))}
          {rows.map((item, i) =>
            item.kind === "note" ? (
              <div
                key={`note-${item.note.seq}`}
                className="relative z-10 min-w-0 pl-0.5"
                style={{ gridRow: i + 1, gridColumn: "2 / span 12" }}
              >
                {/* The connector: from the thought, across the divider, into the agent's lane. */}
                {item.note.handed_at && (
                  <span className="absolute -left-6 top-4 h-px w-6 bg-primary/60" />
                )}
                <NoteRow note={item.note} t={t} onOpen={onOpen} />
              </div>
            ) : null
          )}
        </div>
      )}

      <ol className={cn("space-y-1.5", hasLines && "md:hidden")}>
        {timeline.map((item) =>
          item.kind === "turn" ? (
            <li key={`turn-${item.turn.seq}`} data-seq={item.turn.seq} className="min-w-0">
              {row(item.turn)}
              {arrived(item.turn)}
            </li>
          ) : (
            <li
              key={item.kind === "note" ? `note-${item.note.seq}` : `check-${checkKey(item.check)}`}
              className="ml-4 min-w-0 border-l-2 border-primary/40 pl-2"
            >
              {item.kind === "check" ? (
                <CheckRow check={item.check} t={t} locale={locale} onOpen={onOpen} />
              ) : (
                <NoteRow note={item.note} t={t} onOpen={onOpen} />
              )}
            </li>
          )
        )}
      </ol>
    </div>
  );
}

const SPAN_STYLE: Record<Outcome, { box: string; solid: string }> = {
  note: { box: "border-primary/70 bg-primary/10", solid: "bg-primary/60" },
  silent: { box: "border-muted-foreground/40 bg-muted/40", solid: "bg-muted-foreground/40" },
  repeat: { box: "border-amber-500/60 bg-amber-500/10", solid: "bg-amber-500/50" },
  dropped: { box: "border-amber-500/60 bg-amber-500/10", solid: "bg-amber-500/50" },
  error: { box: "border-red-500/60 bg-red-500/10", solid: "bg-red-500/50" },
  skipped: { box: "border-dashed border-muted-foreground/40", solid: "bg-muted-foreground/20" },
  notChecked: { box: "border-dashed border-muted-foreground/40", solid: "bg-muted-foreground/20" },
};

// The wait before a check began, drawn hatched so it reads apart from the check itself.
const HATCH =
  "repeating-linear-gradient(135deg, transparent 0 4px, color-mix(in oklab, var(--muted-foreground) 25%, transparent) 4px 6px)";

/**
 * One check over the rows it lasted: the check itself (started → ended, solid) above the wait
 * before it (seen → started, hatched), split by how long each took. A moment never checked is
 * only its outline.
 */
function CheckSpanBox({
  check,
  t,
  onOpen,
}: {
  check: SessionCheckRecord;
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  const head = outcomeHead(check.outcome);
  const style = SPAN_STYLE[head ?? "silent"];
  const end = Date.parse(check.at);
  const seen = check.seen_at ? Date.parse(check.seen_at) : end;
  const started = check.started_at ? Date.parse(check.started_at) : null;
  return (
    <button
      type="button"
      onClick={() => onOpen({ kind: "check", check })}
      title={`${triggerLabel(t, check.trigger)} · ${check.moment} → ${outcomeLabel(t, check.outcome)}`}
      className={cn(
        "relative flex h-full min-h-6 w-full flex-col overflow-hidden rounded border text-left hover:ring-1 hover:ring-primary/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/50",
        style.box
      )}
    >
      {started !== null && (
        <>
          <span
            className={cn("min-h-1 w-full", style.solid)}
            style={{ flexGrow: Math.max(end - started, 1) }}
          />
          <span
            className="min-h-1 w-full"
            style={{ flexGrow: Math.max(started - seen, 0), backgroundImage: HATCH }}
          />
        </>
      )}
      <span className="absolute inset-x-1 top-0.5 flex min-w-0 items-center gap-1 text-xs font-medium">
        <OutcomeIcon outcome={check.outcome} />
        <span className="truncate">
          {triggerLabel(t, check.trigger)} → {outcomeLabel(t, check.outcome)}
        </span>
      </span>
    </button>
  );
}

function timeOf(iso: string, locale: string) {
  return new Date(iso).toLocaleTimeString(locale, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

const ROW_BUTTON =
  "block w-full min-w-0 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/50";

/** One turn on the page: what the user or the agent said, or a tool's output (folded). */
function TurnRow({
  turn,
  toolName,
  focused,
  t,
  locale,
  onOpen,
}: {
  turn: SessionTurn;
  toolName?: string;
  focused: boolean;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const [open, setOpen] = useState(false);
  const time = (
    <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
      {timeOf(turn.at, locale)}
    </span>
  );
  const ring = focused && "ring-2 ring-primary ring-offset-2 ring-offset-background";
  if (turn.role === "tool") {
    const first = turn.content.split("\n").find((l) => l.trim()) ?? "";
    return (
      <div className={cn("rounded", ring)}>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className={cn(
            ROW_BUTTON,
            "flex items-center gap-2 rounded px-1 text-xs hover:bg-muted/40",
            turn.is_error ? "text-red-600 dark:text-red-400" : "text-muted-foreground"
          )}
        >
          <ChevronRight
            className={cn("h-3 w-3 shrink-0 transition-transform", open && "rotate-90")}
          />
          {turn.is_error ? (
            <AlertTriangle className="h-3 w-3 shrink-0" />
          ) : (
            <Wrench className="h-3 w-3 shrink-0" />
          )}
          <span className="max-w-[40%] shrink-0 truncate font-medium">
            {toolName ?? t("toolOutput")}
          </span>
          <span className="min-w-0 flex-1 truncate font-mono">{first}</span>
          {time}
        </button>
        {open && <ToolOutput text={turn.content} error={!!turn.is_error} t={t} />}
      </div>
    );
  }
  const user = turn.role === "user";
  return (
    <div className={cn("flex", user ? "justify-end" : "justify-start")}>
      <button
        type="button"
        onClick={() => onOpen({ kind: "turn", turn })}
        className={cn(
          ROW_BUTTON,
          "w-auto max-w-[90%] rounded-xl px-3 py-1.5 hover:ring-1 hover:ring-border",
          user ? "bg-orange-500/10" : "border border-border/60 bg-muted/40",
          ring
        )}
      >
        <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
          <span>{user ? t("roleUser") : t("roleAgent")}</span>
          {time}
        </div>
        {turn.content && <div className="line-clamp-3 break-words text-sm">{turn.content}</div>}
        {turn.role === "assistant" && <ToolChips calls={turn.tool_calls} />}
      </button>
    </div>
  );
}

/** The tools an agent turn called, one compact chip each: the tool and what it acts on. */
function ToolChips({
  calls,
}: {
  calls: Extract<SessionTurn, { role: "assistant" }>["tool_calls"];
}) {
  if (!calls?.length) return null;
  return (
    <div className="mt-1 flex flex-wrap gap-1">
      {calls.map((call) => {
        const chip = toolChip(call);
        return (
          <span
            key={call.id}
            className="inline-flex min-w-0 max-w-full items-center gap-1 rounded border border-border/60 bg-background px-1.5 py-0.5 text-xs"
          >
            <Wrench className="h-3 w-3 shrink-0 text-muted-foreground" />
            <span className="max-w-[40%] shrink-0 truncate font-medium">{chip.tool}</span>
            {chip.target && (
              <span className="min-w-0 truncate font-mono text-muted-foreground">
                {chip.target}
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}

/** A tool's output, the first OUTPUT_CAP characters until "show all"; a failure in red. */
function ToolOutput({ text, error, t }: { text: string; error: boolean; t: Translate }) {
  const [all, setAll] = useState(false);
  const long = text.length > OUTPUT_CAP;
  return (
    <div className="mt-1 min-w-0">
      <pre
        className={cn(
          "max-h-96 overflow-auto whitespace-pre-wrap break-words rounded p-2 font-mono text-xs",
          error ? "bg-red-500/10 text-red-700 dark:text-red-400" : "bg-muted/50"
        )}
      >
        {text ? (long && !all ? `${text.slice(0, OUTPUT_CAP)}…` : text) : t("noOutput")}
      </pre>
      {long && !all && (
        <button
          type="button"
          onClick={() => setAll(true)}
          className="mt-1 text-xs text-primary hover:underline"
        >
          {t("showAll", { count: text.length })}
        </button>
      )}
    </div>
  );
}

const OUTCOME_ICON: Record<Outcome, typeof Lightbulb> = {
  note: Lightbulb,
  silent: Minus,
  repeat: Repeat,
  dropped: Hand,
  skipped: SkipForward,
  notChecked: Ban,
  error: AlertTriangle,
};

const OUTCOME_TEXT: Record<Outcome, string> = {
  note: "text-primary",
  silent: "text-muted-foreground",
  repeat: "text-amber-500",
  dropped: "text-amber-500",
  skipped: "text-muted-foreground/60",
  notChecked: "text-muted-foreground/60",
  error: "text-red-500",
};

function OutcomeIcon({ outcome }: { outcome: string }) {
  const head = outcomeHead(outcome);
  const Icon = head ? OUTCOME_ICON[head] : Minus;
  return <Icon className={cn("h-3.5 w-3.5 shrink-0", head && OUTCOME_TEXT[head])} />;
}

function CheckRow({
  check,
  t,
  locale,
  onOpen,
}: {
  check: SessionCheckRecord;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const head = outcomeHead(check.outcome);
  return (
    <button
      type="button"
      onClick={() => onOpen({ kind: "check", check })}
      className={cn(
        ROW_BUTTON,
        "flex items-center gap-2 rounded-md border border-border/40 px-2 py-1 text-xs hover:bg-muted/40",
        head === "skipped" && "opacity-60"
      )}
    >
      <OutcomeIcon outcome={check.outcome} />
      <span className="shrink-0 text-muted-foreground">{triggerLabel(t, check.trigger)}</span>
      <span className="min-w-0 flex-1 truncate font-mono">{check.moment}</span>
      <span
        className={cn(
          "max-w-[45%] shrink-0 truncate font-medium",
          head === "error" && "text-red-600 dark:text-red-400"
        )}
      >
        {outcomeHead(check.outcome) === "skipped"
          ? t("outcome.skipped")
          : outcomeLabel(t, check.outcome)}
        {check.note_number != null && ` #${check.note_number}`}
      </span>
      {check.gate != null && (
        <span className="hidden shrink-0 text-muted-foreground sm:inline">
          {t("gateShort", { p: check.gate.toFixed(2) })}
        </span>
      )}
      <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
        {timeOf(check.at, locale)}
      </span>
    </button>
  );
}

const VERDICT_STYLE = {
  used: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  not_needed: "bg-muted text-muted-foreground",
  wrong: "bg-red-500/10 text-red-700 dark:text-red-400",
} as const;

function verdictLabel(t: Translate, verdict: string | undefined) {
  return verdict === "used"
    ? t("noteUsed")
    : verdict === "not_needed"
      ? t("noteNotNeeded")
      : verdict === "wrong"
        ? t("noteWrong")
        : t("noteNoAnswer");
}

function VerdictBadge({ note, t }: { note: SessionNoteLog; t: Translate }) {
  const verdict = note.feedback?.verdict;
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium",
        verdict
          ? VERDICT_STYLE[verdict]
          : "border border-dashed border-border text-muted-foreground"
      )}
    >
      {verdict === "used" && <CheckCheck className="h-3 w-3" />}
      {verdictLabel(t, verdict)}
    </span>
  );
}

function NoteRow({
  note,
  t,
  onOpen,
}: {
  note: SessionNoteLog;
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onOpen({ kind: "note", note })}
      className={cn(
        ROW_BUTTON,
        "rounded-lg border border-primary/30 bg-primary/[0.04] px-3 py-2 hover:border-primary/60"
      )}
    >
      <div className="flex items-center gap-2">
        <Lightbulb className="h-3.5 w-3.5 shrink-0 text-primary" />
        <span className="min-w-0 flex-1 truncate text-xs font-semibold text-primary">
          {t("thoughtTitle", { number: note.number })}
        </span>
        <VerdictBadge note={note} t={t} />
      </div>
      <div className="mt-1 line-clamp-2 break-words text-sm">{note.text}</div>
    </button>
  );
}

/** The details of one timeline item. A check that wrote a thought links to that thought. */
function ItemDialog({
  sessionId,
  opened,
  notes,
  t,
  locale,
  onOpen,
  onClose,
  onOpenDocument,
}: {
  sessionId: string;
  opened: Opened | null;
  notes: SessionNoteLog[];
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onClose: () => void;
  onOpenDocument: (id: string) => void;
}) {
  let body: ReactNode = null;
  if (opened?.kind === "turn") {
    const { turn } = opened;
    body = (
      <>
        <DialogHeader>
          <DialogTitle>{roleLabel(t, turn.role)}</DialogTitle>
          <DialogDescription>
            #{turn.seq} · {new Date(turn.at).toLocaleString(locale)}
          </DialogDescription>
        </DialogHeader>
        {turn.role === "tool" ? (
          <ToolOutput text={turn.content} error={!!turn.is_error} t={t} />
        ) : (
          <div className="max-h-[60dvh] overflow-auto whitespace-pre-wrap break-words text-sm">
            {turn.content}
          </div>
        )}
        {turn.role === "assistant" && <ToolChips calls={turn.tool_calls} />}
      </>
    );
  } else if (opened?.kind === "check") {
    const thought =
      opened.check.note_number != null
        ? notes.find((n) => n.number === opened.check.note_number)
        : undefined;
    body = (
      <CheckView
        key={checkKey(opened.check)}
        sessionId={sessionId}
        check={opened.check}
        thought={thought}
        t={t}
        locale={locale}
        onOpen={onOpen}
      />
    );
  } else if (opened?.kind === "note") {
    body = (
      <ThoughtView
        key={opened.note.seq}
        sessionId={sessionId}
        note={opened.note}
        t={t}
        locale={locale}
        onOpenDocument={onOpenDocument}
      />
    );
  }
  return (
    <Dialog open={!!opened} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="w-[calc(100vw-1rem)] gap-3 p-4 sm:max-w-2xl sm:p-6">
        {body}
      </DialogContent>
    </Dialog>
  );
}

function roleLabel(t: Translate, role: string) {
  return role === "user" ? t("roleUser") : role === "tool" ? t("toolOutput") : t("roleAgent");
}

type MomentTurns = { turns: SessionTurn[]; failed: boolean };
const NO_MOMENT: MomentTurns = { turns: [], failed: false };

/**
 * The turns around a moment, oldest first, read by seq: MOMENT_BEFORE turns before the turn
 * that made it and MOMENT_AFTER after. It replaced a read by time (the transcript up to two
 * minutes after the thought, then a guess at which line was the moment), which picked the
 * wrong line when turns arrived in bursts. Records from before `turn_seq` was kept read
 * nothing: the dialog shows the moment's text alone.
 */
function useMomentTurns(sessionId: string, turnSeq: number | null | undefined) {
  const { currentBank } = useBank();
  const [data, setData] = useState<MomentTurns | null>(null);
  useEffect(() => {
    if (!currentBank || turnSeq == null) return;
    let live = true;
    client
      .getSessionTurns(currentBank, sessionId, {
        fromSeq: Math.max(1, turnSeq - MOMENT_BEFORE),
        toSeq: turnSeq + MOMENT_AFTER,
        limit: MOMENT_BEFORE + MOMENT_AFTER + 1,
      })
      .then(
        (page) => live && setData({ turns: page.items, failed: false }),
        () => live && setData({ turns: [], failed: true })
      );
    return () => {
      live = false;
    };
  }, [currentBank, sessionId, turnSeq]);
  return turnSeq == null ? NO_MOMENT : data;
}

/** One turn inside a dialog, in the page's bubble style. */
function Bubble({
  turn,
  t,
  locale,
  marked,
  dim,
}: {
  turn: SessionTurn;
  t: Translate;
  locale: string;
  marked?: string | null;
  dim?: boolean;
}) {
  return (
    <div
      className={cn(
        "min-w-0 rounded-lg px-3 py-2",
        turn.role === "user" ? "bg-orange-500/10" : turn.role === "tool" ? "" : "bg-muted/40",
        marked && "border-l-4 border-primary bg-primary/10",
        dim && "opacity-60"
      )}
    >
      <div className="flex flex-wrap gap-x-2 text-xs text-muted-foreground">
        <span>{roleLabel(t, turn.role)}</span>
        <span className="tabular-nums">{timeOf(turn.at, locale)}</span>
        {marked && <span className="font-medium text-primary">{marked}</span>}
      </div>
      {turn.content && (
        <div
          className={cn(
            "line-clamp-3 break-words",
            turn.role === "tool" ? "font-mono text-xs" : "text-sm",
            turn.role === "tool" &&
              (turn.is_error ? "text-red-600 dark:text-red-400" : "text-muted-foreground")
          )}
        >
          {turn.content}
        </div>
      )}
      {turn.role === "assistant" && <ToolChips calls={turn.tool_calls} />}
    </div>
  );
}

/** A numbered step of a story: one short sentence, then one box. */
function StoryStep({ n, title, children }: { n: number; title: string; children: ReactNode }) {
  return (
    <li className="flex min-w-0 gap-3">
      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-semibold text-primary">
        {n}
      </span>
      <div className="min-w-0 flex-1">
        <div className="mb-1.5 text-sm font-medium">{title}</div>
        <div className="space-y-1.5 rounded-lg border border-border/60 p-3 text-sm">{children}</div>
      </div>
    </li>
  );
}

/** The moment's turn with up to two turns before it, or the moment's text alone. */
function MomentBox({
  win,
  moment,
  fallback,
  t,
  locale,
}: {
  win: MomentTurns | null;
  moment: SessionTurn | null;
  fallback: string;
  t: Translate;
  locale: string;
}) {
  if (!win) return <Spinner size="sm" />;
  if (!moment) {
    return (
      <p className={cn("text-sm", !fallback && "text-muted-foreground")}>
        {fallback || t("contextUnavailable")}
      </p>
    );
  }
  return (
    <>
      {win.turns
        .filter((x) => x.seq >= moment.seq - 2 && x.seq <= moment.seq)
        .map((turn) => (
          <Bubble
            key={turn.seq}
            turn={turn}
            t={t}
            locale={locale}
            dim={turn.seq !== moment.seq}
            marked={turn.seq === moment.seq ? t("theMoment") : null}
          />
        ))}
    </>
  );
}

/** The turns around the moment, the moment and where the thought arrived marked. */
function ConversationTab({
  win,
  moment,
  arrives,
  t,
  locale,
}: {
  win: MomentTurns | null;
  moment: SessionTurn | null;
  arrives?: number | null;
  t: Translate;
  locale: string;
}) {
  const momentRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    momentRef.current?.scrollIntoView?.({ block: "center" });
  }, [win]);
  if (!win) return <Spinner size="sm" />;
  if (win.failed || !win.turns.length)
    return <p className="text-sm text-muted-foreground">{t("contextUnavailable")}</p>;
  return (
    <div className="space-y-1.5">
      {win.turns.map((turn) => (
        <Fragment key={turn.seq}>
          {turn.seq === arrives && (
            <div className="flex items-center gap-2 text-xs font-medium text-primary">
              <Lightbulb className="h-3.5 w-3.5" />
              {t("thoughtArrives")}
              <span className="h-px flex-1 bg-primary/40" />
            </div>
          )}
          <div ref={turn.seq === moment?.seq ? momentRef : undefined}>
            <Bubble
              turn={turn}
              t={t}
              locale={locale}
              marked={turn.seq === moment?.seq ? t("theMoment") : null}
            />
          </div>
        </Fragment>
      ))}
    </div>
  );
}

type DialogTab = "story" | "conversation" | "hood";

function momentSentence(t: Translate, kind: string, text: string | null) {
  return t(`sumMoment.${kind as "task"}`, { text: text ?? "none" });
}

function ThoughtView({
  sessionId,
  note,
  t,
  locale,
  onOpenDocument,
}: {
  sessionId: string;
  note: SessionNoteLog;
  t: Translate;
  locale: string;
  onOpenDocument: (id: string) => void;
}) {
  const [tab, setTab] = useState<DialogTab>("story");
  const win = useMomentTurns(sessionId, note.turn_seq);
  const ctx = momentContext(win?.turns ?? [], note.turn_seq, note.handed_at);
  const sum = thoughtSummary(note, ctx.moment?.content ?? null);
  const tr = note.trace ?? null;
  const src = note.source;
  const tabs: Array<{ id: DialogTab; label: string }> = [
    { id: "story", label: t("tabStory") },
    { id: "conversation", label: t("tabConversation") },
    ...(tr ? [{ id: "hood" as const, label: t("tabHood") }] : []),
  ];

  return (
    <>
      <DialogHeader>
        <DialogTitle className="flex flex-wrap items-center gap-2 pr-8">
          {t("thoughtTitle", { number: note.number })}
          <VerdictBadge note={note} t={t} />
        </DialogTitle>
        <DialogDescription className="text-sm text-foreground">
          {momentSentence(t, sum.kind, sum.text)} {t("sumThought")}{" "}
          {t(`sumVerdict.${sum.verdict}`, { reason: sum.reason ?? "none" })}
        </DialogDescription>
      </DialogHeader>
      <UnderlineTabs tabs={tabs} value={tab} onChange={setTab} className="mb-1" />

      {tab === "story" && (
        <ol className="space-y-4">
          <StoryStep n={1} title={t("storyHappened")}>
            <MomentBox
              win={win}
              moment={ctx.moment}
              fallback={note.moment ?? ""}
              t={t}
              locale={locale}
            />
          </StoryStep>
          <StoryStep n={2} title={t("storyRemembered")}>
            {tr?.memories[0] && <p className="line-clamp-3">{tr.memories[0].text}</p>}
            {src?.quote && <blockquote className="italic">“{src.quote}”</blockquote>}
            {src?.document_id && (
              <div className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
                <button
                  type="button"
                  className="inline-flex min-w-0 max-w-full items-center gap-1 text-primary hover:underline"
                  onClick={() => onOpenDocument(src.document_id)}
                >
                  <FileText className="h-3 w-3 shrink-0" />
                  <span className="truncate">{src.document_id}</span>
                </button>
                {src.mentioned_at && (
                  <span>{new Date(src.mentioned_at).toLocaleDateString(locale)}</span>
                )}
              </div>
            )}
            {!tr?.memories[0] && !src?.quote && (
              <p className="text-muted-foreground">{t("notRecorded")}</p>
            )}
          </StoryStep>
          <StoryStep n={3} title={t("storyTold")}>
            <p className="whitespace-pre-wrap break-words">{note.text}</p>
            <p className="text-xs text-muted-foreground">
              {note.gate != null
                ? t("sentScored", { p: note.gate.toFixed(2), bar: GATE_BAR.toFixed(2) })
                : t("sentNoScore")}
            </p>
          </StoryStep>
          <StoryStep n={4} title={t("storyDid")}>
            <p>{t(`sumVerdict.${sum.verdict}`, { reason: sum.reason ?? "none" })}</p>
            {ctx.agentAfter.map((turn) => (
              <Bubble key={turn.seq} turn={turn} t={t} locale={locale} />
            ))}
          </StoryStep>
        </ol>
      )}
      {tab === "conversation" && (
        <ConversationTab
          win={win}
          moment={ctx.moment}
          arrives={ctx.arrives}
          t={t}
          locale={locale}
        />
      )}
      {tab === "hood" && tr && <UnderTheHood note={note} trace={tr} t={t} locale={locale} />}
    </>
  );
}

function CheckView({
  sessionId,
  check,
  thought,
  t,
  locale,
  onOpen,
}: {
  sessionId: string;
  check: SessionCheckRecord;
  thought: SessionNoteLog | undefined;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const [tab, setTab] = useState<DialogTab>("story");
  const win = useMomentTurns(sessionId, check.turn_seq);
  const { moment } = momentContext(win?.turns ?? [], check.turn_seq);
  const sum = checkSummary(check);
  const head = outcomeHead(check.outcome);
  const ended = Date.parse(check.at);
  const timing = [
    check.seen_at && t("timingSeen", { time: timeOf(check.seen_at, locale) }),
    check.seen_at &&
      check.started_at &&
      t("timingWaited", {
        time: seconds(Date.parse(check.started_at) - Date.parse(check.seen_at)),
      }),
    (check.ms != null || check.started_at) &&
      t("timingChecked", {
        time: seconds(check.ms ?? ended - Date.parse(check.started_at as string)),
      }),
    t("timingEnded", { time: timeOf(check.at, locale) }),
  ].filter(Boolean);

  return (
    <>
      <DialogHeader>
        <DialogTitle className="pr-8">
          {triggerLabel(t, check.trigger)} → {head ? t(`outcome.${head}`) : check.outcome}
        </DialogTitle>
        <DialogDescription className="text-sm text-foreground">
          {momentSentence(t, sum.kind, sum.text)}{" "}
          {t(`sumCheck.${sum.result}`, { reason: sum.reason ?? "none" })}
        </DialogDescription>
      </DialogHeader>
      <UnderlineTabs
        tabs={[
          { id: "story" as const, label: t("tabStory") },
          { id: "conversation" as const, label: t("tabConversation") },
        ]}
        value={tab === "hood" ? "story" : tab}
        onChange={setTab}
        className="mb-1"
      />
      {tab === "conversation" ? (
        <ConversationTab win={win} moment={moment} t={t} locale={locale} />
      ) : (
        <ol className="space-y-4">
          <StoryStep n={1} title={t("storyHappened")}>
            <MomentBox win={win} moment={moment} fallback={check.moment} t={t} locale={locale} />
          </StoryStep>
          <StoryStep n={2} title={t("storyChecked")}>
            <p>{t(`sumCheck.${sum.result}`, { reason: sum.reason ?? "none" })}</p>
            <p className="text-xs text-muted-foreground">
              {timing.join(" · ")}
              {check.gate != null && ` · ${t("gateShort", { p: check.gate.toFixed(2) })}`}
            </p>
            {thought && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => onOpen({ kind: "note", note: thought })}
              >
                <Lightbulb />
                {t("openThought", { number: thought.number })}
              </Button>
            )}
          </StoryStep>
        </ol>
      )}
    </>
  );
}

/** The server's technical steps for one thought: what reflect was asked and did, and the gate. */
function UnderTheHood({
  note,
  trace: tr,
  t,
  locale,
}: {
  note: SessionNoteLog;
  trace: NonNullable<SessionNoteLog["trace"]>;
  t: Translate;
  locale: string;
}) {
  const mono = "whitespace-pre-wrap break-words font-mono text-xs";
  const sections: Array<{ title: string; body: ReactNode }> = [
    {
      title: t("stepQuestion"),
      body: (
        <>
          <p>{tr.question === "headsup" ? t("questionHeadsup") : t("questionConflict")}</p>
          <details>
            <summary className="cursor-pointer text-xs text-muted-foreground">
              {t("contextSent")}
            </summary>
            <pre className={cn(mono, "mt-1 max-h-64 overflow-auto rounded bg-muted/50 p-2")}>
              {tr.context}
            </pre>
          </details>
        </>
      ),
    },
  ];
  if (tr.search_queries.length) {
    sections.push({
      title: t("stepSearches"),
      body: tr.search_queries.map((q, i) => (
        <p key={i} className={mono}>
          {q}
        </p>
      )),
    });
  }
  if (tr.steps.length) {
    sections.push({
      title: t("stepReflect", { time: seconds(tr.reflect_ms) }),
      body: tr.steps.map((s, i) => (
        <div key={i} className="min-w-0">
          <p>
            {stepLabel(t, s.kind, s.detail)}{" "}
            <span className="text-xs text-muted-foreground">{seconds(s.ms)}</span>
          </p>
          {s.detail && <p className={cn(mono, "text-muted-foreground")}>{s.detail}</p>}
        </div>
      )),
    });
  }
  if (tr.memories.length) {
    sections.push({
      title: t("stepMemories", { count: tr.memories.length }),
      body: tr.memories.map((m) => (
        <div key={m.id} className="min-w-0">
          <p className="break-words">{m.text}</p>
          <p className={cn(mono, "text-muted-foreground")}>{m.id}</p>
        </div>
      )),
    });
  }
  if (tr.answer) {
    sections.push({
      title: t("stepAnswer"),
      body: <p className="whitespace-pre-wrap break-words">{tr.answer}</p>,
    });
  }
  if (tr.quote_score != null) {
    sections.push({
      title: t("quoteScore", { score: tr.quote_score.toFixed(2) }),
      body: null,
    });
  }
  if (note.gate != null) {
    sections.push({
      title: t("stepGate"),
      body: (
        <>
          <p>
            {t(note.gate >= GATE_BAR ? "gatePassed" : "gateFailed", {
              p: note.gate.toFixed(2),
              bar: GATE_BAR,
            })}
            {tr.gate_ms != null && (
              <span className="ml-2 text-xs text-muted-foreground">{seconds(tr.gate_ms)}</span>
            )}
          </p>
          <div className="h-1.5 w-full max-w-xs overflow-hidden rounded-full bg-muted">
            <div className="h-full bg-primary" style={{ width: `${note.gate * 100}%` }} />
          </div>
        </>
      ),
    });
  }
  return (
    <div className="space-y-4 text-sm">
      {sections.map((s) => (
        <section key={s.title} className="min-w-0 space-y-1">
          <h3 className="font-medium">{s.title}</h3>
          {s.body}
        </section>
      ))}
      <p className="text-xs text-muted-foreground">
        {t("writtenAt", { when: new Date(note.created_at).toLocaleString(locale) })}
        {note.handed_at &&
          ` · ${t("handedAt", { when: new Date(note.handed_at).toLocaleString(locale) })}`}
      </p>
    </div>
  );
}
