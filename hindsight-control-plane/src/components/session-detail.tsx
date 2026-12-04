"use client";

import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useLocale, useTranslations } from "next-intl";
import {
  ArrowLeft,
  CheckCheck,
  ChevronDown,
  ChevronRight,
  FileText,
  Lightbulb,
  Wrench,
} from "lucide-react";
import {
  client,
  type SessionCheckRecord,
  type SessionDetail as Session,
  type SessionNoteLog,
} from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import {
  buildTimeline,
  mergeTranscriptPage,
  olderOffset,
  pipelineCounts,
  relativeTime,
  type TimelineFilters,
  type TranscriptLine,
} from "@/lib/sessions";
import { resolveHarnessLogo } from "@/lib/harness-logo";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { HarnessLogo } from "@/components/ui/harness-logo";
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table";
import { DocumentChunkModal } from "@/components/document-chunk-modal";
import { cn } from "@/lib/utils";
import { SessionStatusDot, sessionHarness } from "./sessions-view";

// The detail is one GET (summary, notes, the latest checks) and the transcript is paged, so
// both are re-read on a short cadence while something can still change. It replaced a page
// that downloaded the full event log before showing anything, which never finished on a
// session with tens of thousands of events.
const REFRESH_MS = 5000;
// A live session whose client went quiet this long stops being polled (unless a check is
// still running): it is almost surely over, and a forgotten tab should not poll forever.
const FOLLOW_WINDOW_MS = 10 * 60 * 1000;
const PAGE_SIZE = 200;
// The decision model sends a note when its probability reaches this bar.
const GATE_BAR = 0.5;

type Translate = ReturnType<typeof useTranslations<"sessionsView">>;

const TRIGGERS = new Set(["task", "plan", "command", "edit", "failure"]);
const OUTCOMES = new Set(["note", "silent", "dropped", "repeat", "skipped", "error"]);
type Outcome = "note" | "silent" | "dropped" | "repeat" | "skipped" | "error";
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
  const head = outcome.split(":")[0];
  return OUTCOMES.has(head) ? (head as Outcome) : null;
}

/** A check outcome as the server counts it; "skipped: host busy" keeps its reason. */
function outcomeLabel(t: Translate, outcome: string) {
  const head = outcomeHead(outcome);
  if (!head) return outcome;
  const reason = outcome.slice(head.length).replace(/^:\s*/, "");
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
  repeat: "bg-sky-500",
  dropped: "bg-amber-500",
  skipped: "bg-muted-foreground/20",
  error: "bg-red-500",
};

/**
 * One session, for verifying and troubleshooting it: how Hindsight followed it (the
 * pipeline), and one timeline of what was said, each check and each note, with how
 * every note was made step by step.
 */
export function SessionDetail({ sessionId, onBack }: { sessionId: string; onBack: () => void }) {
  const t = useTranslations("sessionsView");
  const locale = useLocale();
  const { currentBank } = useBank();
  const [session, setSession] = useState<Session | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [openDocId, setOpenDocId] = useState<string | null>(null);
  const [lines, setLines] = useState<TranscriptLine[]>([]);
  const [total, setTotal] = useState(0);
  const [transcriptError, setTranscriptError] = useState<string | null>(null);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [filters, setFilters] = useState<TimelineFilters>({
    checks: true,
    tools: true,
    notesOnly: false,
  });
  // The newest request wins: a slow response must not overwrite a newer one.
  const requestRef = useRef(0);

  const load = useCallback(async () => {
    if (!currentBank) return;
    const req = ++requestRef.current;
    const [detail, page] = await Promise.allSettled([
      client.getSession(currentBank, sessionId),
      client.getSessionTranscript(currentBank, sessionId, 0, PAGE_SIZE),
    ]);
    if (req !== requestRef.current) return;
    if (detail.status === "fulfilled") {
      setSession(detail.value);
      setError(null);
    } else if ((detail.reason as { status?: number }).status === 404) {
      setNotFound(true);
    } else {
      setError(errorText(detail.reason));
    }
    if (page.status === "fulfilled") {
      setLines((prev) => mergeTranscriptPage(prev, page.value));
      setTotal(page.value.total);
      setTranscriptError(null);
    } else {
      setTranscriptError(errorText(page.reason));
    }
    setNow(Date.now());
  }, [currentBank, sessionId]);

  const loadOlder = async () => {
    if (!currentBank) return;
    setLoadingOlder(true);
    try {
      const page = await client.getSessionTranscript(
        currentBank,
        sessionId,
        olderOffset(lines, total),
        PAGE_SIZE
      );
      setLines((prev) => mergeTranscriptPage(prev, page));
      setTotal(page.total);
    } catch (e) {
      setTranscriptError(errorText(e));
    } finally {
      setLoadingOlder(false);
    }
  };

  useEffect(() => {
    load();
  }, [load]);

  // Re-read only while the tab is visible and the session can still change.
  const follow =
    !!session &&
    session.live &&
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

  // Without a transcript (an older server, or it failed) every check and note is shown.
  const complete = !!transcriptError || lines.length >= total;
  const timeline = useMemo(
    () =>
      session
        ? buildTimeline(lines, session.recent_checks ?? [], session.notes, complete, filters)
        : [],
    [session, lines, complete, filters]
  );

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

  return (
    <div>
      {back}

      {/* Header */}
      <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0 flex-1">
          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
            <SessionStatusDot session={session} now={now} className="shrink-0" />
            <HarnessLogo harness={harness} size={22} />
            <h1 className="min-w-0 break-all font-mono text-lg font-semibold text-foreground sm:text-xl">
              {session.session_id}
            </h1>
            <span
              className={cn(
                "rounded-full px-2.5 py-0.5 text-xs",
                session.live
                  ? "bg-emerald-500/15 font-medium text-emerald-700 dark:text-emerald-400"
                  : "border border-border text-muted-foreground"
              )}
            >
              {session.live ? t("liveOnLong") : t("liveOffLong")}
            </span>
            <span className="rounded-full border border-border px-2.5 py-0.5 text-xs text-muted-foreground">
              {session.retain === "turns"
                ? t("retainTurns")
                : session.retain === "idle"
                  ? t("retainIdle")
                  : t("retainOff")}
            </span>
            {session.checking && (
              <span className="rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
                {t("checking")}
              </span>
            )}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
            {harnessLabel && <span>{harnessLabel}</span>}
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
            onClick={() => setOpenDocId(session.document_id)}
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

      <Pipeline session={session} t={t} />

      {/* Side-by-side from lg; the side column stacks below the timeline on narrower screens. */}
      <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <Section title={t("timeline")}>
          <p className="mb-3 text-xs text-muted-foreground">{t("timelineHint")}</p>
          <div className="mb-3 flex flex-wrap gap-1.5">
            <FilterChip on={filters.checks} onClick={() => toggle("checks")}>
              {t("filterChecks")}
            </FilterChip>
            <FilterChip on={filters.tools} onClick={() => toggle("tools")}>
              {t("filterTools")}
            </FilterChip>
            <FilterChip on={filters.notesOnly} onClick={() => toggle("notesOnly")}>
              {t("filterNotesOnly")}
            </FilterChip>
          </div>

          {transcriptError && (
            <div className="mb-3 rounded-lg border border-dashed border-border px-3 py-2 text-xs text-muted-foreground">
              {t("transcriptError", { message: transcriptError })}
            </div>
          )}

          {timeline.length === 0 ? (
            <div className="flex flex-col items-center gap-2 py-8 text-center">
              <Lightbulb className="h-6 w-6 text-muted-foreground/60" />
              <div className="text-sm font-medium">{t("timelineEmpty")}</div>
              <p className="max-w-md text-xs text-muted-foreground">
                {session.live ? t("noNotesLive") : t("noNotesOff")}
              </p>
            </div>
          ) : (
            <ol className="space-y-2">
              {timeline.map((item) => (
                <li key={`${item.kind}-${itemKey(item)}`}>
                  {item.kind === "line" ? (
                    <LineRow line={item.line} t={t} locale={locale} />
                  ) : item.kind === "check" ? (
                    <CheckRow check={item.check} t={t} locale={locale} />
                  ) : (
                    <NoteCard note={item.note} t={t} now={now} onOpenDocument={setOpenDocId} />
                  )}
                </li>
              ))}
            </ol>
          )}

          {!transcriptError && total > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
              <span>{t("linesShown", { shown: lines.length, total })}</span>
              {lines.length < total && (
                <Button variant="outline" size="sm" onClick={loadOlder} disabled={loadingOlder}>
                  {loadingOlder && <Spinner size="sm" />}
                  {t("loadOlder")}
                </Button>
              )}
            </div>
          )}
        </Section>

        <div className="min-w-0 space-y-4">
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
                        <span className="text-emerald-600 dark:text-emerald-400">+{f.added}</span>{" "}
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
                            <div className="mt-0.5 text-[11px] text-muted-foreground">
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
            )}
          </Section>
        </div>
      </div>

      {openDocId && (
        <DocumentChunkModal type="document" id={openDocId} onClose={() => setOpenDocId(null)} />
      )}
    </div>
  );
}

function errorText(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}

function itemKey(item: ReturnType<typeof buildTimeline>[number]) {
  if (item.kind === "line") return item.line.index;
  if (item.kind === "note") return item.note.seq;
  return `${item.check.at}-${item.check.trigger}-${item.check.moment}`;
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="min-w-0 rounded-xl border border-border/60 bg-card p-4">
      <h2 className="mb-3 text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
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

/** How Hindsight followed the session, stage by stage, and how it saves the conversation. */
function Pipeline({ session, t }: { session: Session; t: Translate }) {
  const c = pipelineCounts(session);
  const v = c.verdicts;
  const stages: Array<{ value: number; title: string; caption: string; extra?: ReactNode }> = [
    { value: c.messages, title: t("stageMessages"), caption: t("stageMessagesHint") },
    {
      value: c.checked,
      title: t("stageChecked"),
      caption: t("stageCheckedHint", { silent: c.silent, errors: c.errors }),
      extra:
        c.skippedTotal > 0 ? (
          <details className="mt-1 text-[11px] text-muted-foreground">
            <summary className="cursor-pointer">
              {t("stageSkipped", { count: c.skippedTotal })}
            </summary>
            <ul className="mt-1 space-y-0.5">
              {c.skipped.map((s) => (
                <li key={s.reason} className="flex justify-between gap-2">
                  <span className="min-w-0 break-words">{s.reason || t("outcome.skipped")}</span>
                  <span className="tabular-nums">{s.count}</span>
                </li>
              ))}
            </ul>
          </details>
        ) : undefined,
    },
    {
      value: c.spoke,
      title: t("stageSpoke"),
      caption: t("stageSpokeHint", { repeat: c.repeat, dropped: c.dropped }),
    },
    { value: c.sent, title: t("stageSent"), caption: t("stageSentHint") },
    {
      value: v.used,
      title: t("stageAnswered"),
      caption: t("stageAnsweredHint", {
        notNeeded: v.not_needed,
        wrong: v.wrong,
        none: v.none,
      }),
    },
  ];
  const untilSave =
    session.save_every_turns !== undefined && session.turns_since_save !== undefined
      ? Math.max(session.save_every_turns - session.turns_since_save, 0)
      : null;

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_16rem]">
      <Section title={t("pipelineTitle")}>
        <div className="flex flex-col gap-1 md:flex-row md:items-stretch">
          {stages.map((s, i) => (
            <Fragment key={s.title}>
              {i > 0 && (
                <div className="flex shrink-0 items-center justify-center text-muted-foreground/60">
                  <ChevronDown className="h-4 w-4 md:hidden" />
                  <ChevronRight className="hidden h-4 w-4 md:block" />
                </div>
              )}
              <div className="min-w-0 rounded-lg border border-border/60 px-3 py-2 md:flex-1">
                <div className="text-lg font-semibold tabular-nums">{s.value}</div>
                <div className="text-xs font-medium">{s.title}</div>
                <div className="mt-0.5 text-[11px] text-muted-foreground">{s.caption}</div>
                {s.extra}
              </div>
            </Fragment>
          ))}
        </div>
      </Section>
      <Section title={t("savingTitle")}>
        {session.retain === "off" ? (
          <p className="text-sm text-muted-foreground">{t("retainOffHint")}</p>
        ) : (
          <>
            <div className="text-sm font-semibold tabular-nums">
              {t("savedTurns", { saved: session.saved_turns, unsaved: session.unsaved_turns })}
            </div>
            <p className="mt-1 text-[11px] text-muted-foreground">
              {session.retain === "idle"
                ? t("saveOnlyIdle")
                : untilSave !== null
                  ? t("nextSave", { count: untilSave })
                  : t("retainTurns")}
            </p>
            <p className="mt-1 text-[11px] text-muted-foreground">{t("savingHint")}</p>
          </>
        )}
      </Section>
    </div>
  );
}

function timeOf(iso: string, locale: string) {
  return new Date(iso).toLocaleTimeString(locale, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function LineRow({ line, t, locale }: { line: TranscriptLine; t: Translate; locale: string }) {
  const [open, setOpen] = useState(false);
  const time = (
    <span
      className="shrink-0 text-[10px] tabular-nums text-muted-foreground"
      title={new Date(line.timestamp).toLocaleString(locale)}
    >
      {timeOf(line.timestamp, locale)}
    </span>
  );
  const unsaved = !line.saved && (
    <span className="shrink-0 rounded-full border border-dashed border-amber-500/50 px-1.5 text-[10px] text-amber-700 dark:text-amber-400">
      {t("notSavedYet")}
    </span>
  );
  if (line.role === "action") {
    return (
      <div className="flex min-w-0 items-center gap-2 px-1 text-xs text-muted-foreground">
        <Wrench className="h-3 w-3 shrink-0" />
        <span className="min-w-0 flex-1 truncate font-mono" title={line.content}>
          {line.content}
        </span>
        {unsaved}
        {time}
      </div>
    );
  }
  const user = line.role === "user";
  return (
    <div className={cn("flex", user ? "justify-end" : "justify-start")}>
      <div
        className={cn(
          "min-w-0 max-w-[90%] rounded-xl px-3 py-2",
          user ? "bg-primary/10" : "border border-border/60 bg-muted/40"
        )}
      >
        <div className="mb-0.5 flex flex-wrap items-center gap-2 text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
          <span>{user ? t("roleUser") : t("roleAgent")}</span>
          {unsaved}
          {time}
        </div>
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className={cn(
            "block w-full whitespace-pre-wrap break-words text-left text-sm",
            !open && "line-clamp-6"
          )}
        >
          {line.content}
        </button>
      </div>
    </div>
  );
}

function CheckRow({
  check,
  t,
  locale,
}: {
  check: SessionCheckRecord;
  t: Translate;
  locale: string;
}) {
  const head = outcomeHead(check.outcome);
  const skipped = head === "skipped";
  return (
    <div
      className={cn(
        "flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 rounded-md border border-border/40 px-2 py-1 text-xs",
        skipped && "opacity-60"
      )}
    >
      <span
        className={cn(
          "h-2 w-2 shrink-0 rounded-full",
          head ? OUTCOME_COLOR[head] : "bg-muted-foreground/40"
        )}
      />
      <span className="text-muted-foreground">
        {t("checkedTrigger", { trigger: triggerLabel(t, check.trigger) })}
      </span>
      {check.moment && (
        <span className="min-w-0 max-w-full truncate font-mono" title={check.moment}>
          {check.moment}
        </span>
      )}
      <span className={cn("font-medium", head === "error" && "text-red-600 dark:text-red-400")}>
        → {outcomeLabel(t, check.outcome)}
        {check.note_number != null && ` #${check.note_number}`}
      </span>
      {check.gate != null && (
        <span className="text-muted-foreground">
          {t("gateShort", { p: check.gate.toFixed(2) })}
        </span>
      )}
      {check.ms != null && <span className="text-muted-foreground">{seconds(check.ms)}</span>}
      <span
        className="ml-auto shrink-0 text-[10px] tabular-nums text-muted-foreground"
        title={new Date(check.at).toLocaleString(locale)}
      >
        {timeOf(check.at, locale)}
      </span>
    </div>
  );
}

const VERDICT_STYLE = {
  used: "bg-primary/10 text-primary",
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

function NoteCard({
  note,
  t,
  now,
  onOpenDocument,
}: {
  note: SessionNoteLog;
  t: Translate;
  now: number;
  onOpenDocument: (id: string) => void;
}) {
  const locale = useLocale();
  const verdict = note.feedback?.verdict;
  const src = note.source;

  return (
    <article className="rounded-lg border border-primary/30 bg-primary/[0.03] px-3 py-2.5">
      <div className="mb-1.5 flex flex-wrap items-center gap-x-2 gap-y-1">
        <Lightbulb className="h-3.5 w-3.5 text-primary" />
        <span className="font-mono text-xs font-semibold text-primary">#{note.number}</span>
        {note.trigger && (
          <span className="rounded-full bg-primary/10 px-1.5 text-[10px] font-semibold uppercase tracking-wide text-primary">
            {triggerLabel(t, note.trigger)}
          </span>
        )}
        {note.moment && (
          <span className="min-w-0 max-w-full truncate font-mono text-[11px] text-muted-foreground">
            {note.moment}
          </span>
        )}
        <span
          className={cn(
            "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium",
            verdict
              ? VERDICT_STYLE[verdict]
              : "border border-dashed border-border text-muted-foreground"
          )}
        >
          {verdict === "used" && <CheckCheck className="h-3 w-3" />}
          {verdictLabel(t, verdict)}
        </span>
      </div>

      <div className="whitespace-pre-wrap break-words text-sm leading-relaxed">{note.text}</div>

      {note.feedback?.reason && (
        <p className="mt-1.5 text-[13px] italic text-muted-foreground">
          {t("agentReason", { reason: note.feedback.reason })}
        </p>
      )}

      {src?.quote && (
        <blockquote className="mt-2 border-l-2 border-primary/40 pl-3 text-[13px] italic text-foreground/75">
          “{src.quote}”
        </blockquote>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
        {src?.document_id && (
          <button
            type="button"
            className="inline-flex min-w-0 max-w-full items-center gap-1 font-mono text-primary hover:underline"
            onClick={() => onOpenDocument(src.document_id)}
          >
            <FileText className="h-3 w-3 shrink-0" />
            <span className="truncate">{src.document_id}</span>
          </button>
        )}
        {src?.mentioned_at && (
          <span>
            {t("mentionedAt", {
              when: new Date(src.mentioned_at).toLocaleDateString(locale, {
                day: "numeric",
                month: "short",
                year: "numeric",
              }),
            })}
          </span>
        )}
        <span title={new Date(note.created_at).toLocaleString(locale)}>
          {t("writtenAt", { when: relativeTime(note.created_at, locale, now) })}
        </span>
        {note.handed_at ? (
          <span title={new Date(note.handed_at).toLocaleString(locale)}>
            {t("handedAt", { when: relativeTime(note.handed_at, locale, now) })}
          </span>
        ) : (
          <span className="text-amber-700 dark:text-amber-400">{t("pending")}</span>
        )}
        {note.gate != null && <span>{t("gateShort", { p: note.gate.toFixed(2) })}</span>}
      </div>

      <details className="mt-2 rounded-md border border-border/60 bg-card">
        <summary className="cursor-pointer px-2.5 py-1.5 text-xs font-medium">
          {t("howMade")}
        </summary>
        <NoteSteps note={note} t={t} locale={locale} />
      </details>
    </article>
  );
}

/** The server's steps for one note, in order; a step whose data the note lacks is left out. */
function NoteSteps({ note, t, locale }: { note: SessionNoteLog; t: Translate; locale: string }) {
  const tr = note.trace ?? null;
  const steps: Array<{ title: string; body: ReactNode }> = [];
  const mono = "whitespace-pre-wrap break-words font-mono text-[11px]";

  steps.push({
    title: t("stepMoment"),
    body: (
      <>
        <span className="font-medium">{triggerLabel(t, note.trigger)}</span>
        {note.moment && <span className={cn(mono, "ml-2")}>{note.moment}</span>}
        <div className="text-muted-foreground">{t("stepMomentHint")}</div>
      </>
    ),
  });
  if (tr) {
    steps.push({
      title: t("stepQuestion"),
      body: (
        <>
          <div>{tr.question === "headsup" ? t("questionHeadsup") : t("questionConflict")}</div>
          <details className="mt-1">
            <summary className="cursor-pointer text-muted-foreground">{t("contextSent")}</summary>
            <pre className={cn(mono, "mt-1 max-h-64 overflow-auto rounded bg-muted/50 p-2")}>
              {tr.context}
            </pre>
          </details>
        </>
      ),
    });
    if (tr.search_queries.length) {
      steps.push({
        title: t("stepSearches"),
        body: (
          <ul className="list-disc space-y-0.5 pl-4">
            {tr.search_queries.map((q, i) => (
              <li key={i} className={mono}>
                {q}
              </li>
            ))}
          </ul>
        ),
      });
    }
    if (tr.steps.length) {
      steps.push({
        title: t("stepReflect", { time: seconds(tr.reflect_ms) }),
        body: (
          <ol className="space-y-1">
            {tr.steps.map((s, i) => (
              <li key={i} className="min-w-0">
                <span className="font-medium">{stepLabel(t, s.kind, s.detail)}</span>
                <span className="ml-2 text-muted-foreground">{seconds(s.ms)}</span>
                {s.detail && <div className={cn(mono, "text-muted-foreground")}>{s.detail}</div>}
              </li>
            ))}
          </ol>
        ),
      });
    }
  }
  if (tr?.memories.length) {
    steps.push({
      title: t("stepMemories", { count: tr.memories.length }),
      body: (
        <ul className="space-y-1">
          {tr.memories.map((m) => (
            <li key={m.id} className="min-w-0">
              <div className="break-words">{m.text}</div>
              <div className={cn(mono, "text-muted-foreground")}>{m.id}</div>
            </li>
          ))}
        </ul>
      ),
    });
  } else if (note.memory_ids.length) {
    steps.push({
      title: t("stepMemories", { count: note.memory_ids.length }),
      body: <div className={cn(mono, "text-muted-foreground")}>{note.memory_ids.join("\n")}</div>,
    });
  }
  if (tr?.answer) {
    steps.push({
      title: t("stepAnswer"),
      body: <div className="whitespace-pre-wrap break-words">{tr.answer}</div>,
    });
  }
  if (note.source?.quote) {
    steps.push({
      title: t("stepSource"),
      body: (
        <>
          <div className="italic">“{note.source.quote}”</div>
          {tr?.quote_score != null && (
            <div className="text-muted-foreground">
              {t("quoteScore", { score: tr.quote_score.toFixed(2) })}
            </div>
          )}
        </>
      ),
    });
  }
  if (note.gate != null) {
    steps.push({
      title: t("stepGate"),
      body: (
        <>
          <div>
            {t(note.gate >= GATE_BAR ? "gatePassed" : "gateFailed", {
              p: note.gate.toFixed(2),
              bar: GATE_BAR,
            })}
          </div>
          <div className="mt-1 h-1.5 w-full max-w-xs overflow-hidden rounded-full bg-muted">
            <div className="h-full bg-primary" style={{ width: `${note.gate * 100}%` }} />
          </div>
          {tr?.gate_ms != null && (
            <div className="text-muted-foreground">{seconds(tr.gate_ms)}</div>
          )}
        </>
      ),
    });
  }
  steps.push({
    title: t("stepDelivered"),
    body: note.handed_at ? (
      new Date(note.handed_at).toLocaleString(locale)
    ) : (
      <span className="text-amber-700 dark:text-amber-400">{t("pending")}</span>
    ),
  });
  steps.push({
    title: t("stepVerdict"),
    body: (
      <>
        <span className="font-medium">{verdictLabel(t, note.feedback?.verdict)}</span>
        {note.feedback?.reason && (
          <div className="italic text-muted-foreground">{note.feedback.reason}</div>
        )}
      </>
    ),
  });

  return (
    <ol className="space-y-2.5 px-2.5 pb-2.5 pt-1 text-xs">
      {steps.map((s, i) => (
        <li key={s.title} className="flex min-w-0 gap-2">
          <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary/10 text-[10px] font-semibold text-primary">
            {i + 1}
          </span>
          <div className="min-w-0 flex-1">
            <div className="mb-0.5 font-medium">{s.title}</div>
            {s.body}
          </div>
        </li>
      ))}
    </ol>
  );
}
