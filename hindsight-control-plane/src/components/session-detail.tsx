"use client";

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { useLocale, useTranslations } from "next-intl";
import { ArrowLeft, CheckCheck, FileText, Lightbulb } from "lucide-react";
import { client, type SessionDetail as Session, type SessionNoteLog } from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import { relativeTime } from "@/lib/sessions";
import { resolveHarnessLogo } from "@/lib/harness-logo";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { HarnessLogo } from "@/components/ui/harness-logo";
import { DocumentChunkModal } from "@/components/document-chunk-modal";
import { cn } from "@/lib/utils";
import { SessionStatusDot, sessionHarness } from "./sessions-view";

// One GET returns the whole page (summary, request, files, check counts, notes), so it is
// re-read on a short cadence while something can still change. It replaced a page that
// downloaded the full event log page by page before showing anything, which never
// finished on a session with tens of thousands of events.
const REFRESH_MS = 5000;

type Translate = ReturnType<typeof useTranslations<"sessionsView">>;

const TRIGGERS = new Set(["task", "plan", "command", "edit", "failure"]);
const OUTCOMES = new Set(["note", "silent", "dropped", "repeat", "skipped", "error"]);

function triggerLabel(t: Translate, trigger: string) {
  return TRIGGERS.has(trigger)
    ? t(`trigger.${trigger as "task" | "plan" | "command" | "edit" | "failure"}`)
    : trigger;
}

/** A check outcome as the server counts it; "skipped: host busy" keeps its reason. */
function outcomeLabel(t: Translate, outcome: string) {
  const [head, ...rest] = outcome.split(":");
  if (!OUTCOMES.has(head)) return outcome;
  const label = t(
    `outcome.${head as "note" | "silent" | "dropped" | "repeat" | "skipped" | "error"}`
  );
  return rest.length ? `${label}: ${rest.join(":").trim()}` : label;
}

/** One live session: what the agent is doing, and every note Hindsight wrote it, newest first. */
export function SessionDetail({ sessionId, onBack }: { sessionId: string; onBack: () => void }) {
  const t = useTranslations("sessionsView");
  const locale = useLocale();
  const { currentBank } = useBank();
  const [session, setSession] = useState<Session | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [openDocId, setOpenDocId] = useState<string | null>(null);
  // The newest request wins: a slow response must not overwrite a newer one.
  const requestRef = useRef(0);

  const load = useCallback(async () => {
    if (!currentBank) return;
    const req = ++requestRef.current;
    try {
      const s = await client.getSession(currentBank, sessionId);
      if (req !== requestRef.current) return;
      setSession(s);
      setError(null);
    } catch (e) {
      if (req !== requestRef.current) return;
      if ((e as { status?: number }).status === 404) setNotFound(true);
      else setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (req === requestRef.current) setNow(Date.now());
    }
  }, [currentBank, sessionId]);

  useEffect(() => {
    load();
  }, [load]);

  // Re-read only while the tab is visible and the session can still change.
  const follow = !!session && (session.live || session.checking);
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
  const notes = [...session.notes].reverse();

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

      <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label={t("statMessages")} value={String(session.message_count)} />
        <Stat label={t("statChecks")} value={String(session.check_count)} />
        <Stat
          label={t("statNotes")}
          value={String(session.note_count)}
          hint={t("noteMentions", {
            used: session.credit_count,
            skipped: session.dismissed_count,
          })}
          accent={session.note_count > 0}
        />
        <Stat
          label={t("statSaved")}
          value={
            session.retain === "off"
              ? t("retainOff")
              : t("savedTurns", { saved: session.saved_turns, unsaved: session.unsaved_turns })
          }
          hint={
            session.retain === "turns"
              ? t("retainTurns")
              : session.retain === "idle"
                ? t("retainIdle")
                : t("retainOffHint")
          }
        />
      </div>

      {/* Side-by-side from lg; stacked (notes first) on narrower screens. */}
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_20rem]">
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

          <Section title={t("statNotes")}>
            {notes.length === 0 ? (
              <div className="flex flex-col items-center gap-2 py-8 text-center">
                <Lightbulb className="h-6 w-6 text-muted-foreground/60" />
                <div className="text-sm font-medium">{t("noNotes")}</div>
                <p className="max-w-md text-xs text-muted-foreground">
                  {session.live ? t("noNotesLive") : t("noNotesOff")}
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                {notes.map((n) => (
                  <NoteCard key={n.seq} note={n} t={t} now={now} onOpenDocument={setOpenDocId} />
                ))}
              </div>
            )}
          </Section>
        </div>

        <div className="min-w-0 space-y-4">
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

          <Section title={t("statChecks")}>
            {checks.length === 0 ? (
              <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {checks.map(([outcome, count]) => (
                  <span
                    key={outcome}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs",
                      outcome === "note"
                        ? "border-primary/30 bg-primary/10 text-primary"
                        : outcome === "error"
                          ? "border-red-500/30 bg-red-500/10 text-red-600 dark:text-red-400"
                          : "border-border text-muted-foreground"
                    )}
                  >
                    {outcomeLabel(t, outcome)}
                    <span className="font-semibold tabular-nums">{count}</span>
                  </span>
                ))}
              </div>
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

function Stat({
  label,
  value,
  hint,
  accent,
}: {
  label: string;
  value: string;
  hint?: string;
  accent?: boolean;
}) {
  return (
    <div className="min-w-0 rounded-xl border border-border/60 bg-card px-3 py-2">
      <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
        {label}
      </div>
      <div className={cn("mt-1 text-sm font-semibold tabular-nums", accent && "text-primary")}>
        {value}
      </div>
      {hint && <div className="mt-1 truncate text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  );
}

const VERDICT_STYLE = {
  used: "bg-primary/10 text-primary",
  not_needed: "bg-muted text-muted-foreground",
  wrong: "bg-red-500/10 text-red-700 dark:text-red-400",
} as const;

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
    <article className="rounded-lg border border-border/60 px-3 py-2.5">
      <div className="mb-1.5 flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="font-mono text-xs font-semibold text-primary">#{note.number}</span>
        {note.trigger && (
          <span className="rounded-full bg-primary/10 px-1.5 text-[10px] font-semibold uppercase tracking-wide text-primary">
            {triggerLabel(t, note.trigger)}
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
          {verdict === "used"
            ? t("noteUsed")
            : verdict === "not_needed"
              ? t("noteNotNeeded")
              : verdict === "wrong"
                ? t("noteWrong")
                : t("noteNoAnswer")}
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
      </div>
    </article>
  );
}
