"use client";

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import { MessagesSquare, Search, CheckCheck } from "lucide-react";
import {
  client,
  type SessionSearchHit,
  type SessionSearchResponse,
  type SessionSummary,
} from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import { dayRange, highlightParts, isActive, relativeTime } from "@/lib/sessions";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Pagination } from "@/components/ui/pagination";
import { Spinner } from "@/components/ui/spinner";
import { HarnessLogo } from "@/components/ui/harness-logo";
import { documentHarness, resolveHarnessLogo } from "@/lib/harness-logo";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import { SessionDetail } from "./session-detail";

const PAGE_SIZE = 50;
// The list is cheap (one indexed query) and a session's counts move every few
// seconds while an agent works, so it refreshes on a short cadence while visible.
const LIST_REFRESH_MS = 5000;
const SEARCH_DEBOUNCE_MS = 250;
const HIT_LIMIT = 25;
// Radix rejects an empty SelectItem value, so "any" stands for no filter.
const ANY = "any";

interface SearchState {
  query: string;
  fromDay: string;
  toDay: string;
  role: "user" | "assistant" | typeof ANY;
  session: string;
}

const NO_SEARCH: SearchState = { query: "", fromDay: "", toDay: "", role: ANY, session: ANY };
// ponytail: the last search lives in the module, so "All sessions" after opening a hit comes
// back to the same results; a reload clears it. Move it to the URL if links to a search matter.
let lastSearch: SearchState = NO_SEARCH;

/**
 * The client streaming a session, read like a document's: the `harness` metadata the
 * coding-agents plugin stamps (and the session's own `source` as a fallback).
 */
export function sessionHarness(session: Pick<SessionSummary, "metadata">) {
  return documentHarness(session.metadata, null);
}

/** The state dot every session row and header shares: pulsing when live, a spinner while checking. */
export function SessionStatusDot({
  session,
  now,
  className,
}: {
  session: Pick<SessionSummary, "last_event_at" | "checking">;
  now: number;
  className?: string;
}) {
  const t = useTranslations("sessionsView");
  if (session.checking) {
    return (
      <span className={cn("relative inline-flex h-2.5 w-2.5", className)} title={t("checking")}>
        <span className="absolute inset-0 rounded-full border-2 border-primary/30 border-t-primary animate-spin" />
      </span>
    );
  }
  const live = isActive(session, now);
  return (
    <span
      className={cn("relative inline-flex h-2.5 w-2.5", className)}
      title={live ? t("statusLive") : t("statusIdle")}
    >
      {live && (
        <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-500 opacity-60" />
      )}
      <span
        className={cn(
          "relative inline-flex h-2.5 w-2.5 rounded-full",
          live ? "bg-emerald-500" : "bg-muted-foreground/30"
        )}
      />
    </span>
  );
}

/**
 * Sessions tab: the bank's sessions, a search over what was said in them, and — when
 * `sessionId` is set — one of them. The open session (and the turn a search hit points at)
 * live in the URL (`?session=&seq=`) so a link to it can be shared and survives a reload.
 */
export function SessionsView({
  sessionId,
  focusSeq,
  onOpenSession,
}: {
  sessionId: string | null;
  focusSeq: number | null;
  onOpenSession: (id: string | null, seq?: number) => void;
}) {
  if (sessionId) {
    return (
      <SessionDetail
        // A new hit in the same session reads its turns afresh.
        key={`${sessionId}:${focusSeq ?? ""}`}
        sessionId={sessionId}
        focusSeq={focusSeq}
        onBack={() => onOpenSession(null)}
      />
    );
  }
  return <SessionsList onOpenSession={onOpenSession} />;
}

function SessionsList({ onOpenSession }: { onOpenSession: (id: string, seq?: number) => void }) {
  const t = useTranslations("sessionsView");
  const locale = useLocale();
  const { currentBank } = useBank();
  const [items, setItems] = useState<SessionSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState<SearchState>(lastSearch);
  const [debounced, setDebounced] = useState<SearchState>(lastSearch);
  const [page, setPage] = useState(1);
  const [now, setNow] = useState(() => Date.now());
  // The newest request wins: a slow refresh must not overwrite a newer one.
  const requestRef = useRef(0);

  useEffect(() => {
    lastSearch = search;
    const id = window.setTimeout(
      () => setDebounced({ ...search, query: search.query.trim() }),
      SEARCH_DEBOUNCE_MS
    );
    return () => window.clearTimeout(id);
  }, [search]);
  const setFilter = (patch: Partial<SearchState>) => setSearch((s) => ({ ...s, ...patch }));

  const load = useCallback(async () => {
    if (!currentBank) return;
    const req = ++requestRef.current;
    try {
      const res = await client.listSessions(currentBank, {
        limit: PAGE_SIZE,
        offset: (page - 1) * PAGE_SIZE,
      });
      if (req !== requestRef.current) return;
      setItems(res.items);
      setTotal(res.total);
      setError(null);
    } catch (e) {
      if (req !== requestRef.current) return;
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (req === requestRef.current) {
        setLoaded(true);
        setNow(Date.now());
      }
    }
  }, [currentBank, page]);

  // Refresh in place (rows keyed by id, no spinner) so the table never flickers,
  // and only while the tab is visible and no search is shown over it.
  const searching = debounced.query !== "";
  useEffect(() => {
    if (searching) return;
    load();
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, LIST_REFRESH_MS);
    const onVisible = () => document.visibilityState === "visible" && load();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [load, searching]);

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-3xl font-bold mb-2 text-foreground">{t("title")}</h1>
          <p className="text-muted-foreground max-w-2xl">{t("description")}</p>
        </div>
      </div>

      <div className="mb-3 flex flex-wrap items-center gap-3">
        <div className="relative w-full sm:w-96">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={search.query}
            onChange={(e) => setFilter({ query: e.target.value })}
            placeholder={t("searchPlaceholder")}
            aria-label={t("searchPlaceholder")}
            className="pl-8"
          />
        </div>
        {loaded && !search.query && (
          <span className="text-xs text-muted-foreground">
            {t("sessionCount", { count: total })}
          </span>
        )}
      </div>

      {search.query && (
        <div className="mb-4 flex flex-wrap items-center gap-2 text-xs">
          <label className="flex items-center gap-1.5 text-muted-foreground">
            {t("filterFrom")}
            <Input
              type="date"
              value={search.fromDay}
              onChange={(e) => setFilter({ fromDay: e.target.value })}
              className="h-8 w-auto"
            />
          </label>
          <label className="flex items-center gap-1.5 text-muted-foreground">
            {t("filterTo")}
            <Input
              type="date"
              value={search.toDay}
              onChange={(e) => setFilter({ toDay: e.target.value })}
              className="h-8 w-auto"
            />
          </label>
          <Select
            value={search.role}
            onValueChange={(v) => setFilter({ role: v as SearchState["role"] })}
          >
            <SelectTrigger className="h-8 w-auto" aria-label={t("filterRole")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ANY}>{t("roleAny")}</SelectItem>
              <SelectItem value="user">{t("roleUser")}</SelectItem>
              <SelectItem value="assistant">{t("roleAgent")}</SelectItem>
            </SelectContent>
          </Select>
          <Select value={search.session} onValueChange={(v) => setFilter({ session: v })}>
            <SelectTrigger className="h-8 w-auto max-w-full" aria-label={t("filterSession")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ANY}>{t("sessionAny")}</SelectItem>
              {/* The sessions on the list's page, plus the chosen one if it scrolled off it. */}
              {[...new Set([...items.map((s) => s.session_id), search.session])]
                .filter((id) => id !== ANY)
                .map((id) => (
                  <SelectItem key={id} value={id}>
                    <span className="font-mono">{id}</span>
                  </SelectItem>
                ))}
            </SelectContent>
          </Select>
        </div>
      )}

      {searching ? (
        <SearchResults search={debounced} locale={locale} onOpenSession={onOpenSession} />
      ) : !loaded ? (
        <div className="flex justify-center py-16">
          <Spinner size="lg" />
        </div>
      ) : error && items.length === 0 ? (
        <div className="rounded-xl border border-red-500/20 bg-red-500/5 p-4 text-sm text-red-600 dark:text-red-400">
          {error}
        </div>
      ) : items.length === 0 ? (
        <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-border py-16 text-center">
          <MessagesSquare className="h-8 w-8 text-muted-foreground/60" />
          <div className="text-sm font-medium">{t("empty")}</div>
          <p className="max-w-md px-4 text-xs text-muted-foreground">{t("emptyHint")}</p>
        </div>
      ) : (
        <>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t("colSession")}</TableHead>
                <TableHead className="w-[11rem]">{t("colActivity")}</TableHead>
                <TableHead className="w-[12rem]">{t("colNotes")}</TableHead>
                <TableHead className="w-[9rem]">{t("colLastActivity")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {items.map((s) => (
                <TableRow
                  key={s.session_id}
                  className="cursor-pointer"
                  onClick={() => onOpenSession(s.session_id)}
                >
                  <TableCell>
                    <div className="flex min-w-0 items-center gap-2.5">
                      <SessionStatusDot session={s} now={now} className="shrink-0" />
                      <HarnessLogo harness={sessionHarness(s)} size={16} />
                      <div className="min-w-0">
                        <button
                          type="button"
                          className="block max-w-full truncate text-left font-medium hover:underline"
                          onClick={(e) => {
                            e.stopPropagation();
                            onOpenSession(s.session_id);
                          }}
                        >
                          {s.session_id}
                        </button>
                        <div className="truncate text-xs text-muted-foreground">
                          {resolveHarnessLogo(sessionHarness(s))?.label ?? ""}
                        </div>
                      </div>
                    </div>
                  </TableCell>
                  <TableCell className="text-xs text-muted-foreground whitespace-nowrap">
                    {t("counts", {
                      messages: s.message_count,
                      checks: s.check_count,
                    })}
                  </TableCell>
                  <TableCell className="whitespace-nowrap">
                    {s.note_count > 0 ? (
                      <span
                        className="inline-flex items-center gap-1 rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary"
                        title={t("deliveredCount", { count: s.acked_note })}
                      >
                        {t("noteCount", { count: s.note_count })}
                        {s.acked_note > 0 && <CheckCheck className="h-3 w-3" />}
                      </span>
                    ) : (
                      <span className="text-xs text-muted-foreground">
                        {s.thoughts ? "—" : t("thoughtsOff")}
                      </span>
                    )}
                    {s.note_count > 0 && s.credit_count + s.dismissed_count > 0 && (
                      <span className="ml-1.5 text-xs text-muted-foreground">
                        {t("noteMentions", {
                          used: s.credit_count,
                          skipped: s.dismissed_count,
                        })}
                      </span>
                    )}
                  </TableCell>
                  <TableCell
                    className="text-xs text-muted-foreground whitespace-nowrap"
                    title={new Date(s.last_event_at ?? s.created_at).toLocaleString(locale)}
                  >
                    {relativeTime(s.last_event_at ?? s.created_at, locale, now)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <Pagination page={page} pageSize={PAGE_SIZE} total={total} onPageChange={setPage} />
        </>
      )}
    </div>
  );
}

/**
 * What a search found: the sessions whose id (or thought number) matches, then each turn
 * whose words match, best first, its matched words marked. A hit opens its session at that turn.
 */
function SearchResults({
  search,
  locale,
  onOpenSession,
}: {
  search: SearchState;
  locale: string;
  onOpenSession: (id: string, seq?: number) => void;
}) {
  const t = useTranslations("sessionsView");
  const { currentBank } = useBank();
  const [result, setResult] = useState<{
    hits: SessionSearchResponse;
    sessions: SessionSummary[];
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!currentBank) return;
    let live = true;
    const { from, to } = dayRange(search.fromDay, search.toDay);
    Promise.all([
      client.searchSessions(currentBank, search.query, {
        from,
        to,
        role: search.role === ANY ? undefined : search.role,
        sessionIds: search.session === ANY ? undefined : [search.session],
        limit: HIT_LIMIT,
      }),
      client.listSessions(currentBank, { q: search.query, limit: 10 }),
    ]).then(
      ([hits, sessions]) => {
        if (!live) return;
        setResult({ hits, sessions: sessions.items });
        setError(null);
      },
      (e) => live && setError(e instanceof Error ? e.message : String(e))
    );
    return () => {
      live = false;
    };
  }, [currentBank, search]);

  if (error) {
    return (
      <div className="rounded-xl border border-red-500/20 bg-red-500/5 p-4 text-sm text-red-600 dark:text-red-400">
        {error}
      </div>
    );
  }
  if (!result) {
    return (
      <div className="flex justify-center py-16">
        <Spinner size="lg" />
      </div>
    );
  }
  const { hits, sessions } = result;
  if (!hits.hits.length && !sessions.length) {
    return (
      <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-border py-16 text-center">
        <Search className="h-8 w-8 text-muted-foreground/60" />
        <div className="text-sm font-medium">{t("emptySearch")}</div>
      </div>
    );
  }
  return (
    <div className="space-y-4">
      {sessions.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-muted-foreground">{t("sessionsMatching")}</span>
          {sessions.map((s) => (
            <button
              key={s.session_id}
              type="button"
              onClick={() => onOpenSession(s.session_id)}
              className="max-w-full truncate rounded-full border border-border px-2.5 py-0.5 font-mono hover:border-primary/60"
            >
              {s.session_id}
            </button>
          ))}
        </div>
      )}
      {hits.hits.length > 0 && (
        <ul className="space-y-2">
          {hits.hits.map((hit) => (
            <li key={`${hit.session_id}:${hit.seq}`}>
              <HitRow hit={hit} query={search.query} locale={locale} onOpen={onOpenSession} />
            </li>
          ))}
        </ul>
      )}
      {hits.more && (
        <p className="text-xs text-muted-foreground">{t("hitsMore", { count: HIT_LIMIT })}</p>
      )}
    </div>
  );
}

function HitRow({
  hit,
  query,
  locale,
  onOpen,
}: {
  hit: SessionSearchHit;
  query: string;
  locale: string;
  onOpen: (id: string, seq?: number) => void;
}) {
  const t = useTranslations("sessionsView");
  const role =
    hit.role === "user"
      ? t("roleUser")
      : hit.role === "assistant"
        ? t("roleAgent")
        : t("toolOutput");
  return (
    <button
      type="button"
      onClick={() => onOpen(hit.session_id, hit.seq)}
      className="block w-full min-w-0 rounded-lg border border-border/60 bg-card px-3 py-2 text-left hover:border-primary/60 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
        <span
          className={cn(
            "font-medium uppercase tracking-wide",
            hit.role === "user" && "text-orange-600 dark:text-orange-400"
          )}
        >
          {role}
        </span>
        <span className="min-w-0 truncate font-mono">{hit.session_id}</span>
        <span>#{hit.seq}</span>
        <span title={new Date(hit.at).toLocaleString(locale)}>{relativeTime(hit.at, locale)}</span>
      </div>
      <p className="mt-1 break-words text-sm">
        {highlightParts(hit.snippet, query).map((part, i) =>
          part.hit ? (
            <mark key={i} className="rounded bg-primary/15 px-0.5 text-foreground">
              {part.text}
            </mark>
          ) : (
            <Fragment key={i}>{part.text}</Fragment>
          )
        )}
      </p>
    </button>
  );
}
