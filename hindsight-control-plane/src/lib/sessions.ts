/** Small rules shared by the Sessions list and a session's page (tests/lib/sessions.test.ts). */
import type { SessionSummary } from "@/lib/api";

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
