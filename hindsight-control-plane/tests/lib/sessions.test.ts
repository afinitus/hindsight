import { describe, expect, it } from "vitest";
import { isActive, relativeTime } from "@/lib/sessions";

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
});
