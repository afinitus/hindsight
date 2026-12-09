// @vitest-environment jsdom
/**
 * #7107: the details dialog re-reads the operation when the polled list row moves on,
 * so an operation that finishes while the dialog is open stops saying Processing.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, waitFor } from "@testing-library/react";

vi.mock("next-intl", () => ({
  useTranslations: () => (key: string) => key,
}));

vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams("operation=op-1"),
  useRouter: () => ({ push: vi.fn() }),
}));

vi.mock("@/lib/bank-context", () => ({
  useBank: () => ({ currentBank: "bank-a" }),
}));

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const details = (status: string, updated: string) => ({
  operation_id: "op-1",
  status,
  operation_type: "consolidation",
  created_at: "2026-12-01T10:00:00Z",
  updated_at: updated,
  completed_at: status === "completed" ? updated : null,
  error_message: null,
  result_metadata: {},
});

// Opens while processing; the next read sees it completed.
const getOperationStatus = vi
  .fn()
  .mockResolvedValueOnce(details("processing", "2026-12-01T10:00:05Z"))
  .mockResolvedValue(details("completed", "2026-12-01T10:00:09Z"));

// The polled list already has the operation completed.
const listOperations = vi.fn(async () => ({
  operations: [
    {
      id: "op-1",
      task_type: "consolidation",
      items_count: 0,
      document_id: null,
      created_at: "2026-12-01T10:00:00Z",
      updated_at: "2026-12-01T10:00:09Z",
      completed_at: "2026-12-01T10:00:09Z",
      status: "completed",
      error_message: null,
    },
  ],
  total: 1,
}));

vi.mock("@/lib/api", () => ({
  client: {
    listOperations: (...args: unknown[]) => listOperations(...(args as [])),
    getOperationStatus: (...args: unknown[]) => getOperationStatus(...args),
    listLLMRequests: vi.fn(async () => ({ items: [], total: 0 })),
    cancelOperation: vi.fn(),
    deleteOperation: vi.fn(),
    retryOperation: vi.fn(),
  },
}));

vi.mock("@/components/document-chunk-modal", () => ({ DocumentChunkModal: () => null }));

const { BankOperationsView } = await import("@/components/bank-operations-view");

afterEach(cleanup);

describe("BankOperationsView details dialog", () => {
  it("re-reads the operation when the polled row has moved on", async () => {
    render(<BankOperationsView />);
    await waitFor(() => expect(getOperationStatus).toHaveBeenCalledTimes(2));
    // Once it matches the row, it stops re-reading.
    await new Promise((r) => setTimeout(r, 50));
    expect(getOperationStatus).toHaveBeenCalledTimes(2);
  });
});
