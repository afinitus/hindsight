#!/usr/bin/env node
/**
 * Sessions API examples for Hindsight (Node.js): live sessions.
 * Run: node examples/api/sessions.mjs
 */
import { HindsightClient, sdk, createClient, createConfig } from '@vectorize-io/hindsight-client';

const HINDSIGHT_URL = process.env.HINDSIGHT_API_URL || 'http://localhost:8888';

// =============================================================================
// Setup (not shown in docs)
// =============================================================================
const client = new HindsightClient({ baseUrl: HINDSIGHT_URL });
const apiClient = createClient(createConfig({ baseUrl: HINDSIGHT_URL }));
const sessionId = `chat-${Math.random().toString(16).slice(2, 10)}`;

// =============================================================================
// Doc Examples
// =============================================================================

// [docs:sessions-append]
// Send the messages since the last append, in the OpenAI chat format your agent likely
// keeps already, each with your own id: sending one again (a retry after a lost response)
// stores nothing twice. The first append creates the session.
const { data: appended } = await sdk.appendSessionEvents({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
    body: {
        session: { thoughts: true, document: true },
        messages: [
            { id: '1', role: 'user', content: 'Half cents round the wrong way.' },
            {
                id: '2',
                role: 'assistant',
                tool_calls: [{ id: 't1', type: 'function', function: { name: 'edit_file', arguments: '{"path": "pay/rounding.py"}' } }],
            },
            { id: '3', role: 'tool', tool_call_id: 't1', content: 'updated' },
        ],
    },
});
console.log(appended.notes, appended.checking);
// [/docs:sessions-append]

// [docs:sessions-notes]
// Notes come back with every append. `ack` is the seq of the last note you delivered:
// the response carries the notes after it, so a note is handed over until you confirm it.
let delivered = 0;
const { data: polled } = await sdk.appendSessionEvents({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
    body: { ack: delivered },
});
for (const note of polled.notes) {
    console.log(`#${note.seq} ${note.text} (source: ${note.source?.document_id ?? 'memory'})`);
    delivered = note.seq;
}
// [/docs:sessions-notes]

// [docs:sessions-turn-end]
// The end of a turn saves the conversation into the session's document
// (`session:<id>` unless you named one), where memories are extracted from it.
await sdk.appendSessionEvents({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
    body: {
        messages: [{ id: '4', role: 'assistant', content: 'Fixed: half cents round down.' }],
        turn_end: true,
        ack: delivered,
    },
});
// [/docs:sessions-turn-end]

// [docs:sessions-get]
// One session: its counts, what the agent is working on, and every note with what the agent
// said it did with it (used, not needed, or wrong).
const { data: s } = await sdk.getSession({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
});
console.log(s.request, s.files.map((f) => `${f.path} +${f.added} -${f.removed}`), s.checks);
for (const note of s.notes) {
    console.log(`#${note.number} [${note.trigger}] ${note.text}`, note.feedback?.verdict ?? '-');
}
// [/docs:sessions-get]

// [docs:sessions-turns]
// The turns in order, each typed by its role: what was said, the tools the assistant called,
// and each tool's output. Read on from the last seq + 1 while `more` is true.
const { data: page } = await sdk.listSessionTurns({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
    query: { from_seq: 1, limit: 100 },
});
for (const turn of page.items) {
    const calls = turn.role === 'assistant' ? (turn.tool_calls ?? []).map((c) => c.function.name) : [];
    console.log(turn.seq, turn.role, turn.content, calls);
}

// Why each moment did or did not get a note: the latest checks, and the steps behind each note.
const { data: detail } = await sdk.getSession({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
});
for (const check of detail.recent_checks) {
    console.log(check.at, check.trigger, check.moment, check.outcome, check.gate);
}
for (const note of detail.notes) {
    console.log(`#${note.number} at ${note.moment}, gate ${note.gate}`);
    for (const step of note.trace?.steps ?? []) {
        console.log(`  ${step.kind} (${step.ms}ms): ${step.detail}`);
    }
}
// [/docs:sessions-turns]

// [docs:sessions-search]
// The turns of the bank's sessions whose words match, best first, with the words around each
// match. Filter by session, by time (`from` / `to`) and by role.
const { data: found } = await sdk.searchSessions({
    client: apiClient,
    path: { bank_id: 'my-bank' },
    query: { q: 'half cents rounding', role: 'user', limit: 25 },
});
for (const hit of found.hits) {
    console.log(hit.session_id, hit.seq, hit.role, hit.snippet);
}
// [/docs:sessions-search]

// [docs:sessions-update]
// Change a session's flags later: here, stop the thoughts and keep saving the conversation.
const { data: updated } = await sdk.updateSession({
    client: apiClient,
    path: { bank_id: 'my-bank', session_id: sessionId },
    body: { thoughts: false },
});
console.log(updated.document, updated.thoughts, updated.drop_saved_turns, updated.index_tool_output);
// [/docs:sessions-update]

// [docs:sessions-list]
const { data: sessions } = await sdk.listSessions({
    client: apiClient,
    path: { bank_id: 'my-bank' },
    query: { limit: 20 },
});
for (const s of sessions.items) {
    console.log(s.session_id, s.last_event_at, s.note_count);
}
// [/docs:sessions-list]


// [docs:sessions-delete]
// Deletes the session. The document it saved stays: that is memory now.
await sdk.deleteSession({ client: apiClient, path: { bank_id: 'my-bank', session_id: sessionId } });
// [/docs:sessions-delete]

// =============================================================================
// Cleanup (not shown in docs)
// =============================================================================
await client.deleteBank('my-bank');
