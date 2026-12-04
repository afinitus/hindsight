package main

import (
	"context"
	"fmt"
	"log"
	"math/rand"
	"os"

	hindsight "github.com/vectorize-io/hindsight/hindsight-clients/go"
)

func main() {
	apiURL := os.Getenv("HINDSIGHT_API_URL")
	if apiURL == "" {
		apiURL = "http://localhost:8888"
	}

	cfg := hindsight.NewConfiguration()
	cfg.Servers = hindsight.ServerConfigurations{{URL: apiURL}}
	client := hindsight.NewAPIClient(cfg)
	ctx := context.Background()
	sessionID := fmt.Sprintf("chat-%08x", rand.Uint32())

	// [docs:sessions-append]
	// Send the messages since the last append, in the OpenAI chat format your agent likely
	// keeps already, each with your own id: sending one again (a retry after a lost response)
	// stores nothing twice. The first append creates the session.
	opts := hindsight.NewSessionOptions()
	opts.SetLive(true)
	opts.SetRetain("turns")

	text := func(s string) hindsight.Content1 { return hindsight.Content1{String: &s} }
	ask := hindsight.NewSessionMessage("1", "user")
	ask.SetContent(text("Half cents round the wrong way."))
	args := `{"path": "pay/rounding.py"}`
	call := hindsight.NewSessionMessage("2", "assistant")
	call.SetToolCalls([]hindsight.ToolCall{*hindsight.NewToolCall("t1",
		*hindsight.NewToolCallFunction("edit_file", hindsight.Arguments{String: &args}))})
	result := hindsight.NewSessionMessage("3", "tool")
	result.SetToolCallId("t1")
	result.SetContent(text("updated"))

	req := hindsight.NewSessionAppendRequest()
	req.SetSession(*opts)
	req.SetMessages([]hindsight.SessionMessage{*ask, *call, *result})
	appended, _, err := client.SessionsAPI.AppendSessionEvents(ctx, "my-bank", sessionID).
		SessionAppendRequest(*req).Execute()
	if err != nil {
		log.Fatalf("append: %v", err)
	}
	fmt.Println(appended.Notes, appended.Checking)
	// [/docs:sessions-append]

	// [docs:sessions-notes]
	// Notes come back with every append. `ack` is the seq of the last note you delivered:
	// the response carries the notes after it, so a note is handed over until you confirm it.
	delivered := int32(0)
	poll := hindsight.NewSessionAppendRequest()
	poll.SetAck(delivered)
	polled, _, err := client.SessionsAPI.AppendSessionEvents(ctx, "my-bank", sessionID).
		SessionAppendRequest(*poll).Execute()
	if err != nil {
		log.Fatalf("poll: %v", err)
	}
	for _, note := range polled.Notes {
		fmt.Printf("#%d %s\n", note.Seq, note.Text)
		delivered = note.Seq
	}
	// [/docs:sessions-notes]

	// [docs:sessions-turn-end]
	// The end of a turn saves the conversation into the session's document
	// (`session:<id>` unless you named one), where memories are extracted from it.
	reply := hindsight.NewSessionMessage("4", "assistant")
	reply.SetContent(text("Fixed: half cents round down."))
	turn := hindsight.NewSessionAppendRequest()
	turn.SetMessages([]hindsight.SessionMessage{*reply})
	turn.SetTurnEnd(true)
	turn.SetAck(delivered)
	if _, _, err := client.SessionsAPI.AppendSessionEvents(ctx, "my-bank", sessionID).
		SessionAppendRequest(*turn).Execute(); err != nil {
		log.Fatalf("turn end: %v", err)
	}
	// [/docs:sessions-turn-end]

	// [docs:sessions-get]
	// One session: its counts, what the agent is working on, and every note with what the agent
	// said it did with it (used, not needed, or wrong).
	s, _, err := client.SessionsAPI.GetSession(ctx, "my-bank", sessionID).Execute()
	if err != nil {
		log.Fatalf("get: %v", err)
	}
	fmt.Println(s.GetRequest(), s.GetFiles(), s.GetChecks())
	for _, note := range s.Notes {
		verdict := "-"
		if fb, ok := note.GetFeedbackOk(); ok && fb != nil {
			verdict = fb.Verdict
		}
		fmt.Printf("#%d [%s] %s %s\n", note.Number, note.Trigger, note.Text, verdict)
	}
	// [/docs:sessions-get]

	// [docs:sessions-transcript]
	// The conversation as saved: what the user and the assistant said, and one `action` line per
	// tool call (never its output). Newest first; `Saved` is false for lines not saved yet.
	page, _, err := client.SessionsAPI.GetSessionTranscript(ctx, "my-bank", sessionID).
		Limit(200).Offset(0).Execute()
	if err != nil {
		log.Fatalf("transcript: %v", err)
	}
	for i := len(page.Items) - 1; i >= 0; i-- {
		line := page.Items[i]
		fmt.Printf("%s: %s (saved: %t)\n", line.Role, line.Content, line.Saved)
	}

	// Why each moment did or did not get a note: the latest checks, and the steps behind each note.
	detail, _, err := client.SessionsAPI.GetSession(ctx, "my-bank", sessionID).Execute()
	if err != nil {
		log.Fatalf("get: %v", err)
	}
	for _, check := range detail.RecentChecks {
		fmt.Println(check.At, check.Trigger, check.Moment, check.Outcome, check.GetGate())
	}
	for _, note := range detail.Notes {
		fmt.Printf("#%d at %q, gate %.2f\n", note.Number, note.GetMoment(), note.GetGate())
		if trace, ok := note.GetTraceOk(); ok && trace != nil {
			for _, step := range trace.Steps {
				fmt.Printf("  %s (%dms): %s\n", step.Kind, step.Ms, step.GetDetail())
			}
		}
	}
	// [/docs:sessions-transcript]

	// [docs:sessions-list]
	sessions, _, err := client.SessionsAPI.ListSessions(ctx, "my-bank").Limit(20).Execute()
	if err != nil {
		log.Fatalf("list: %v", err)
	}
	for _, s := range sessions.Items {
		fmt.Println(s.SessionId, s.GetLastEventAt(), s.NoteCount)
	}
	// [/docs:sessions-list]


	// [docs:sessions-delete]
	// Deletes the session. The document it saved stays: that is memory now.
	if _, _, err := client.SessionsAPI.DeleteSession(ctx, "my-bank", sessionID).Execute(); err != nil {
		log.Fatalf("delete: %v", err)
	}
	// [/docs:sessions-delete]

	client.BanksAPI.DeleteBank(ctx, "my-bank").Execute()
}
