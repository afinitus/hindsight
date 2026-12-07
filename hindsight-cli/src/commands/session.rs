//! Session commands: live sessions streamed into a bank, and what Hindsight did in them.
//!
//! `session get` shows one session: its counts, the request and files the watcher reads, and every
//! note with what the agent said it did with it. `session turns` reads its turns by seq, and
//! `session search` finds turns across the bank's sessions by their words.

use anyhow::{Context, Result};
use colored::Colorize;
use serde_json::{json, Value};

use crate::api::ApiClient;
use crate::output::{self, OutputFormat};
use crate::ui;

fn clip(s: &str, n: usize) -> String {
    let one_line = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() > n {
        format!("{}…", one_line.chars().take(n).collect::<String>())
    } else {
        one_line
    }
}

fn text(p: &Value, key: &str) -> String {
    p.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

pub fn list(
    client: &ApiClient,
    bank_id: &str,
    query: Option<String>,
    limit: u64,
    offset: u64,
    output_format: OutputFormat,
) -> Result<()> {
    let result = client.list_sessions(bank_id, query.as_deref(), limit, offset)?;
    if output_format != OutputFormat::Pretty {
        return output::print_output(&result, output_format);
    }
    ui::print_section_header(&format!("Sessions: {}", bank_id));
    let v = serde_json::to_value(&result)?;
    let items = v
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if items.is_empty() {
        println!("  {}", ui::dim("No sessions."));
    }
    for s in &items {
        println!(
            "  {} {}",
            s["session_id"].as_str().unwrap_or_default(),
            ui::dim(&format!(
                "[{}]",
                s["metadata"]["harness"].as_str().unwrap_or("-")
            ))
        );
        println!(
            "    {}",
            ui::dim(&format!(
                "{} messages · {} checks · {} notes · last active {}",
                s["message_count"],
                s["check_count"],
                s["note_count"],
                s["last_event_at"].as_str().unwrap_or("-")
            ))
        );
    }
    println!();
    println!("  {} {} total", ui::dim("Total:"), v["total"]);
    Ok(())
}

/// A gate score (the decision model's send probability) as ` · gate 0.82`, or nothing.
fn gate(v: &Value) -> String {
    v.as_f64()
        .map(|g| format!(" · gate {g:.2}"))
        .unwrap_or_default()
}

/// One session as lines: counts, the request, the files, the recent checks, then each note with
/// its verdict (and, with `trace`, the steps that made it).
pub(crate) fn detail_lines(s: &Value, trace: bool) -> Vec<String> {
    let mut out = vec![format!(
        "{} messages · {} checks · {} notes ({} used, {} dismissed) · {} turns saved, {} waiting{}",
        s["message_count"],
        s["check_count"],
        s["note_count"],
        s["credit_count"],
        s["dismissed_count"],
        s["saved_turns"],
        s["unsaved_turns"],
        if s["checking"].as_bool().unwrap_or(false) {
            " · checking"
        } else {
            ""
        }
    )];
    let request = text(s, "request");
    if !request.is_empty() {
        out.push(format!("request: {}", clip(&request, 200)));
    }
    for f in s["files"].as_array().into_iter().flatten() {
        out.push(format!(
            "file: {} +{} -{}",
            text(f, "path"),
            f["added"].as_i64().unwrap_or_default(),
            f["removed"].as_i64().unwrap_or_default()
        ));
    }
    if let Some(checks) = s["checks"].as_object().filter(|c| !c.is_empty()) {
        let parts: Vec<String> = checks.iter().map(|(k, v)| format!("{k} {v}")).collect();
        out.push(format!("checks: {}", parts.join(", ")));
    }
    if let Some(every) = s["save_every_turns"].as_i64() {
        out.push(format!(
            "next save: {} of {} turns",
            s["turns_since_save"].as_i64().unwrap_or_default(),
            every
        ));
    }
    for c in s["recent_checks"].as_array().into_iter().flatten() {
        out.push(format!(
            "check {} ({}): {} → {}{}{}{}",
            text(c, "at"),
            text(c, "trigger"),
            clip(&text(c, "moment"), 80),
            text(c, "outcome"),
            gate(&c["gate"]),
            c["ms"]
                .as_i64()
                .map(|ms| format!(" · {ms}ms"))
                .unwrap_or_default(),
            c["note_number"]
                .as_i64()
                .map(|n| format!(" · note #{n}"))
                .unwrap_or_default()
        ));
    }
    for n in s["notes"].as_array().into_iter().flatten() {
        let verdict = match n["feedback"]["verdict"].as_str() {
            Some(v) => {
                let reason = text(&n["feedback"], "reason");
                if reason.is_empty() {
                    v.to_string()
                } else {
                    format!("{v}: {}", clip(&reason, 120))
                }
            }
            None if n["handed_at"].is_string() => "delivered, no verdict yet".to_string(),
            None => "not delivered yet".to_string(),
        };
        out.push(format!(
            "note #{} ({}): {} [{}]",
            n["number"],
            text(n, "trigger"),
            text(n, "text"),
            verdict
        ));
        let moment = text(n, "moment");
        if !moment.is_empty() || n["gate"].is_number() {
            out.push(format!("  at: {}{}", clip(&moment, 120), gate(&n["gate"])));
        }
        if let Some(src) = n["source"].as_object() {
            let quote = src.get("quote").and_then(Value::as_str).unwrap_or_default();
            out.push(format!(
                "  from {}{}",
                src.get("document_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                if quote.is_empty() {
                    String::new()
                } else {
                    format!(": \"{}\"", clip(quote, 160))
                }
            ));
        }
        if trace {
            for st in n["trace"]["steps"].as_array().into_iter().flatten() {
                out.push(format!(
                    "  step {} ({}ms): {}",
                    text(st, "kind"),
                    st["ms"].as_i64().unwrap_or_default(),
                    clip(&text(st, "detail"), 160)
                ));
            }
        }
    }
    out
}

pub fn get(
    client: &ApiClient,
    bank_id: &str,
    session_id: &str,
    trace: bool,
    output_format: OutputFormat,
) -> Result<()> {
    let result = client.get_session(bank_id, session_id)?;
    if output_format != OutputFormat::Pretty {
        return output::print_output(&result, output_format);
    }
    let v = serde_json::to_value(&result)?;
    ui::print_section_header(&format!(
        "Session: {} [{}]",
        session_id,
        v["metadata"]["harness"].as_str().unwrap_or("-")
    ));
    for line in detail_lines(&v, trace) {
        println!("  {line}");
    }
    Ok(())
}

/// One turn as a line: the role coloured, tool calls and tool output dim.
fn turn_line(t: &Value) -> String {
    let seq = ui::dim(&format!("#{}", t["seq"]));
    let content = clip(&text(t, "content"), 300);
    match text(t, "role").as_str() {
        "user" => format!("{seq} {} {content}", "user:".cyan().bold()),
        "assistant" => {
            let mut line = format!("{seq} {} {content}", "assistant:".green().bold());
            for c in t["tool_calls"].as_array().into_iter().flatten() {
                let call = format!(
                    "→ {} {}",
                    text(&c["function"], "name"),
                    clip(
                        &match &c["function"]["arguments"] {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        },
                        120
                    )
                );
                line.push_str(&format!("\n      {}", ui::dim(&call)));
            }
            line
        }
        role => {
            let failed = if t["is_error"].as_bool().unwrap_or(false) {
                " (failed)"
            } else {
                ""
            };
            format!("{seq} {}", ui::dim(&format!("{role}{failed}: {content}")))
        }
    }
}

pub fn turns(
    client: &ApiClient,
    bank_id: &str,
    session_id: &str,
    from_seq: u64,
    to_seq: Option<u64>,
    limit: u64,
    output_format: OutputFormat,
) -> Result<()> {
    let result = client.list_session_turns(bank_id, session_id, from_seq, to_seq, limit)?;
    if output_format != OutputFormat::Pretty {
        return output::print_output(&result, output_format);
    }
    let v = serde_json::to_value(&result)?;
    ui::print_section_header(&format!("Turns: {}", session_id));
    let items = v["items"].as_array().cloned().unwrap_or_default();
    if items.is_empty() {
        println!("  {}", ui::dim("No turns."));
    }
    for t in &items {
        println!("  {}", turn_line(t));
    }
    if v["more"].as_bool().unwrap_or(false) {
        let next = items.last().and_then(|t| t["seq"].as_u64()).unwrap_or(0) + 1;
        println!();
        println!("  {}", ui::dim(&format!("More: --from-seq {next}")));
    }
    Ok(())
}

/// What `session search` looks for.
pub struct SearchArgs {
    pub query: String,
    pub sessions: Vec<String>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub role: Option<String>,
    pub limit: u64,
}

fn time_of(flag: &str, value: &Option<String>) -> Result<Option<chrono::DateTime<chrono::Utc>>> {
    value
        .as_deref()
        .map(|v| {
            chrono::DateTime::parse_from_rfc3339(v)
                .map(|t| t.with_timezone(&chrono::Utc))
                .with_context(|| {
                    format!("--{flag} must be an ISO 8601 time, like 2026-12-01T10:00:00Z")
                })
        })
        .transpose()
}

pub fn search(
    client: &ApiClient,
    bank_id: &str,
    args: SearchArgs,
    output_format: OutputFormat,
) -> Result<()> {
    let role = args
        .role
        .as_deref()
        .map(|r| serde_json::from_value(json!(r)))
        .transpose()
        .context("--role must be user or assistant")?;
    let sessions = (!args.sessions.is_empty()).then_some(&args.sessions);
    let from = time_of("from", &args.from)?;
    let to = time_of("to", &args.to)?;
    let result = client.search_sessions(
        bank_id,
        &args.query,
        sessions,
        from.as_ref(),
        to.as_ref(),
        role,
        args.limit,
    )?;
    if output_format != OutputFormat::Pretty {
        return output::print_output(&result, output_format);
    }
    let v = serde_json::to_value(&result)?;
    ui::print_section_header(&format!("Search: {}", args.query));
    let hits = v["hits"].as_array().cloned().unwrap_or_default();
    if hits.is_empty() {
        println!("  {}", ui::dim("Nothing found."));
    }
    for h in &hits {
        println!(
            "  {} {}",
            format!("{} #{}", text(h, "session_id"), h["seq"]).bold(),
            ui::dim(&format!("{} · {}", text(h, "role"), text(h, "at")))
        );
        println!("    {}", clip(&text(h, "snippet"), 300));
    }
    if v["more"].as_bool().unwrap_or(false) {
        println!();
        println!(
            "  {}",
            ui::dim("More matched: raise --limit or narrow the search.")
        );
    }
    Ok(())
}

/// The messages to send: from a JSON file (an array of OpenAI-style messages, each with an `id`),
/// or one message from the flags; plus whether the turn ended.
pub struct MessageArgs {
    pub messages_file: Option<String>,
    pub id: Option<String>,
    pub role: String,
    pub text: Option<String>,
    pub tool_call_id: Option<String>,
    pub turn_end: bool,
}

/// A session's flags, on `session append` (applied when it creates the session, or changed) and
/// `session update`. Unset ones stay as they are (a new session takes the bank's).
#[derive(clap::Args)]
pub struct SessionFlags {
    /// Save the conversation into its document, where memories are extracted
    #[arg(long)]
    pub document: Option<bool>,

    /// Follow the session live and send thoughts back
    #[arg(long)]
    pub thoughts: Option<bool>,

    /// Delete the turns once they are saved into the document
    #[arg(long)]
    pub drop_saved_turns: Option<bool>,

    /// Make tool outputs searchable
    #[arg(long)]
    pub index_tool_output: Option<bool>,
}

impl SessionFlags {
    /// The flags that were set, as JSON, or None when none was.
    fn json(&self) -> Option<Value> {
        let mut out = serde_json::Map::new();
        for (key, value) in [
            ("document", self.document),
            ("thoughts", self.thoughts),
            ("drop_saved_turns", self.drop_saved_turns),
            ("index_tool_output", self.index_tool_output),
        ] {
            if let Some(v) = value {
                out.insert(key.to_string(), json!(v));
            }
        }
        (!out.is_empty()).then_some(Value::Object(out))
    }
}

fn messages_of(a: &MessageArgs) -> Result<Vec<Value>> {
    if let Some(path) = &a.messages_file {
        let raw = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        let messages: Vec<Value> = serde_json::from_str(&raw)
            .context("the messages file must be a JSON array of messages")?;
        return Ok(messages);
    }
    let Some(text) = &a.text else {
        return Ok(vec![]); // nothing said: fetch notes (or end the turn)
    };
    // Without an id a retry would store the message again; with the clock, two calls never collide.
    let id = a.id.clone().unwrap_or_else(|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        format!("cli-{}", now.as_nanos())
    });
    let mut m = json!({"id": id, "role": a.role, "content": text});
    if let Some(c) = &a.tool_call_id {
        m["tool_call_id"] = json!(c);
    }
    Ok(vec![m])
}

pub fn append(
    client: &ApiClient,
    bank_id: &str,
    session_id: &str,
    messages: MessageArgs,
    flags: SessionFlags,
    ack: Option<u64>,
    output_format: OutputFormat,
) -> Result<()> {
    let mut body = json!({"messages": messages_of(&messages)?});
    if messages.turn_end {
        body["turn_end"] = json!(true);
    }
    if let Some(a) = ack {
        body["ack"] = json!(a);
    }
    if let Some(opts) = flags.json() {
        body["session"] = opts;
    }
    let result = client.append_session_events(bank_id, session_id, body)?;
    if output_format != OutputFormat::Pretty {
        return output::print_output(&result, output_format);
    }
    let v = serde_json::to_value(&result)?;
    ui::print_success(if v["checking"].as_bool().unwrap_or(false) {
        "Sent (Hindsight is checking)"
    } else {
        "Sent"
    });
    for n in v["notes"].as_array().cloned().unwrap_or_default() {
        println!(
            "  {} {}",
            ui::gradient_text(&format!("note #{}", n["seq"])),
            n["text"].as_str().unwrap_or_default()
        );
    }
    Ok(())
}

pub fn update(
    client: &ApiClient,
    bank_id: &str,
    session_id: &str,
    flags: SessionFlags,
    output_format: OutputFormat,
) -> Result<()> {
    let body = flags.json().ok_or_else(|| {
        anyhow::anyhow!(
            "nothing to change: pass --document, --thoughts, --drop-saved-turns or --index-tool-output"
        )
    })?;
    let result = client.update_session(bank_id, session_id, body)?;
    if output_format != OutputFormat::Pretty {
        return output::print_output(&result, output_format);
    }
    let v = serde_json::to_value(&result)?;
    ui::print_success(&format!("Session '{}' updated", session_id));
    for key in [
        "document",
        "thoughts",
        "drop_saved_turns",
        "index_tool_output",
    ] {
        println!("  {key}: {}", v[key]);
    }
    Ok(())
}

pub fn delete(
    client: &ApiClient,
    bank_id: &str,
    session_id: &str,
    output_format: OutputFormat,
) -> Result<()> {
    let result = client.delete_session(bank_id, session_id)?;
    if output_format == OutputFormat::Pretty {
        ui::print_success(&format!("Session '{}' deleted", session_id));
        Ok(())
    } else {
        output::print_output(&result, output_format)
    }
}

#[cfg(test)]
mod tests {
    use super::{detail_lines, messages_of, turn_line, MessageArgs, SessionFlags};
    use serde_json::json;

    #[test]
    fn a_session_shows_its_request_files_and_notes_with_verdicts() {
        let s = json!({
            "message_count": 4, "check_count": 2, "note_count": 2, "credit_count": 1,
            "dismissed_count": 0, "saved_turns": 3, "unsaved_turns": 1, "checking": false,
            "request": "make K configurable",
            "files": [{"path": "a.py", "added": 3, "removed": 1}],
            "checks": {"note": 2},
            "notes": [
                {"seq": 1, "number": 7, "text": "K is 1024.", "trigger": "edit",
                 "handed_at": "2026-01-01T00:00:00Z",
                 "feedback": {"verdict": "used", "reason": "kept 1024"},
                 "source": {"document_id": "doc-1", "quote": "We set K to 1024."}},
                {"seq": 2, "number": 8, "text": "Run make test.", "trigger": "plan"}
            ]
        });
        let lines = detail_lines(&s, false);
        assert!(lines[0].starts_with("4 messages · 2 checks · 2 notes (1 used, 0 dismissed)"));
        assert!(lines.contains(&"request: make K configurable".to_string()));
        assert!(lines.contains(&"file: a.py +3 -1".to_string()));
        assert!(lines.contains(&"checks: note 2".to_string()));
        assert!(lines.contains(&"note #7 (edit): K is 1024. [used: kept 1024]".to_string()));
        assert!(lines.contains(&"  from doc-1: \"We set K to 1024.\"".to_string()));
        assert!(lines.contains(&"note #8 (plan): Run make test. [not delivered yet]".to_string()));
    }

    #[test]
    fn recent_checks_and_a_notes_moment_gate_and_steps_show() {
        let s = json!({
            "turns_since_save": 1, "save_every_turns": 3,
            "recent_checks": [
                {"at": "t1", "trigger": "edit", "moment": "a.py", "outcome": "silent", "gate": 0.12, "ms": 900},
                {"at": "t2", "trigger": "plan", "moment": "make K configurable", "outcome": "note", "note_number": 7}
            ],
            "notes": [{"seq": 1, "number": 7, "text": "K is 1024.", "trigger": "plan",
                       "moment": "make K configurable", "gate": 0.875,
                       "trace": {"steps": [{"kind": "search", "ms": 40, "detail": "K default: 3 memories"}]}}]
        });
        let lines = detail_lines(&s, false);
        assert!(lines.contains(&"next save: 1 of 3 turns".to_string()));
        assert!(lines.contains(&"check t1 (edit): a.py → silent · gate 0.12 · 900ms".to_string()));
        assert!(
            lines.contains(&"check t2 (plan): make K configurable → note · note #7".to_string())
        );
        assert!(lines.contains(&"  at: make K configurable · gate 0.88".to_string()));
        assert!(!lines.iter().any(|l| l.starts_with("  step")));
        let traced = detail_lines(&s, true);
        assert!(traced.contains(&"  step search (40ms): K default: 3 memories".to_string()));
    }

    #[test]
    fn a_turn_shows_its_seq_role_tool_calls_and_failures() {
        let user = turn_line(&json!({"seq": 1, "role": "user", "content": "hi"}));
        assert!(user.contains("#1") && user.contains("user:") && user.ends_with("hi"));
        let call = turn_line(
            &json!({"seq": 2, "role": "assistant", "content": "Looking.",
            "tool_calls": [{"id": "c", "type": "function",
                            "function": {"name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]}),
        );
        assert!(call.contains("Looking.") && call.contains("→ Bash {\"command\": \"ls\"}"));
        let failed =
            turn_line(&json!({"seq": 3, "role": "tool", "content": "boom", "is_error": true}));
        assert!(failed.contains("tool (failed): boom"));
    }

    #[test]
    fn only_the_flags_given_are_sent() {
        let none = SessionFlags {
            document: None,
            thoughts: None,
            drop_saved_turns: None,
            index_tool_output: None,
        };
        assert_eq!(none.json(), None);
        let some = SessionFlags {
            thoughts: Some(true),
            document: Some(false),
            ..none
        };
        assert_eq!(
            some.json(),
            Some(json!({"document": false, "thoughts": true}))
        );
    }

    #[test]
    fn one_message_from_the_flags_or_none_to_fetch_notes() {
        let args = |text: Option<&str>| MessageArgs {
            messages_file: None,
            id: Some("m1".into()),
            role: "user".into(),
            text: text.map(str::to_string),
            tool_call_id: None,
            turn_end: false,
        };
        assert_eq!(
            messages_of(&args(Some("hi"))).unwrap(),
            vec![json!({"id": "m1", "role": "user", "content": "hi"})]
        );
        assert!(messages_of(&args(None)).unwrap().is_empty());
    }
}
