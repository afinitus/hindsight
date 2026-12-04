//! Session commands: live sessions streamed into a bank, and what Hindsight did in them.
//!
//! `session get` shows one session: its counts, the request and files the watcher reads, and every
//! note with what the agent said it did with it.

use anyhow::{Context, Result};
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

/// One session as lines: counts, the request, the files, then each note with its verdict.
pub(crate) fn detail_lines(s: &Value) -> Vec<String> {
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
    }
    out
}

pub fn get(
    client: &ApiClient,
    bank_id: &str,
    session_id: &str,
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
    for line in detail_lines(&v) {
        println!("  {line}");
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

pub struct SessionArgs {
    pub live: bool,
    pub retain: Option<String>,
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
    session: SessionArgs,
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
    if session.live || session.retain.is_some() {
        let mut opts = json!({});
        if session.live {
            opts["live"] = json!(true);
        }
        if let Some(r) = &session.retain {
            opts["retain"] = json!(r);
        }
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
    use super::{detail_lines, messages_of, MessageArgs};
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
        let lines = detail_lines(&s);
        assert!(lines[0].starts_with("4 messages · 2 checks · 2 notes (1 used, 0 dismissed)"));
        assert!(lines.contains(&"request: make K configurable".to_string()));
        assert!(lines.contains(&"file: a.py +3 -1".to_string()));
        assert!(lines.contains(&"checks: note 2".to_string()));
        assert!(lines.contains(&"note #7 (edit): K is 1024. [used: kept 1024]".to_string()));
        assert!(lines.contains(&"  from doc-1: \"We set K to 1024.\"".to_string()));
        assert!(lines.contains(&"note #8 (plan): Run make test. [not delivered yet]".to_string()));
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
