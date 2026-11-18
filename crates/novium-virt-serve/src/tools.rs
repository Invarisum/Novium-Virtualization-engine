//! Tool/function-call helpers.
//!
//! Small, dependency-free utilities used by the HTTP layer to (a) describe the
//! tools available to a model in a compact prompt block and (b) recover tool
//! calls from free-form model output. Two common emission formats are
//! understood:
//!
//! * a bare JSON object such as `{"tool":"get_weather","arguments":{"city":"Paris"}}`
//!   (optionally wrapped in a JSON array or a ````json` fence), and
//! * an XML-ish block `<tool_call>get_weather:{"city":"Paris"}</tool_call>`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A single tool invocation recovered from model output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Stable identifier, e.g. `call_1`. Assigned by [`extract_tool_calls`].
    pub id: String,
    /// Name of the tool to invoke.
    pub name: String,
    /// JSON arguments passed to the tool (usually an object).
    pub arguments: Value,
}

/// Extract tool calls from an arbitrary model completion.
///
/// The parser is deliberately tolerant: it scans for balanced JSON objects
/// (ignoring braces inside strings) and recurses through arrays/wrappers, and
/// it also understands `<tool_call>name:{...}</tool_call>` blocks. Text that is
/// not a tool call is simply ignored.
pub fn extract_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    if text.trim().is_empty() {
        return calls;
    }

    // Case-insensitive search without altering byte offsets (all tags are ASCII).
    let lower = text.to_ascii_lowercase();
    let open_tag = "<tool_call>";
    let close_tag = "</tool_call>";
    let mut excluded: Vec<(usize, usize)> = Vec::new();

    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(open_tag) {
        let start = cursor + rel;
        let content_start = start + open_tag.len();
        let Some(rel_end) = lower[content_start..].find(close_tag) else {
            break;
        };
        let content_end = content_start + rel_end;
        let after = content_end + close_tag.len();
        excluded.push((start, after));

        let inner = text[content_start..content_end].trim();
        let before = calls.len();
        if let Ok(value) = serde_json::from_str::<Value>(inner) {
            collect_from_value(&value, &mut calls);
        }
        // Fall back to the `name:{...}` shorthand when the body was not itself
        // a JSON tool object.
        if calls.len() == before {
            if let Some((name, args)) = inner.split_once(':') {
                let name = name.trim();
                let raw_args = args.trim();
                let arguments = serde_json::from_str::<Value>(raw_args)
                    .ok()
                    .or_else(|| {
                        first_balanced_object(raw_args).and_then(|s| serde_json::from_str(s).ok())
                    })
                    .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                if !name.is_empty() {
                    calls.push(ToolCall {
                        id: String::new(),
                        name: name.to_owned(),
                        arguments,
                    });
                }
            }
        }
        cursor = after;
    }

    // Bare JSON calls. Skip regions already handled by the XML pass.
    for (start, end) in balanced_objects(text) {
        if excluded.iter().any(|(s, e)| start >= *s && start < *e) {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(&text[start..end]) {
            collect_from_value(&value, &mut calls);
        }
    }

    for (index, call) in calls.iter_mut().enumerate() {
        if call.id.is_empty() {
            call.id = format!("call_{}", index + 1);
        }
    }
    calls
}

/// Recursively collect tool objects from a parsed JSON value.
fn collect_from_value(value: &Value, out: &mut Vec<ToolCall>) {
    match value {
        Value::Object(map) => {
            let name = map
                .get("tool")
                .and_then(Value::as_str)
                .or_else(|| map.get("name").and_then(Value::as_str));
            if let Some(name) = name {
                if map.contains_key("arguments") {
                    out.push(ToolCall {
                        id: map
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        name: name.to_owned(),
                        arguments: map.get("arguments").cloned().unwrap_or(Value::Null),
                    });
                    return;
                }
            }
            for nested in map.values() {
                collect_from_value(nested, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_from_value(item, out);
            }
        }
        _ => {}
    }
}

/// Byte ranges of every balanced `{...}` object in `text` (strings respected).
fn balanced_objects(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(end) = matching_brace(bytes, i) {
                ranges.push((i, end + 1));
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    ranges
}

fn first_balanced_object(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let open = bytes.iter().position(|&b| b == b'{')?;
    let end = matching_brace(bytes, open)?;
    Some(&text[open..end + 1])
}

fn matching_brace(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    for i in open..bytes.len() {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Build a compact instruction block describing `tools` for inclusion in a
/// prompt. Accepts either a bare array of tool definitions or an object with a
/// `tools` array. Returns an empty string when there are no tools.
pub fn tool_prompt(tools: &Value) -> String {
    let items = tools
        .as_array()
        .or_else(|| tools.get("tools").and_then(Value::as_array));
    let items = match items {
        Some(items) if !items.is_empty() => items,
        _ => return String::new(),
    };

    let mut out =
        String::from("Available tools: call one with {\"tool\":\"name\",\"arguments\":{...}}.\n");
    for tool in items {
        // Standard shape is `{"type":"function","function":{...}}`; accept the
        // bare function object as well.
        let function = tool.get("function").unwrap_or(tool);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unnamed");
        let description = function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let mut line = format!("- {name}");
        if !description.is_empty() {
            line.push_str(": ");
            line.push_str(description);
        }
        if let Some(properties) = function
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        {
            let keys: Vec<&str> = properties.keys().map(String::as_str).collect();
            if !keys.is_empty() {
                line.push_str(&format!(" (args: {})", keys.join(", ")));
            }
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_bare_json_tool_call() {
        let calls = extract_tool_calls(
            r#"Sure. {"tool":"get_weather","arguments":{"city":"Paris","units":"c"}}"#,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
        assert_eq!(calls[0].id, "call_1");
    }

    #[test]
    fn extracts_multiple_and_nested_calls() {
        let text =
            r#"{"tool_calls":[{"tool":"a","arguments":{}},{"tool":"b","arguments":{"x":1}}]}"#;
        let calls = extract_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
        assert_eq!(calls[1].arguments["x"], 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[1].id, "call_2");
    }

    #[test]
    fn ignores_braces_inside_strings() {
        let text = r#"{"tool":"echo","arguments":{"text":"a } b { c"}}"#;
        let calls = extract_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["text"], "a } b { c");
    }

    #[test]
    fn extracts_xml_tool_call() {
        let calls = extract_tool_calls("<tool_call>search:{\"q\":\"novium\"}</tool_call>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].arguments["q"], "novium");
    }

    #[test]
    fn xml_and_json_calls_are_not_duplicated() {
        let text = "<tool_call>search:{\"q\":1}</tool_call> {\"tool\":\"other\",\"arguments\":{}}";
        let calls = extract_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[1].name, "other");
    }

    #[test]
    fn no_calls_returns_empty() {
        assert!(extract_tool_calls("just a normal answer").is_empty());
    }

    #[test]
    fn tool_prompt_is_compact_and_lists_arguments() {
        let tools = json!([
            {"type":"function","function":{
                "name":"get_weather","description":"Look up weather",
                "parameters":{"type":"object","properties":{"city":{"type":"string"}}}
            }}
        ]);
        let prompt = tool_prompt(&tools);
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("Look up weather"));
        assert!(prompt.contains("city"));
        assert!(prompt.contains("\"tool\""));
        assert!(tool_prompt(&json!([])).is_empty());
    }
}
