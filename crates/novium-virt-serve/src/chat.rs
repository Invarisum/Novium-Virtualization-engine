//! Chat prompt templating.
//!
//! Kept deliberately simple: a role-per-line format that matches many GGUF
//! templates (`system\n...\nuser\n...\nassistant\n`), plus a ChatML variant for
//! models whose names hint at the `<|im_start|>` format.

use serde_json::Value;

use crate::ChatMessage;

/// Render chat messages into a single prompt string.
pub fn build_prompt(messages: &[ChatMessage], model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    let chatml = lower.contains("chatml") || lower.contains("im_start") || lower.contains("qwen");
    if chatml {
        let mut out = render_chatml(messages);
        if lower.contains("qwen3") {
            // Qwen3 starts in "thinking" mode: after `<|im_start|>assistant` it
            // expects a `<think>` block. Supplying an empty one (the HuggingFace
            // `enable_thinking=False` template) makes the model answer directly
            // instead of emitting `<think>` as its first generated token, which
            // the sampler treats as a special token and silently stops on.
            out.push_str("<think>\n\n</think>\n\n");
        }
        out
    } else {
        render_plain(messages)
    }
}

/// Render chat messages into a prompt, appending a short instruction block that
/// describes the supplied tools (JSON tool definitions) when any are present.
///
/// `build_prompt` keeps its original signature; callers that accept tool calls
/// use this variant instead.
pub fn build_prompt_with_tools(
    messages: &[ChatMessage],
    model: &str,
    tools_json: Option<&Value>,
) -> String {
    let mut prompt = build_prompt(messages, model);
    if let Some(tools) = tools_json {
        let block = tools_instruction_block(tools);
        if !block.is_empty() {
            prompt.push('\n');
            prompt.push_str(&block);
        }
    }
    prompt
}

fn tools_instruction_block(tools: &Value) -> String {
    let items = match tools.as_array() {
        Some(items) if !items.is_empty() => items,
        _ => return String::new(),
    };

    let mut out = String::from("Available tools:\n");
    for tool in items {
        // Tool definitions are `{"type":"function","function":{...}}`; fall back to
        // the tool object itself for simpler/older shapes.
        let function = tool.get("function").unwrap_or(tool);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unnamed");
        let description = function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        if description.is_empty() {
            out.push_str(&format!("- {}\n", name));
        } else {
            out.push_str(&format!("- {}: {}\n", name, description));
        }
    }
    out.push_str(
        "When a tool is appropriate, respond with a JSON object containing the tool name and arguments.",
    );
    out
}

fn normalize_role(role: &str) -> &'static str {
    match role {
        "system" => "system",
        "user" | "human" => "user",
        "assistant" | "model" | "bot" | "ai" => "assistant",
        _ => "user",
    }
}

fn render_plain(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for message in messages {
        out.push_str(normalize_role(&message.role));
        out.push('\n');
        out.push_str(message.content.trim_end());
        out.push('\n');
    }
    if out.is_empty() {
        out.push_str("Assistant:");
    } else {
        out.push_str("assistant\n");
    }
    out
}

fn render_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for message in messages {
        out.push_str("<|im_start|>");
        out.push_str(normalize_role(&message.role));
        out.push('\n');
        out.push_str(message.content.trim());
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn plain_template_matches_role_per_line_format() {
        let messages = vec![msg("system", "You are helpful"), msg("user", "Hi")];
        assert_eq!(
            build_prompt(&messages, "llama-3"),
            "system\nYou are helpful\nuser\nHi\nassistant\n"
        );
    }

    #[test]
    fn aliases_are_normalized() {
        let messages = vec![msg("human", "Hello"), msg("bot", "Earlier reply")];
        assert_eq!(
            build_prompt(&messages, "generic"),
            "user\nHello\nassistant\nEarlier reply\nassistant\n"
        );
    }

    #[test]
    fn chatml_template_used_for_matching_model_names() {
        let messages = vec![msg("user", "Hello")];
        assert_eq!(
            build_prompt(&messages, "Qwen2.5-ChatML"),
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn qwen3_chatml_suppresses_thinking_by_default() {
        let messages = vec![msg("user", "Hello")];
        assert_eq!(
            build_prompt(&messages, "Qwen3-0.6B"),
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // Qwen2 / generic ChatML models are unchanged.
        assert_eq!(
            build_prompt(&messages, "Qwen2.5-ChatML"),
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn empty_messages_fall_back_to_assistant_prompt() {
        assert_eq!(build_prompt(&[], "generic"), "Assistant:");
        assert_eq!(build_prompt(&[], "chatml-model"), "<|im_start|>assistant\n");
    }

    #[test]
    fn tools_are_appended_as_an_instruction_block() {
        let messages = vec![msg("user", "What is the weather?")];
        let tools: Value = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Look up the weather","parameters":{}}}]"#,
        )
        .unwrap();

        let with_tools = build_prompt_with_tools(&messages, "generic", Some(&tools));
        assert!(with_tools.contains("Available tools:"));
        assert!(with_tools.contains("get_weather"));
        assert!(with_tools.contains("Look up the weather"));
        // The original prompt content is preserved before the tool block.
        assert!(with_tools.starts_with(&build_prompt(&messages, "generic")));

        let without = build_prompt_with_tools(&messages, "generic", None);
        assert_eq!(without, build_prompt(&messages, "generic"));
        assert!(!without.contains("Available tools:"));
    }
}
