//! Chat prompt templating.
//!
//! Kept deliberately simple: a role-per-line format that matches many GGUF
//! templates (`system\n...\nuser\n...\nassistant\n`), plus a ChatML variant for
//! models whose names hint at the `<|im_start|>` format.

use crate::ChatMessage;

/// Render chat messages into a single prompt string.
pub fn build_prompt(messages: &[ChatMessage], model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    let chatml = lower.contains("chatml") || lower.contains("im_start") || lower.contains("qwen");
    if chatml {
        render_chatml(messages)
    } else {
        render_plain(messages)
    }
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
    fn empty_messages_fall_back_to_assistant_prompt() {
        assert_eq!(build_prompt(&[], "generic"), "Assistant:");
        assert_eq!(
            build_prompt(&[], "chatml-model"),
            "<|im_start|>assistant\n"
        );
    }
}
