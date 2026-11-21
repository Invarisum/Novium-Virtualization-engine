//! Reasoning / "thinking" block parsing.
//!
//! Many reasoning-tuned models emit their chain of thought inside a tag such
//! as `<think>...</think>` before the final answer. [`ReasoningParser`] splits
//! that output into its reasoning and answer halves so serving layers can
//! expose the reasoning separately (e.g. via `reasoning_content`).

/// Splits model output into reasoning and answer at a configurable tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningParser {
    tag: String,
}

impl ReasoningParser {
    /// Create a parser for `<tag>...</tag>`.
    ///
    /// The tag may be supplied with or without angle brackets: both
    /// `ReasoningParser::new("think")` and `ReasoningParser::new("<think>")`
    /// produce the same parser.
    pub fn new(tag: &str) -> Self {
        let tag = tag.trim();
        let tag = tag
            .strip_prefix('<')
            .and_then(|rest| rest.strip_suffix('>'))
            .unwrap_or(tag)
            .trim();
        Self {
            tag: if tag.is_empty() {
                "think".to_owned()
            } else {
                tag.to_owned()
            },
        }
    }

    /// Return the tag name without angle brackets.
    pub fn tag(&self) -> &str {
        &self.tag
    }

    /// Split `text` into `(reasoning, answer)`.
    ///
    /// * No opening tag → `("", text)`.
    /// * Closed tag → content between the tags (trimmed) and the text after
    ///   the closing tag (trimmed). Any text before the opening tag is kept as
    ///   part of the answer.
    /// * Unclosed tag → everything after the opening tag is reasoning and the
    ///   answer is empty.
    pub fn split(&self, text: &str) -> (String, String) {
        let open = format!("<{}>", self.tag);
        let close = format!("</{}>", self.tag);
        let lower = text.to_ascii_lowercase();
        let Some(rel_start) = lower.find(&open.to_ascii_lowercase()) else {
            return (String::new(), text.to_owned());
        };
        let content_start = rel_start + open.len();

        let reasoning = match lower[content_start..].find(&close.to_ascii_lowercase()) {
            Some(rel_end) => {
                let content_end = content_start + rel_end;
                let answer_start = content_end + close.len();
                let mut answer = String::new();
                let prefix = text[..rel_start].trim();
                if !prefix.is_empty() {
                    answer.push_str(prefix);
                }
                let suffix = text[answer_start..].trim();
                if !suffix.is_empty() {
                    if !answer.is_empty() {
                        answer.push('\n');
                    }
                    answer.push_str(suffix);
                }
                return (text[content_start..content_end].trim().to_owned(), answer);
            }
            None => text[content_start..].trim().to_owned(),
        };

        (reasoning, String::new())
    }

    /// Whether `text` contains a reasoning block for this parser's tag.
    pub fn contains(&self, text: &str) -> bool {
        text.to_ascii_lowercase()
            .contains(&format!("<{}>", self.tag))
    }
}

/// Remove `<think>...</think>` blocks (including their contents) and any
/// remaining angle-bracket markup from `text`, leaving the clean answer.
pub fn strip_tags(text: &str) -> String {
    let (_, answer) = ReasoningParser::new("think").split(text);
    strip_angle_brackets(
        if answer.is_empty() && ReasoningParser::new("think").contains(text) {
            ""
        } else {
            &answer
        },
    )
}

fn strip_angle_brackets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut inside = false;
    for ch in text.chars() {
        match ch {
            '<' => inside = true,
            '>' => inside = false,
            _ if !inside => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_think_block() {
        let parser = ReasoningParser::new("think");
        assert_eq!(
            parser.split("<think>Because reasons.</think>Here is the answer."),
            (
                "Because reasons.".to_owned(),
                "Here is the answer.".to_owned()
            )
        );
    }

    #[test]
    fn accepts_tag_with_brackets_and_custom_tag() {
        let parser = ReasoningParser::new("<reason>");
        assert_eq!(parser.tag(), "reason");
        assert_eq!(
            parser.split("<reason>why</reason>because"),
            ("why".to_owned(), "because".to_owned())
        );
    }

    #[test]
    fn no_tag_returns_empty_reasoning() {
        let parser = ReasoningParser::new("think");
        assert_eq!(
            parser.split("plain answer"),
            (String::new(), "plain answer".to_owned())
        );
    }

    #[test]
    fn unclosed_tag_is_all_reasoning() {
        let parser = ReasoningParser::new("think");
        assert_eq!(
            parser.split("<think>still thinking"),
            ("still thinking".to_owned(), String::new())
        );
    }

    #[test]
    fn strip_tags_removes_thinking_and_markup() {
        assert_eq!(
            strip_tags("<think>secret reasoning</think>The <b>answer</b>"),
            "The answer"
        );
    }
}
