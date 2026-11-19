//! BPE tokenizer for text-to-token conversion (subword pre-tokenization semantics).
//!
//! The vocabulary, merge table, special tokens and byte-fallback table are all
//! derived from GGUF `tokenizer.ggml.*` metadata via [`TokenizerSpec`].
//! Implementation uses only the standard library.

use crate::model::gguf::TokenizerSpec;
use std::collections::{HashMap, HashSet};

pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
    pub bos_token: u32,
    pub eos_token: u32,

    /// token string -> token id
    token_to_id: HashMap<String, u32>,
    /// adjacent symbol pair -> merge rank (lower merges first)
    merge_ranks: HashMap<(String, String), u32>,
    /// ids of tokens treated as special (control) tokens
    special_ids: HashSet<u32>,
    /// map from raw UTF-8 byte value -> id of its `<0xXX>` fallback token
    byte_tokens: HashMap<u8, u32>,
    /// GPT-2 style byte ↔ unicode mapping used by qwen-style GGUF tokenizers.
    byte_map: HashMap<u8, char>,
    char_map: HashMap<char, u8>,
    byte_level: bool,
    add_bos: bool,
    add_eos: bool,
}

impl Tokenizer {
    /// Backward-compatible constructor: no merges, byte-level fallback.
    /// Keeps the legacy behaviour of always prepending BOS and appending EOS.
    pub fn new(vocab: Vec<String>, scores: Vec<f32>, bos_token: u32, eos_token: u32) -> Self {
        let token_to_id = build_token_to_id(&vocab);
        let special_ids = build_special_ids(&vocab, &token_to_id);
        let byte_tokens = build_byte_tokens(&vocab, &token_to_id);
        Self {
            vocab,
            scores,
            bos_token,
            eos_token,
            token_to_id,
            merge_ranks: HashMap::new(),
            special_ids,
            byte_tokens,
            byte_map: HashMap::new(),
            char_map: HashMap::new(),
            byte_level: false,
            add_bos: true,
            add_eos: true,
        }
    }

    /// Build a tokenizer from a GGUF tokenizer specification.
    pub fn from_spec(spec: &TokenizerSpec) -> anyhow::Result<Self> {
        if spec.tokens.is_empty() {
            anyhow::bail!("empty tokenizer vocabulary");
        }
        let token_to_id = build_token_to_id(&spec.tokens);
        let special_ids = build_special_ids(&spec.tokens, &token_to_id);
        let byte_tokens = build_byte_tokens(&spec.tokens, &token_to_id);

        let mut merge_ranks = HashMap::new();
        for (rank, merge) in spec.merges.iter().enumerate() {
            if let Some((left, right)) = merge.split_once(' ') {
                merge_ranks.insert((left.to_string(), right.to_string()), rank as u32);
            }
        }

        let mut scores = spec.scores.clone();
        scores.resize(spec.tokens.len(), 0.0);

        let (byte_map, char_map) = byte_unicode_tables();
        let byte_level = spec
            .tokens
            .iter()
            .any(|t| t.chars().any(|c| ('\u{0100}'..='\u{017f}').contains(&c)));

        Ok(Self {
            vocab: spec.tokens.clone(),
            scores,
            bos_token: spec.bos,
            eos_token: spec.eos,
            token_to_id,
            merge_ranks,
            special_ids,
            byte_tokens,
            byte_map,
            char_map,
            byte_level,
            add_bos: spec.add_bos,
            add_eos: spec.add_eos,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    // ---------------------------------------------------------------------
    // Encoding
    // ---------------------------------------------------------------------

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            out.push(self.bos_token);
        }
        self.encode_inner(text, &mut out);
        if self.add_eos {
            out.push(self.eos_token);
        }
        out
    }

    /// Split around special tokens, encoding the surrounding normal text.
    fn encode_inner(&self, text: &str, out: &mut Vec<u32>) {
        if let Some((start, end, id)) = self.find_special(text) {
            if start > 0 {
                self.encode_normal(&text[..start], out);
            }
            out.push(id);
            if end < text.len() {
                self.encode_inner(&text[end..], out);
            }
        } else {
            self.encode_normal(text, out);
        }
    }

    /// Locate the earliest (leftmost, then longest) special token in `text`.
    fn find_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (token, id) in self.special_tokens_iter() {
            let mut from = 0usize;
            while from <= text.len() {
                let rel = match text[from..].find(token.as_str()) {
                    Some(r) => r,
                    None => break,
                };
                let start = from + rel;
                let end = start + token.len();
                let better = match best {
                    None => true,
                    Some((bs, be, _)) => start < bs || (start == bs && end > be),
                };
                if better {
                    best = Some((start, end, id));
                }
                from = end;
            }
        }
        best
    }

    // Helper so we can iterate specials as (&String, u32).
    fn special_tokens_iter(&self) -> Vec<(&String, u32)> {
        self.vocab
            .iter()
            .enumerate()
            .filter(|(i, _)| self.special_ids.contains(&(*i as u32)))
            .map(|(i, s)| (s, i as u32))
            .collect()
    }

    fn encode_normal(&self, text: &str, out: &mut Vec<u32>) {
        if self.byte_level {
            let mapped: String = text
                .as_bytes()
                .iter()
                .map(|&b| self.byte_map.get(&b).copied().unwrap_or(b as char))
                .collect();
            self.encode_mapped(&mapped, out);
        } else {
            for piece in pre_tokenize(text) {
                self.encode_piece(&piece, out);
            }
        }
    }

    /// BPE over a byte-mapped string (one symbol per unicode char).
    fn encode_mapped(&self, mapped: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best_rank: Option<u32> = None;
            let mut best_idx = 0usize;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if best_rank.map_or(true, |r| rank < r) {
                        best_rank = Some(rank);
                        best_idx = i;
                    }
                }
            }
            match best_rank {
                Some(_) => {
                    let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
                    symbols[best_idx] = merged;
                    symbols.remove(best_idx + 1);
                }
                None => break,
            }
        }
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for ch in sym.chars() {
                    if let Some(&b) = self.char_map.get(&ch) {
                        if let Some(&id) = self.byte_tokens.get(&b) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Byte-fallback + greedy BPE for a single pre-tokenized piece.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        // Initial symbols: one per Unicode codepoint, falling back to the
        // `<0xXX>` token string for each raw byte of unrepresentable chars.
        let mut symbols: Vec<String> = Vec::new();
        for ch in piece.chars() {
            let s = ch.to_string();
            if self.token_to_id.contains_key(&s) {
                symbols.push(s);
            } else {
                for &b in s.as_bytes() {
                    match self.byte_tokens.get(&b) {
                        Some(&id) => symbols.push(self.vocab[id as usize].clone()),
                        None => symbols.push((b as char).to_string()),
                    }
                }
            }
        }

        // Greedy BPE: repeatedly merge the adjacent pair with the lowest rank.
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_rank: Option<u32> = None;
            let mut best_idx = 0usize;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if best_rank.map_or(true, |r| rank < r) {
                        best_rank = Some(rank);
                        best_idx = i;
                    }
                }
            }
            match best_rank {
                Some(_) => {
                    let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
                    symbols[best_idx] = merged;
                    symbols.remove(best_idx + 1);
                }
                None => break,
            }
        }

        // Map final symbols to ids (with a final byte-level safety net).
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for &b in sym.as_bytes() {
                    if let Some(&id) = self.byte_tokens.get(&b) {
                        out.push(id);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Decoding
    // ---------------------------------------------------------------------

    pub fn decode(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&self.tokens_to_bytes(tokens)).into_owned()
    }

    /// Incrementally decode only the text introduced by `tokens` compared to
    /// the previously emitted `prev` token sequence. Byte tokens that split a
    /// UTF-8 codepoint across the boundary are re-assembled correctly.
    pub fn decode_piece(&self, prev: &[u32], tokens: &[u32]) -> String {
        let mut common = 0usize;
        while common < prev.len() && common < tokens.len() && prev[common] == tokens[common] {
            common += 1;
        }

        let full = self.tokens_to_bytes(tokens);
        let prefix = self.tokens_to_bytes(&tokens[..common]);
        let mut start = prefix.len();

        // If the boundary cuts a multi-byte codepoint, back up to its leading
        // byte so the codepoint is emitted whole in this call.
        while start > 0 && start < full.len() && (full[start] & 0xC0) == 0x80 {
            start -= 1;
        }

        String::from_utf8_lossy(&full[start..]).into_owned()
    }

    fn tokens_to_bytes(&self, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &id in tokens {
            let piece = match self.vocab.get(id as usize) {
                Some(s) => s,
                None => continue,
            };
            if self.is_special(id) {
                continue;
            }
            if let Some(b) = parse_byte_token(piece) {
                bytes.push(b);
            } else if self.byte_level {
                for ch in piece.chars() {
                    if let Some(&b) = self.char_map.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            } else {
                bytes.extend_from_slice(piece.as_bytes());
            }
        }
        bytes
    }
}

// -------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------

/// GPT-2 / Qwen byte-to-unicode mapping (space → `Ġ`, newline → `Ċ`, …).
fn byte_unicode_tables() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(33..=126u8);
    bs.extend(161..=172u8);
    bs.extend(174..=255u8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_map = HashMap::with_capacity(256);
    let mut char_map = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        if let Some(ch) = char::from_u32(c) {
            byte_map.insert(b, ch);
            char_map.insert(ch, b);
        }
    }
    (byte_map, char_map)
}

fn build_token_to_id(vocab: &[String]) -> HashMap<String, u32> {
    let mut map = HashMap::with_capacity(vocab.len());
    for (i, token) in vocab.iter().enumerate() {
        map.entry(token.clone()).or_insert(i as u32);
    }
    map
}

fn build_special_ids(vocab: &[String], token_to_id: &HashMap<String, u32>) -> HashSet<u32> {
    let mut set = HashSet::new();
    for token in vocab {
        // Byte-fallback tokens are data, not control tokens.
        if parse_byte_token(token).is_some() {
            continue;
        }
        if token.starts_with('<') && token.ends_with('>') && token.len() > 2 {
            if let Some(&id) = token_to_id.get(token) {
                set.insert(id);
            }
        }
    }
    set
}

fn build_byte_tokens(vocab: &[String], token_to_id: &HashMap<String, u32>) -> HashMap<u8, u32> {
    let mut map = HashMap::new();
    for token in vocab {
        if let Some(b) = parse_byte_token(token) {
            if let Some(&id) = token_to_id.get(token) {
                map.entry(b).or_insert(id);
            }
        }
    }
    map
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && &b[..3] == b"<0x" && b[5] == b'>' {
        Some((hex_val(b[3])? << 4) | hex_val(b[4])?)
    } else {
        None
    }
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// Length (in chars) of a subword contraction starting at `chars[i]`.
fn contraction_len(chars: &[char], i: usize) -> Option<usize> {
    if chars.get(i) != Some(&'\'') {
        return None;
    }
    for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
        let sc: Vec<char> = suffix.chars().collect();
        if chars.len() >= i + 1 + sc.len() && chars[i + 1..i + 1 + sc.len()] == sc[..] {
            return Some(1 + sc.len());
        }
    }
    None
}

/// Subword BPE pre-tokenization implemented manually:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn pre_tokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        // Contractions: 's 't 're 've 'm 'll 'd
        if let Some(len) = contraction_len(&chars, i) {
            pieces.push(chars[i..i + len].iter().collect());
            i += len;
            continue;
        }

        // Optional leading space + letters.
        let letter_start = if chars[i] == ' ' && i + 1 < chars.len() && is_letter(chars[i + 1]) {
            i + 1
        } else if is_letter(chars[i]) {
            i
        } else {
            usize::MAX
        };
        if letter_start != usize::MAX {
            let mut j = letter_start;
            while j < chars.len() && is_letter(chars[j]) {
                j += 1;
            }
            pieces.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // Optional leading space + numbers.
        let number_start = if chars[i] == ' ' && i + 1 < chars.len() && is_number(chars[i + 1]) {
            i + 1
        } else if is_number(chars[i]) {
            i
        } else {
            usize::MAX
        };
        if number_start != usize::MAX {
            let mut j = number_start;
            while j < chars.len() && is_number(chars[j]) {
                j += 1;
            }
            pieces.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // Optional leading space + punctuation (non-space, non-letter, non-number).
        let punct_start = if chars[i] == ' ' && i + 1 < chars.len() {
            i + 1
        } else {
            i
        };
        if punct_start < chars.len()
            && !is_whitespace(chars[punct_start])
            && !is_letter(chars[punct_start])
            && !is_number(chars[punct_start])
        {
            let mut j = punct_start;
            while j < chars.len()
                && !is_whitespace(chars[j])
                && !is_letter(chars[j])
                && !is_number(chars[j])
            {
                j += 1;
            }
            pieces.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // Whitespace runs: \s+(?!\S) | \s+
        if is_whitespace(chars[i]) {
            let mut j = i;
            while j < chars.len() && is_whitespace(chars[j]) {
                j += 1;
            }
            if j < chars.len() && j - i > 1 {
                // Leave the final whitespace to attach to the next piece.
                pieces.push(chars[i..j - 1].iter().collect());
                i = j - 1;
            } else {
                pieces.push(chars[i..j].iter().collect());
                i = j;
            }
            continue;
        }

        // Fallback: single character.
        pieces.push(chars[i].to_string());
        i += 1;
    }

    pieces
}

fn is_whitespace(c: char) -> bool {
    c.is_whitespace()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn test_vocab() -> Vec<String> {
        sv(&[
            "<s>",
            "</s>",
            "<unk>",
            "<|im_start|>",
            "<|im_end|>", // 0..4
            "h",
            "e",
            "l",
            "o",
            "w",
            "r",
            "d",
            " ",
            "!", // 5..13
            "he",
            "hel",
            "hell",
            "hello", // 14..17
            "<0xE2>",
            "<0x82>",
            "<0xAC>", // 18..20
        ])
    }

    fn make_spec(add_bos: bool, add_eos: bool) -> TokenizerSpec {
        let tokens = test_vocab();
        TokenizerSpec {
            tokens,
            scores: vec![0.0; 21],
            merges: sv(&["h e", "he l", "hel l", "hell o"]),
            bos: 0,
            eos: 1,
            add_bos,
            add_eos,
        }
    }

    #[test]
    fn bpe_merges_hello() {
        let t = Tokenizer::from_spec(&make_spec(false, false)).unwrap();
        let ids = t.encode("hello");
        assert_eq!(ids, vec![t.token_id("hello").unwrap()]);
        assert_eq!(t.decode(&ids), "hello");
    }

    #[test]
    fn byte_fallback_roundtrip() {
        let t = Tokenizer::from_spec(&make_spec(false, false)).unwrap();
        let ids = t.encode("€");
        assert_eq!(
            ids,
            vec![
                t.token_id("<0xE2>").unwrap(),
                t.token_id("<0x82>").unwrap(),
                t.token_id("<0xAC>").unwrap(),
            ]
        );
        assert_eq!(t.decode(&ids), "€");
        assert!(!t.is_special(t.token_id("<0xE2>").unwrap()));
    }

    #[test]
    fn special_tokens_are_detected_and_skipped() {
        let t = Tokenizer::from_spec(&make_spec(false, false)).unwrap();
        let ids = t.encode("<|im_start|>hello<|im_end|>");
        assert_eq!(
            ids,
            vec![
                t.token_id("<|im_start|>").unwrap(),
                t.token_id("hello").unwrap(),
                t.token_id("<|im_end|>").unwrap(),
            ]
        );
        assert_eq!(t.decode(&ids), "hello");
        assert!(t.is_special(t.token_id("<|im_start|>").unwrap()));
        assert!(!t.is_special(t.token_id("hello").unwrap()));
    }

    #[test]
    fn encode_decode_roundtrip_with_spaces() {
        let t = Tokenizer::from_spec(&make_spec(false, false)).unwrap();
        let ids = t.encode("hello world");
        assert_eq!(t.decode(&ids), "hello world");
    }

    #[test]
    fn bos_eos_flags() {
        let t = Tokenizer::from_spec(&make_spec(true, true)).unwrap();
        let ids = t.encode("hello");
        assert_eq!(ids, vec![0, t.token_id("hello").unwrap(), 1]);
        assert_eq!(t.decode(&ids), "hello"); // specials skipped
    }

    #[test]
    fn decode_piece_trims_prefix() {
        let t = Tokenizer::from_spec(&make_spec(false, false)).unwrap();
        let all = t.encode("hello world");
        assert_eq!(t.decode_piece(&all[..1], &all), " world");
    }

    #[test]
    fn decode_piece_handles_split_byte_token() {
        let t = Tokenizer::from_spec(&make_spec(false, false)).unwrap();
        let all = t.encode("€");
        assert_eq!(t.decode_piece(&all[..1], &all), "€");
    }

    #[test]
    fn backward_compat_new_uses_byte_level_fallback() {
        let vocab = test_vocab();
        let t = Tokenizer::new(vocab.clone(), vec![0.0; vocab.len()], 0, 1);
        let ids = t.encode("hello");
        assert_eq!(ids, vec![0, 5, 6, 7, 7, 8, 1]);
        assert_eq!(t.decode(&ids), "hello");
        assert_eq!(t.vocab_size(), vocab.len());
    }
}
