//! Suffix n-gram draft table: zero-cost proposal source for repetitive text
//! (code, logs, structured output). A match on the last `order` committed
//! tokens proposes the tokens that followed that suffix in the prompt/so far.
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct NgramTable {
    order: usize,
    map: HashMap<Vec<u32>, Vec<u32>>,
}

impl NgramTable {
    pub fn new(order: usize) -> Self {
        Self {
            order: order.max(1),
            map: HashMap::new(),
        }
    }

    /// Learn continuations from a token stream. Each suffix of `order` tokens
    /// maps to the tokens that followed it; longer learned runs win.
    pub fn build(tokens: &[u32], order: usize) -> Self {
        let mut table = Self::new(order);
        for i in order..tokens.len() {
            let key = tokens[i - order..i].to_vec();
            let next = tokens[i];
            let entry = table.map.entry(key).or_default();
            if !entry.contains(&next) {
                entry.push(next);
            }
        }
        table
    }

    /// Observe a newly committed token, so the table adapts during generation.
    pub fn observe(&mut self, prefix: &[u32], token: u32) {
        if prefix.len() >= self.order {
            let key = prefix[prefix.len() - self.order..].to_vec();
            let entry = self.map.entry(key).or_default();
            if !entry.contains(&token) {
                entry.push(token);
            }
        }
    }

    /// Propose up to `max` tokens following the current suffix. Returns an
    /// empty vector when there is no match (caller falls back to a draft model).
    pub fn propose(&self, prefix: &[u32], max: usize) -> Vec<u32> {
        if prefix.len() < self.order || max == 0 {
            return Vec::new();
        }
        let key = &prefix[prefix.len() - self.order..];
        self.map
            .get(key)
            .map(|v| v.iter().take(max).copied().collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_and_proposes_suffix() {
        let t = NgramTable::build(&[1, 2, 3, 4, 1, 2, 3, 9], 3);
        assert_eq!(t.propose(&[1, 2, 3], 4), vec![4, 9]);
        assert!(t.propose(&[7, 7, 7], 4).is_empty());
        assert_eq!(t.propose(&[1, 2, 3], 1), vec![4]);
    }

    #[test]
    fn observe_adds_new_continuation() {
        let mut t = NgramTable::build(&[1, 2, 3, 4, 1, 2, 5], 2);
        t.observe(&[1, 2], 9);
        assert_eq!(t.propose(&[1, 2], 4), vec![3, 5, 9]);
    }
}
