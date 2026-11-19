//! Deterministic input mutation for the fuzz harness.
//!
//! Every value produced here is derived from a `u64` seed through a
//! xorshift64* generator, so the same `(seed, input, rounds)` triple always
//! yields the same buffer. No external RNG crate is needed.

/// Hard cap on any generated or mutated buffer. Keeps a hostile seed from
/// encoding an unbounded allocation.
pub const MAX_BUFFER_LEN: usize = 1 << 20; // 1 MiB

/// Deterministic xorshift64* generator plus the mutation primitives built on
/// top of it.
#[derive(Debug, Clone)]
pub struct MutationEngine {
    state: u64,
}

impl MutationEngine {
    /// Create an engine from `seed`. A zero seed is replaced with a fixed
    /// non-zero constant so the xorshift stream is never degenerate.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Advance the generator and return the next raw `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Next byte, taken from the high bits of the generator (better mixing
    /// than the low bits for xorshift).
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    /// Next index in `0..bound`; `bound` must be non-zero.
    fn next_index(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % bound as u64) as usize
    }

    /// Generate up to `len` pseudo-random bytes (clamped to [`MAX_BUFFER_LEN`]).
    pub fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let len = len.min(MAX_BUFFER_LEN);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_u8());
        }
        out
    }

    /// Generate up to `len` printable ASCII bytes (`0x20..=0x7e`).
    pub fn fill_ascii(&mut self, len: usize) -> Vec<u8> {
        const FIRST: u8 = 0x20;
        const SPAN: u8 = 0x5f; // 0x7e - 0x20 + 1
        let len = len.min(MAX_BUFFER_LEN);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(FIRST + (self.next_u8() % SPAN));
        }
        out
    }

    /// Apply `rounds` mutation passes to `input`, returning a fresh buffer.
    ///
    /// Each pass picks uniformly among: bit flip, byte splice, truncation and
    /// insertion. Empty buffers only get insertions so the loop always makes
    /// progress without underflowing.
    pub fn mutate_owned(&mut self, input: &[u8], rounds: usize) -> Vec<u8> {
        let mut buf = input.to_vec();
        if buf.len() > MAX_BUFFER_LEN {
            buf.truncate(MAX_BUFFER_LEN);
        }
        for _ in 0..rounds {
            if buf.is_empty() {
                self.insert_random(&mut buf);
                continue;
            }
            match self.next_u64() & 3 {
                0 => self.flip_bit(&mut buf),
                1 => self.splice_byte(&mut buf),
                2 => self.truncate(&mut buf),
                _ => self.insert_random(&mut buf),
            }
        }
        buf
    }

    fn flip_bit(&mut self, buf: &mut Vec<u8>) {
        let i = self.next_index(buf.len());
        let bit = (self.next_u64() % 8) as u8;
        buf[i] ^= 1u8 << bit;
    }

    fn splice_byte(&mut self, buf: &mut Vec<u8>) {
        let i = self.next_index(buf.len());
        let j = self.next_index(buf.len());
        buf.swap(i, j);
        if self.next_u64() & 1 == 0 {
            // Sometimes overwrite rather than swap, to introduce fresh bytes.
            buf[i] = self.next_u8();
        }
    }

    fn truncate(&mut self, buf: &mut Vec<u8>) {
        if buf.is_empty() {
            return;
        }
        let keep = self.next_index(buf.len() + 1);
        buf.truncate(keep);
    }

    fn insert_random(&mut self, buf: &mut Vec<u8>) {
        if buf.len() >= MAX_BUFFER_LEN {
            return;
        }
        let pos = self.next_index(buf.len() + 1);
        let count = (1 + (self.next_u64() % 4) as usize).min(MAX_BUFFER_LEN - buf.len());
        for _ in 0..count {
            buf.insert(pos, self.next_u8());
        }
    }
}

/// Generate `len` deterministic pseudo-random bytes from `seed`.
pub fn bytes(seed: u64, len: usize) -> Vec<u8> {
    MutationEngine::new(seed).fill_bytes(len)
}

/// Generate `len` deterministic printable-ASCII bytes from `seed`.
pub fn ascii(seed: u64, len: usize) -> Vec<u8> {
    MutationEngine::new(seed).fill_ascii(len)
}

/// Mutate `input` with `rounds` deterministic passes derived from `seed`.
pub fn mutate(input: &[u8], seed: u64, rounds: usize) -> Vec<u8> {
    MutationEngine::new(seed).mutate_owned(input, rounds)
}
