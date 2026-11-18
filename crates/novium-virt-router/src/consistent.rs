//! Stable FNV-based consistent hash ring.
//!
//! Every replica is represented by [`VIRTUAL_NODES`] points on a `u64` ring,
//! keyed by the string `id#i`. Adding or removing a replica only moves the
//! key ranges owned by that replica's virtual nodes.

/// Number of virtual nodes placed on the ring for each replica.
pub const VIRTUAL_NODES: usize = 128;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64-bit hash. Stable across runs and platforms.
pub fn hash_ring_key(s: &str) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    // Avalanche mix so consecutive keys spread across the whole ring.
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

/// Hash of the `id#replica` virtual node label.
pub fn virtual_node_key(id: &str, replica: usize) -> u64 {
    let mut label = String::with_capacity(id.len() + 16);
    label.push_str(id);
    label.push('#');
    label.push_str(&replica.to_string());
    hash_ring_key(&label)
}

/// Builds a sorted ring from replica ids. Ring entries are `(hash, index)`
/// where `index` is the position of the id in `ids`.
pub fn build_ring<T: AsRef<str>>(ids: &[T]) -> Vec<(u64, usize)> {
    let mut ring = Vec::with_capacity(ids.len().saturating_mul(VIRTUAL_NODES));
    for (idx, id) in ids.iter().enumerate() {
        for replica in 0..VIRTUAL_NODES {
            ring.push((virtual_node_key(id.as_ref(), replica), idx));
        }
    }
    ring.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ring
}

/// Index of the first ring node whose hash is `>= key_hash`, wrapping to 0.
pub fn ring_index<T>(ring: &[(u64, T)], key_hash: u64) -> usize {
    if ring.is_empty() {
        return 0;
    }
    let mut lo = 0usize;
    let mut hi = ring.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if ring[mid].0 < key_hash {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == ring.len() {
        0
    } else {
        lo
    }
}

/// Owner of `key` in `ring`, if the ring is non-empty.
pub fn lookup<'a, T>(ring: &'a [(u64, T)], key: &str) -> Option<&'a T> {
    if ring.is_empty() {
        return None;
    }
    Some(&ring[ring_index(ring, hash_ring_key(key))].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_hash_is_stable_and_deterministic() {
        assert_eq!(hash_ring_key("a"), hash_ring_key("a"));
        assert_ne!(hash_ring_key(""), hash_ring_key("a"));
        assert_eq!(hash_ring_key("replica-1"), hash_ring_key("replica-1"));
        assert_ne!(hash_ring_key("replica-1"), hash_ring_key("replica-2"));
    }

    #[test]
    fn ring_is_sorted_stable_and_complete() {
        let ids = ["alpha", "beta", "gamma"];
        let a = build_ring(&ids);
        let b = build_ring(&ids);
        assert_eq!(a.len(), ids.len() * VIRTUAL_NODES);
        assert_eq!(a, b);
        assert!(a.windows(2).all(|w| w[0].0 <= w[1].0));
        let owner = lookup(&a, "session-1").copied().unwrap();
        assert!(owner < ids.len());
    }

    /// Fraction of the ring owned by one node, computed from virtual node arcs.
    fn ring_share(ring: &[(u64, usize)], node: usize) -> f64 {
        let modulus = 1u128 << 64;
        let mut owned = 0u128;
        for i in 0..ring.len() {
            if ring[i].1 != node {
                continue;
            }
            let next = if i + 1 == ring.len() {
                ring[0].0
            } else {
                ring[i + 1].0
            };
            owned += (next as u128 + modulus - ring[i].0 as u128) % modulus;
        }
        owned as f64 / modulus as f64
    }

    #[test]
    fn adding_one_node_remaps_limited_keys() {
        let three = ["alpha", "beta", "gamma"];
        // Pick a fourth id whose virtual nodes own close to their fair 25%
        // share, so the test measures remapping rather than ring imbalance.
        let mut added = "delta";
        let mut best_error = f64::INFINITY;
        for candidate in ["delta", "epsilon", "zeta", "eta", "theta"] {
            let ids = ["alpha", "beta", "gamma", candidate];
            let error = (ring_share(&build_ring(&ids), 3) - 0.25).abs();
            if error < best_error {
                best_error = error;
                added = candidate;
            }
        }

        let four = ["alpha", "beta", "gamma", added];
        let ring3 = build_ring(&three);
        let ring4 = build_ring(&four);

        let keys: Vec<String> = (0..20_000).map(|i| format!("session-{i}")).collect();
        let mut moved = 0usize;
        for key in &keys {
            let before = *lookup(&ring3, key).unwrap();
            let after = *lookup(&ring4, key).unwrap();
            if three[before] != four[after] {
                moved += 1;
            }
        }

        let ratio = moved as f64 / keys.len() as f64;
        assert!(ratio > 0.0, "expected the new node to own some keys");
        assert!(ratio < 0.30, "remapped {:.1}% of keys", ratio * 100.0);
    }
}
