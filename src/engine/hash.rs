//! Deterministic key hashing used by the hash partitioner.

use std::hash::{Hash, Hasher};

/// FNV-1a 64-bit hasher. `DefaultHasher` is explicitly not stable across Rust
/// releases (and unrelated in Rattle), so shuffle partitioning uses its own.
pub(crate) struct FnvHasher {
    state: u64,
}

impl FnvHasher {
    fn new() -> FnvHasher {
        FnvHasher {
            state: 0xcbf2_9ce4_8422_2325,
        }
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.state ^= *byte as u64;
            self.state = self.state.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

pub(crate) fn hash_key<K: Hash>(key: &K) -> u64 {
    let mut hasher = FnvHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

/// Maps a key to a partition in `0..num_partitions` (Spark's HashPartitioner).
pub(crate) fn partition_for<K: Hash>(key: &K, num_partitions: usize) -> usize {
    let n = if num_partitions == 0 { 1 } else { num_partitions };
    (hash_key(key) % n as u64) as usize
}
