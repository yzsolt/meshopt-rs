use crate::INVALID_INDEX;

use std::hash::{BuildHasherDefault, Hash, Hasher};

#[derive(Default)]
pub struct NoopHasher {
    state: u32,
}

impl Hasher for NoopHasher {
    fn write(&mut self, bytes: &[u8]) {
        debug_assert_eq!(bytes.len(), 4);
        self.state = u32::from_ne_bytes(bytes.try_into().unwrap());
    }

    fn finish(&self) -> u64 {
        // `HashMap` picks the bucket using the low bits, and filters entries by the top 7 bits, so both have to be filled
        ((self.state as u64) << 32) | self.state as u64
    }
}

pub type BuildNoopHasher = BuildHasherDefault<NoopHasher>;

/// Returns the number of entries for a table used by [hash_lookup]
pub fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1;
    while buckets < count + count / 4 {
        buckets *= 2;
    }

    buckets
}

/// Looks up `key` in a hash table, and returns its entry, or the empty ([INVALID_INDEX]) one where it should be inserted
///
/// The table only contains indices, `key_at` returns the key that belongs to an index.
#[inline]
pub fn hash_lookup<'a, H, K>(table: &'a mut [u32], key: &K, key_at: impl Fn(u32) -> K) -> &'a mut u32
where
    H: Hasher + Default,
    K: Eq + Hash,
{
    debug_assert!(table.len().is_power_of_two());

    let mut hasher = H::default();
    key.hash(&mut hasher);

    let hashmod = table.len() - 1;
    let mut bucket = hasher.finish() as usize & hashmod;

    for probe in 0..table.len() {
        let item = table[bucket];

        if item == INVALID_INDEX || key_at(item) == *key {
            return &mut table[bucket];
        }

        // hash collision, quadratic probing
        bucket = (bucket + probe + 1) & hashmod;
    }

    unreachable!("hash table is full")
}
