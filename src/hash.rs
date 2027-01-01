use std::hash::{BuildHasherDefault, Hasher};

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
