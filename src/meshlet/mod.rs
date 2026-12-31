#[cfg(feature = "experimental")]
pub mod codec;
pub mod utils;

#[cfg(feature = "experimental")]
#[derive(Debug)]
pub enum DecodeError {
    ExtraBytes,
    UnexpectedEof,
}
