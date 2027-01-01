pub mod codec;
pub mod utils;

#[derive(Debug)]
pub enum DecodeError {
    ExtraBytes,
    UnexpectedEof,
}
