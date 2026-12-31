pub mod codec;

#[derive(Debug)]
pub enum DecodeError {
    ExtraBytes,
    UnexpectedEof,
}
