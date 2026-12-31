pub mod buffer;
pub mod generator;
pub mod sequence;

use crate::util::{read_byte, write_byte};

use buffer::INDEX_HEADER;
use sequence::SEQUENCE_HEADER;

use std::io::{Read, Write};

#[derive(Debug)]
pub enum DecodeError {
    InvalidHeader,
    UnsupportedVersion,
    ExtraBytes,
    UnexpectedEof,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexEncodingVersion {
    /// Decodable by all versions
    V0,
    /// Decodable by 0.14+
    #[default]
    V1,
}

impl From<IndexEncodingVersion> for u8 {
    fn from(value: IndexEncodingVersion) -> u8 {
        match value {
            IndexEncodingVersion::V0 => 0,
            IndexEncodingVersion::V1 => 1,
        }
    }
}

impl TryFrom<u8> for IndexEncodingVersion {
    type Error = DecodeError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::V0),
            1 => Ok(Self::V1),
            _ => Err(DecodeError::UnsupportedVersion),
        }
    }
}

/// Returns format version of the encoded index buffer/sequence, or an error if the buffer header is invalid.
///
/// Note that a successful result doesn't guarantee that the buffer will be decoded correctly if the input is malformed.
pub fn decode_index_version(buffer: &[u8]) -> Result<IndexEncodingVersion, DecodeError> {
    if buffer.is_empty() {
        return Err(DecodeError::UnexpectedEof);
    }

    let header = buffer[0];

    if (header & 0xf0) != INDEX_HEADER && (header & 0xf0) != SEQUENCE_HEADER {
        return Err(DecodeError::InvalidHeader);
    }

    IndexEncodingVersion::try_from(header & 0x0f)
}

fn encode_v_byte<W: Write>(data: &mut W, mut v: u32) {
    // encode 32-bit value in up to 5 7-bit groups
    loop {
        write_byte(data, ((v & 127) | (if v > 127 { 128 } else { 0 })) as u8);
        v >>= 7;

        if v == 0 {
            break;
        }
    }
}

fn decode_v_byte<R: Read>(data: &mut R) -> u32 {
    let lead = read_byte(data) as u32;

    // fast path: single byte
    if lead < 128 {
        return lead;
    }

    // slow path: up to 4 extra bytes
    // note that this loop always terminates, which is important for malformed data
    let mut result = lead & 127;
    let mut shift: u32 = 7;

    for _ in 0..4 {
        let group = read_byte(data) as u32;
        result |= (group & 127) << shift;
        shift += 7;

        if group < 128 {
            break;
        }
    }

    result
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_decode_index_version() {
        assert_eq!(decode_index_version(b"\xe0").unwrap(), IndexEncodingVersion::V0);
        assert_eq!(decode_index_version(b"\xd1").unwrap(), IndexEncodingVersion::V1);
        assert_eq!(decode_index_version(b"\xe1hello").unwrap(), IndexEncodingVersion::V1);

        assert!(matches!(decode_index_version(b""), Err(DecodeError::UnexpectedEof)));
        assert!(matches!(decode_index_version(b"\xa7"), Err(DecodeError::InvalidHeader)));
        assert!(matches!(decode_index_version(b"\xa1"), Err(DecodeError::InvalidHeader)));
        assert!(matches!(
            decode_index_version(b"\xe7"),
            Err(DecodeError::UnsupportedVersion)
        ));
    }
}
