//! Vertex buffer encoding and decoding

use crate::util::{as_bytes, as_mut_bytes, read_byte, write_byte, write_exact};

use std::io::{Read, Write};

use super::{DecodeError, VertexEncodingVersion};

const VERTEX_HEADER: u8 = 0xa0;

const VERTEX_BLOCK_SIZE_BYTES: usize = 8192;
const VERTEX_BLOCK_MAX_SIZE: usize = 256;
const BYTE_GROUP_SIZE: usize = 16;
const BYTE_GROUP_DECODE_LIMIT: usize = 24;
const TAIL_MAX_SIZE: usize = 32;

const BITS_V0: [u32; 4] = [0, 2, 4, 8];
const BITS_V1: [u32; 5] = [0, 1, 2, 4, 8];

fn get_vertex_block_size(vertex_size: usize) -> usize {
    // make sure the entire block fits into the scratch buffer
    let mut result = VERTEX_BLOCK_SIZE_BYTES / vertex_size;

    // align to byte group size; we encode each byte as a byte group
    // if vertex block is misaligned, it results in wasted bytes, so just truncate the block size
    result &= !(BYTE_GROUP_SIZE - 1);

    result.min(VERTEX_BLOCK_MAX_SIZE)
}

fn zigzag8(v: u8) -> u8 {
    ((v as i8) >> 7) as u8 ^ (v << 1)
}

fn unzigzag8(v: u8) -> u8 {
    (v & 1).wrapping_neg() ^ (v >> 1)
}

fn can_encode_zero(buffer: &[u8]) -> bool {
    !buffer.iter().any(|b| *b > 0)
}

fn encode_bytes_group_measure(buffer: &[u8], bits: u32) -> usize {
    assert!(bits <= 8);

    match bits {
        0 => {
            if can_encode_zero(&buffer[0..BYTE_GROUP_SIZE]) {
                0
            } else {
                usize::MAX
            }
        }
        8 => BYTE_GROUP_SIZE,
        _ => {
            let mut result = BYTE_GROUP_SIZE * bits as usize / 8;

            let sentinel = (1 << bits) - 1;

            result += &buffer[0..BYTE_GROUP_SIZE]
                .iter()
                .map(|b| (*b >= sentinel) as usize)
                .sum();

            result
        }
    }
}

fn encode_bytes_group<W: Write>(data: &mut W, buffer: &[u8], bits: u32) -> Option<usize> {
    assert!(bits <= 8);
    assert!(BYTE_GROUP_SIZE.is_multiple_of(8));

    match bits {
        0 => Some(0),
        8 => write_exact(data, &buffer[0..BYTE_GROUP_SIZE]),
        _ => {
            let byte_size = 8 / bits as usize;
            assert!(BYTE_GROUP_SIZE.is_multiple_of(byte_size));

            // fixed portion: bits bits for each value
            // variable portion: full byte for each out-of-range value (using 1...1 as sentinel)
            let sentinel = (1 << bits) - 1;

            let mut written = 0;

            for i in (0..BYTE_GROUP_SIZE).step_by(byte_size) {
                let mut byte = 0;

                for k in 0..byte_size {
                    let enc = if buffer[i + k] >= sentinel {
                        sentinel
                    } else {
                        buffer[i + k]
                    };

                    byte <<= bits;
                    byte |= enc;
                }

                // encode 1-bit groups in reverse bit order
                // this makes them faster to decode alongside other groups
                if bits == 1 {
                    byte = ((((byte as u64).wrapping_mul(0x80200802)) & 0x0884422110).wrapping_mul(0x0101010101) >> 32)
                        as u8;
                }

                written += write_byte(data, byte);
            }

            for b in buffer.iter().take(BYTE_GROUP_SIZE) {
                if *b >= sentinel {
                    written += write_byte(data, *b);
                }
            }

            Some(written)
        }
    }
}

fn encode_bytes(data: &mut [u8], buffer: &[u8], bits: &[u32; 4]) -> Option<usize> {
    assert!(buffer.len().is_multiple_of(BYTE_GROUP_SIZE));

    // round number of groups to 4 to get number of header bytes
    let header_size = (buffer.len() / BYTE_GROUP_SIZE).div_ceil(4);

    if data.len() < header_size {
        return None;
    }

    let (header, mut data) = data.split_at_mut(header_size);
    header.fill(0);

    let mut written = header_size;

    let mut last_bits = u32::MAX;

    for i in (0..buffer.len()).step_by(BYTE_GROUP_SIZE) {
        if data.len() < BYTE_GROUP_DECODE_LIMIT {
            return None;
        }

        let mut best_bitk = 3;
        let mut best_size = encode_bytes_group_measure(&buffer[i..], bits[best_bitk as usize]);

        for bitk in [0, 1, 2].into_iter() {
            let size = encode_bytes_group_measure(&buffer[i..], bits[bitk as usize]);

            // favor consistent bit selection across groups, but never replace literals
            if size < best_size
                || (size == best_size && bits[bitk as usize] == last_bits && bits[best_bitk as usize] != 8)
            {
                best_bitk = bitk;
                best_size = size;
            }
        }

        let header_offset = i / BYTE_GROUP_SIZE;
        header[header_offset / 4] |= best_bitk << ((header_offset % 4) * 2);

        let best_bits = bits[best_bitk as usize];
        let group_written = encode_bytes_group(&mut data, &buffer[i..], best_bits)?;

        assert_eq!(group_written, best_size);
        written += group_written;

        last_bits = best_bits;
    }

    Some(written)
}

fn encode_bytes_measure(buffer: &[u8], bits: &[u32; 4]) -> usize {
    assert!(buffer.len().is_multiple_of(BYTE_GROUP_SIZE));

    let mut result = 0;

    // round number of groups to 4 to get number of header bytes
    let header_size = (buffer.len() / BYTE_GROUP_SIZE).div_ceil(4);
    result += header_size;

    for i in (0..buffer.len()).step_by(BYTE_GROUP_SIZE) {
        let mut best_size = usize::MAX;

        for bitk in 0..4 {
            let size = encode_bytes_group_measure(&buffer[i..], bits[bitk as usize]);
            best_size = best_size.min(size);
        }

        result += best_size;
    }

    result
}

fn encode_vertex_block(
    data: &mut [u8],
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8; 256],
    version: u8,
) -> Option<usize> {
    assert!(vertex_count > 0 && vertex_count <= VERTEX_BLOCK_MAX_SIZE);
    assert!(vertex_size.is_multiple_of(4));

    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    // we sometimes encode elements we didn't fill when rounding to BYTE_GROUP_SIZE
    let mut buffer = [0u8; VERTEX_BLOCK_MAX_SIZE];
    assert!(VERTEX_BLOCK_MAX_SIZE.is_multiple_of(BYTE_GROUP_SIZE));

    let control_size = if version == 0 { 0 } else { vertex_size / 4 };
    if data.len() < control_size {
        return None;
    }

    let mut written_sum = control_size;

    let (control, mut data) = data.split_at_mut(control_size);
    control.fill(0);

    for (k, mut p) in last_vertex.iter().copied().enumerate().take(vertex_size) {
        let mut vertex_offset = k;

        for b in buffer.iter_mut().take(vertex_count) {
            *b = zigzag8(vertex_data[vertex_offset].wrapping_sub(p));

            p = vertex_data[vertex_offset];

            vertex_offset += vertex_size;
        }

        if version == 0xe {
            let mut best_ctrl = 3; // literal encoding
            let mut best_bytes = vertex_count;

            if can_encode_zero(&buffer[0..vertex_count]) {
                // zero encoding
                best_ctrl = 2;
                best_bytes = 0;
            } else {
                // pick shortest control entry
                for i in 0..2 {
                    let est_bytes =
                        encode_bytes_measure(&buffer[0..vertex_count_aligned], &BITS_V1[i..i + 4].try_into().unwrap()); // SAFETY: `i` is either 0 or 1, `BITS_V1.len()` is 5, so this always yields a 4-length slice

                    if est_bytes < best_bytes {
                        best_ctrl = i;
                        best_bytes = est_bytes;
                    }
                }
            }

            control[k / 4] |= (best_ctrl << ((k % 4) * 2)) as u8;

            if best_ctrl == 3 {
                // literal encoding
                if data.len() < vertex_count {
                    return None;
                }

                let written = data.write(&buffer[0..vertex_count]).unwrap();
                written_sum += written;
                data = &mut data[written..];
            } else if best_ctrl != 2 {
                if let Some(next) = encode_bytes(
                    data,
                    &buffer[0..vertex_count_aligned],
                    &BITS_V1[best_ctrl..best_ctrl + 4].try_into().unwrap(), // SAFETY: `best_ctrl` is either 0 or 1, `BITS_V1.len()` is 5, so this always yields a 4-length slice
                ) {
                    assert_eq!(best_bytes, next);
                    written_sum += next;
                    data = &mut data[next..];
                } else {
                    return None;
                }
            }
        } else {
            let written = encode_bytes(data, &buffer[0..vertex_count_aligned], &BITS_V0)?;
            data = &mut data[written..];
            written_sum += written;
        }
    }

    let offset = vertex_size * (vertex_count - 1);
    last_vertex[0..vertex_size].copy_from_slice(&vertex_data[offset..offset + vertex_size]);

    Some(written_sum)
}

fn decode_bytes_group<W>(data: &mut &[u8], buffer: &mut W, bits: u32)
where
    W: Write,
{
    let mut byte = 0;

    let read = |data: &mut &[u8], byte: &mut u8| {
        *byte = read_byte(data);
    };

    let mut next = |bits, data_var: &mut &[u8], byte: &mut u8| {
        let enc = *byte >> (8 - bits);
        *byte <<= bits;

        write_byte(
            buffer,
            if enc == (1 << bits) as u8 - 1 {
                read_byte(data_var)
            } else {
                enc
            },
        );
    };

    let mut buf = [0; BYTE_GROUP_SIZE];

    match bits {
        0 => {
            buffer.write_all(&[0; BYTE_GROUP_SIZE]).unwrap();
        }
        1 => {
            let data_var = &mut &data[2..];

            // 2 groups with 8 1-bit values in each byte (reversed from the order in other groups)
            for _ in 0..2 {
                read(data, &mut byte);
                byte =
                    (((byte as usize).wrapping_mul(0x80200802) & 0x0884422110).wrapping_mul(0x0101010101) >> 32) as u8;
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
                next(1, data_var, &mut byte);
            }

            *data = data_var;
        }
        2 => {
            let data_var = &mut &data[4..];

            // 4 groups with 4 2-bit values in each byte
            for _ in 0..4 {
                read(data, &mut byte);
                next(2, data_var, &mut byte);
                next(2, data_var, &mut byte);
                next(2, data_var, &mut byte);
                next(2, data_var, &mut byte);
            }

            *data = data_var;
        }
        4 => {
            let data_var = &mut &data[8..];

            // 8 groups with 2 4-bit values in each byte
            for _ in 0..8 {
                read(data, &mut byte);
                next(4, data_var, &mut byte);
                next(4, data_var, &mut byte);
            }

            *data = data_var;
        }
        8 => {
            data.read_exact(&mut buf).unwrap();
            buffer.write_all(&buf).unwrap();
        }
        _ => unreachable!("unexpected bit length"),
    }
}

fn decode_bytes(data: &mut &[u8], buffer: &mut [u8], bits: &[u32]) -> Result<(), DecodeError> {
    assert!(buffer.len().is_multiple_of(BYTE_GROUP_SIZE));

    // round number of groups to 4 to get number of header bytes
    let header_size = (buffer.len() / BYTE_GROUP_SIZE).div_ceil(4);

    if data.len() < header_size {
        return Err(DecodeError::UnexpectedEof);
    }

    let (header, after_header) = data.split_at(header_size);
    *data = after_header;

    for i in (0..buffer.len()).step_by(BYTE_GROUP_SIZE) {
        if data.len() < BYTE_GROUP_DECODE_LIMIT {
            return Err(DecodeError::UnexpectedEof);
        }

        let header_offset = i / BYTE_GROUP_SIZE;
        let bitsk = (header[header_offset / 4] >> ((header_offset % 4) * 2)) & 3;

        let mut b = &mut buffer[i..];
        decode_bytes_group(data, &mut b, bits[bitsk as usize]);
    }

    Ok(())
}

fn decode_deltas1(buffer: &[u8], transposed: &mut [u8], vertex_count: usize, vertex_size: usize, last_vertex: u8) {
    let mut vertex_offset = 0;

    let mut p = last_vertex;

    for byte in &buffer[0..vertex_count] {
        let v = unzigzag8(*byte).wrapping_add(p);

        transposed[vertex_offset] = v;
        p = v;

        vertex_offset += vertex_size;
    }
}

fn decode_vertex_block(
    data: &mut &[u8],
    vertex_data: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8; 256],
    version: u8,
) -> Result<(), DecodeError> {
    assert!((1..=VERTEX_BLOCK_MAX_SIZE).contains(&vertex_count));

    let mut buffer = [0; VERTEX_BLOCK_MAX_SIZE];
    let mut transposed = [0; VERTEX_BLOCK_SIZE_BYTES];

    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    let control_size = if version == 0 { 0 } else { vertex_size / 4 };
    if data.len() < control_size {
        return Err(DecodeError::UnexpectedEof);
    }

    let (control, after_control) = data.split_at(control_size);
    *data = after_control;

    for k in 0..vertex_size {
        let ctrl = if version == 0 {
            0
        } else {
            (control[k / 4] >> ((k % 4) * 2)) & 3
        } as usize;

        match ctrl {
            3 => {
                // literal encoding
                if data.len() < vertex_count {
                    return Err(DecodeError::UnexpectedEof);
                }

                data.read_exact(&mut buffer[0..vertex_count]).unwrap();
            }
            2 => {
                // zero encoding
                buffer[0..vertex_count].fill(0);
            }
            _ => {
                decode_bytes(
                    data,
                    &mut buffer[0..vertex_count_aligned],
                    if version == 0 {
                        &BITS_V0
                    } else {
                        &BITS_V1[ctrl..ctrl + 4]
                    },
                )?;
            }
        }

        decode_deltas1(&buffer, &mut transposed[k..], vertex_count, vertex_size, last_vertex[k]);
    }

    vertex_data[0..vertex_count * vertex_size].copy_from_slice(&transposed[0..vertex_count * vertex_size]);

    let offset = vertex_size * (vertex_count - 1);
    last_vertex[0..vertex_size].copy_from_slice(&transposed[offset..offset + vertex_size]);

    Ok(())
}

/// Encodes vertex data into an array of bytes that is generally smaller and compresses better compared to original.
///
/// Returns encoded data size on success, `None` on error; the only error condition is if buffer doesn't have enough space.
///
/// This function works for a single vertex stream; for multiple vertex streams, call [encode_vertex_buffer] for each stream.
///
/// Note that all bytes of each vertex are encoded verbatim, including padding which should be zero-initialized.
///
/// # Arguments
///
/// * `buffer`: must contain enough space for the encoded vertex buffer (use [encode_vertex_buffer_bound] to compute worst case size)
pub fn encode_vertex_buffer<Vertex>(
    buffer: &mut [u8],
    vertices: &[Vertex],
    version: VertexEncodingVersion,
) -> Option<usize> {
    let vertex_size = std::mem::size_of::<Vertex>();

    assert!(vertex_size > 0 && vertex_size <= 256);
    assert!(vertex_size.is_multiple_of(4));

    let vertex_data = as_bytes(vertices);

    let buffer_size = buffer.len();
    if buffer_size < 1 + vertex_size {
        return None;
    }

    let version: u8 = version.into();

    let mut data = buffer;
    let mut written_sum = write_byte(&mut data, VERTEX_HEADER | version);

    let mut first_vertex = [0; 256];
    if !vertices.is_empty() {
        first_vertex[0..vertex_size].copy_from_slice(&vertex_data[0..vertex_size]);
    }

    let mut last_vertex = [0; 256];
    last_vertex[0..vertex_size].copy_from_slice(&first_vertex[0..vertex_size]);

    let vertex_block_size = get_vertex_block_size(vertex_size);

    let mut vertex_offset = 0;

    while vertex_offset < vertices.len() {
        let block_size = if vertex_offset + vertex_block_size < vertices.len() {
            vertex_block_size
        } else {
            vertices.len() - vertex_offset
        };

        let written = encode_vertex_block(
            data,
            &vertex_data[vertex_offset * vertex_size..],
            block_size,
            vertex_size,
            &mut last_vertex,
            version,
        )?;

        data = &mut data[written..];
        written_sum += written;

        vertex_offset += block_size;
    }

    let tail_size = vertex_size.max(TAIL_MAX_SIZE);

    if data.len() < tail_size {
        return None;
    }

    // write first vertex to the end of the stream and pad it to 32 bytes; this is important to simplify bounds checks in decoder
    if vertex_size < TAIL_MAX_SIZE {
        let written = TAIL_MAX_SIZE - vertex_size;
        data[0..written].fill(0);

        data = &mut data[written..];
        written_sum += written;
    }

    written_sum += write_exact(&mut data, &first_vertex[0..vertex_size])?;

    assert!(written_sum >= tail_size);
    assert!(written_sum <= buffer_size);

    Some(written_sum)
}

/// Returns worst case size requirement for [encode_vertex_buffer].
pub fn encode_vertex_buffer_bound(vertex_count: usize, vertex_size: usize) -> usize {
    assert!(vertex_size > 0 && vertex_size <= 256);
    assert!(vertex_size.is_multiple_of(4));

    let vertex_block_size = get_vertex_block_size(vertex_size);
    let vertex_block_count = vertex_count.div_ceil(vertex_block_size);

    let vertex_block_control_size = vertex_size / 4;
    let vertex_block_header_size = (vertex_block_size / BYTE_GROUP_SIZE).div_ceil(4);
    let vertex_block_data_size = vertex_block_size;

    let tail_size = vertex_size.max(TAIL_MAX_SIZE);

    1 + vertex_block_count
        * vertex_size
        * (vertex_block_control_size + vertex_block_header_size + vertex_block_data_size)
        + tail_size
}

/// Decodes vertex data from an array of bytes generated by [encode_vertex_buffer].
///
/// Returns `Ok` if decoding was successful, and an error otherwise.
///
/// The decoder is safe to use for untrusted input, but it may produce garbage data.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the resulting vertex buffer (vertex_count * vertex_size bytes)
pub fn decode_vertex_buffer<Vertex>(destination: &mut [Vertex], mut buffer: &[u8]) -> Result<(), DecodeError> {
    let vertex_size = std::mem::size_of::<Vertex>();
    let vertex_count = destination.len();

    assert!((1..=256).contains(&vertex_size));
    assert!(vertex_size.is_multiple_of(4));

    let vertex_data = as_mut_bytes(destination);

    if buffer.len() < 1 + vertex_size {
        return Err(DecodeError::UnexpectedEof);
    }

    let mut data = &mut buffer;

    let data_header = read_byte(&mut data);

    if (data_header & 0xf0) != VERTEX_HEADER {
        return Err(DecodeError::InvalidHeader);
    }

    let version: u8 = VertexEncodingVersion::try_from(data_header & 0x0f)?.into();

    let mut last_vertex = [0; 256];
    last_vertex[0..vertex_size].copy_from_slice(&data[data.len() - vertex_size..]);

    let vertex_block_size = get_vertex_block_size(vertex_size);

    let mut vertex_offset = 0;

    while vertex_offset < vertex_count {
        let block_size = if vertex_offset + vertex_block_size < vertex_count {
            vertex_block_size
        } else {
            vertex_count - vertex_offset
        };

        decode_vertex_block(
            data,
            &mut vertex_data[vertex_offset * vertex_size..],
            block_size,
            vertex_size,
            &mut last_vertex,
            version,
        )?;

        vertex_offset += block_size;
    }

    let tail_size = vertex_size.max(TAIL_MAX_SIZE);

    if data.len() != tail_size {
        return Err(DecodeError::UnexpectedEof);
    }

    Ok(())
}

#[cfg(test)]
mod test {
    use rstest::rstest;

    use super::*;

    #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
    #[repr(C)]
    struct PackedVertexOct {
        p: [u16; 3],
        n: [i8; 2], // octahedron encoded normal, aliases .pw
        t: [u16; 2],
    }

    const VERTEX_BUFFER: [PackedVertexOct; 4] = [
        PackedVertexOct {
            p: [0, 0, 0],
            n: [0, 0],
            t: [0, 0],
        },
        PackedVertexOct {
            p: [300, 0, 0],
            n: [0, 0],
            t: [500, 0],
        },
        PackedVertexOct {
            p: [0, 300, 0],
            n: [0, 0],
            t: [0, 500],
        },
        PackedVertexOct {
            p: [300, 300, 0],
            n: [0, 0],
            t: [500, 500],
        },
    ];

    const VERTEX_DATA_V0: [u8; 85] = [
        0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x58, 0x57, 0x58, 0x01, 0x26, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x00, 0x00,
        0x00, 0x58, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x17, 0x18,
        0x17, 0x01, 0x26, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x00, 0x00, 0x00, 0x17, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn test_decode_vertex_v0() {
        let mut decoded = [PackedVertexOct::default(); VERTEX_BUFFER.len()];

        assert!(decode_vertex_buffer(&mut decoded, &VERTEX_DATA_V0).is_ok());
        assert_eq!(decoded, VERTEX_BUFFER);
    }

    fn encode_test_vertex() -> Vec<u8> {
        let mut buffer =
            vec![0; encode_vertex_buffer_bound(VERTEX_BUFFER.len(), std::mem::size_of::<PackedVertexOct>())];

        let written = encode_vertex_buffer(&mut buffer, &VERTEX_BUFFER, VertexEncodingVersion::default()).unwrap();
        buffer.truncate(written);

        buffer
    }

    #[test]
    fn test_encode_vertex_memory_safe() {
        let mut buffer = encode_test_vertex();

        // check that encode is memory-safe
        for i in 0..=buffer.len() {
            let result = encode_vertex_buffer(&mut buffer[0..i], &VERTEX_BUFFER, VertexEncodingVersion::default());

            if i == buffer.len() {
                assert_eq!(result, Some(buffer.len()));
            } else {
                assert_eq!(result, None);
            }
        }
    }

    #[test]
    fn test_decode_vertex_memory_safe() {
        let buffer = encode_test_vertex();

        // check that decode is memory-safe
        let mut decoded = vec![PackedVertexOct::default(); VERTEX_BUFFER.len()];

        for i in 0..=buffer.len() {
            let result = decode_vertex_buffer(&mut decoded, &buffer[0..i]);

            if i == buffer.len() {
                assert!(result.is_ok());
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn test_decode_vertex_reject_extra_bytes() {
        let mut buffer = encode_test_vertex();

        // check that decoder doesn't accept extra bytes after a valid stream
        buffer.push(0);

        let mut decoded = vec![PackedVertexOct::default(); VERTEX_BUFFER.len()];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_err());
    }

    #[test]
    fn test_decode_vertex_reject_malformed_headers() {
        let mut buffer = encode_test_vertex();

        // check that decoder doesn't accept malformed headers
        buffer[0] = 0;

        let mut decoded = vec![PackedVertexOct::default(); VERTEX_BUFFER.len()];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_err());
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    #[repr(C)]
    struct Vertex([u8; 4]);

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[cfg(feature = "experimental")]
    #[case::ve(VertexEncodingVersion::VE)]
    fn test_decode_vertex_bit_groups(#[case] version: VertexEncodingVersion) {
        let mut data = [Vertex::default(); 16];

        // this tests 0/2/4/8 bit groups in one stream
        for (i, v) in data.iter_mut().enumerate() {
            let i = i as u8;
            v.0 = [i * 0, i * 1, i * 2, i * 8];
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(data.len(), std::mem::size_of::<Vertex>())];

        let written = encode_vertex_buffer(&mut buffer, &data, version).unwrap();
        buffer.truncate(written);

        let mut decoded = [Vertex::default(); 16];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[cfg(feature = "experimental")]
    #[case::ve(VertexEncodingVersion::VE)]
    fn test_decode_vertex_bit_group_sentinels(#[case] version: VertexEncodingVersion) {
        let mut data = [Vertex::default(); 16];

        // this tests 0/2/4/8 bit groups and sentinels in one stream
        for (i, v) in data.iter_mut().enumerate() {
            let i = i as u8;

            if i == 7 || i == 13 {
                v.0 = [42; 4];
            } else {
                v.0 = [i * 0, i * 1, i * 2, i * 8];
            }
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(data.len(), std::mem::size_of::<Vertex>())];

        let written = encode_vertex_buffer(&mut buffer, &data, version).unwrap();
        buffer.truncate(written);

        let mut decoded = [Vertex::default(); 16];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[cfg(feature = "experimental")]
    #[case::ve(VertexEncodingVersion::VE)]
    fn test_decode_vertex_large(#[case] version: VertexEncodingVersion) {
        let mut data = [Vertex::default(); 128];

        // this tests 0/2/4/8 bit groups in one stream
        for (i, v) in data.iter_mut().enumerate() {
            let i = i as u8;
            v.0 = [i * 0, i * 1, i.wrapping_mul(2), i.wrapping_mul(8)];
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(data.len(), std::mem::size_of::<Vertex>())];

        let written = encode_vertex_buffer(&mut buffer, &data, version).unwrap();
        buffer.truncate(written);

        let mut decoded = [Vertex::default(); 128];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[cfg(feature = "experimental")]
    #[case::ve(VertexEncodingVersion::VE)]
    fn test_encode_vertex_empty(#[case] version: VertexEncodingVersion) {
        let mut buffer = vec![0; encode_vertex_buffer_bound(0, 16)];
        let size = encode_vertex_buffer::<PackedVertexOct>(&mut buffer, &[], version).unwrap();
        buffer.resize(size, 0);

        assert!(decode_vertex_buffer::<PackedVertexOct>(&mut [], &buffer).is_ok());
    }
}
