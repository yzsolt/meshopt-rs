//! Vertex buffer encoding and decoding

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd;

use crate::util::{as_bytes, as_mut_bytes, read_byte, write_byte, write_exact};

use std::io::Read;

use super::{DecodeError, VertexEncodingVersion};

const VERTEX_HEADER: u8 = 0xa0;

const VERTEX_BLOCK_SIZE_BYTES: usize = 8192;
const VERTEX_BLOCK_MAX_SIZE: usize = 256;
const BYTE_GROUP_SIZE: usize = 16;
const BYTE_GROUP_DECODE_LIMIT: usize = 24;
const TAIL_MIN_SIZE_V0: usize = 32;
const TAIL_MIN_SIZE_V1: usize = 24;

const BITS_V0: [u32; 4] = [0, 2, 4, 8];
const BITS_V1: [u32; 5] = [0, 1, 2, 4, 8];

const ENCODE_DEFAULT_LEVEL: u32 = 2;

fn get_vertex_block_size(vertex_size: usize) -> usize {
    // make sure the entire block fits into the scratch buffer and is aligned to byte group size
    // note: the block size is implicitly part of the format, so we can't change it without breaking compatibility
    let result = (VERTEX_BLOCK_SIZE_BYTES / vertex_size) & !(BYTE_GROUP_SIZE - 1);

    result.min(VERTEX_BLOCK_MAX_SIZE)
}

fn rotate(v: u32, r: u32) -> u32 {
    v.rotate_left(r)
}

macro_rules! zigzag {
    ($type:ty, $val:expr) => {
        ($val >> (<$type>::BITS - 1)).wrapping_neg() ^ ($val << 1)
    };
}

macro_rules! unzigzag {
    ($type:ty, $val:expr) => {
        ($val & 1).wrapping_neg() as $type ^ ($val >> 1)
    };
}

fn encode_bytes_group_zero(buffer: &[u8]) -> bool {
    const SIZE: usize = std::mem::size_of::<u64>();
    const { assert!(BYTE_GROUP_SIZE == SIZE * 2) };

    let v = [
        u64::from_ne_bytes(buffer[0..SIZE].try_into().unwrap()),
        u64::from_ne_bytes(buffer[SIZE..SIZE * 2].try_into().unwrap()),
    ];

    (v[0] | v[1]) == 0
}

fn encode_bytes_group_measure(buffer: &[u8], bits: u32) -> usize {
    assert!(bits <= 8);

    match bits {
        0 => {
            if encode_bytes_group_zero(buffer) {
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

fn encode_bytes_group(data: &mut [u8], buffer: &[u8], bits: u32) -> usize {
    assert!(bits <= 8);
    assert!(BYTE_GROUP_SIZE.is_multiple_of(8));

    match bits {
        0 => 0,
        8 => {
            data[0..BYTE_GROUP_SIZE].copy_from_slice(&buffer[0..BYTE_GROUP_SIZE]);
            BYTE_GROUP_SIZE
        }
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

                data[written] = byte;
                written += 1;
            }

            for v in buffer.iter().copied().take(BYTE_GROUP_SIZE) {
                // branchless append of out-of-range values
                data[written] = v;
                written += (v >= sentinel) as usize;
            }

            written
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
        let group_written = encode_bytes_group(data, &buffer[i..], best_bits);

        assert_eq!(group_written, best_size);
        data = &mut data[group_written..];
        written += group_written;

        last_bits = best_bits;
    }

    Some(written)
}

macro_rules! impl_encode_deltas1 {
    ($name:ident, $type:ty) => {
        #[allow(clippy::reversed_empty_ranges)] // `1..SIZE` is intentionally empty for `u8`
        fn $name<const XOR: bool>(
            buffer: &mut [u8],
            vertex_data: &[u8],
            vertex_count: usize,
            vertex_size: usize,
            last_vertex: &[u8; 256],
            k: usize,
            rot: u32,
        ) {
            const SIZE: usize = std::mem::size_of::<$type>();

            let k0 = k & !(SIZE - 1);
            let ks = (k & (SIZE - 1)) * 8;

            let mut p = <$type>::from(last_vertex[k0]);
            for j in 1..SIZE {
                p |= ((last_vertex[k0 + j] as usize) << (j * 8)) as $type;
            }

            let vertices = vertex_data[k0..].chunks(vertex_size);

            for (b, vertex) in buffer[0..vertex_count].iter_mut().zip(vertices) {
                let mut v = <$type>::from(vertex[0]);
                for j in 1..SIZE {
                    v |= ((vertex[j] as usize) << (j * 8)) as $type;
                }

                let d = if XOR {
                    rotate((v ^ p) as u32, rot) as $type
                } else {
                    zigzag!($type, v.wrapping_sub(p))
                };

                *b = (d >> ks) as u8;
                p = v;
            }
        }
    };
}

impl_encode_deltas1!(encode_deltas1_u8, u8);
impl_encode_deltas1!(encode_deltas1_u16, u16);
impl_encode_deltas1!(encode_deltas1_u32, u32);

fn encode_deltas(
    buffer: &mut [u8],
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &[u8; 256],
    k: usize,
    channel: u8,
) {
    match channel & 3 {
        0 => encode_deltas1_u8::<false>(buffer, vertex_data, vertex_count, vertex_size, last_vertex, k, 0),
        1 => encode_deltas1_u16::<false>(buffer, vertex_data, vertex_count, vertex_size, last_vertex, k, 0),
        2 => encode_deltas1_u32::<true>(
            buffer,
            vertex_data,
            vertex_count,
            vertex_size,
            last_vertex,
            k,
            (channel >> 4) as u32,
        ),
        _ => unreachable!("unsupported channel encoding"),
    }
}

fn estimate_bits(v: u8) -> usize {
    match v {
        0 => 0,
        1..=3 => 2,
        4..=15 => 4,
        _ => 8,
    }
}

fn estimate_rotate(vertex_data: &[u8], vertex_count: usize, vertex_size: usize, k: usize, group_size: usize) -> u8 {
    let mut sizes = [0usize; 8];

    let read_vertex = |i: usize| {
        let offset = i * vertex_size + k;
        u32::from_le_bytes(vertex_data[offset..offset + 4].try_into().unwrap())
    };

    let mut last = read_vertex(0);

    for i in (0..vertex_count).step_by(group_size) {
        let mut bitg = 0u32;

        // calculate bit consistency mask for the group
        for j in i..(i + group_size).min(vertex_count) {
            let v = read_vertex(j);
            let d = v ^ last;

            bitg |= d;
            last = v;
        }

        for (j, size) in sizes.iter_mut().enumerate() {
            let bitr = rotate(bitg, j as u32);

            *size += bitr.to_le_bytes().into_iter().map(estimate_bits).sum::<usize>();
        }
    }

    let mut best_rot = 0;
    for rot in 1..8 {
        best_rot = if sizes[rot as usize] < sizes[best_rot as usize] {
            rot
        } else {
            best_rot
        };
    }

    best_rot
}

#[allow(clippy::too_many_arguments)]
fn estimate_channel(
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    k: usize,
    vertex_block_size: usize,
    block_skip: usize,
    max_channel: u8,
    xor_rot: u8,
) -> u8 {
    let mut block = [0u8; VERTEX_BLOCK_MAX_SIZE];
    assert!(vertex_block_size <= VERTEX_BLOCK_MAX_SIZE);

    let mut last_vertex = [0u8; 256];

    let mut sizes = [0usize; 3];
    assert!(max_channel <= 3);

    for i in (0..vertex_count).step_by(vertex_block_size * block_skip) {
        let block_size = if i + vertex_block_size < vertex_count {
            vertex_block_size
        } else {
            vertex_count - i
        };
        let block_size_aligned = (block_size + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

        let last_offset = i.saturating_sub(1) * vertex_size;
        last_vertex[0..vertex_size].copy_from_slice(&vertex_data[last_offset..last_offset + vertex_size]);

        // we sometimes encode elements we didn't fill when rounding to `BYTE_GROUP_SIZE`
        block[block_size..block_size_aligned].fill(0);

        for channel in 0..max_channel {
            for j in 0..4 {
                encode_deltas(
                    &mut block,
                    &vertex_data[i * vertex_size..],
                    block_size,
                    vertex_size,
                    &last_vertex,
                    k + j,
                    channel | (xor_rot << 4),
                );

                for ig in (0..block_size).step_by(BYTE_GROUP_SIZE) {
                    // to maximize encoding performance we only evaluate 1/2/4/8 bit groups
                    let size1 = encode_bytes_group_measure(&block[ig..], 1);
                    let size2 = encode_bytes_group_measure(&block[ig..], 2);
                    let size4 = encode_bytes_group_measure(&block[ig..], 4);
                    let size8 = encode_bytes_group_measure(&block[ig..], 8);

                    let best_size = size1.min(size2).min(size4).min(size8);

                    sizes[channel as usize] += best_size;
                }
            }
        }
    }

    let mut best_channel = 0;
    for channel in 1..max_channel {
        best_channel = if sizes[channel as usize] < sizes[best_channel as usize] {
            channel
        } else {
            best_channel
        };
    }

    if best_channel == 2 {
        best_channel | (xor_rot << 4)
    } else {
        best_channel
    }
}

fn estimate_control_zero(buffer: &[u8], vertex_count_aligned: usize) -> bool {
    for i in (0..vertex_count_aligned).step_by(BYTE_GROUP_SIZE) {
        if !encode_bytes_group_zero(&buffer[i..]) {
            return false;
        }
    }

    true
}

fn estimate_control(buffer: &[u8], vertex_count: usize, vertex_count_aligned: usize, level: u32) -> usize {
    if estimate_control_zero(buffer, vertex_count_aligned) {
        return 2; // zero encoding
    }

    if level == 0 {
        return 1; // 1248 encoding in level 0 for encoding speed
    }

    // round number of groups to 4 to get number of header bytes
    let header_size = (vertex_count_aligned / BYTE_GROUP_SIZE).div_ceil(4);

    let mut est_bytes0 = header_size;
    let mut est_bytes1 = header_size;

    for i in (0..vertex_count_aligned).step_by(BYTE_GROUP_SIZE) {
        // assumes `BITS_V1` = [0, 1, 2, 4, 8] for performance
        let size0 = encode_bytes_group_measure(&buffer[i..], 0);
        let size1 = encode_bytes_group_measure(&buffer[i..], 1);
        let size2 = encode_bytes_group_measure(&buffer[i..], 2);
        let size4 = encode_bytes_group_measure(&buffer[i..], 4);
        let size8 = encode_bytes_group_measure(&buffer[i..], 8);

        // both control modes have access to 1/2/4 bit encoding
        let size12 = size1.min(size2);
        let size124 = size12.min(size4);

        // each control mode has access to 0/8 bit encoding respectively
        est_bytes0 += size124.min(size0);
        est_bytes1 += size124.min(size8);
    }

    // pick shortest control entry but prefer literal encoding
    if est_bytes0 < vertex_count || est_bytes1 < vertex_count {
        if est_bytes0 < est_bytes1 { 0 } else { 1 }
    } else {
        3 // literal encoding
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_vertex_block(
    data: &mut [u8],
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8; 256],
    channels: &[u8],
    version: u8,
    level: u32,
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

    for k in 0..vertex_size {
        encode_deltas(
            &mut buffer,
            vertex_data,
            vertex_count,
            vertex_size,
            last_vertex,
            k,
            if version == 0 { 0 } else { channels[k / 4] },
        );

        let mut ctrl = 0;

        if version != 0 {
            ctrl = estimate_control(&buffer, vertex_count, vertex_count_aligned, level);
            assert!(ctrl < 4);
            control[k / 4] |= (ctrl << ((k % 4) * 2)) as u8;
        }

        if ctrl == 3 {
            // literal encoding
            if data.len() < vertex_count {
                return None;
            }

            // note: writing to a slice also advances it
            written_sum += write_exact(&mut data, &buffer[0..vertex_count])?;
        } else if ctrl != 2 {
            // non-zero encoding
            let bits = if version == 0 {
                &BITS_V0
            } else {
                BITS_V1[ctrl..ctrl + 4].try_into().unwrap() // SAFETY: `ctrl` is either 0 or 1, `BITS_V1.len()` is 5, so this always yields a 4-length slice
            };

            let written = encode_bytes(data, &buffer[0..vertex_count_aligned], bits)?;
            data = &mut data[written..];
            written_sum += written;
        }
    }

    let offset = vertex_size * (vertex_count - 1);
    last_vertex[0..vertex_size].copy_from_slice(&vertex_data[offset..offset + vertex_size]);

    Some(written_sum)
}

/// Decodes values for 1, 2 and 4 bits, and returns the number of bytes used
fn decode_bytes_group_bits<const BITS: u32>(
    data: &[u8; BYTE_GROUP_DECODE_LIMIT],
    buffer: &mut [u8; BYTE_GROUP_SIZE],
) -> usize {
    let sentinel = ((1u32 << BITS) - 1) as u8;

    // fixed size values are followed by a byte for each sentinel; BYTE_GROUP_DECODE_LIMIT covers the worst case
    let mut data_var = BITS as usize * 2;

    for (i, values) in buffer.chunks_exact_mut(8 / BITS as usize).enumerate() {
        let mut byte = data[i];

        // 1-bit values are reversed from the order in other groups
        if BITS == 1 {
            byte = byte.reverse_bits();
        }

        for v in values {
            let enc = byte >> (8 - BITS);
            byte <<= BITS;

            // note: this is branchless, as sentinels are hard to predict
            let encv = data[data_var];
            *v = if enc == sentinel { encv } else { enc };
            data_var += (enc == sentinel) as usize;
        }
    }

    data_var
}

fn decode_bytes_group(data: &[u8; BYTE_GROUP_DECODE_LIMIT], buffer: &mut [u8; BYTE_GROUP_SIZE], bits: u32) -> usize {
    match bits {
        0 => {
            buffer.fill(0);
            0
        }
        1 => decode_bytes_group_bits::<1>(data, buffer),
        2 => decode_bytes_group_bits::<2>(data, buffer),
        4 => decode_bytes_group_bits::<4>(data, buffer),
        8 => {
            buffer.copy_from_slice(&data[..BYTE_GROUP_SIZE]);
            BYTE_GROUP_SIZE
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

    for (i, group) in buffer.as_chunks_mut::<BYTE_GROUP_SIZE>().0.iter_mut().enumerate() {
        let Some(group_data) = data.first_chunk::<BYTE_GROUP_DECODE_LIMIT>() else {
            return Err(DecodeError::UnexpectedEof);
        };

        let bitsk = (header[i / 4] >> ((i % 4) * 2)) & 3;

        let size = decode_bytes_group(group_data, group, bits[bitsk as usize]);
        *data = &data[size..];
    }

    Ok(())
}

macro_rules! impl_decode_deltas1 {
    ($name:ident, $type:ty) => {
        #[allow(clippy::reversed_empty_ranges)] // `1..SIZE` is intentionally empty for `u8`
        fn $name<const XOR: bool>(
            mut buffer: &[u8],
            transposed: &mut [u8],
            vertex_count: usize,
            vertex_size: usize,
            mut last_vertex: &[u8],
            rot: u32,
        ) {
            const SIZE: usize = std::mem::size_of::<$type>();

            let buffer = &mut buffer;
            let last_vertex = &mut last_vertex;

            for k in (0..4).step_by(SIZE) {
                let mut p = <$type>::from(last_vertex[0]);
                for j in 1..SIZE {
                    p |= ((last_vertex[j] as usize) << (8 * j)) as $type;
                }

                let planes: [&[u8]; SIZE] = std::array::from_fn(|j| &buffer[vertex_count * j..][..vertex_count]);

                for (i, t) in transposed[k..]
                    .chunks_mut(vertex_size)
                    .take(vertex_count)
                    .enumerate()
                {
                    let mut v = <$type>::from(planes[0][i]);
                    for j in 1..SIZE {
                        v |= ((planes[j][i] as usize) << (8 * j)) as $type;
                    }

                    v = if XOR {
                        rotate(v as u32, rot) as $type ^ p
                    } else {
                        unzigzag!($type, v).wrapping_add(p)
                    };

                    t[..SIZE].copy_from_slice(&v.to_le_bytes());

                    p = v;
                }

                *buffer = &buffer[vertex_count * SIZE..];
                *last_vertex = &last_vertex[SIZE..];
            }
        }
    };
}

impl_decode_deltas1!(decode_deltas1_u8, u8);
impl_decode_deltas1!(decode_deltas1_u16, u16);
impl_decode_deltas1!(decode_deltas1_u32, u32);

#[allow(clippy::too_many_arguments)]
fn decode_vertex_block(
    data: &mut &[u8],
    vertex_data: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8; 256],
    channels: &[u8],
    version: u8,
    transposed: &mut [u8; VERTEX_BLOCK_SIZE_BYTES],
) -> Result<(), DecodeError> {
    assert!((1..=VERTEX_BLOCK_MAX_SIZE).contains(&vertex_count));

    let mut buffer = [0; VERTEX_BLOCK_MAX_SIZE * 4];

    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    let control_size = if version == 0 { 0 } else { vertex_size / 4 };
    if data.len() < control_size {
        return Err(DecodeError::UnexpectedEof);
    }

    let (control, after_control) = data.split_at(control_size);
    *data = after_control;

    for k in (0..vertex_size).step_by(4) {
        let ctrl_byte = if version == 0 { 0 } else { control[k / 4] };

        for j in 0..4 {
            let ctrl = ((ctrl_byte >> (j * 2)) & 3) as usize;
            let buf_start = j * vertex_count;

            match ctrl {
                3 => {
                    // literal encoding
                    if data.len() < vertex_count {
                        return Err(DecodeError::UnexpectedEof);
                    }

                    data.read_exact(&mut buffer[buf_start..buf_start + vertex_count])
                        .unwrap();
                }
                2 => {
                    // zero encoding
                    buffer[buf_start..buf_start + vertex_count].fill(0);
                }
                _ => {
                    decode_bytes(
                        data,
                        &mut buffer[buf_start..buf_start + vertex_count_aligned],
                        if version == 0 {
                            &BITS_V0
                        } else {
                            &BITS_V1[ctrl..ctrl + 4]
                        },
                    )?;
                }
            }
        }

        let channel = if version == 0 { 0 } else { channels[k / 4] };

        match channel & 3 {
            0 => decode_deltas1_u8::<false>(
                &buffer,
                &mut transposed[k..],
                vertex_count,
                vertex_size,
                &last_vertex[k..],
                0,
            ),
            1 => decode_deltas1_u16::<false>(
                &buffer,
                &mut transposed[k..],
                vertex_count,
                vertex_size,
                &last_vertex[k..],
                0,
            ),
            2 => decode_deltas1_u32::<true>(
                &buffer,
                &mut transposed[k..],
                vertex_count,
                vertex_size,
                &last_vertex[k..],
                (32 - (channel >> 4) as u32) & 31,
            ),
            _ => return Err(DecodeError::InvalidChannelType),
        }
    }

    vertex_data[0..vertex_count * vertex_size].copy_from_slice(&transposed[0..vertex_count * vertex_size]);

    let offset = vertex_size * (vertex_count - 1);
    last_vertex[0..vertex_size].copy_from_slice(&transposed[offset..offset + vertex_size]);

    Ok(())
}

type DecodeVertexBlock = unsafe fn(
    data: &mut &[u8],
    vertex_data: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8; 256],
    channels: &[u8],
    version: u8,
    transposed: &mut [u8; VERTEX_BLOCK_SIZE_BYTES],
) -> Result<(), DecodeError>;

/// Returns the fastest decoder that the CPU supports.
fn get_decode_vertex_block() -> DecodeVertexBlock {
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if simd::is_supported() {
        return simd::decode_vertex_block_simd;
    }

    decode_vertex_block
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
/// * `vertices`: the size of `Vertex` must be a multiple of 4 (and <= 256)
pub fn encode_vertex_buffer<Vertex>(
    buffer: &mut [u8],
    vertices: &[Vertex],
    version: VertexEncodingVersion,
) -> Option<usize> {
    encode_vertex_buffer_inner(buffer, vertices, version, ENCODE_DEFAULT_LEVEL)
}

/// Encodes vertex data just like [encode_vertex_buffer], but allows to override compression level.
///
/// For compression level to take effect, the vertex encoding version must be set to [V1](VertexEncodingVersion::V1).
/// The default compression level implied by [encode_vertex_buffer] is 2.
///
/// # Arguments
///
/// * `buffer`: must contain enough space for the encoded vertex buffer (use [encode_vertex_buffer_bound] to compute worst case size)
/// * `vertices`: the size of `Vertex` must be a multiple of 4 (and <= 256)
/// * `level`: should be in the range [0, 3] with 0 being the fastest and 3 being the slowest and producing the best compression ratio
pub fn encode_vertex_buffer_level<Vertex>(
    buffer: &mut [u8],
    vertices: &[Vertex],
    version: VertexEncodingVersion,
    level: u32,
) -> Option<usize> {
    encode_vertex_buffer_inner(buffer, vertices, version, level)
}

fn encode_vertex_buffer_inner<Vertex>(
    buffer: &mut [u8],
    vertices: &[Vertex],
    version: VertexEncodingVersion,
    level: u32,
) -> Option<usize> {
    let vertex_size = std::mem::size_of::<Vertex>();

    assert!(vertex_size > 0 && vertex_size <= 256);
    assert!(vertex_size.is_multiple_of(4));
    assert!(level <= 9); // only a subset of this range is used right now

    let vertex_data = as_bytes(vertices);

    let buffer_size = buffer.len();
    if buffer_size < 1 {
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

    let mut channels = [0u8; 64];
    if version != 0 && level > 1 && vertices.len() > 1 {
        for k in (0..vertex_size).step_by(4) {
            let rot = if level >= 3 {
                estimate_rotate(vertex_data, vertices.len(), vertex_size, k, 16)
            } else {
                0
            };
            let channel = estimate_channel(
                vertex_data,
                vertices.len(),
                vertex_size,
                k,
                vertex_block_size,
                3,
                if level >= 3 { 3 } else { 2 },
                rot,
            );

            assert!(channel < 2 || ((channel & 3) == 2 && (channel >> 4) < 8));
            channels[k / 4] = channel;
        }
    }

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
            &channels,
            version,
            level,
        )?;

        data = &mut data[written..];
        written_sum += written;

        vertex_offset += block_size;
    }

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 {
        TAIL_MIN_SIZE_V0
    } else {
        TAIL_MIN_SIZE_V1
    };
    let tail_size_pad = tail_size.max(tail_size_min);

    if data.len() < tail_size_pad {
        return None;
    }

    if tail_size < tail_size_pad {
        let written = tail_size_pad - tail_size;
        data[0..written].fill(0);

        data = &mut data[written..];
        written_sum += written;
    }

    written_sum += write_exact(&mut data, &first_vertex[0..vertex_size])?;

    if version != 0 {
        written_sum += write_exact(&mut data, &channels[0..vertex_size / 4])?;
    }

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
    let vertex_byte_header_size = (vertex_block_size / BYTE_GROUP_SIZE).div_ceil(4);
    let vertex_byte_data_size = vertex_block_size;

    let tail_size = vertex_size + (vertex_size / 4);
    let tail_size_min = TAIL_MIN_SIZE_V0.max(TAIL_MIN_SIZE_V1);
    let tail_size_pad = tail_size.max(tail_size_min);
    assert!(tail_size_pad >= BYTE_GROUP_DECODE_LIMIT);

    1 + vertex_block_count
        * (vertex_block_control_size + vertex_size * (vertex_byte_header_size + vertex_byte_data_size))
        + tail_size_pad
}

/// Returns format version of the encoded vertex buffer, or an error if the buffer header is invalid.
///
/// Note that a successful result doesn't guarantee that the buffer will be decoded correctly if the input is malformed.
pub fn decode_vertex_version(buffer: &[u8]) -> Result<VertexEncodingVersion, DecodeError> {
    if buffer.is_empty() {
        return Err(DecodeError::UnexpectedEof);
    }

    let header = buffer[0];

    if (header & 0xf0) != VERTEX_HEADER {
        return Err(DecodeError::InvalidHeader);
    }

    VertexEncodingVersion::try_from(header & 0x0f)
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
pub fn decode_vertex_buffer<Vertex>(destination: &mut [Vertex], buffer: &[u8]) -> Result<(), DecodeError> {
    let vertex_size = std::mem::size_of::<Vertex>();
    let vertex_count = destination.len();

    // SAFETY: the returned decoder is supported by the CPU
    unsafe {
        decode_vertex_buffer_inner(
            as_mut_bytes(destination),
            vertex_count,
            vertex_size,
            buffer,
            get_decode_vertex_block(),
        )
    }
}

/// # Safety
///
/// The CPU must support the instructions used by `decode`.
unsafe fn decode_vertex_buffer_inner(
    vertex_data: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    mut buffer: &[u8],
    decode: DecodeVertexBlock,
) -> Result<(), DecodeError> {
    assert!((1..=256).contains(&vertex_size));
    assert!(vertex_size.is_multiple_of(4));

    if buffer.len() < 1 {
        return Err(DecodeError::UnexpectedEof);
    }

    let mut data = &mut buffer;

    let data_header = read_byte(&mut data);

    if (data_header & 0xf0) != VERTEX_HEADER {
        return Err(DecodeError::InvalidHeader);
    }

    let version: u8 = VertexEncodingVersion::try_from(data_header & 0x0f)?.into();

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 {
        TAIL_MIN_SIZE_V0
    } else {
        TAIL_MIN_SIZE_V1
    };
    let tail_size_pad = tail_size.max(tail_size_min);

    if data.len() < tail_size_pad {
        return Err(DecodeError::UnexpectedEof);
    }

    let tail = &data[data.len() - tail_size..];

    let mut last_vertex = [0; 256];
    last_vertex[0..vertex_size].copy_from_slice(&tail[0..vertex_size]);

    let channels = if version == 0 { &[] } else { &tail[vertex_size..] };

    let vertex_block_size = get_vertex_block_size(vertex_size);

    let mut transposed = [0; VERTEX_BLOCK_SIZE_BYTES];
    let mut vertex_offset = 0;

    while vertex_offset < vertex_count {
        let block_size = if vertex_offset + vertex_block_size < vertex_count {
            vertex_block_size
        } else {
            vertex_count - vertex_offset
        };

        // SAFETY: ensured by the caller
        unsafe {
            decode(
                data,
                &mut vertex_data[vertex_offset * vertex_size..],
                block_size,
                vertex_size,
                &mut last_vertex,
                channels,
                version,
                &mut transposed,
            )?;
        }

        vertex_offset += block_size;
    }

    if data.len() != tail_size_pad {
        return Err(DecodeError::ExtraBytes);
    }

    Ok(())
}

#[cfg(test)]
mod test {
    use rstest::rstest;

    use super::*;

    /// Decodes with both the scalar and the fastest supported decoder, and makes sure that they agree.
    fn decode_vertex_buffer<Vertex: Copy>(destination: &mut [Vertex], buffer: &[u8]) -> Result<(), DecodeError> {
        let vertex_size = std::mem::size_of::<Vertex>();
        let vertex_count = destination.len();

        let mut scalar = destination.to_vec();
        // SAFETY: the scalar decoder is always supported
        let scalar_result = unsafe {
            decode_vertex_buffer_inner(
                as_mut_bytes(&mut scalar),
                vertex_count,
                vertex_size,
                buffer,
                decode_vertex_block,
            )
        };

        let result = super::decode_vertex_buffer(destination, buffer);

        assert_eq!(result.is_ok(), scalar_result.is_ok());
        if result.is_ok() {
            assert!(as_bytes(destination) == as_bytes(&scalar));
        }

        result
    }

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

    const VERTEX_DATA_V1: [u8; 44] = [
        0xa1, 0xee, 0xaa, 0xee, 0x00, 0x4b, 0x4b, 0x4b, 0x00, 0x00, 0x4b, 0x00, 0x00, 0x7d, 0x7d, 0x7d, 0x00, 0x00,
        0x7d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x62, 0x00, 0x62,
    ];

    // This binary blob is a valid v1 encoding of vertex buffer but it used a custom version of
    // the encoder that exercised all features of the format; because of this it is much larger
    // and will never be produced by the encoder itself.
    const VERTEX_DATA_V1_CUSTOM: [u8; 103] = [
        0xa1, 0xd4, 0x94, 0xd4, 0x01, 0x0e, 0x00, 0x58, 0x57, 0x58, 0x02, 0x02, 0x12, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x02, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x7d, 0x7d, 0x7d, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x62,
    ];

    #[test]
    fn test_decode_vertex_extra_bytes() {
        let mut decoded = [PackedVertexOct::default(); VERTEX_BUFFER.len()];

        let mut buffer = VERTEX_DATA_V1.to_vec();
        buffer.extend([0; 4]);

        assert!(matches!(
            decode_vertex_buffer(&mut decoded, &buffer),
            Err(DecodeError::ExtraBytes)
        ));
    }

    #[test]
    fn test_decode_vertex_v0() {
        let mut decoded = [PackedVertexOct::default(); VERTEX_BUFFER.len()];

        assert!(decode_vertex_buffer(&mut decoded, &VERTEX_DATA_V0).is_ok());
        assert_eq!(decoded, VERTEX_BUFFER);
    }

    #[test]
    fn test_decode_vertex_v0_more() {
        #[rustfmt::skip]
        const EXPECTED: [[u8; 4]; 16] = [
            [0, 0, 0, 0], [0, 1, 2, 8], [0, 2, 4, 16], [0, 3, 6, 24],
            [0, 4, 8, 32], [0, 5, 10, 40], [0, 6, 12, 48], [0, 7, 14, 56],
            [0, 8, 16, 64], [0, 9, 18, 72], [0, 10, 20, 80], [0, 11, 22, 88],
            [0, 12, 24, 96], [0, 13, 26, 104], [0, 14, 28, 112], [0, 15, 30, 120],
        ];

        #[rustfmt::skip]
        const INPUT: [u8; 65] = [
            0xa0, 0x00, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44,
            0x03, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
            0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00,
        ];

        let mut decoded = [[0u8; 4]; EXPECTED.len()];

        assert!(decode_vertex_buffer(&mut decoded, &INPUT).is_ok());
        assert_eq!(decoded, EXPECTED);
    }

    #[test]
    fn test_decode_vertex_v0_mode2() {
        #[rustfmt::skip]
        const EXPECTED: [[u8; 4]; 16] = [
            [0, 0, 0, 0], [4, 5, 6, 7], [8, 10, 12, 14], [12, 15, 18, 21],
            [16, 20, 24, 28], [20, 25, 30, 35], [24, 30, 36, 42], [28, 35, 42, 49],
            [32, 40, 48, 56], [36, 45, 54, 63], [40, 50, 60, 70], [44, 55, 66, 77],
            [48, 60, 72, 84], [52, 65, 78, 91], [56, 70, 84, 98], [60, 75, 90, 105],
        ];

        #[rustfmt::skip]
        const INPUT: [u8; 69] = [
            0xa0, 0x02, 0x08, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x02, 0x0a, 0xaa, 0xaa, 0xaa, 0xaa,
            0xaa, 0xaa, 0xaa, 0x02, 0x0c, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x02, 0x0e, 0xee, 0xee,
            0xee, 0xee, 0xee, 0xee, 0xee, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00,
        ];

        let mut decoded = [[0u8; 4]; EXPECTED.len()];

        assert!(decode_vertex_buffer(&mut decoded, &INPUT).is_ok());
        assert_eq!(decoded, EXPECTED);
    }

    #[test]
    fn test_decode_vertex_v1() {
        let mut decoded = [PackedVertexOct::default(); VERTEX_BUFFER.len()];

        assert!(decode_vertex_buffer(&mut decoded, &VERTEX_DATA_V1).is_ok());
        assert_eq!(decoded, VERTEX_BUFFER);
    }

    #[test]
    fn test_decode_vertex_v1_custom() {
        let mut decoded = [PackedVertexOct::default(); VERTEX_BUFFER.len()];

        assert!(decode_vertex_buffer(&mut decoded, &VERTEX_DATA_V1_CUSTOM).is_ok());
        assert_eq!(decoded, VERTEX_BUFFER);
    }

    #[test]
    fn test_decode_vertex_v1_deltas() {
        #[rustfmt::skip]
        const EXPECTED: [[u16; 4]; 16] = [
            [248, 248, 240, 240], [249, 250, 243, 244], [250, 252, 246, 248], [251, 254, 249, 252],
            [252, 256, 252, 256], [253, 258, 255, 260], [254, 260, 258, 264], [255, 262, 261, 268],
            [256, 264, 264, 272], [257, 262, 267, 268], [258, 260, 270, 264], [259, 258, 273, 260],
            [260, 256, 276, 256], [261, 254, 279, 252], [262, 252, 282, 248], [263, 250, 285, 244],
        ];

        #[rustfmt::skip]
        const INPUT: [u8; 59] = [
            0xa1, 0x99, 0x99, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x43, 0x33, 0x33,
            0x33, 0x02, 0x06, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x02, 0x08, 0x88, 0x88, 0x88, 0x87,
            0x77, 0x77, 0x77, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0xf8, 0x00, 0xf8, 0x00, 0xf0, 0x00, 0xf0, 0x00, 0x01, 0x01,
        ];

        let mut decoded = [[0u16; 4]; EXPECTED.len()];

        assert!(decode_vertex_buffer(&mut decoded, &INPUT).is_ok());
        assert_eq!(decoded, EXPECTED);
    }

    fn encode_test_vertex(version: VertexEncodingVersion) -> Vec<u8> {
        let mut buffer =
            vec![0; encode_vertex_buffer_bound(VERTEX_BUFFER.len(), std::mem::size_of::<PackedVertexOct>())];

        let written = encode_vertex_buffer(&mut buffer, &VERTEX_BUFFER, version).unwrap();
        buffer.truncate(written);

        buffer
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_encode_vertex_memory_safe(#[case] version: VertexEncodingVersion) {
        let mut buffer = encode_test_vertex(version);

        // check that encode is memory-safe
        for i in 0..=buffer.len() {
            let result = encode_vertex_buffer(&mut buffer[0..i], &VERTEX_BUFFER, version);

            if i == buffer.len() {
                assert_eq!(result, Some(buffer.len()));
            } else {
                assert_eq!(result, None);
            }
        }
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_memory_safe(#[case] version: VertexEncodingVersion) {
        let buffer = encode_test_vertex(version);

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

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_reject_extra_bytes(#[case] version: VertexEncodingVersion) {
        let mut buffer = encode_test_vertex(version);

        // check that decoder doesn't accept extra bytes after a valid stream
        buffer.push(0);

        let mut decoded = vec![PackedVertexOct::default(); VERTEX_BUFFER.len()];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_err());
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_reject_malformed_headers(#[case] version: VertexEncodingVersion) {
        let mut buffer = encode_test_vertex(version);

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
    #[case::v1(VertexEncodingVersion::V1)]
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
    #[case::v1(VertexEncodingVersion::V1)]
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

    #[test]
    fn test_decode_vertex_bit_group_sentinel_count() {
        #[rustfmt::skip]
        const EXPECTED: [[u8; 4]; 13] = [
            [0xff, 0, 0, 0], [0xfe, 0, 0, 0], [0xfd, 0, 0, 0], [0xfd, 0, 0, 0],
            [0xfd, 0, 0, 0], [0xfc, 0, 0, 0], [0xfb, 0, 0, 0], [0xfb, 0, 0, 0],
            [0xfa, 0, 0, 0], [0xfa, 0, 0, 0], [0xf9, 0, 0, 0], [0xf9, 0, 0, 0],
            [0xf8, 0, 0, 0],
        ];

        // encodes several 2-bit sentinels including lane 12; lane 3 is clear so bit 30 does not alias bit 0 during counting
        #[rustfmt::skip]
        const INPUT: [u8; 40] = [
            0xa1, 0xa9,
            0x01, 0xfc, 0x3c, 0xcc, 0xcc,
            0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
            0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00,
        ];

        let mut decoded = [[0u8; 4]; EXPECTED.len()];
        assert!(decode_vertex_buffer(&mut decoded, &INPUT).is_ok());
        assert_eq!(decoded, EXPECTED);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_deltas(#[case] version: VertexEncodingVersion) {
        let mut data = [[0u16; 4]; 16];

        // this forces wider deltas by using values that cross byte boundary
        for (i, v) in data.iter_mut().enumerate() {
            let i = i as u16;
            let j = if i < 8 { i } else { 16 - i };
            *v = [0xf8 + i * 1, 0xf8 + j * 2, 0xf0 + i * 3, 0xf0 + j * 4];
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(data.len(), std::mem::size_of::<[u16; 4]>())];

        let written = encode_vertex_buffer_level(&mut buffer, &data, version, 2).unwrap();
        buffer.truncate(written);

        let mut decoded = [[0u16; 4]; 16];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_bit_xor(#[case] version: VertexEncodingVersion) {
        let mut data = [[0u32; 4]; 16];

        // this forces xors by using bit values at an offset
        for (i, v) in data.iter_mut().enumerate() {
            let i = i as u32;
            *v = [i << 0, i << 2, i << 15, i << 28];
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(data.len(), std::mem::size_of::<[u32; 4]>())];

        let written = encode_vertex_buffer_level(&mut buffer, &data, version, 3).unwrap();
        buffer.truncate(written);

        let mut decoded = [[0u32; 4]; 16];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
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
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_small(#[case] version: VertexEncodingVersion) {
        let mut data = [Vertex::default(); 13];

        // this tests 0/2/4/8 bit groups in one stream
        for (i, v) in data.iter_mut().enumerate() {
            let i = i as u8;
            v.0 = [i * 0, i * 1, i * 2, i * 8];
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(13, 4)];
        let size = encode_vertex_buffer::<Vertex>(&mut buffer, &data, version).unwrap();
        buffer.truncate(size);

        let mut decoded = [Vertex::default(); 13];
        assert!(decode_vertex_buffer::<Vertex>(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_decode_vertex_literals(#[case] version: VertexEncodingVersion) {
        let mut data = [Vertex::default(); 32];

        // incompressible data, this tests consecutive literal encoded byte streams in `V1`
        let mut state = 1u32;

        for v in data.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            v.0 = state.to_le_bytes();
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(data.len(), std::mem::size_of::<Vertex>())];

        let written = encode_vertex_buffer(&mut buffer, &data, version).unwrap();
        buffer.truncate(written);

        let mut decoded = [Vertex::default(); 32];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert_eq!(decoded, data);
    }

    #[rstest]
    #[case::v0(VertexEncodingVersion::V0)]
    #[case::v1(VertexEncodingVersion::V1)]
    fn test_encode_vertex_empty(#[case] version: VertexEncodingVersion) {
        let mut buffer = vec![0; encode_vertex_buffer_bound(0, 16)];
        let size = encode_vertex_buffer::<PackedVertexOct>(&mut buffer, &[], version).unwrap();
        buffer.truncate(size);

        assert!(decode_vertex_buffer::<PackedVertexOct>(&mut [], &buffer).is_ok());
    }

    #[test]
    fn test_decode_vertex_version() {
        assert_eq!(decode_vertex_version(b"\xa0").unwrap(), VertexEncodingVersion::V0);
        assert_eq!(decode_vertex_version(b"\xa1").unwrap(), VertexEncodingVersion::V1);
        assert_eq!(decode_vertex_version(b"\xa1hello").unwrap(), VertexEncodingVersion::V1);

        assert!(matches!(decode_vertex_version(b""), Err(DecodeError::UnexpectedEof)));
        assert!(matches!(
            decode_vertex_version(b"\xa7"),
            Err(DecodeError::UnsupportedVersion)
        ));
        assert!(matches!(
            decode_vertex_version(b"\xb1"),
            Err(DecodeError::InvalidHeader)
        ));
    }

    #[rstest]
    fn test_decode_vertex_random(
        #[values(VertexEncodingVersion::V0, VertexEncodingVersion::V1)] version: VertexEncodingVersion,
        #[values(0, 1, 2, 3)] level: u32,
        #[values(1, 15, 16, 17, 63, 64, 65, 250, 256, 700)] vertex_count: usize,
    ) {
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state >> 16
        };

        // deltas of each word have a different magnitude, with occasional outliers, to cover every group type
        let mut vertices = vec![[0u32; 12]; vertex_count];
        let mut last = [0u32; 12];

        for v in &mut vertices {
            for (k, l) in last.iter_mut().enumerate() {
                let bits = if random() % 16 == 0 { 15 } else { k as u32 };
                let d = random() & ((1 << bits) - 1);

                *l = match k % 3 {
                    0 => l.wrapping_add(d.wrapping_mul(0x01010101)),
                    1 => l.wrapping_sub(d.wrapping_mul(0x00010001)),
                    _ => *l ^ (d << 7),
                };
            }

            *v = last;
        }

        let mut buffer = vec![0; encode_vertex_buffer_bound(vertex_count, std::mem::size_of::<[u32; 12]>())];
        let size = encode_vertex_buffer_level(&mut buffer, &vertices, version, level).unwrap();
        buffer.truncate(size);

        let mut decoded = vec![[0u32; 12]; vertex_count];
        assert!(decode_vertex_buffer(&mut decoded, &buffer).is_ok());
        assert!(decoded == vertices);

        // corrupted data may decode to garbage or fail, but must not panic
        for _ in 0..20 {
            let mut corrupted = buffer.clone();
            for _ in 0..3 {
                corrupted[1 + random() as usize % (size - 1)] = random() as u8;
            }

            let _ = super::decode_vertex_buffer(&mut decoded, &corrupted);
        }
    }
}
