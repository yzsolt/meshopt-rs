//! SIMD implementation of vertex buffer decoding
//!
//! The parts which depend on the instruction set are in separate modules with the same interface.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[path = "simd/sse.rs"]
mod arch;

#[cfg(target_arch = "aarch64")]
#[path = "simd/neon.rs"]
mod arch;

#[cfg(target_arch = "wasm32")]
#[path = "simd/wasm.rs"]
mod arch;

use super::{BYTE_GROUP_DECODE_LIMIT, BYTE_GROUP_SIZE, DecodeError, VERTEX_BLOCK_MAX_SIZE, VERTEX_BLOCK_SIZE_BYTES};

use arch::*;

/// Returns true if the CPU supports the instructions used by this module.
pub fn is_supported() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return is_x86_feature_detected!("ssse3") && is_x86_feature_detected!("popcnt");

    // the module is only compiled if the required features are enabled for the entire program
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return true;
}

const fn decode_bytes_group_build_tables() -> ([[u8; 8]; 256], [u8; 256]) {
    let mut shuffles = [[0; 8]; 256];
    let mut counts = [0; 256];

    let mut mask = 0;
    while mask < 256 {
        let mut count = 0;

        let mut i = 0;
        while i < 8 {
            let maski = ((mask >> i) & 1) as u8;
            shuffles[mask][i] = if maski != 0 { count } else { 0x80 };
            count += maski;
            i += 1;
        }

        counts[mask] = count;
        mask += 1;
    }

    (shuffles, counts)
}

static DECODE_BYTES_GROUP_SHUFFLE: [[u8; 8]; 256] = decode_bytes_group_build_tables().0;
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
static DECODE_BYTES_GROUP_COUNT: [u8; 256] = decode_bytes_group_build_tables().1;

#[cfg_attr(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature(enable = "ssse3,popcnt")
)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn decode_bytes_simd(data: &mut &[u8], buffer: &mut [u8], hshift: usize) -> Result<(), DecodeError> {
    assert!(buffer.len().is_multiple_of(BYTE_GROUP_SIZE));

    // round number of groups to 4 to get number of header bytes
    let header_size = (buffer.len() / BYTE_GROUP_SIZE).div_ceil(4);

    if data.len() < header_size {
        return Err(DecodeError::UnexpectedEof);
    }

    let (header, mut rest) = data.split_at(header_size);

    let (groups4, groups) = buffer.as_chunks_mut::<{ BYTE_GROUP_SIZE * 4 }>();
    let mut groups4 = groups4.iter_mut();
    let mut header_offset = 0;

    // fast-path: process 4 groups at a time, do a shared bounds check
    while rest.len() >= BYTE_GROUP_DECODE_LIMIT * 4 {
        let Some(group4) = groups4.next() else {
            break;
        };

        let header_byte = header[header_offset / 4];
        header_offset += 4;

        // very-fast-path: for consecutive 4 groups that are all 0-bit (v0/0, v1/0/0000) or 8-bit (v0/3333, v1/1/3333),
        // the branchless decoders are slower than branching over the decoding of 4 groups and issuing a few load/store ops
        if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            if hshift != 5 && header_byte == 0 {
                group4.fill(0);
                continue;
            } else if hshift != 4 && header_byte == 255 {
                group4.copy_from_slice(&rest[..BYTE_GROUP_SIZE * 4]);
                rest = &rest[BYTE_GROUP_SIZE * 4..];
                continue;
            }
        }

        for (k, group) in group4.as_chunks_mut::<BYTE_GROUP_SIZE>().0.iter_mut().enumerate() {
            let group_data = rest.first_chunk::<BYTE_GROUP_DECODE_LIMIT>().unwrap();
            let size = decode_bytes_group_simd(group_data, group, hshift + ((header_byte >> (k * 2)) & 3) as usize);
            rest = &rest[size..];
        }
    }

    // slow-path: process remaining groups
    for group in groups4
        .into_slice()
        .as_flattened_mut()
        .as_chunks_mut::<BYTE_GROUP_SIZE>()
        .0
        .iter_mut()
        .chain(groups.as_chunks_mut::<BYTE_GROUP_SIZE>().0)
    {
        let Some(group_data) = rest.first_chunk::<BYTE_GROUP_DECODE_LIMIT>() else {
            return Err(DecodeError::UnexpectedEof);
        };

        let header_byte = header[header_offset / 4];

        let size = decode_bytes_group_simd(
            group_data,
            group,
            hshift + ((header_byte >> ((header_offset % 4) * 2)) & 3) as usize,
        );
        rest = &rest[size..];
        header_offset += 1;
    }

    *data = rest;

    Ok(())
}

#[cfg_attr(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature(enable = "ssse3,popcnt")
)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn decode_deltas4_simd<const CHANNEL: u8>(
    buffer: &[u8],
    transposed: &mut [u8],
    vertex_count_aligned: usize,
    vertex_size: usize,
    last_vertex: &[u8; 4],
    rot: u32,
) {
    // these cover every load and save below
    assert!(vertex_count_aligned > 0 && vertex_count_aligned.is_multiple_of(16));
    assert!(buffer.len() >= vertex_count_aligned * 4);
    assert!(transposed.len() >= (vertex_count_aligned - 1) * vertex_size + 4);

    let mut pi = prep(last_vertex);

    for j in (0..vertex_count_aligned).step_by(16) {
        // SAFETY: `j + 16 <= vertex_count_aligned`, and `buffer` contains at least `vertex_count_aligned * 4` bytes
        let r: [_; 4] = std::array::from_fn(|i| unsafe { load(buffer.as_ptr().add(j + i * vertex_count_aligned)) });

        let mut r = transpose8(r);

        let npi = pi;

        for (i, ri) in r.iter_mut().enumerate() {
            *ri = match CHANNEL {
                0 => unzigzag8(*ri),
                1 => unzigzag16(*ri),
                _ => rotate32(*ri, rot),
            };

            for (k, t) in grp4(*ri).into_iter().enumerate() {
                pi = fixd::<CHANNEL>(pi, t);

                // SAFETY: `j + i * 4 + k < vertex_count_aligned`, and `transposed` contains at least 4 bytes for each vertex
                unsafe { save(transposed.as_mut_ptr().add((j + i * 4 + k) * vertex_size), pi) };
            }
        }

        // instead of relying on accumulated pi, recompute it from scratch from r0..r3; this shortens dependency between loop iterations
        #[cfg(all(target_arch = "aarch64", any(target_vendor = "apple", windows)))]
        {
            pi = rebase::<CHANNEL>(npi, r);
        }
        #[cfg(not(all(target_arch = "aarch64", any(target_vendor = "apple", windows))))]
        let _ = npi;
    }
}

#[cfg_attr(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature(enable = "ssse3,popcnt")
)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[allow(clippy::too_many_arguments)]
pub fn decode_vertex_block_simd(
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

        for (j, buffer) in buffer[..vertex_count_aligned * 4]
            .chunks_exact_mut(vertex_count_aligned)
            .enumerate()
        {
            let ctrl = ((ctrl_byte >> (j * 2)) & 3) as usize;

            match ctrl {
                3 => {
                    // literal encoding; safe to over-copy due to tail
                    if data.len() < vertex_count_aligned {
                        return Err(DecodeError::UnexpectedEof);
                    }

                    buffer.copy_from_slice(&data[..vertex_count_aligned]);
                    *data = &data[vertex_count..];
                }
                2 => {
                    // zero encoding
                    buffer.fill(0);
                }
                _ => {
                    // for v0, headers are mapped to 0..3; for v1, headers are mapped to 4..8
                    let hshift = if version == 0 { 0 } else { 4 + ctrl };

                    decode_bytes_simd(data, buffer, hshift)?;
                }
            }
        }

        let channel = if version == 0 { 0 } else { channels[k / 4] };
        let target = &mut transposed[k..];
        let last = last_vertex[k..].first_chunk().unwrap();

        match channel & 3 {
            0 => decode_deltas4_simd::<0>(&buffer, target, vertex_count_aligned, vertex_size, last, 0),
            1 => decode_deltas4_simd::<1>(&buffer, target, vertex_count_aligned, vertex_size, last, 0),
            2 => decode_deltas4_simd::<2>(
                &buffer,
                target,
                vertex_count_aligned,
                vertex_size,
                last,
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
