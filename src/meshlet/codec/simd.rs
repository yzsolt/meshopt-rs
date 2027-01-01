//! SIMD implementation of meshlet decoding
//!
//! The parts which depend on the instruction set are in separate modules with the same interface. Like in the original
//! implementation, there is no WASM version.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[path = "simd/sse.rs"]
mod arch;

#[cfg(target_arch = "aarch64")]
#[path = "simd/neon.rs"]
mod arch;

use super::{DecodeError, MeshletTriangle, MeshletVertex};

use arch::*;

/// Returns true if the CPU supports the instructions used by this module.
pub fn is_supported() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return is_x86_feature_detected!("sse4.1");

    // the module is only compiled if the required features are enabled for the entire program
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return true;
}

// SIMD state is stored in a single 16b register as follows:
// 0..5: 6 next extra bytes
// 6..14: 9 bytes = 3 triangles worth of index data
// 15: 'next' byte

// upon reading each triangle pair we need to transform this state such that the 9 bytes with triangle data contain the newly decoded triangles,
// which is a permutation of original state modulo per-element additions
// this transform can be chained to decode second triangle from original state; we create tables for 256 combinations of two 4-bit triangle codes
// the actual decoding becomes shuffle+add per triangle pair, plus management of extra bytes
static DECODE_TABLE_MASKS: [[u8; 16]; 256] = TABLES.masks;
static DECODE_TABLE_EXTRA: [u8; 256] = TABLES.extra;

// for SIMD vertex decoding we need to unpack 4 values with 0-4 bytes in each
// this can be done with a single control-dependent shuffle per group
static DECODE_TABLE_VERTS: [[u8; 16]; 256] = TABLES.verts;
static DECODE_TABLE_LENGTH: [u8; 256] = TABLES.length;

const TABLES: DecodeTables = decode_build_tables();

struct DecodeTables {
    masks: [[u8; 16]; 256],
    extra: [u8; 256],
    verts: [[u8; 16]; 256],
    length: [u8; 256],
}

const fn decode_build_tables() -> DecodeTables {
    let mut tables = DecodeTables {
        masks: [[0; 16]; 256],
        extra: [0; 256],
        verts: [[0; 16]; 256],
        length: [0; 256],
    };

    // fill triangle decoding tables for each combination of two triangle codes
    let mut code = 0;
    while code < 256 {
        let mut shuf = [0u8; 16];
        let mut next = [0u8; 16];
        let mut extra = 0;
        let mut nextoff = 0;

        macro_rules! next {
            ($var:expr, $ec:expr) => {
                let var = $var;
                let ec = $ec;
                shuf[var] = if ec { extra } else { 15 };
                next[var] = if ec { 0 } else { nextoff };
                extra += ec as u8;
                nextoff += !ec as u8;
            };
        }

        // state 0..5 will be refilled every iteration, so we ignore that
        // state 6..8 will always contain the last decoded triangle because every triangle shifts fifo equally, so we can decode it independently
        shuf[6] = 12;
        shuf[7] = 13;
        shuf[8] = 14;

        // state 15 will contain next (potentially incremented a few times)
        shuf[15] = 15;

        // state 9..11 will contain the first decoded triangle (tri0), which can refer to extra/next and the original triangle history
        // state 12..14 will contain the second decoded triangle (tri1); when decoding edge reuse, we need to handle edge 0/1 specially as it was just decoded earlier
        let mut k = 0;
        while k < 2 {
            let tri = (code >> (k * 4)) & 0xf;

            if tri < 12 {
                // edge cb or ac
                let e0 = if tri & 2 != 0 { 2 } else { 0 };
                let e1 = if tri & 2 != 0 { 1 } else { 2 };

                if k == 1 && tri / 4 == 0 {
                    // we need to decode one of two edges from the triangle we just decoded earlier
                    // for that we simply need to copy shuf/next values for the two decoded indices
                    shuf[9 + k * 3] = shuf[9 + e0];
                    next[9 + k * 3] = next[9 + e0];

                    shuf[10 + k * 3] = shuf[9 + e1];
                    next[10 + k * 3] = next[9 + e1];
                } else {
                    // reuse: edge comes from the history based on edge index
                    // note: we reuse with an offset because last triangle in the original history was consumed by tri0
                    let trioff = 6 + k * 3 + (2 - tri / 4) * 3;

                    shuf[9 + k * 3] = (trioff + e0) as u8;
                    shuf[10 + k * 3] = (trioff + e1) as u8;
                }

                // third vertex is either next or comes from extra
                next!(11 + k * 3, tri & 1 != 0);
            } else {
                // restart: three vertices, each comes from next or extra
                next!(9 + k * 3, tri > 12);
                next!(10 + k * 3, tri > 13);
                next!(11 + k * 3, tri > 14);
            }

            k += 1;
        }

        // next needs to advance
        next[15] = nextoff;

        // next[0..8] = 0 trivially (never written to); next[9] must also be 0 because nextoff is 0 initially
        // shuf[0..5] is not used, which allows us to pack next[10..15] + shuf[6..15] into a single 16-byte entry
        assert!(next[9] == 0);

        let mut i = 0;
        while i < 16 {
            tables.masks[code][i] = if i < 6 { next[10 + i] } else { shuf[i] };
            i += 1;
        }

        tables.extra[code] = extra;
        code += 1;
    }

    // fill vertex decoding tables for each combination of four vertex references
    let mut i = 0;
    while i < 256 {
        let mut offset = 0;

        let mut k = 0;
        while k < 4 {
            let code = ((i >> k) & 1) | ((i >> (k + 3)) & 2);
            let length = if i == 0xff { 4 } else { code }; // 0/1/2/3 bytes, or all 4 bytes if code==0xff

            let mut j = 0;
            while j < 4 {
                tables.verts[i][k * 4 + j] = if length > j { (offset + j) as u8 } else { 0x80 };
                j += 1;
            }

            offset += length;
            k += 1;
        }

        tables.length[i] = offset as u8;
        i += 1;
    }

    tables
}

/// Returns `N` bytes of `buffer` starting at `offset`, without a bounds check.
///
/// # Safety
///
/// `offset + N` must not be greater than the length of `buffer`.
#[inline(always)]
unsafe fn read<const N: usize>(buffer: &[u8], offset: usize) -> &[u8; N] {
    debug_assert!(offset + N <= buffer.len());
    unsafe { &*(buffer.as_ptr().add(offset) as *const [u8; N]) }
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), target_feature(enable = "sse4.1"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn decode_triangles_simd<T: MeshletTriangle>(
    triangles: &mut [T],
    codes: &[u8],
    buffer: &[u8],
    mut extra: usize,
    bound: usize,
) -> Result<usize, DecodeError> {
    // the gap guarantees 16 bytes of overread, which covers every read below
    assert!(buffer.len() >= 16 && bound <= buffer.len() - 16);

    let mut state = prep_triangles();

    // if the output is tightly packed, we can optimize writes by processing 2 *pairs* at a time (12-byte write)
    // unlike the original, we can't write past the last triangle, so the remaining 1-3 triangles are processed below
    let groups = triangles.len() / 4;
    let (mut triangles, mut codes) = (triangles, codes);

    if let Some(indices) = T::as_indices_mut(&mut triangles[..groups * 4]) {
        let (group_codes, tail_codes) = codes.split_at(groups * 2);

        for (group, [code0, code1]) in indices
            .as_chunks_mut::<12>()
            .0
            .iter_mut()
            .zip(group_codes.as_chunks().0)
        {
            // each triangle pair reads <=6 bytes from extra, so two pairs need <=12 bytes and gap guarantees 16 byte of overread
            if extra > bound {
                return Err(DecodeError::UnexpectedEof);
            }

            // SAFETY: `extra <= bound`, and `buffer` contains at least 16 bytes after `bound`
            let state0 = decode_triangle_group(state, *code0, unsafe { read(buffer, extra) });
            extra += DECODE_TABLE_EXTRA[*code0 as usize] as usize;

            // SAFETY: the first pair advanced `extra` by at most 6, so this reads at most 14 bytes after `bound`
            state = decode_triangle_group(state0, *code1, unsafe { read(buffer, extra) });
            extra += DECODE_TABLE_EXTRA[*code1 as usize] as usize;

            write_triangles4(group, state0, state);
        }

        triangles = &mut triangles[groups * 4..];
        codes = tail_codes;
    }

    let (pairs, tail) = triangles.as_chunks_mut::<2>();
    let (codes, tail_codes) = codes.split_at(pairs.len());

    // process all complete groups
    for (pair, code) in pairs.iter_mut().zip(codes) {
        if extra > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        // SAFETY: `extra <= bound`, and `buffer` contains at least 16 bytes after `bound`
        state = decode_triangle_group(state, *code, unsafe { read(buffer, extra) });
        extra += DECODE_TABLE_EXTRA[*code as usize] as usize;

        *pair = repack_triangles(state).map(T::from_packed);
    }

    // process a 1 triangle tail
    if let ([triangle], [code, ..]) = (tail, tail_codes) {
        if extra > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        // SAFETY: `extra <= bound`, and `buffer` contains at least 16 bytes after `bound`
        state = decode_triangle_group(state, *code, unsafe { read(buffer, extra) });
        extra += DECODE_TABLE_EXTRA[*code as usize] as usize;

        *triangle = T::from_packed(repack_triangles(state)[0]);
    }

    Ok(extra)
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), target_feature(enable = "sse4.1"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn decode_vertices_simd<V: MeshletVertex>(
    vertices: &mut [V],
    ctrl: &[u8],
    buffer: &[u8],
    mut data: usize,
    bound: usize,
) -> Result<usize, DecodeError> {
    // the gap guarantees 16 bytes of overread, which covers every read below
    assert!(buffer.len() >= 16 && bound <= buffer.len() - 16);

    let mut last = prep_vertices();

    let (groups, tail) = vertices.as_chunks_mut::<4>();
    let (ctrl, tail_ctrl) = ctrl.split_at(groups.len());

    // process all complete groups
    for (group, code) in groups.iter_mut().zip(ctrl) {
        if data > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        // SAFETY: `data <= bound`, and `buffer` contains at least 16 bytes after `bound`
        last = decode_vertex_group(last, *code, unsafe { read(buffer, data) });
        data += DECODE_TABLE_LENGTH[*code as usize] as usize;

        *group = unpack_vertices(last).map(V::from_index);
    }

    // process a 1-3 vertex tail
    if let (false, [code, ..]) = (tail.is_empty(), tail_ctrl) {
        if data > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        // SAFETY: `data <= bound`, and `buffer` contains at least 16 bytes after `bound`
        last = decode_vertex_group(last, *code, unsafe { read(buffer, data) });
        data += DECODE_TABLE_LENGTH[*code as usize] as usize;

        for (vertex, r) in tail.iter_mut().zip(unpack_vertices(last)) {
            *vertex = V::from_index(r);
        }
    }

    Ok(data)
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), target_feature(enable = "sse4.1"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub fn decode_meshlet_simd<V: MeshletVertex, T: MeshletTriangle>(
    vertices: &mut [V],
    triangles: &mut [T],
    codes: &[u8],
    ctrl: &[u8],
    buffer: &[u8],
    bound: usize,
) -> Result<(), DecodeError> {
    // decodes 4 vertices at a time with tail processing
    let data = decode_vertices_simd(vertices, ctrl, buffer, 0, bound)?;

    // decodes 2 triangles at a time with tail processing
    let data = decode_triangles_simd(triangles, codes, buffer, data, bound)?;

    if data == bound {
        Ok(())
    } else {
        Err(DecodeError::ExtraBytes)
    }
}
