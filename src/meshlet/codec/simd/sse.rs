use super::{DECODE_TABLE_MASKS, DECODE_TABLE_VERTS};

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "sse4.1")]
fn load8(data: &[u8; 8]) -> __m128i {
    // SAFETY: `data` is 8 bytes long
    unsafe { _mm_loadl_epi64(data.as_ptr() as *const __m128i) }
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn load16(data: &[u8; 16]) -> __m128i {
    // SAFETY: `data` is 16 bytes long
    unsafe { _mm_loadu_si128(data.as_ptr() as *const __m128i) }
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub fn prep_triangles() -> __m128i {
    _mm_setzero_si128()
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub fn decode_triangle_group(state: __m128i, code: u8, extra: &[u8; 8]) -> __m128i {
    let shuf = load16(&DECODE_TABLE_MASKS[code as usize]);
    let next = _mm_slli_si128::<10>(shuf);

    // patch first 6 bytes with current extra and roll state forward
    let ext = load8(extra);
    let state = _mm_blend_epi16::<7>(state, ext);

    _mm_add_epi8(_mm_shuffle_epi8(state, shuf), next)
}

/// Returns the last two triangles, formatted as 4 bytes each with 0 padding.
#[inline]
#[target_feature(enable = "sse4.1")]
pub fn repack_triangles(state: __m128i) -> [u32; 2] {
    let repack = _mm_setr_epi8(9, 10, 11, -1, 12, 13, 14, -1, 0, 0, 0, 0, 0, 0, 0, 0);
    let r = _mm_shuffle_epi8(state, repack);

    [
        _mm_cvtsi128_si32(r) as u32,
        _mm_extract_epi32::<1>(r) as u32,
    ]
}

/// Writes the last two triangles of both states as 12 consecutive indices.
#[inline]
#[target_feature(enable = "sse4.1")]
pub fn write_triangles4(indices: &mut [u8; 12], state0: __m128i, state1: __m128i) {
    // write first decoded triangle and first index of second decoded triangle
    let r0 = _mm_srli_si128::<9>(state0);
    // SAFETY: `indices` is 12 bytes long
    unsafe { (indices.as_mut_ptr() as *mut i32).write_unaligned(_mm_cvtsi128_si32(r0)) };

    // write last two indices of second decoded triangle that we didn't write above plus two new ones
    // note that the second decoded triangle has shifted down to 6-8 bytes, hence shift by 7
    let r1 = _mm_srli_si128::<7>(state1);
    // SAFETY: `indices` is 12 bytes long
    unsafe { _mm_storel_epi64(indices.as_mut_ptr().add(4) as *mut __m128i, r1) };
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub fn prep_vertices() -> __m128i {
    _mm_set1_epi32(-1)
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub fn decode_vertex_group(last: __m128i, code: u8, data: &[u8; 16]) -> __m128i {
    let word = load16(data);
    let shuf = load16(&DECODE_TABLE_VERTS[code as usize]);

    let v = _mm_shuffle_epi8(word, shuf);

    // unzigzag+1
    let xl = _mm_sub_epi32(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi32(1)));
    let xr = _mm_srli_epi32::<1>(v);
    let mut x = _mm_add_epi32(_mm_xor_si128(xl, xr), _mm_set1_epi32(1));

    // prefix sum
    x = _mm_add_epi32(x, _mm_slli_si128::<8>(x));
    x = _mm_add_epi32(x, _mm_slli_si128::<4>(x));
    _mm_add_epi32(x, _mm_shuffle_epi32::<0xff>(last))
}

#[inline]
#[target_feature(enable = "sse4.1")]
pub fn unpack_vertices(v: __m128i) -> [u32; 4] {
    let mut r = [0; 4];
    // SAFETY: `r` is 16 bytes long
    unsafe { _mm_storeu_si128(r.as_mut_ptr() as *mut __m128i, v) };
    r
}
