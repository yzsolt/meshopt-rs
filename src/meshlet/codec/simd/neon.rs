use super::{DECODE_TABLE_MASKS, DECODE_TABLE_VERTS};

use std::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
fn load8(data: &[u8; 8]) -> uint8x8_t {
    // SAFETY: `data` is 8 bytes long
    unsafe { vld1_u8(data.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load16(data: &[u8; 16]) -> uint8x16_t {
    // SAFETY: `data` is 16 bytes long
    unsafe { vld1q_u8(data.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn prep_triangles() -> uint8x16_t {
    vdupq_n_u8(0)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_triangle_group(state: uint8x16_t, code: u8, extra: &[u8; 8]) -> uint8x16_t {
    let shuf = load16(&DECODE_TABLE_MASKS[code as usize]);
    let next = vextq_u8::<6>(vdupq_n_u8(0), shuf);

    // patch first 6 bytes with current extra and roll state forward
    let extl = load8(extra);
    let ext = vcombine_u8(extl, vdup_n_u8(0));
    let state = vbslq_u8(vcombine_u8(vcreate_u8(0xffffffffffff), vdup_n_u8(0)), ext, state);

    vaddq_u8(vqtbl1q_u8(state, shuf), next)
}

/// Returns the last two triangles, formatted as 4 bytes each with 0 padding.
#[inline]
#[target_feature(enable = "neon")]
pub fn repack_triangles(state: uint8x16_t) -> [u32; 2] {
    let repack = vcreate_u8(0xff0e0d0cff0b0a09);
    let r = vreinterpret_u32_u8(vqtbl1_u8(state, repack));

    [vget_lane_u32::<0>(r), vget_lane_u32::<1>(r)]
}

/// Writes the last two triangles of both states as 12 consecutive indices.
#[inline]
#[target_feature(enable = "neon")]
pub fn write_triangles4(indices: &mut [u8; 12], state0: uint8x16_t, state1: uint8x16_t) {
    // write first decoded triangle and first index of second decoded triangle
    let r0 = vreinterpretq_u32_u8(vextq_u8::<9>(state0, vdupq_n_u8(0)));
    // SAFETY: `indices` is 12 bytes long
    unsafe { (indices.as_mut_ptr() as *mut u32).write_unaligned(vgetq_lane_u32::<0>(r0)) };

    // write last two indices of second decoded triangle that we didn't write above plus two new ones
    // note that the second decoded triangle has shifted down to 6-8 bytes, hence shift by 7
    let r1 = vextq_u8::<7>(state1, vdupq_n_u8(0));
    // SAFETY: `indices` is 12 bytes long
    unsafe { vst1_u8(indices.as_mut_ptr().add(4), vget_low_u8(r1)) };
}

#[inline]
#[target_feature(enable = "neon")]
pub fn prep_vertices() -> uint32x4_t {
    vdupq_n_u32(!0)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_vertex_group(last: uint32x4_t, code: u8, data: &[u8; 16]) -> uint32x4_t {
    let word = load16(data);
    let shuf = load16(&DECODE_TABLE_VERTS[code as usize]);

    let v = vreinterpretq_u32_u8(vqtbl1q_u8(word, shuf));

    // unzigzag+1
    let xl = vsubq_u32(vdupq_n_u32(0), vandq_u32(v, vdupq_n_u32(1)));
    let xr = vshrq_n_u32::<1>(v);
    let mut x = vaddq_u32(veorq_u32(xl, xr), vdupq_n_u32(1));

    // prefix sum
    x = vaddq_u32(x, vextq_u32::<2>(vdupq_n_u32(0), x));
    x = vaddq_u32(x, vextq_u32::<3>(vdupq_n_u32(0), x));
    vaddq_u32(x, vdupq_n_u32(vgetq_lane_u32::<3>(last)))
}

#[inline]
#[target_feature(enable = "neon")]
pub fn unpack_vertices(v: uint32x4_t) -> [u32; 4] {
    let mut r = [0; 4];
    // SAFETY: `r` is 16 bytes long
    unsafe { vst1q_u32(r.as_mut_ptr(), v) };
    r
}
