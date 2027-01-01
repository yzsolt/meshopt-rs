use super::{BYTE_GROUP_DECODE_LIMIT, BYTE_GROUP_SIZE, DECODE_BYTES_GROUP_COUNT, DECODE_BYTES_GROUP_SHUFFLE};

use std::arch::aarch64::*;

/// Loads 8 bytes from the given offset.
#[inline]
#[target_feature(enable = "neon")]
fn load8(data: &[u8; BYTE_GROUP_DECODE_LIMIT], offset: usize) -> uint8x8_t {
    let data: &[u8; 8] = data[offset..].first_chunk().unwrap();
    // SAFETY: `data` is 8 bytes long
    unsafe { vld1_u8(data.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store16(buffer: &mut [u8; BYTE_GROUP_SIZE], v: uint8x16_t) {
    // SAFETY: `buffer` is 16 bytes long
    unsafe { vst1q_u8(buffer.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn shuffle_bytes(mask0: u8, mask1: u8, rest0: uint8x8_t, rest1: uint8x8_t) -> uint8x16_t {
    // SAFETY: the elements of the table are 8 bytes long
    let sm0 = unsafe { vld1_u8(DECODE_BYTES_GROUP_SHUFFLE[mask0 as usize].as_ptr()) };
    let sm1 = unsafe { vld1_u8(DECODE_BYTES_GROUP_SHUFFLE[mask1 as usize].as_ptr()) };

    let r0 = vtbl1_u8(rest0, sm0);
    let r1 = vtbl1_u8(rest1, sm1);

    vcombine_u8(r0, r1)
}

#[inline]
#[target_feature(enable = "neon")]
fn neon_move_mask(mask: uint8x16_t) -> (u8, u8) {
    // magic constant found using z3 SMT assuming mask has 8 groups of 0xff or 0x00
    const MAGIC: u64 = 0x000103070f1f3f80;

    let mask2 = vreinterpretq_u64_u8(mask);

    let mask0 = (vgetq_lane_u64::<0>(mask2).wrapping_mul(MAGIC) >> 56) as u8;
    let mask1 = (vgetq_lane_u64::<1>(mask2).wrapping_mul(MAGIC) >> 56) as u8;

    (mask0, mask1)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_bytes_group_simd(
    data: &[u8; BYTE_GROUP_DECODE_LIMIT],
    buffer: &mut [u8; BYTE_GROUP_SIZE],
    hbits: usize,
) -> usize {
    match hbits {
        0 | 4 => {
            store16(buffer, vdupq_n_u8(0));

            0
        }
        1 | 6 => {
            let mut data32 = u32::from_le_bytes(*data.first_chunk().unwrap());
            data32 &= data32 >> 1;

            // arrange bits such that low bits of nibbles of data64 contain all 2-bit elements of data32
            let data64 = ((data32 as u64) << 30) | data32 as u64;

            // adds all 1-bit nibbles together; the sum fits in 4 bits because datacnt=16 would have used a cheaper mode
            let datacnt = ((data64 & 0x1111111111111111).wrapping_mul(0x1111111111111111) >> 60) as usize;

            let sel2 = load8(data, 0);
            let sel22 = vzip_u8(vshr_n_u8::<4>(sel2), sel2).0;
            let sel2222 = vzip_u8(vshr_n_u8::<2>(sel22), sel22);
            let sel = vandq_u8(vcombine_u8(sel2222.0, sel2222.1), vdupq_n_u8(3));

            let mask = vceqq_u8(sel, vdupq_n_u8(3));
            let (mask0, mask1) = neon_move_mask(mask);

            let rest0 = load8(data, 4);
            let rest1 = load8(data, 4 + DECODE_BYTES_GROUP_COUNT[mask0 as usize] as usize);

            let result = vbslq_u8(mask, shuffle_bytes(mask0, mask1, rest0, rest1), sel);

            store16(buffer, result);

            4 + datacnt
        }
        2 | 7 => {
            let mut data64 = u64::from_le_bytes(*data.first_chunk().unwrap());
            data64 &= data64 >> 1;
            data64 &= data64 >> 2;

            // adds all 1-bit nibbles together; the sum fits in 4 bits because datacnt=16 would have used a cheaper mode
            let datacnt = ((data64 & 0x1111111111111111).wrapping_mul(0x1111111111111111) >> 60) as usize;

            let sel4 = load8(data, 0);
            let sel44 = vzip_u8(vshr_n_u8::<4>(sel4), vand_u8(sel4, vdup_n_u8(15)));
            let sel = vcombine_u8(sel44.0, sel44.1);

            let mask = vceqq_u8(sel, vdupq_n_u8(15));
            let (mask0, mask1) = neon_move_mask(mask);

            let rest0 = load8(data, 8);
            let rest1 = load8(data, 8 + DECODE_BYTES_GROUP_COUNT[mask0 as usize] as usize);

            let result = vbslq_u8(mask, shuffle_bytes(mask0, mask1, rest0, rest1), sel);

            store16(buffer, result);

            8 + datacnt
        }
        3 | 8 => {
            buffer.copy_from_slice(&data[..BYTE_GROUP_SIZE]);

            16
        }
        5 => {
            let mask0 = data[0];
            let mask1 = data[1];

            let count0 = DECODE_BYTES_GROUP_COUNT[mask0 as usize] as usize;
            let count1 = DECODE_BYTES_GROUP_COUNT[mask1 as usize] as usize;

            let rest0 = load8(data, 2);
            let rest1 = load8(data, 2 + count0);

            let result = shuffle_bytes(mask0, mask1, rest0, rest1);

            store16(buffer, result);

            2 + count0 + count1
        }
        _ => unreachable!("unexpected bit length"),
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn transpose8(x: [uint8x16_t; 4]) -> [uint8x16_t; 4] {
    let t01 = vzipq_u8(x[0], x[1]);
    let t23 = vzipq_u8(x[2], x[3]);

    let x01 = vzipq_u16(vreinterpretq_u16_u8(t01.0), vreinterpretq_u16_u8(t23.0));
    let x23 = vzipq_u16(vreinterpretq_u16_u8(t01.1), vreinterpretq_u16_u8(t23.1));

    [
        vreinterpretq_u8_u16(x01.0),
        vreinterpretq_u8_u16(x01.1),
        vreinterpretq_u8_u16(x23.0),
        vreinterpretq_u8_u16(x23.1),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
pub fn unzigzag8(v: uint8x16_t) -> uint8x16_t {
    let xl = vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(1)))));
    let xr = vshrq_n_u8::<1>(v);

    veorq_u8(xl, xr)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn unzigzag16(v: uint8x16_t) -> uint8x16_t {
    let vv = vreinterpretq_u16_u8(v);
    let xl = vreinterpretq_u8_s16(vnegq_s16(vreinterpretq_s16_u16(vandq_u16(vv, vdupq_n_u16(1)))));
    let xr = vreinterpretq_u8_u16(vshrq_n_u16::<1>(vv));

    veorq_u8(xl, xr)
}

#[inline]
#[target_feature(enable = "neon")]
pub fn rotate32(v: uint8x16_t, r: u32) -> uint8x16_t {
    let v32 = vreinterpretq_u32_u8(v);
    let r = r as i32;
    vreinterpretq_u8_u32(vorrq_u32(
        vshlq_u32(v32, vdupq_n_s32(r)),
        vshlq_u32(v32, vdupq_n_s32(r - 32)),
    ))
}

#[cfg(any(target_vendor = "apple", windows))]
#[inline]
#[target_feature(enable = "neon")]
pub fn rebase<const CHANNEL: u8>(npi: uint8x8_t, r: [uint8x16_t; 4]) -> uint8x8_t {
    match CHANNEL {
        0 => {
            let rsum = vaddq_u8(vaddq_u8(r[0], r[1]), vaddq_u8(r[2], r[3]));
            let rsumx = vadd_u8(vget_low_u8(rsum), vget_high_u8(rsum));
            vadd_u8(vadd_u8(npi, rsumx), vext_u8::<4>(rsumx, rsumx))
        }
        1 => {
            let r = r.map(|r| vreinterpretq_u16_u8(r));
            let rsum = vaddq_u16(vaddq_u16(r[0], r[1]), vaddq_u16(r[2], r[3]));
            let rsumx = vadd_u16(vget_low_u16(rsum), vget_high_u16(rsum));
            vreinterpret_u8_u16(vadd_u16(
                vadd_u16(vreinterpret_u16_u8(npi), rsumx),
                vext_u16::<2>(rsumx, rsumx),
            ))
        }
        _ => {
            let rsum = veorq_u8(veorq_u8(r[0], r[1]), veorq_u8(r[2], r[3]));
            let rsumx = veor_u8(vget_low_u8(rsum), vget_high_u8(rsum));
            veor_u8(veor_u8(npi, rsumx), vext_u8::<4>(rsumx, rsumx))
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn prep(last_vertex: &[u8; 4]) -> uint8x8_t {
    vreinterpret_u8_u32(vset_lane_u32::<0>(u32::from_le_bytes(*last_vertex), vdup_n_u32(0)))
}

/// # Safety
///
/// `p` must be valid for reading 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
pub unsafe fn load(p: *const u8) -> uint8x16_t {
    unsafe { vld1q_u8(p) }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn grp4(r: uint8x16_t) -> [uint8x8_t; 4] {
    let t0 = vget_low_u8(r);
    let t1 = vreinterpret_u8_u32(vdup_lane_u32::<1>(vreinterpret_u32_u8(t0)));
    let t2 = vget_high_u8(r);
    let t3 = vreinterpret_u8_u32(vdup_lane_u32::<1>(vreinterpret_u32_u8(t2)));

    [t0, t1, t2, t3]
}

#[inline]
#[target_feature(enable = "neon")]
pub fn fixd<const CHANNEL: u8>(pi: uint8x8_t, t: uint8x8_t) -> uint8x8_t {
    match CHANNEL {
        0 => vadd_u8(pi, t),
        1 => vreinterpret_u8_u16(vadd_u16(vreinterpret_u16_u8(pi), vreinterpret_u16_u8(t))),
        _ => veor_u8(pi, t),
    }
}

/// # Safety
///
/// `p` must be valid for writing 4 bytes.
#[inline]
#[target_feature(enable = "neon")]
pub unsafe fn save(p: *mut u8, t: uint8x8_t) {
    unsafe { vst1_lane_u32::<0>(p as *mut u32, vreinterpret_u32_u8(t)) }
}
