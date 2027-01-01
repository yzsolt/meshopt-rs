use super::{BYTE_GROUP_DECODE_LIMIT, BYTE_GROUP_SIZE, DECODE_BYTES_GROUP_COUNT, DECODE_BYTES_GROUP_SHUFFLE};

use std::arch::wasm32::*;

fn wasmx_unpacklo_v8x16(a: v128, b: v128) -> v128 {
    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b)
}

fn wasmx_unpackhi_v8x16(a: v128, b: v128) -> v128 {
    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b)
}

fn wasmx_unpacklo_v16x8(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b)
}

fn wasmx_unpackhi_v16x8(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b)
}

fn wasmx_unpacklo_v64x2(a: v128, b: v128) -> v128 {
    i64x2_shuffle::<0, 2>(a, b)
}

/// Loads 16 bytes from the given offset.
#[inline]
fn load16(data: &[u8; BYTE_GROUP_DECODE_LIMIT], offset: usize) -> v128 {
    let data: &[u8; 16] = data[offset..].first_chunk().unwrap();
    // SAFETY: `data` is 16 bytes long
    unsafe { v128_load(data.as_ptr() as *const v128) }
}

#[inline]
fn store16(buffer: &mut [u8; BYTE_GROUP_SIZE], v: v128) {
    // SAFETY: `buffer` is 16 bytes long
    unsafe { v128_store(buffer.as_mut_ptr() as *mut v128, v) }
}

#[inline]
fn decode_shuffle_mask(mask0: u8, mask1: u8) -> v128 {
    // SAFETY: the elements of the table are 8 bytes long
    let sm0 = unsafe { v128_load64_zero(DECODE_BYTES_GROUP_SHUFFLE[mask0 as usize].as_ptr() as *const u64) };
    let sm1 = unsafe { v128_load64_zero(DECODE_BYTES_GROUP_SHUFFLE[mask1 as usize].as_ptr() as *const u64) };

    let sm1off = u8x16_splat(DECODE_BYTES_GROUP_COUNT[mask0 as usize]);
    let sm1r = i8x16_add(sm1, sm1off);

    wasmx_unpacklo_v64x2(sm0, sm1r)
}

#[inline]
fn wasm_move_mask(mask: v128) -> (u8, u8) {
    // magic constant found using z3 SMT assuming mask has 8 groups of 0xff or 0x00
    const MAGIC: u64 = 0x000103070f1f3f80;

    let mask0 = (u64x2_extract_lane::<0>(mask).wrapping_mul(MAGIC) >> 56) as u8;
    let mask1 = (u64x2_extract_lane::<1>(mask).wrapping_mul(MAGIC) >> 56) as u8;

    (mask0, mask1)
}

#[inline]
pub fn decode_bytes_group_simd(
    data: &[u8; BYTE_GROUP_DECODE_LIMIT],
    buffer: &mut [u8; BYTE_GROUP_SIZE],
    hbits: usize,
) -> usize {
    match hbits {
        0 | 4 => {
            store16(buffer, i8x16_splat(0));

            0
        }
        1 | 6 => {
            let sel2 = load16(data, 0);
            let rest = load16(data, 4);

            let sel22 = wasmx_unpacklo_v8x16(i16x8_shr(sel2, 4), sel2);
            let sel2222 = wasmx_unpacklo_v8x16(i16x8_shr(sel22, 2), sel22);
            let sel = v128_and(sel2222, i8x16_splat(3));

            let mask = i8x16_eq(sel, i8x16_splat(3));

            let (mask0, mask1) = wasm_move_mask(mask);

            let shuf = decode_shuffle_mask(mask0, mask1);
            let result = v128_bitselect(i8x16_swizzle(rest, shuf), sel, mask);

            store16(buffer, result);

            4 + DECODE_BYTES_GROUP_COUNT[mask0 as usize] as usize + DECODE_BYTES_GROUP_COUNT[mask1 as usize] as usize
        }
        2 | 7 => {
            let sel4 = load16(data, 0);
            let rest = load16(data, 8);

            let sel44 = wasmx_unpacklo_v8x16(i16x8_shr(sel4, 4), sel4);
            let sel = v128_and(sel44, i8x16_splat(15));

            let mask = i8x16_eq(sel, i8x16_splat(15));

            let (mask0, mask1) = wasm_move_mask(mask);

            let shuf = decode_shuffle_mask(mask0, mask1);
            let result = v128_bitselect(i8x16_swizzle(rest, shuf), sel, mask);

            store16(buffer, result);

            8 + DECODE_BYTES_GROUP_COUNT[mask0 as usize] as usize + DECODE_BYTES_GROUP_COUNT[mask1 as usize] as usize
        }
        3 | 8 => {
            store16(buffer, load16(data, 0));

            16
        }
        5 => {
            let rest = load16(data, 2);

            let mask0 = data[0];
            let mask1 = data[1];

            let shuf = decode_shuffle_mask(mask0, mask1);
            let result = i8x16_swizzle(rest, shuf);

            store16(buffer, result);

            2 + DECODE_BYTES_GROUP_COUNT[mask0 as usize] as usize + DECODE_BYTES_GROUP_COUNT[mask1 as usize] as usize
        }
        _ => unreachable!("unexpected bit length"),
    }
}

#[inline]
pub fn transpose8(x: [v128; 4]) -> [v128; 4] {
    let t0 = wasmx_unpacklo_v8x16(x[0], x[1]);
    let t1 = wasmx_unpackhi_v8x16(x[0], x[1]);
    let t2 = wasmx_unpacklo_v8x16(x[2], x[3]);
    let t3 = wasmx_unpackhi_v8x16(x[2], x[3]);

    [
        wasmx_unpacklo_v16x8(t0, t2),
        wasmx_unpackhi_v16x8(t0, t2),
        wasmx_unpacklo_v16x8(t1, t3),
        wasmx_unpackhi_v16x8(t1, t3),
    ]
}

#[inline]
pub fn unzigzag8(v: v128) -> v128 {
    let xl = i8x16_neg(v128_and(v, i8x16_splat(1)));
    let xr = u8x16_shr(v, 1);

    v128_xor(xl, xr)
}

#[inline]
pub fn unzigzag16(v: v128) -> v128 {
    let xl = i16x8_neg(v128_and(v, i16x8_splat(1)));
    let xr = u16x8_shr(v, 1);

    v128_xor(xl, xr)
}

#[inline]
pub fn rotate32(v: v128, r: u32) -> v128 {
    // note: shift amounts are modulo 32
    v128_or(i32x4_shl(v, r), u32x4_shr(v, 32 - r))
}

#[inline]
pub fn prep(last_vertex: &[u8; 4]) -> v128 {
    u32x4(u32::from_le_bytes(*last_vertex), 0, 0, 0)
}

/// # Safety
///
/// `p` must be valid for reading 16 bytes.
#[inline]
pub unsafe fn load(p: *const u8) -> v128 {
    unsafe { v128_load(p as *const v128) }
}

#[inline]
pub fn grp4(r: v128) -> [v128; 4] {
    [
        r,
        i32x4_shuffle::<1, 1, 1, 1>(r, r),
        i32x4_shuffle::<2, 2, 2, 2>(r, r),
        i32x4_shuffle::<3, 3, 3, 3>(r, r),
    ]
}

#[inline]
pub fn fixd<const CHANNEL: u8>(pi: v128, t: v128) -> v128 {
    match CHANNEL {
        0 => i8x16_add(pi, t),
        1 => i16x8_add(pi, t),
        _ => v128_xor(pi, t),
    }
}

/// # Safety
///
/// `p` must be valid for writing 4 bytes.
#[inline]
pub unsafe fn save(p: *mut u8, t: v128) {
    unsafe { v128_store32_lane::<0>(t, p as *mut u32) }
}
