use super::{BYTE_GROUP_DECODE_LIMIT, BYTE_GROUP_SIZE, DECODE_BYTES_GROUP_SHUFFLE};

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// sent mask, replicating shuffle, and two multipliers (even/odd) for multishift emulation
#[rustfmt::skip]
static DECODE_BYTES_GROUP_CONFIG: [[[u8; 16]; 4]; 9] = [
    [
        [1; 16],
        [128; 16],
        [0; 16],
        [0; 16],
    ],
    [
        [3; 16],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        [4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0],
        [16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1],
    ],
    [
        [15; 16],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        [16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    ],
    [
        [0; 16],
        [128; 16],
        [0; 16],
        [0; 16],
    ],
    [
        [1; 16],
        [128; 16],
        [0; 16],
        [0; 16],
    ],
    [
        [1; 16],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 64, 0, 16, 0, 4, 0, 0, 1, 64, 0, 16, 0, 4, 0],
        [128, 0, 32, 0, 8, 0, 2, 0, 128, 0, 32, 0, 8, 0, 2, 0],
    ],
    [
        [3; 16],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        [4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0],
        [16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1],
    ],
    [
        [15; 16],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        [16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    ],
    [
        [0; 16],
        [128; 16],
        [0; 16],
        [0; 16],
    ],
];

/// Loads the first 8 bytes.
#[inline]
#[target_feature(enable = "ssse3,popcnt")]
fn load8(data: &[u8; 8]) -> __m128i {
    // SAFETY: `data` is 8 bytes long
    unsafe { _mm_loadl_epi64(data.as_ptr() as *const __m128i) }
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
fn load16(data: &[u8; 16]) -> __m128i {
    // SAFETY: `data` is 16 bytes long
    unsafe { _mm_loadu_si128(data.as_ptr() as *const __m128i) }
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn decode_bytes_group_simd(
    data: &[u8; BYTE_GROUP_DECODE_LIMIT],
    buffer: &mut [u8; BYTE_GROUP_SIZE],
    hbits: usize,
) -> usize {
    // 0 for 1-bit, 1 for 2-bit, 2 for 4-bit, 3 for 8-bit, and 4 for 0-bit as it makes some of the uses easier
    static HBTN: [u8; 9] = [4, 1, 2, 3, 4, 0, 1, 2, 3];

    let n = HBTN[hbits];

    // for 8-bit groups, instead of loading the bytes through 'data', we load them through 'skip' as they are easier to preserve
    // for 0-bit groups, the load results get discarded because mask is always 0; in both cases the shift wraps to zero
    let skip = (2 << n) & 15;

    let selb = load8(data.first_chunk().unwrap());
    let rest = load16(data[skip..].first_chunk().unwrap());

    let config = &DECODE_BYTES_GROUP_CONFIG[hbits];

    // unpack 1, 2 or 4-bit values: shuffle replicates each source byte into both halves of a 16-bit lane
    // mulhi extracts even and odd fields into the low byte; the results are interleaved back with shift/or
    let selw = _mm_shuffle_epi8(selb, load16(&config[1]));
    let sel0 = _mm_mulhi_epu16(selw, load16(&config[2]));
    let sel1 = _mm_mulhi_epu16(selw, load16(&config[3]));
    let seli = _mm_or_si128(sel0, _mm_slli_epi16::<8>(sel1));

    // the interleaved fields are masked by the bit count (special handling: for 0/8-bit values, mul produces 0)
    let sent = load16(&config[0]);
    let sel = _mm_and_si128(seli, sent);

    // compare sel to sentinel; returns 0 for 0-bit (mul produces 0, sent is 1), 1 for 8-bit (mul produces 0, sent is 0)
    let mask = _mm_cmpeq_epi8(sel, sent);
    let mask16 = _mm_movemask_epi8(mask);
    let mask0 = (mask16 & 255) as u8;
    let mask1 = (mask16 >> 8) as u8;

    // decode shuffle mask from two halves; second half needs to be shifted by popcount(mask0)
    let sm0 = load8(&DECODE_BYTES_GROUP_SHUFFLE[mask0 as usize]);
    let sm1 = load8(&DECODE_BYTES_GROUP_SHUFFLE[mask1 as usize]);

    // each lane of mask is 0x00 or 0xff; sad yields 255*popcount(mask0) in low word => low byte is -popcount(mask0)
    let npops = _mm_sad_epu8(mask, _mm_setzero_si128());
    let sm1r = _mm_sub_epi8(sm1, _mm_shuffle_epi8(npops, _mm_setzero_si128()));
    let shuf = _mm_unpacklo_epi64(sm0, sm1r);

    // expand rest via shuffle mask and combine with sel; shuffle mask zeroes out bytes that are replaced by sel
    let result = _mm_or_si128(_mm_shuffle_epi8(rest, shuf), _mm_andnot_si128(mask, sel));

    // SAFETY: `buffer` is 16 bytes long
    unsafe { _mm_storeu_si128(buffer.as_mut_ptr() as *mut __m128i, result) };

    #[cfg(target_arch = "x86_64")]
    {
        let mut data64 = u64::from_le_bytes(*data.first_chunk().unwrap());
        data64 &= data64 >> n;
        data64 &= data64 >> (n >> 1);

        // mask out one bit per group that is set if all group bits were 1
        static LANES: [u64; 9] = [
            0,
            0x55555555,
            0x1111111111111111,
            0,
            0,
            0xffff,
            0x55555555,
            0x1111111111111111,
            0,
        ];
        let datacnt = (data64 & LANES[hbits]).count_ones() as usize;

        // datacnt is 0 for 8-bit groups so we can't use skip to advance; 0-bit groups wrap the shift to zero
        ((2 << n) & 31) + datacnt
    }

    #[cfg(target_arch = "x86")]
    {
        skip + mask16.count_ones() as usize
    }
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn transpose8(x: [__m128i; 4]) -> [__m128i; 4] {
    let t0 = _mm_unpacklo_epi8(x[0], x[1]);
    let t1 = _mm_unpackhi_epi8(x[0], x[1]);
    let t2 = _mm_unpacklo_epi8(x[2], x[3]);
    let t3 = _mm_unpackhi_epi8(x[2], x[3]);

    [
        _mm_unpacklo_epi16(t0, t2),
        _mm_unpackhi_epi16(t0, t2),
        _mm_unpacklo_epi16(t1, t3),
        _mm_unpackhi_epi16(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn unzigzag8(v: __m128i) -> __m128i {
    let xl = _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi8(1)));
    let xr = _mm_and_si128(_mm_srli_epi16::<1>(v), _mm_set1_epi8(127));

    _mm_xor_si128(xl, xr)
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn unzigzag16(v: __m128i) -> __m128i {
    let xl = _mm_sub_epi16(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi16(1)));
    let xr = _mm_srli_epi16::<1>(v);

    _mm_xor_si128(xl, xr)
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn rotate32(v: __m128i, r: u32) -> __m128i {
    let r = r as i32;
    _mm_or_si128(
        _mm_sll_epi32(v, _mm_cvtsi32_si128(r)),
        _mm_srl_epi32(v, _mm_cvtsi32_si128(32 - r)),
    )
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn prep(last_vertex: &[u8; 4]) -> __m128i {
    _mm_cvtsi32_si128(i32::from_le_bytes(*last_vertex))
}

/// # Safety
///
/// `p` must be valid for reading 16 bytes.
#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub unsafe fn load(p: *const u8) -> __m128i {
    unsafe { _mm_loadu_si128(p as *const __m128i) }
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn grp4(r: __m128i) -> [__m128i; 4] {
    [
        r,
        _mm_shuffle_epi32::<1>(r),
        _mm_shuffle_epi32::<2>(r),
        _mm_shuffle_epi32::<3>(r),
    ]
}

#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub fn fixd<const CHANNEL: u8>(pi: __m128i, t: __m128i) -> __m128i {
    match CHANNEL {
        0 => _mm_add_epi8(pi, t),
        1 => _mm_add_epi16(pi, t),
        _ => _mm_xor_si128(pi, t),
    }
}

/// # Safety
///
/// `p` must be valid for writing 4 bytes.
#[inline]
#[target_feature(enable = "ssse3,popcnt")]
pub unsafe fn save(p: *mut u8, t: __m128i) {
    unsafe { (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(t)) }
}
