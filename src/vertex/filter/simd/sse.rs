use super::{Pod, to_u16x4};

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Loads 16 bytes.
#[inline]
#[target_feature(enable = "sse2")]
fn load<T: Pod>(data: &[T]) -> __m128i {
    assert!(std::mem::size_of_val(data) == 16);
    // SAFETY: `data` is 16 bytes long
    unsafe { _mm_loadu_si128(data.as_ptr() as *const __m128i) }
}

/// Stores 16 bytes.
#[inline]
#[target_feature(enable = "sse2")]
fn store<T: Pod>(data: &mut [T], v: __m128i) {
    assert!(std::mem::size_of_val(data) == 16);
    // SAFETY: `data` is 16 bytes long, and any bit pattern is valid
    unsafe { _mm_storeu_si128(data.as_mut_ptr() as *mut __m128i, v) }
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn decode_filter_oct_simd_8(data: &mut [[u8; 4]; 4]) {
    let sign = _mm_set1_ps(-0.0);

    let n4 = load(data);

    // sign-extends each of x,y in [x y ? ?] with arithmetic shifts
    let xf = _mm_srai_epi32::<24>(_mm_slli_epi32::<24>(n4));
    let yf = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(n4));

    // unpack z; note that z is unsigned so we technically don't need to sign extend it
    let zf = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(n4));

    // convert x and y to floats and reconstruct z; this assumes zf encodes 1.f at the same bit count
    let mut x = _mm_cvtepi32_ps(xf);
    let mut y = _mm_cvtepi32_ps(yf);
    let z = _mm_sub_ps(
        _mm_cvtepi32_ps(zf),
        _mm_add_ps(_mm_andnot_ps(sign, x), _mm_andnot_ps(sign, y)),
    );

    // fixup octahedral coordinates for z<0
    let t = _mm_min_ps(z, _mm_setzero_ps());

    x = _mm_add_ps(x, _mm_xor_ps(t, _mm_and_ps(x, sign)));
    y = _mm_add_ps(y, _mm_xor_ps(t, _mm_and_ps(y, sign)));

    // compute normal length & scale
    let ll = _mm_add_ps(_mm_mul_ps(x, x), _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(z, z)));
    let s = _mm_mul_ps(_mm_set1_ps(127.0), _mm_rsqrt_ps(ll));

    // rounded signed float->int
    let xr = _mm_cvtps_epi32(_mm_mul_ps(x, s));
    let yr = _mm_cvtps_epi32(_mm_mul_ps(y, s));
    let zr = _mm_cvtps_epi32(_mm_mul_ps(z, s));

    // combine xr/yr/zr into final value
    let mut res = _mm_and_si128(n4, _mm_set1_epi32(0xff000000u32 as i32));
    res = _mm_or_si128(res, _mm_and_si128(xr, _mm_set1_epi32(0xff)));
    res = _mm_or_si128(res, _mm_slli_epi32::<8>(_mm_and_si128(yr, _mm_set1_epi32(0xff))));
    res = _mm_or_si128(res, _mm_slli_epi32::<16>(_mm_and_si128(zr, _mm_set1_epi32(0xff))));

    store(data, res);
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn decode_filter_oct_simd_16(data: &mut [[u16; 4]; 4]) {
    let sign = _mm_set1_ps(-0.0);

    let n4_0 = _mm_castsi128_ps(load(&data[0..2]));
    let n4_1 = _mm_castsi128_ps(load(&data[2..4]));

    // gather both x/y 16-bit pairs in each 32-bit lane
    let n4 = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(n4_0, n4_1));

    // sign-extends each of x,y in [x y] with arithmetic shifts
    let xf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(n4));
    let yf = _mm_srai_epi32::<16>(n4);

    // unpack z; note that z is unsigned so we don't need to sign extend it
    let z4 = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(n4_0, n4_1));
    let zf = _mm_and_si128(z4, _mm_set1_epi32(0x7fff));

    // convert x and y to floats and reconstruct z; this assumes zf encodes 1.f at the same bit count
    let mut x = _mm_cvtepi32_ps(xf);
    let mut y = _mm_cvtepi32_ps(yf);
    let z = _mm_sub_ps(
        _mm_cvtepi32_ps(zf),
        _mm_add_ps(_mm_andnot_ps(sign, x), _mm_andnot_ps(sign, y)),
    );

    // fixup octahedral coordinates for z<0
    let t = _mm_min_ps(z, _mm_setzero_ps());

    x = _mm_add_ps(x, _mm_xor_ps(t, _mm_and_ps(x, sign)));
    y = _mm_add_ps(y, _mm_xor_ps(t, _mm_and_ps(y, sign)));

    // compute normal length & scale
    let ll = _mm_add_ps(_mm_mul_ps(x, x), _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(z, z)));
    let s = _mm_div_ps(_mm_set1_ps(32767.0), _mm_sqrt_ps(ll));

    // rounded signed float->int
    let xr = _mm_cvtps_epi32(_mm_mul_ps(x, s));
    let yr = _mm_cvtps_epi32(_mm_mul_ps(y, s));
    let zr = _mm_cvtps_epi32(_mm_mul_ps(z, s));

    // mix x/z and y/0 to make 16-bit unpack easier
    let xzr = _mm_or_si128(_mm_and_si128(xr, _mm_set1_epi32(0xffff)), _mm_slli_epi32::<16>(zr));
    let y0r = _mm_and_si128(yr, _mm_set1_epi32(0xffff));

    // pack x/y/z using 16-bit unpacks; note that this has 0 where we should have .w
    let mut res_0 = _mm_unpacklo_epi16(xzr, y0r);
    let mut res_1 = _mm_unpackhi_epi16(xzr, y0r);

    // patch in .w
    let maskw = _mm_set_epi32(0xffff0000u32 as i32, 0, 0xffff0000u32 as i32, 0);
    res_0 = _mm_or_si128(res_0, _mm_and_si128(_mm_castps_si128(n4_0), maskw));
    res_1 = _mm_or_si128(res_1, _mm_and_si128(_mm_castps_si128(n4_1), maskw));

    store(&mut data[0..2], res_0);
    store(&mut data[2..4], res_1);
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn decode_filter_quat_simd(data: &mut [[u16; 4]; 4]) {
    let scale = 32767.0 / 2.0f32.sqrt();

    let q4_0 = _mm_castsi128_ps(load(&data[0..2]));
    let q4_1 = _mm_castsi128_ps(load(&data[2..4]));

    // gather both x/y 16-bit pairs in each 32-bit lane
    let q4_xy = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(q4_0, q4_1));
    let q4_zc = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(q4_0, q4_1));

    // sign-extends each of x,y in [x y] with arithmetic shifts
    let xf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(q4_xy));
    let yf = _mm_srai_epi32::<16>(q4_xy);
    let zf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(q4_zc));
    let cf = _mm_srai_epi32::<16>(q4_zc);

    // get a floating-point scaler using zc with bottom 2 bits set to 1 (which represents 1.f)
    let sf = _mm_or_si128(cf, _mm_set1_epi32(3));
    let s = _mm_cvtepi32_ps(sf);

    // convert x/y/z to floating point (unscaled! implied scale of 1/sqrt(2.f) * 1/sf)
    let x = _mm_cvtepi32_ps(xf);
    let y = _mm_cvtepi32_ps(yf);
    let z = _mm_cvtepi32_ps(zf);

    // reconstruct w as a square root (unscaled); we clamp to 0.f to avoid NaN due to precision errors
    let ws = _mm_mul_ps(s, _mm_add_ps(s, s)); // s*2s instead of 2*(s*s) to work around clang bug with integer multiplication
    let ww = _mm_sub_ps(
        ws,
        _mm_add_ps(_mm_mul_ps(x, x), _mm_add_ps(_mm_mul_ps(y, y), _mm_mul_ps(z, z))),
    );
    let w = _mm_sqrt_ps(_mm_max_ps(ww, _mm_setzero_ps()));

    // compute final scale; note that all computations above are unscaled
    // we need to divide by sf to get out of fixed point, divide by sqrt(2) to renormalize and multiply by 32767 to get to int16 range
    let ss = _mm_div_ps(_mm_set1_ps(scale), s);

    // rounded signed float->int
    let xr = _mm_cvtps_epi32(_mm_mul_ps(x, ss));
    let yr = _mm_cvtps_epi32(_mm_mul_ps(y, ss));
    let zr = _mm_cvtps_epi32(_mm_mul_ps(z, ss));
    let wr = _mm_cvtps_epi32(_mm_mul_ps(w, ss));

    // mix x/z and w/y to make 16-bit unpack easier
    let xzr = _mm_or_si128(_mm_and_si128(xr, _mm_set1_epi32(0xffff)), _mm_slli_epi32::<16>(zr));
    let wyr = _mm_or_si128(_mm_and_si128(wr, _mm_set1_epi32(0xffff)), _mm_slli_epi32::<16>(yr));

    // pack x/y/z/w using 16-bit unpacks; we pack wxyz by default (for qc=0)
    let res_0 = _mm_unpacklo_epi16(wyr, xzr);
    let res_1 = _mm_unpackhi_epi16(wyr, xzr);

    // store results to stack so that we can rotate using scalar instructions
    let mut res = [[0u64; 2]; 2];
    store(&mut res[0], res_0);
    store(&mut res[1], res_1);

    // rotate and store
    for (q, res) in data.iter_mut().zip(res.as_flattened()) {
        *q = to_u16x4(res.rotate_left((q[3] as u32) << 4));
    }
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn decode_filter_color_simd_8(data: &mut [[u8; 4]; 4]) {
    let c4 = load(data);

    // unpack y/co/cg/a (co/cg are sign extended with arithmetic shifts)
    let yf = _mm_and_si128(c4, _mm_set1_epi32(0xff));
    let cof = _mm_srai_epi32::<24>(_mm_slli_epi32::<16>(c4));
    let cgf = _mm_srai_epi32::<24>(_mm_slli_epi32::<8>(c4));
    let mut af = _mm_srli_epi32::<24>(c4);

    // recover scale from alpha high bit
    let mut as_ = af;
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<1>(as_));
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<2>(as_));
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<4>(as_));

    // expand alpha by one bit to match other components
    af = _mm_or_si128(
        _mm_and_si128(_mm_slli_epi32::<1>(af), as_),
        _mm_and_si128(af, _mm_set1_epi32(1)),
    );

    // compute scaling factor
    let ss = _mm_mul_ps(_mm_set1_ps(255.0), _mm_rcp_ps(_mm_cvtepi32_ps(as_)));

    // convert to RGB in fixed point
    let rf = _mm_add_epi32(yf, _mm_sub_epi32(cof, cgf));
    let gf = _mm_add_epi32(yf, cgf);
    let bf = _mm_sub_epi32(yf, _mm_add_epi32(cof, cgf));

    // rounded signed float->int
    let rr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(rf), ss));
    let gr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(gf), ss));
    let br = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(bf), ss));
    let ar = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(af), ss));

    // repack rgba into final value
    let mut res = rr;
    res = _mm_or_si128(res, _mm_slli_epi32::<8>(gr));
    res = _mm_or_si128(res, _mm_slli_epi32::<16>(br));
    res = _mm_or_si128(res, _mm_slli_epi32::<24>(ar));

    store(data, res);
}

#[inline]
#[target_feature(enable = "sse2")]
pub fn decode_filter_color_simd_16(data: &mut [[u16; 4]; 4]) {
    let c4_0 = load(&data[0..2]);
    let c4_1 = load(&data[2..4]);

    // gather both y/co 16-bit pairs in each 32-bit lane
    let c4_yco = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
        _mm_castsi128_ps(c4_0),
        _mm_castsi128_ps(c4_1),
    ));
    let c4_cga = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(
        _mm_castsi128_ps(c4_0),
        _mm_castsi128_ps(c4_1),
    ));

    // unpack y/co/cg/a components (co/cg are sign extended with arithmetic shifts)
    let yf = _mm_and_si128(c4_yco, _mm_set1_epi32(0xffff));
    let cof = _mm_srai_epi32::<16>(c4_yco);
    let cgf = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(c4_cga));
    let mut af = _mm_srli_epi32::<16>(c4_cga);

    // recover scale from alpha high bit
    let mut as_ = af;
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<1>(as_));
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<2>(as_));
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<4>(as_));
    as_ = _mm_or_si128(as_, _mm_srli_epi32::<8>(as_));

    // expand alpha by one bit to match other components
    af = _mm_or_si128(
        _mm_and_si128(_mm_slli_epi32::<1>(af), as_),
        _mm_and_si128(af, _mm_set1_epi32(1)),
    );

    // compute scaling factor
    let ss = _mm_div_ps(_mm_set1_ps(65535.0), _mm_cvtepi32_ps(as_));

    // convert to RGB in fixed point
    let rf = _mm_add_epi32(yf, _mm_sub_epi32(cof, cgf));
    let gf = _mm_add_epi32(yf, cgf);
    let bf = _mm_sub_epi32(yf, _mm_add_epi32(cof, cgf));

    // rounded signed float->int
    let rr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(rf), ss));
    let gr = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(gf), ss));
    let br = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(bf), ss));
    let ar = _mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(af), ss));

    // mix r/b and g/a to make 16-bit unpack easier
    let rbr = _mm_or_si128(_mm_and_si128(rr, _mm_set1_epi32(0xffff)), _mm_slli_epi32::<16>(br));
    let gar = _mm_or_si128(_mm_and_si128(gr, _mm_set1_epi32(0xffff)), _mm_slli_epi32::<16>(ar));

    // pack r/g/b/a using 16-bit unpacks
    let res_0 = _mm_unpacklo_epi16(rbr, gar);
    let res_1 = _mm_unpackhi_epi16(rbr, gar);

    store(&mut data[0..2], res_0);
    store(&mut data[2..4], res_1);
}
