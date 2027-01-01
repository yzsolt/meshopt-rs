use super::{Pod, to_u16x4};

use std::arch::aarch64::*;

/// Loads 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn load<T: Pod>(data: &[T]) -> int32x4_t {
    assert!(std::mem::size_of_val(data) == 16);
    // SAFETY: `data` is 16 bytes long
    unsafe { vld1q_s32(data.as_ptr() as *const i32) }
}

/// Stores 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn store<T: Pod>(data: &mut [T], v: int32x4_t) {
    assert!(std::mem::size_of_val(data) == 16);
    // SAFETY: `data` is 16 bytes long, and any bit pattern is valid
    unsafe { vst1q_s32(data.as_mut_ptr() as *mut i32, v) }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_filter_oct_simd_8(data: &mut [[u8; 4]; 4]) {
    let sign = vdupq_n_s32(0x80000000u32 as i32);

    let n4 = load(data);

    // sign-extends each of x,y in [x y ? ?] with arithmetic shifts
    let xf = vshrq_n_s32::<24>(vshlq_n_s32::<24>(n4));
    let yf = vshrq_n_s32::<24>(vshlq_n_s32::<16>(n4));

    // unpack z; note that z is unsigned so we technically don't need to sign extend it
    let zf = vshrq_n_s32::<24>(vshlq_n_s32::<8>(n4));

    // convert x and y to floats and reconstruct z; this assumes zf encodes 1.f at the same bit count
    let mut x = vcvtq_f32_s32(xf);
    let mut y = vcvtq_f32_s32(yf);
    let z = vsubq_f32(vcvtq_f32_s32(zf), vaddq_f32(vabsq_f32(x), vabsq_f32(y)));

    // fixup octahedral coordinates for z<0
    let t = vminq_f32(z, vdupq_n_f32(0.0));

    x = vaddq_f32(
        x,
        vreinterpretq_f32_s32(veorq_s32(
            vreinterpretq_s32_f32(t),
            vandq_s32(vreinterpretq_s32_f32(x), sign),
        )),
    );
    y = vaddq_f32(
        y,
        vreinterpretq_f32_s32(veorq_s32(
            vreinterpretq_s32_f32(t),
            vandq_s32(vreinterpretq_s32_f32(y), sign),
        )),
    );

    // compute normal length & scale
    let ll = vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z);
    let rl = vrsqrteq_f32(ll);
    let s = vmulq_f32(vdupq_n_f32(127.0), rl);

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 8 bits so we can omit the subtraction
    let fsnap = vdupq_n_f32((3 << 22) as f32);

    let xr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, x, s));
    let yr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, y, s));
    let zr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, z, s));

    // combine xr/yr/zr into final value
    let mut res = vsliq_n_s32::<8>(xr, vsliq_n_s32::<8>(yr, zr));
    res = vbslq_s32(vdupq_n_u32(0xff000000), n4, res);

    store(data, res);
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_filter_oct_simd_16(data: &mut [[u16; 4]; 4]) {
    let sign = vdupq_n_s32(0x80000000u32 as i32);

    let n4_0 = load(&data[0..2]);
    let n4_1 = load(&data[2..4]);

    // gather both x/y 16-bit pairs in each 32-bit lane
    let n4 = vuzpq_s32(n4_0, n4_1).0;

    // sign-extends each of x,y in [x y] with arithmetic shifts
    let xf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(n4));
    let yf = vshrq_n_s32::<16>(n4);

    // unpack z; note that z is unsigned so we don't need to sign extend it
    let z4 = vuzpq_s32(n4_0, n4_1).1;
    let zf = vandq_s32(z4, vdupq_n_s32(0x7fff));

    // convert x and y to floats and reconstruct z; this assumes zf encodes 1.f at the same bit count
    let mut x = vcvtq_f32_s32(xf);
    let mut y = vcvtq_f32_s32(yf);
    let z = vsubq_f32(vcvtq_f32_s32(zf), vaddq_f32(vabsq_f32(x), vabsq_f32(y)));

    // fixup octahedral coordinates for z<0
    let t = vminq_f32(z, vdupq_n_f32(0.0));

    x = vaddq_f32(
        x,
        vreinterpretq_f32_s32(veorq_s32(
            vreinterpretq_s32_f32(t),
            vandq_s32(vreinterpretq_s32_f32(x), sign),
        )),
    );
    y = vaddq_f32(
        y,
        vreinterpretq_f32_s32(veorq_s32(
            vreinterpretq_s32_f32(t),
            vandq_s32(vreinterpretq_s32_f32(y), sign),
        )),
    );

    // compute normal length & scale
    let ll = vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z);
    let s = vdivq_f32(vdupq_n_f32(32767.0), vsqrtq_f32(ll));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 16 bits so we can omit the subtraction
    let fsnap = vdupq_n_f32((3 << 22) as f32);

    let xr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, x, s));
    let yr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, y, s));
    let zr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, z, s));

    // mix x/z and y/0 to make 16-bit unpack easier
    let xzr = vsliq_n_s32::<16>(xr, zr);
    let y0r = vandq_s32(yr, vdupq_n_s32(0xffff));

    // pack x/y/z using 16-bit unpacks; note that this has 0 where we should have .w
    let mut res_0 = vreinterpretq_s32_s16(vzipq_s16(vreinterpretq_s16_s32(xzr), vreinterpretq_s16_s32(y0r)).0);
    let mut res_1 = vreinterpretq_s32_s16(vzipq_s16(vreinterpretq_s16_s32(xzr), vreinterpretq_s16_s32(y0r)).1);

    // patch in .w
    res_0 = vbslq_s32(vreinterpretq_u32_u64(vdupq_n_u64(0xffff000000000000)), n4_0, res_0);
    res_1 = vbslq_s32(vreinterpretq_u32_u64(vdupq_n_u64(0xffff000000000000)), n4_1, res_1);

    store(&mut data[0..2], res_0);
    store(&mut data[2..4], res_1);
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_filter_quat_simd(data: &mut [[u16; 4]; 4]) {
    let scale = 32767.0 / 2.0f32.sqrt();

    let q4_0 = load(&data[0..2]);
    let q4_1 = load(&data[2..4]);

    // gather both x/y 16-bit pairs in each 32-bit lane
    let q4_xy = vuzpq_s32(q4_0, q4_1).0;
    let q4_zc = vuzpq_s32(q4_0, q4_1).1;

    // sign-extends each of x,y in [x y] with arithmetic shifts
    let xf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(q4_xy));
    let yf = vshrq_n_s32::<16>(q4_xy);
    let zf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(q4_zc));
    let cf = vshrq_n_s32::<16>(q4_zc);

    // get a floating-point scaler using zc with bottom 2 bits set to 1 (which represents 1.f)
    let sf = vorrq_s32(cf, vdupq_n_s32(3));
    let s = vcvtq_f32_s32(sf);

    // convert x/y/z to floating point (unscaled! implied scale of 1/sqrt(2.f) * 1/sf)
    let x = vcvtq_f32_s32(xf);
    let y = vcvtq_f32_s32(yf);
    let z = vcvtq_f32_s32(zf);

    // reconstruct w as a square root (unscaled); we clamp to 0.f to avoid NaN due to precision errors
    let ws = vmulq_f32(s, s);
    let ww = vsubq_f32(vaddq_f32(ws, ws), vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z));
    let w = vsqrtq_f32(vmaxq_f32(ww, vdupq_n_f32(0.0)));

    // compute final scale; note that all computations above are unscaled
    // we need to divide by sf to get out of fixed point, divide by sqrt(2) to renormalize and multiply by 32767 to get to int16 range
    let ss = vdivq_f32(vdupq_n_f32(scale), s);

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 16 bits so we can omit the subtraction
    let fsnap = vdupq_n_f32((3 << 22) as f32);

    let xr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, x, ss));
    let yr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, y, ss));
    let zr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, z, ss));
    let wr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, w, ss));

    // mix x/z and w/y to make 16-bit unpack easier
    let xzr = vsliq_n_s32::<16>(xr, zr);
    let wyr = vsliq_n_s32::<16>(wr, yr);

    // pack x/y/z/w using 16-bit unpacks; we pack wxyz by default (for qc=0)
    let res_0 = vreinterpretq_u64_s16(vzipq_s16(vreinterpretq_s16_s32(wyr), vreinterpretq_s16_s32(xzr)).0);
    let res_1 = vreinterpretq_u64_s16(vzipq_s16(vreinterpretq_s16_s32(wyr), vreinterpretq_s16_s32(xzr)).1);

    // rotate and store
    let res = [
        vgetq_lane_u64::<0>(res_0),
        vgetq_lane_u64::<1>(res_0),
        vgetq_lane_u64::<0>(res_1),
        vgetq_lane_u64::<1>(res_1),
    ];
    for (q, res) in data.iter_mut().zip(res) {
        *q = to_u16x4(res.rotate_left((q[3] as u32) << 4));
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_filter_color_simd_8(data: &mut [[u8; 4]; 4]) {
    let c4 = load(data);

    // unpack y/co/cg/a (co/cg are sign extended with arithmetic shifts)
    let yf = vandq_s32(c4, vdupq_n_s32(0xff));
    let cof = vshrq_n_s32::<24>(vshlq_n_s32::<16>(c4));
    let cgf = vshrq_n_s32::<24>(vshlq_n_s32::<8>(c4));
    let mut af = vreinterpretq_s32_u32(vshrq_n_u32::<24>(vreinterpretq_u32_s32(c4)));

    // recover scale from alpha high bit
    let mut as_ = af;
    as_ = vorrq_s32(as_, vshrq_n_s32::<1>(as_));
    as_ = vorrq_s32(as_, vshrq_n_s32::<2>(as_));
    as_ = vorrq_s32(as_, vshrq_n_s32::<4>(as_));

    // expand alpha by one bit to match other components
    af = vorrq_s32(vandq_s32(vshlq_n_s32::<1>(af), as_), vandq_s32(af, vdupq_n_s32(1)));

    // compute scaling factor
    let ss = vmulq_f32(vdupq_n_f32(255.0), vrecpeq_f32(vcvtq_f32_s32(as_)));

    // convert to RGB in fixed point
    let rf = vaddq_s32(yf, vsubq_s32(cof, cgf));
    let gf = vaddq_s32(yf, cgf);
    let bf = vsubq_s32(yf, vaddq_s32(cof, cgf));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 8 bits so we can omit the subtraction
    let fsnap = vdupq_n_f32((3 << 22) as f32);

    let rr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(rf), ss));
    let gr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(gf), ss));
    let br = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(bf), ss));
    let ar = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(af), ss));

    // repack rgba into final value
    let res = vsliq_n_s32::<8>(rr, vsliq_n_s32::<8>(gr, vsliq_n_s32::<8>(br, ar)));

    store(data, res);
}

#[inline]
#[target_feature(enable = "neon")]
pub fn decode_filter_color_simd_16(data: &mut [[u16; 4]; 4]) {
    let c4_0 = load(&data[0..2]);
    let c4_1 = load(&data[2..4]);

    // gather both y/co 16-bit pairs in each 32-bit lane
    let c4_yco = vuzpq_s32(c4_0, c4_1).0;
    let c4_cga = vuzpq_s32(c4_0, c4_1).1;

    // unpack y/co/cg/a components (co/cg are sign extended with arithmetic shifts)
    let yf = vandq_s32(c4_yco, vdupq_n_s32(0xffff));
    let cof = vshrq_n_s32::<16>(c4_yco);
    let cgf = vshrq_n_s32::<16>(vshlq_n_s32::<16>(c4_cga));
    let mut af = vreinterpretq_s32_u32(vshrq_n_u32::<16>(vreinterpretq_u32_s32(c4_cga)));

    // recover scale from alpha high bit
    let mut as_ = af;
    as_ = vorrq_s32(as_, vshrq_n_s32::<1>(as_));
    as_ = vorrq_s32(as_, vshrq_n_s32::<2>(as_));
    as_ = vorrq_s32(as_, vshrq_n_s32::<4>(as_));
    as_ = vorrq_s32(as_, vshrq_n_s32::<8>(as_));

    // expand alpha by one bit to match other components
    af = vorrq_s32(vandq_s32(vshlq_n_s32::<1>(af), as_), vandq_s32(af, vdupq_n_s32(1)));

    // compute scaling factor
    let ss = vdivq_f32(vdupq_n_f32(65535.0), vcvtq_f32_s32(as_));

    // convert to RGB in fixed point
    let rf = vaddq_s32(yf, vsubq_s32(cof, cgf));
    let gf = vaddq_s32(yf, cgf);
    let bf = vsubq_s32(yf, vaddq_s32(cof, cgf));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 16 bits so we can omit the subtraction
    let fsnap = vdupq_n_f32((3 << 22) as f32);

    let rr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(rf), ss));
    let gr = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(gf), ss));
    let br = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(bf), ss));
    let ar = vreinterpretq_s32_f32(vfmaq_f32(fsnap, vcvtq_f32_s32(af), ss));

    // mix r/b and g/a to make 16-bit unpack easier
    let rbr = vsliq_n_s32::<16>(rr, br);
    let gar = vsliq_n_s32::<16>(gr, ar);

    // pack r/g/b/a using 16-bit unpacks
    let res_0 = vreinterpretq_s32_s16(vzipq_s16(vreinterpretq_s16_s32(rbr), vreinterpretq_s16_s32(gar)).0);
    let res_1 = vreinterpretq_s32_s16(vzipq_s16(vreinterpretq_s16_s32(rbr), vreinterpretq_s16_s32(gar)).1);

    store(&mut data[0..2], res_0);
    store(&mut data[2..4], res_1);
}
