use super::{Pod, to_u16x4};

use std::arch::wasm32::*;

fn wasmx_unpacklo_v16x8(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b)
}

fn wasmx_unpackhi_v16x8(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b)
}

fn wasmx_unziplo_v32x4(a: v128, b: v128) -> v128 {
    i32x4_shuffle::<0, 2, 4, 6>(a, b)
}

fn wasmx_unziphi_v32x4(a: v128, b: v128) -> v128 {
    i32x4_shuffle::<1, 3, 5, 7>(a, b)
}

/// Loads 16 bytes.
#[inline]
fn load<T: Pod>(data: &[T]) -> v128 {
    assert!(std::mem::size_of_val(data) == 16);
    // SAFETY: `data` is 16 bytes long
    unsafe { v128_load(data.as_ptr() as *const v128) }
}

/// Stores 16 bytes.
#[inline]
fn store<T: Pod>(data: &mut [T], v: v128) {
    assert!(std::mem::size_of_val(data) == 16);
    // SAFETY: `data` is 16 bytes long, and any bit pattern is valid
    unsafe { v128_store(data.as_mut_ptr() as *mut v128, v) }
}

#[inline]
pub fn decode_filter_oct_simd_8(data: &mut [[u8; 4]; 4]) {
    let sign = f32x4_splat(-0.0);

    let n4 = load(data);

    // sign-extends each of x,y in [x y ? ?] with arithmetic shifts
    let xf = i32x4_shr(i32x4_shl(n4, 24), 24);
    let yf = i32x4_shr(i32x4_shl(n4, 16), 24);

    // unpack z; note that z is unsigned so we technically don't need to sign extend it
    let zf = i32x4_shr(i32x4_shl(n4, 8), 24);

    // convert x and y to floats and reconstruct z; this assumes zf encodes 1.f at the same bit count
    let mut x = f32x4_convert_i32x4(xf);
    let mut y = f32x4_convert_i32x4(yf);
    let z = f32x4_sub(f32x4_convert_i32x4(zf), f32x4_add(f32x4_abs(x), f32x4_abs(y)));

    // fixup octahedral coordinates for z<0
    // note: i32x4_min with 0 is equivalent to f32x4_min
    let t = i32x4_min(z, i32x4_splat(0));

    x = f32x4_add(x, v128_xor(t, v128_and(x, sign)));
    y = f32x4_add(y, v128_xor(t, v128_and(y, sign)));

    // compute normal length & scale
    let ll = f32x4_add(f32x4_mul(x, x), f32x4_add(f32x4_mul(y, y), f32x4_mul(z, z)));
    let s = f32x4_div(f32x4_splat(127.0), f32x4_sqrt(ll));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 8 bits so we can omit the subtraction
    let fsnap = f32x4_splat((3 << 22) as f32);

    let xr = f32x4_add(f32x4_mul(x, s), fsnap);
    let yr = f32x4_add(f32x4_mul(y, s), fsnap);
    let zr = f32x4_add(f32x4_mul(z, s), fsnap);

    // combine xr/yr/zr into final value
    let mut res = v128_and(n4, i32x4_splat(0xff000000u32 as i32));
    res = v128_or(res, v128_and(xr, i32x4_splat(0xff)));
    res = v128_or(res, i32x4_shl(v128_and(yr, i32x4_splat(0xff)), 8));
    res = v128_or(res, i32x4_shl(v128_and(zr, i32x4_splat(0xff)), 16));

    store(data, res);
}

#[inline]
pub fn decode_filter_oct_simd_16(data: &mut [[u16; 4]; 4]) {
    let sign = f32x4_splat(-0.0);
    let zmask = i32x4_splat(0x7fff);

    let n4_0 = load(&data[0..2]);
    let n4_1 = load(&data[2..4]);

    // gather both x/y 16-bit pairs in each 32-bit lane
    let n4 = wasmx_unziplo_v32x4(n4_0, n4_1);

    // sign-extends each of x,y in [x y] with arithmetic shifts
    let xf = i32x4_shr(i32x4_shl(n4, 16), 16);
    let yf = i32x4_shr(n4, 16);

    // unpack z; note that z is unsigned so we don't need to sign extend it
    let z4 = wasmx_unziphi_v32x4(n4_0, n4_1);
    let zf = v128_and(z4, zmask);

    // convert x and y to floats and reconstruct z; this assumes zf encodes 1.f at the same bit count
    let mut x = f32x4_convert_i32x4(xf);
    let mut y = f32x4_convert_i32x4(yf);
    let z = f32x4_sub(f32x4_convert_i32x4(zf), f32x4_add(f32x4_abs(x), f32x4_abs(y)));

    // fixup octahedral coordinates for z<0
    // note: i32x4_min with 0 is equivalent to f32x4_min
    let t = i32x4_min(z, i32x4_splat(0));

    x = f32x4_add(x, v128_xor(t, v128_and(x, sign)));
    y = f32x4_add(y, v128_xor(t, v128_and(y, sign)));

    // compute normal length & scale
    let ll = f32x4_add(f32x4_mul(x, x), f32x4_add(f32x4_mul(y, y), f32x4_mul(z, z)));
    let s = f32x4_div(f32x4_splat(32767.0), f32x4_sqrt(ll));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 16 bits so we can omit the subtraction
    let fsnap = f32x4_splat((3 << 22) as f32);

    let xr = f32x4_add(f32x4_mul(x, s), fsnap);
    let yr = f32x4_add(f32x4_mul(y, s), fsnap);
    let zr = f32x4_add(f32x4_mul(z, s), fsnap);

    // mix x/z and y/0 to make 16-bit unpack easier
    let xzr = v128_or(v128_and(xr, i32x4_splat(0xffff)), i32x4_shl(zr, 16));
    let y0r = v128_and(yr, i32x4_splat(0xffff));

    // pack x/y/z using 16-bit unpacks; note that this has 0 where we should have .w
    let mut res_0 = wasmx_unpacklo_v16x8(xzr, y0r);
    let mut res_1 = wasmx_unpackhi_v16x8(xzr, y0r);

    // patch in .w
    res_0 = v128_or(res_0, v128_and(n4_0, u64x2_splat(0xffff000000000000)));
    res_1 = v128_or(res_1, v128_and(n4_1, u64x2_splat(0xffff000000000000)));

    store(&mut data[0..2], res_0);
    store(&mut data[2..4], res_1);
}

#[inline]
pub fn decode_filter_quat_simd(data: &mut [[u16; 4]; 4]) {
    let scale = 32767.0 / 2.0f32.sqrt();

    let q4_0 = load(&data[0..2]);
    let q4_1 = load(&data[2..4]);

    // gather both x/y 16-bit pairs in each 32-bit lane
    let q4_xy = wasmx_unziplo_v32x4(q4_0, q4_1);
    let q4_zc = wasmx_unziphi_v32x4(q4_0, q4_1);

    // sign-extends each of x,y in [x y] with arithmetic shifts
    let xf = i32x4_shr(i32x4_shl(q4_xy, 16), 16);
    let yf = i32x4_shr(q4_xy, 16);
    let zf = i32x4_shr(i32x4_shl(q4_zc, 16), 16);
    let cf = i32x4_shr(q4_zc, 16);

    // get a floating-point scaler using zc with bottom 2 bits set to 1 (which represents 1.f)
    let sf = v128_or(cf, i32x4_splat(3));
    let s = f32x4_convert_i32x4(sf);

    // convert x/y/z to floating point (unscaled! implied scale of 1/sqrt(2.f) * 1/sf)
    let x = f32x4_convert_i32x4(xf);
    let y = f32x4_convert_i32x4(yf);
    let z = f32x4_convert_i32x4(zf);

    // reconstruct w as a square root (unscaled); we clamp to 0.f to avoid NaN due to precision errors
    // note: i32x4_max with 0 is equivalent to f32x4_max
    let ws = f32x4_mul(s, s);
    let ww = f32x4_sub(
        f32x4_add(ws, ws),
        f32x4_add(f32x4_mul(x, x), f32x4_add(f32x4_mul(y, y), f32x4_mul(z, z))),
    );
    let w = f32x4_sqrt(i32x4_max(ww, i32x4_splat(0)));

    // compute final scale; note that all computations above are unscaled
    // we need to divide by sf to get out of fixed point, divide by sqrt(2) to renormalize and multiply by 32767 to get to int16 range
    let ss = f32x4_div(f32x4_splat(scale), s);

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 16 bits so we can omit the subtraction
    let fsnap = f32x4_splat((3 << 22) as f32);

    let xr = f32x4_add(f32x4_mul(x, ss), fsnap);
    let yr = f32x4_add(f32x4_mul(y, ss), fsnap);
    let zr = f32x4_add(f32x4_mul(z, ss), fsnap);
    let wr = f32x4_add(f32x4_mul(w, ss), fsnap);

    // mix x/z and w/y to make 16-bit unpack easier
    let xzr = v128_or(v128_and(xr, i32x4_splat(0xffff)), i32x4_shl(zr, 16));
    let wyr = v128_or(v128_and(wr, i32x4_splat(0xffff)), i32x4_shl(yr, 16));

    // pack x/y/z/w using 16-bit unpacks; we pack wxyz by default (for qc=0)
    let res_0 = wasmx_unpacklo_v16x8(wyr, xzr);
    let res_1 = wasmx_unpackhi_v16x8(wyr, xzr);

    // rotate and store
    let res = [
        u64x2_extract_lane::<0>(res_0),
        u64x2_extract_lane::<1>(res_0),
        u64x2_extract_lane::<0>(res_1),
        u64x2_extract_lane::<1>(res_1),
    ];
    for (q, res) in data.iter_mut().zip(res) {
        *q = to_u16x4(res.rotate_left((q[3] as u32) << 4));
    }
}

#[inline]
pub fn decode_filter_color_simd_8(data: &mut [[u8; 4]; 4]) {
    let c4 = load(data);

    // unpack y/co/cg/a (co/cg are sign extended with arithmetic shifts)
    let yf = v128_and(c4, i32x4_splat(0xff));
    let cof = i32x4_shr(i32x4_shl(c4, 16), 24);
    let cgf = i32x4_shr(i32x4_shl(c4, 8), 24);
    let mut af = u32x4_shr(c4, 24);

    // recover scale from alpha high bit
    let mut as_ = af;
    as_ = v128_or(as_, i32x4_shr(as_, 1));
    as_ = v128_or(as_, i32x4_shr(as_, 2));
    as_ = v128_or(as_, i32x4_shr(as_, 4));

    // expand alpha by one bit to match other components
    af = v128_or(v128_and(i32x4_shl(af, 1), as_), v128_and(af, i32x4_splat(1)));

    // compute scaling factor
    let ss = f32x4_div(f32x4_splat(255.0), f32x4_convert_i32x4(as_));

    // convert to RGB in fixed point
    let rf = i32x4_add(yf, i32x4_sub(cof, cgf));
    let gf = i32x4_add(yf, cgf);
    let bf = i32x4_sub(yf, i32x4_add(cof, cgf));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 8 bits so we can omit the subtraction
    let fsnap = f32x4_splat((3 << 22) as f32);

    let rr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(rf), ss), fsnap);
    let gr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(gf), ss), fsnap);
    let br = f32x4_add(f32x4_mul(f32x4_convert_i32x4(bf), ss), fsnap);
    let ar = f32x4_add(f32x4_mul(f32x4_convert_i32x4(af), ss), fsnap);

    // repack rgba into final value
    let mut res = v128_and(rr, i32x4_splat(0xff));
    res = v128_or(res, i32x4_shl(v128_and(gr, i32x4_splat(0xff)), 8));
    res = v128_or(res, i32x4_shl(v128_and(br, i32x4_splat(0xff)), 16));
    res = v128_or(res, i32x4_shl(ar, 24));

    store(data, res);
}

#[inline]
pub fn decode_filter_color_simd_16(data: &mut [[u16; 4]; 4]) {
    let c4_0 = load(&data[0..2]);
    let c4_1 = load(&data[2..4]);

    // gather both y/co 16-bit pairs in each 32-bit lane
    let c4_yco = wasmx_unziplo_v32x4(c4_0, c4_1);
    let c4_cga = wasmx_unziphi_v32x4(c4_0, c4_1);

    // unpack y/co/cg/a components (co/cg are sign extended with arithmetic shifts)
    let yf = v128_and(c4_yco, i32x4_splat(0xffff));
    let cof = i32x4_shr(c4_yco, 16);
    let cgf = i32x4_shr(i32x4_shl(c4_cga, 16), 16);
    let mut af = u32x4_shr(c4_cga, 16);

    // recover scale from alpha high bit
    let mut as_ = af;
    as_ = v128_or(as_, i32x4_shr(as_, 1));
    as_ = v128_or(as_, i32x4_shr(as_, 2));
    as_ = v128_or(as_, i32x4_shr(as_, 4));
    as_ = v128_or(as_, i32x4_shr(as_, 8));

    // expand alpha by one bit to match other components
    af = v128_or(v128_and(i32x4_shl(af, 1), as_), v128_and(af, i32x4_splat(1)));

    // compute scaling factor
    let ss = f32x4_div(f32x4_splat(65535.0), f32x4_convert_i32x4(as_));

    // convert to RGB in fixed point
    let rf = i32x4_add(yf, i32x4_sub(cof, cgf));
    let gf = i32x4_add(yf, cgf);
    let bf = i32x4_sub(yf, i32x4_add(cof, cgf));

    // fast rounded signed float->int: addition triggers renormalization after which mantissa stores the integer value
    // note: the result is offset by 0x4B40_0000, but we only need the low 16 bits so we can omit the subtraction
    let fsnap = f32x4_splat((3 << 22) as f32);

    let rr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(rf), ss), fsnap);
    let gr = f32x4_add(f32x4_mul(f32x4_convert_i32x4(gf), ss), fsnap);
    let br = f32x4_add(f32x4_mul(f32x4_convert_i32x4(bf), ss), fsnap);
    let ar = f32x4_add(f32x4_mul(f32x4_convert_i32x4(af), ss), fsnap);

    // mix r/b and g/a to make 16-bit unpack easier
    let rbr = v128_or(v128_and(rr, i32x4_splat(0xffff)), i32x4_shl(br, 16));
    let gar = v128_or(v128_and(gr, i32x4_splat(0xffff)), i32x4_shl(ar, 16));

    // pack r/g/b/a using 16-bit unpacks
    let res_0 = wasmx_unpacklo_v16x8(rbr, gar);
    let res_1 = wasmx_unpackhi_v16x8(rbr, gar);

    store(&mut data[0..2], res_0);
    store(&mut data[2..4], res_1);
}
