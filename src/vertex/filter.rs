//! Vertex buffer filters
//!
//! These functions can be used to filter output of [decode_vertex_buffer](crate::vertex::buffer::decode_vertex_buffer) in-place.
//!
//! Mainly useful in combination with the `EXT_meshopt_compression` glTF extension.

#[cfg(any(
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd;

use crate::{
    quantize::{quantize_snorm, quantize_unorm},
    util::zero_inverse,
};

macro_rules! impl_decode_filter_oct_scalar {
    ($name:ident, $dest:ty, $signed_dest:ty) => {
        #[allow(dead_code)] // only used by tests if SIMD is available
        fn $name(data: &mut [[$dest; 4]]) {
            const MAX: f32 = ((1 << (std::mem::size_of::<$dest>() * 8 - 1)) - 1) as f32;

            for v in data {
                // convert x and y to floats and reconstruct z; this assumes zf encodes 1.0 at the same bit count
                let (mut x, mut y, mut z) = (
                    v[0] as $signed_dest as f32,
                    v[1] as $signed_dest as f32,
                    v[2] as $signed_dest as f32,
                );

                z = z - x.abs() - y.abs();

                // fixup octahedral coordinates for z<0
                let t = z.min(0.0);

                x += if x >= 0.0 { t } else { -t };
                y += if y >= 0.0 { t } else { -t };

                // compute normal length & scale
                let l = (x * x + y * y + z * z).sqrt();
                let s = MAX / l;

                // rounded signed float->int
                let xf = (x * s + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let yf = (y * s + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let zf = (z * s + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;

                v[0] = xf as $dest;
                v[1] = yf as $dest;
                v[2] = zf as $dest;
            }
        }
    };
}

impl_decode_filter_oct_scalar!(decode_filter_oct_scalar_8, u8, i8);
impl_decode_filter_oct_scalar!(decode_filter_oct_scalar_16, u16, i16);

#[allow(dead_code)] // only used by tests if SIMD is available
fn decode_filter_quat_scalar(data: &mut [[u16; 4]]) {
    let scale = 32767.0 / 2.0f32.sqrt();

    for q in data {
        // recover scale from the high byte/word of the component
        let sf = q[3] as i16 as i32 | 3;
        let s = sf as f32;

        // convert x/y/z to floating point (unscaled! implied scale of 1/sqrt(2.0) * 1/sf)
        let x = q[0] as i16 as f32;
        let y = q[1] as i16 as f32;
        let z = q[2] as i16 as f32;

        // reconstruct w as a square root (unscaled); we clamp to 0.0 to avoid NaN due to precision errors
        let ws = s * s;
        let ww = ws * 2.0 - x * x - y * y - z * z;
        let w = ww.max(0.0).sqrt();

        // compute final scale; note that all computations above are unscaled
        // we need to divide by sf to get out of fixed point, divide by sqrt(2) to renormalize and multiply by 32767 to get to int16 range
        let ss = scale / s;

        // rounded signed float->int
        let xf = (x * ss + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let yf = (y * ss + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let zf = (z * ss + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let wf = (w * ss + 0.5) as i32;

        let qc = (q[3] & 3) as usize;

        // output order is dictated by input index
        q[(qc + 1) & 3] = (xf as i16) as u16;
        q[(qc + 2) & 3] = (yf as i16) as u16;
        q[(qc + 3) & 3] = (zf as i16) as u16;
        q[(qc + 0) & 3] = (wf as i16) as u16;
    }
}

fn decode_filter_exp_scalar(data: &mut [u32]) {
    for v in data {
        // decode mantissa and exponent
        let m = (*v << 8) as i32 >> 8;
        let e = *v as i32 >> 24;

        // optimized version of ldexp(float(m), e)
        let ui = ((e + 127) as u32) << 23;
        let f = f32::from_bits(ui) * m as f32;

        *v = f.to_bits();
    }
}

macro_rules! impl_decode_filter_color_scalar {
    ($name:ident, $dest:ty, $signed_dest:ty) => {
        #[allow(dead_code)] // only used by tests if SIMD is available
        fn $name(data: &mut [[$dest; 4]]) {
            const MAX: f32 = ((1 << (std::mem::size_of::<$dest>() * 8)) - 1) as f32;

            for v in data {
                // recover scale from alpha high bit
                let mut as_ = v[3] as i32;
                as_ |= as_ >> 1;
                as_ |= as_ >> 2;
                as_ |= as_ >> 4;
                as_ |= as_ >> 8; // noop for 8-bit

                // convert to RGB in fixed point (co/cg are sign extended)
                let (y, co, cg) = (
                    v[0] as i32,
                    v[1] as $signed_dest as i32,
                    v[2] as $signed_dest as i32,
                );

                let r = y + co - cg;
                let g = y + cg;
                let b = y - co - cg;

                // expand alpha by one bit to match other components
                let mut a = v[3] as i32;
                a = ((a << 1) & as_) | (a & 1);

                // compute scaling factor
                let ss = MAX / as_ as f32;

                // rounded float->int
                let rf = (r as f32 * ss + 0.5) as i32;
                let gf = (g as f32 * ss + 0.5) as i32;
                let bf = (b as f32 * ss + 0.5) as i32;
                let af = (a as f32 * ss + 0.5) as i32;

                v[0] = rf as $dest;
                v[1] = gf as $dest;
                v[2] = bf as $dest;
                v[3] = af as $dest;
            }
        }
    };
}

impl_decode_filter_color_scalar!(decode_filter_color_scalar_8, u8, i8);
impl_decode_filter_color_scalar!(decode_filter_color_scalar_16, u16, i16);

/// Calls the SIMD variant of a filter if it's available, and the scalar one otherwise.
macro_rules! decode_filter {
    ($simd:ident, $scalar:ident, $data:expr) => {
        #[cfg(any(
            all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        simd::$simd($data);
        #[cfg(not(any(
            all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        $scalar($data);
    };
}

/// Decodes octahedral encoding of a unit vector with K-bit signed X/Y as an input; Z must store 1.0.
///
/// Each component is stored as an 8-bit normalized integer. W is preserved as is.
pub fn decode_filter_oct_8(data: &mut [[u8; 4]]) {
    decode_filter!(decode_filter_oct_simd_8, decode_filter_oct_scalar_8, data);
}

/// Decodes octahedral encoding of a unit vector with K-bit signed X/Y as an input; Z must store 1.0.
///
/// Each component is stored as a 16-bit normalized integer. W is preserved as is.
pub fn decode_filter_oct_16(data: &mut [[u16; 4]]) {
    decode_filter!(decode_filter_oct_simd_16, decode_filter_oct_scalar_16, data);
}

/// Decodes 3-component quaternion encoding with K-bit component encoding and a 2-bit component index indicating which component to reconstruct.
pub fn decode_filter_quat(data: &mut [[u16; 4]]) {
    decode_filter!(decode_filter_quat_simd, decode_filter_quat_scalar, data);
}

/// Decodes exponential encoding of floating-point data with 8-bit exponent and 24-bit integer mantissa as 2^E*M.
///
/// Each 32-bit component is decoded in isolation.
pub fn decode_filter_exp(data: &mut [u32]) {
    decode_filter_exp_scalar(data);
}

/// Decodes RGBA colors from YCoCg (+A) color encoding where RGB is converted to YCoCg space with K-bit component encoding, and A is stored using K-1 bits.
///
/// Each component is stored as an 8-bit normalized integer.
pub fn decode_filter_color_8(data: &mut [[u8; 4]]) {
    decode_filter!(decode_filter_color_simd_8, decode_filter_color_scalar_8, data);
}

/// Decodes RGBA colors from YCoCg (+A) color encoding where RGB is converted to YCoCg space with K-bit component encoding, and A is stored using K-1 bits.
///
/// Each component is stored as a 16-bit normalized integer.
pub fn decode_filter_color_16(data: &mut [[u16; 4]]) {
    decode_filter!(decode_filter_color_simd_16, decode_filter_color_scalar_16, data);
}

macro_rules! encode_filter_oct_scalar_impl {
    ($data_type:ty, $signed_data_type:ty, $bits: expr, $data:expr, $dest:expr) => {
        assert!((2..=16).contains(&$bits));
        assert!(std::mem::size_of::<$data_type>() == 2 || $bits <= 8);

        const STRIDE: usize = std::mem::size_of::<$data_type>() * 4;
        const BYTE_BITS: u32 = (STRIDE * 2) as u32;

        for (n, dest) in $data.zip($dest) {
            // octahedral encoding of a unit vector
            let mut nx = n[0];
            let mut ny = n[1];
            let nz = n[2];
            let nw = n[3];
            let nl = nx.abs() + ny.abs() + nz.abs();
            let ns = zero_inverse(nl);

            nx *= ns;
            ny *= ns;

            let u = if nz >= 0.0 {
                nx
            } else {
                (1.0 - ny.abs()) * if nx >= 0.0 { 1.0 } else { -1.0 }
            };
            let v = if nz >= 0.0 {
                ny
            } else {
                (1.0 - nx.abs()) * if ny >= 0.0 { 1.0 } else { -1.0 }
            };

            let fu = quantize_snorm(u, $bits);
            let fv = quantize_snorm(v, $bits);
            let fo = quantize_snorm(1.0, $bits);
            let fw = quantize_snorm(nw, BYTE_BITS);

            dest[0] = (fu as $signed_data_type) as $data_type;
            dest[1] = (fv as $signed_data_type) as $data_type;
            dest[2] = (fo as $signed_data_type) as $data_type;
            dest[3] = (fw as $signed_data_type) as $data_type;
        }
    };
}

/// Encodes unit vectors with K-bit (2 <= K <= 8) signed X/Y as an output.
///
/// Each component is stored as an 8-bit normalized integer. Z will store 1.0, W is preserved as is.
pub fn encode_filter_oct_8<'a>(
    destination: impl Iterator<Item = &'a mut [u8; 4]>,
    bits: u32,
    data: impl Iterator<Item = &'a [f32; 4]>,
) {
    encode_filter_oct_scalar_impl!(u8, i8, bits, data, destination);
}

/// Encodes unit vectors with K-bit (2 <= K <= 16) signed X/Y as an output.
///
/// Each component is stored as a 16-bit normalized integer. Z will store 1.0, W is preserved as is.
pub fn encode_filter_oct_16<'a>(
    destination: impl Iterator<Item = &'a mut [u16; 4]>,
    bits: u32,
    data: impl Iterator<Item = &'a [f32; 4]>,
) {
    encode_filter_oct_scalar_impl!(u16, i16, bits, data, destination);
}

/// Encodes unit quaternions with K-bit (4 <= K <= 16) component encoding.
///
/// Each component is stored as a 16-bit integer.
pub fn encode_filter_quat<'a>(
    destination: impl Iterator<Item = &'a mut [u16; 4]>,
    bits: u32,
    data: impl Iterator<Item = &'a [f32; 4]>,
) {
    assert!((4..=16).contains(&bits));

    let scaler = 2.0f32.sqrt();

    for (q, d) in data.zip(destination) {
        // establish maximum quaternion component
        let mut qc = 0;
        qc = if q[1].abs() > q[qc].abs() { 1 } else { qc };
        qc = if q[2].abs() > q[qc].abs() { 2 } else { qc };
        qc = if q[3].abs() > q[qc].abs() { 3 } else { qc };

        // we use double-cover properties to discard the sign
        let sign = if q[qc] < 0.0 { -1.0 } else { 1.0 };

        // note: we always encode a cyclical swizzle to be able to recover the order via rotation
        d[0] = quantize_snorm(q[(qc + 1) & 3] * scaler * sign, bits) as u16;
        d[1] = quantize_snorm(q[(qc + 2) & 3] * scaler * sign, bits) as u16;
        d[2] = quantize_snorm(q[(qc + 3) & 3] * scaler * sign, bits) as u16;
        d[3] = ((quantize_snorm(1.0, bits) & !3) | (qc as i32)) as u16;
    }
}

// optimized variant of frexp
fn optlog2(v: f32) -> i32 {
    let u = v.to_bits();
    // +1 accounts for implicit 1. in mantissa; zero and denormalized numbers will end up clamped to min_exp by calling code
    // this is important for shared exponent modes, as a zero component should not inflate the shared exponent
    ((u >> 23) & 0xff) as i32 - 127 + 1
}

// optimized variant of ldexp
fn optexp2(e: i32) -> f32 {
    let u = ((e + 127) as u32) << 23;
    f32::from_bits(u)
}

#[derive(Debug, PartialEq, Eq)]
pub enum EncodeExpMode {
    /// When encoding exponents, use separate values for each component (maximum quality)
    Separate,
    /// When encoding exponents, use shared value for all components of each vector (better compression)
    SharedVector,
    /// When encoding exponents, use shared value for each component of all vectors (best compression)
    SharedComponent,
    /// When encoding exponents, use separate values for each component, but clamp to 0 (good quality if very small values are not important)
    Clamped,
}

/// Encodes arbitrary (finite) floating-point data with 8-bit exponent and K-bit integer mantissa (1 <= K <= 24).
///
/// Exponent can be shared between all components of a given vector as defined by `N` (<= 64) or all values of a given component.
pub fn encode_filter_exp<'a, const N: usize>(
    destination: impl Iterator<Item = &'a mut [u32; N]>,
    bits: u32,
    data: impl Iterator<Item = &'a [f32; N]> + Clone,
    mode: EncodeExpMode,
) {
    assert!((1..=24).contains(&bits));
    assert!((1..=64).contains(&N));

    const MIN_EXP: i32 = -100;

    // used to track maximum exponent for EncodeExpMode::SharedComponent and zero exponent reuse for EncodeExpMode::Separate
    let mut component_exp = [if mode == EncodeExpMode::Separate { 0 } else { MIN_EXP }; N];

    if mode == EncodeExpMode::SharedComponent {
        for v in data.clone() {
            // use maximum exponent to encode values; this guarantees that mantissa is [-1, 1]
            for (c, ce) in v.iter().zip(component_exp.iter_mut()) {
                let e = optlog2(*c);
                *ce = (*ce).max(e);
            }
        }
    }

    for (v, d) in data.zip(destination) {
        let mut vector_exp = MIN_EXP;

        match mode {
            EncodeExpMode::SharedVector => {
                // use maximum exponent to encode values; this guarantees that mantissa is [-1, 1]
                for c in v {
                    let e = optlog2(*c);
                    vector_exp = vector_exp.max(e);
                }
            }
            EncodeExpMode::Separate => {
                for (c, ce) in v.iter().zip(component_exp.iter_mut()) {
                    let e = optlog2(*c);

                    // zero values inherit the last encoded exponent to keep the encoded data more compressible
                    if *c != 0.0 {
                        *ce = MIN_EXP.max(e);
                    }
                }
            }
            EncodeExpMode::Clamped => {
                for (c, ce) in v.iter().zip(component_exp.iter_mut()) {
                    let e = optlog2(*c);
                    *ce = 0.max(e);
                }
            }
            // the code below assumes component_exp is initialized outside of the loop
            EncodeExpMode::SharedComponent => {}
        }

        for ((vc, dc), ce) in v.iter().zip(d.iter_mut()).zip(component_exp) {
            let mut exp = if mode == EncodeExpMode::SharedVector {
                vector_exp
            } else {
                ce
            };

            // note that we additionally scale the mantissa to make it a K-bit signed integer (K-1 bits for magnitude)
            exp -= bits as i32 - 1;

            // compute renormalized rounded mantissa for each component
            let mmask = (1 << 24) - 1;
            let mmax = mmask >> 1;

            let m = (vc * optexp2(-exp) + if *vc >= 0.0 { 0.5 } else { -0.5 }) as i32;

            // clamp mantissa so that rounding away from zero doesn't overflow
            let m = m.min(mmax);

            *dc = ((m & mmask) as u32) | ((exp as u32) << 24);
        }
    }
}

macro_rules! encode_filter_color_scalar_impl {
    ($data_type:ty, $bits: expr, $data:expr, $dest:expr) => {
        assert!((2..=16).contains(&$bits));
        assert!(std::mem::size_of::<$data_type>() == 2 || $bits <= 8);

        for (c, dest) in $data.zip($dest) {
            let fr = quantize_unorm(c[0], $bits as i32);
            let fg = quantize_unorm(c[1], $bits as i32);
            let fb = quantize_unorm(c[2], $bits as i32);

            // YCoCg-R encoding with truncated Co/Cg ensures that decoding can be done using integers
            let fco = (fr - fb) / 2;
            let tmp = fb + fco;
            let fcg = (fg - tmp) / 2;
            let fy = tmp + fcg;

            // validate that R/G/B can be reconstructed with K bit integers
            assert!((((fy + fco - fcg) | (fy + fcg) | (fy - fco - fcg)) as u32) < (1 << $bits));

            // alpha: K-1-bit encoding with high bit set to 1
            let fa = (quantize_unorm(c[3], $bits as i32) >> 1) | (1 << ($bits - 1));

            dest[0] = fy as $data_type;
            dest[1] = fco as $data_type;
            dest[2] = fcg as $data_type;
            dest[3] = fa as $data_type;
        }
    };
}

/// Encodes RGBA color data by converting RGB to YCoCg color space with K-bit (2 <= K <= 8) component encoding; A is stored using K-1 bits.
///
/// Each component is stored as an 8-bit integer.
pub fn encode_filter_color_8<'a>(
    destination: impl Iterator<Item = &'a mut [u8; 4]>,
    bits: u32,
    data: impl Iterator<Item = &'a [f32; 4]>,
) {
    encode_filter_color_scalar_impl!(u8, bits, data, destination);
}

/// Encodes RGBA color data by converting RGB to YCoCg color space with K-bit (2 <= K <= 16) component encoding; A is stored using K-1 bits.
///
/// Each component is stored as a 16-bit integer.
pub fn encode_filter_color_16<'a>(
    destination: impl Iterator<Item = &'a mut [u16; 4]>,
    bits: u32,
    data: impl Iterator<Item = &'a [f32; 4]>,
) {
    encode_filter_color_scalar_impl!(u16, bits, data, destination);
}

#[cfg(test)]
mod test {
    use std::f32::consts::FRAC_1_SQRT_2;

    use super::*;

    #[test]
    fn test_decode_filter_oct_8() {
        const DATA: [[u8; 4]; 4] = [
            [0, 1, 127, 0],
            [0, 187, 127, 1],
            [255, 1, 127, 0],
            [14, 130, 127, 1],
        ];

        const EXPECTED: [[u8; 4]; 4] = [
            [0, 1, 127, 0],
            [0, 159, 82, 1],
            [255, 1, 127, 0],
            [1, 130, 241, 1],
        ];

        // Aligned by 4
        let mut full = [[0; 4]; 4];
        full.copy_from_slice(&DATA);
        decode_filter_oct_8(&mut full);
        assert_eq!(full, EXPECTED);

        // Tail processing for unaligned data
        let mut tail = [[0; 4]; 3];
        tail.copy_from_slice(&DATA[0..3]);
        decode_filter_oct_8(&mut tail);
        assert_eq!(tail, &EXPECTED[0..tail.len()]);
    }

    #[test]
    fn test_decode_filter_oct_12() {
        const DATA: [[u16; 4]; 4] = [
            [0, 1, 2047, 0],
            [0, 1870, 2047, 1],
            [2017, 1, 2047, 0],
            [14, 1300, 2047, 1],
        ];

        const EXPECTED: [[u16; 4]; 4] = [
            [0, 16, 32767, 0],
            [0, 32621, 3088, 1],
            [32764, 16, 471, 0],
            [307, 28541, 16093, 1],
        ];

        // Aligned by 4
        let mut full = [[0; 4]; 4];
        full.copy_from_slice(&DATA);
        decode_filter_oct_16(&mut full);
        assert_eq!(full, EXPECTED);

        // Tail processing for unaligned data
        let mut tail = [[0; 4]; 3];
        tail.copy_from_slice(&DATA[0..3]);
        decode_filter_oct_16(&mut tail);
        assert_eq!(tail, &EXPECTED[0..tail.len()]);
    }

    #[test]
    fn test_decode_filter_quat_12() {
        const DATA: [[u16; 4]; 4] = [
            [0, 1, 0, 0x7fc],
            [0, 1870, 0, 0x7fd],
            [2017, 1, 0, 0x7fe],
            [14, 1300, 0, 0x7ff],
        ];

        const EXPECTED: [[u16; 4]; 4] = [
            [32767, 0, 11, 0],
            [0, 25013, 0, 21166],
            [11, 0, 23504, 22830],
            [158, 14715, 0, 29277],
        ];

        // Aligned by 4
        let mut full = DATA;
        decode_filter_quat(&mut full);
        assert_eq!(full, EXPECTED);

        // Tail processing for unaligned data
        let mut tail = [[0; 4]; 3];
        tail.copy_from_slice(&DATA[0..3]);
        decode_filter_quat(&mut tail);
        assert_eq!(tail, &EXPECTED[0..tail.len()]);
    }

    #[test]
    fn test_decode_filter_exp() {
        const DATA: [u32; 4] = [0, 0xff000003, 0x02fffff7, 0xfe7fffff];
        const EXPECTED: [u32; 4] = [0, 0x3fc00000, 0xc2100000, 0x49fffffe];

        // Aligned by 4
        let mut full = DATA;
        decode_filter_exp(&mut full);
        assert_eq!(full, EXPECTED);

        // Tail processing for unaligned data
        let mut tail = [0; 3];
        tail.copy_from_slice(&DATA[0..3]);
        decode_filter_exp(&mut tail);
        assert_eq!(tail, &EXPECTED[0..tail.len()]);
    }

    #[test]
    fn test_encode_filter_oct_8() {
        const DATA: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [FRAC_1_SQRT_2, 0.0, 0.707168, 1.0],
            [-FRAC_1_SQRT_2, 0.0, -0.707168, 1.0],
        ];

        const EXPECTED: [[u8; 4]; 4] = [
            [0x7f, 0, 0x7f, 0],
            [0, 0x81, 0x7f, 0],
            [0x3f, 0, 0x7f, 0x7f],
            [0x81, 0x40, 0x7f, 0x7f],
        ];

        let mut encoded = [0u8; 4 * 4];
        encode_filter_oct_8(encoded.as_chunks_mut::<4>().0.iter_mut(), 8, DATA.iter());

        assert_eq!(encoded, *EXPECTED.iter().flatten().copied().collect::<Vec<_>>());

        let mut decoded = encoded;
        decode_filter_oct_8(decoded.as_chunks_mut::<4>().0);

        for (dat, dec) in DATA.iter().flatten().zip(decoded) {
            assert!((dec as i8 as f32 / 127.0 - dat).abs() < 1e-2);
        }
    }

    #[test]
    fn test_encode_filter_oct_12() {
        const DATA: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [FRAC_1_SQRT_2, 0.0, 0.707168, 1.0],
            [-FRAC_1_SQRT_2, 0.0, -0.707168, 1.0],
        ];

        const EXPECTED: [[u16; 4]; 4] = [
            [0x7ff, 0, 0x7ff, 0],
            [0, 0xf801, 0x7ff, 0],
            [0x3ff, 0, 0x7ff, 0x7fff],
            [0xf801, 0x400, 0x7ff, 0x7fff],
        ];

        let mut encoded = [0u16; 4 * 4];
        encode_filter_oct_16(encoded.as_chunks_mut::<4>().0.iter_mut(), 12, DATA.iter());

        assert_eq!(encoded, *EXPECTED.iter().flatten().copied().collect::<Vec<_>>());

        let mut decoded = encoded;
        decode_filter_oct_16(decoded.as_chunks_mut::<4>().0);

        for (dat, dec) in DATA.iter().flatten().zip(decoded) {
            assert!((dec as i16 as f32 / 32767.0 - dat).abs() < 1e-3);
        }
    }

    #[test]
    fn test_encode_filter_quat_12() {
        const DATA: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [FRAC_1_SQRT_2, 0.0, 0.0, 0.707168],
            [-FRAC_1_SQRT_2, 0.0, 0.0, -0.707168],
        ];

        const EXPECTED: [[u16; 4]; 4] = [
            [0, 0, 0, 0x7fc],
            [0, 0, 0, 0x7fd],
            [0x7ff, 0, 0, 0x7ff],
            [0x7ff, 0, 0, 0x7ff],
        ];

        let mut encoded = [0u16; 4 * 4];
        encode_filter_quat(encoded.as_chunks_mut::<4>().0.iter_mut(), 12, DATA.iter());

        assert_eq!(encoded, *EXPECTED.iter().flatten().copied().collect::<Vec<_>>());

        let mut decoded = encoded;
        decode_filter_quat(decoded.as_chunks_mut::<4>().0);

        for (dat, dec) in DATA.iter().zip(decoded.as_chunks::<4>().0) {
            let dx = dec[0] as f32 / 32767.0;
            let dy = dec[1] as f32 / 32767.0;
            let dz = dec[2] as f32 / 32767.0;
            let dw = dec[3] as f32 / 32767.0;

            let dp = dat[0] * dx + dat[1] * dy + dat[2] * dz + dat[3] * dw;

            assert!((dp.abs() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_encode_filter_quat_negative() {
        const DATA: [[f32; 4]; 2] = [[0.5, -0.5, 0.5, -0.5], [-0.1, 0.7, -0.1, -0.7]];

        let mut encoded = [[0u16; 4]; 2];
        encode_filter_quat(encoded.iter_mut(), 16, DATA.iter());

        let mut decoded = encoded;
        decode_filter_quat(&mut decoded);

        for (dat, dec) in DATA.iter().zip(decoded) {
            let dp: f32 = dat.iter().zip(dec).map(|(a, b)| a * (b as i16 as f32 / 32767.0)).sum();

            assert!((dp.abs() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_encode_filter_exp() {
        const DATA: [[f32; 2]; 2] = [[1.0, -23.4], [-0.1, 11.0]];

        // separate exponents: each component gets its own value
        const EXPECTED1: [[u32; 2]; 2] = [[0xf3002000, 0xf7ffd133], [0xefffcccd, 0xf6002c00]];

        // shared exponents (vector): all components of each vector get the same value
        const EXPECTED2: [[u32; 2]; 2] = [[0xf7000200, 0xf7ffd133], [0xf6ffff9a, 0xf6002c00]];

        // shared exponents (component): each component gets the same value across all vectors
        const EXPECTED3: [[u32; 2]; 2] = [[0xf3002000, 0xf7ffd133], [0xf3fffccd, 0xf7001600]];

        let mut encoded1 = [[0u32; 2]; 2];
        encode_filter_exp::<2>(encoded1.iter_mut(), 15, DATA.iter(), EncodeExpMode::Separate);
        assert_eq!(encoded1, EXPECTED1);

        let mut encoded2 = [[0u32; 2]; 2];
        encode_filter_exp::<2>(encoded2.iter_mut(), 15, DATA.iter(), EncodeExpMode::SharedVector);
        assert_eq!(encoded2, EXPECTED2);

        let mut encoded3 = [[0u32; 2]; 2];
        encode_filter_exp::<2>(encoded3.iter_mut(), 15, DATA.iter(), EncodeExpMode::SharedComponent);
        assert_eq!(encoded3, EXPECTED3);

        let mut decoded1 = encoded1;
        decode_filter_exp(decoded1.as_flattened_mut());

        let mut decoded2 = encoded2;
        decode_filter_exp(decoded2.as_flattened_mut());

        let mut decoded3 = encoded3;
        decode_filter_exp(decoded3.as_flattened_mut());

        for (i, data) in DATA[0].iter().enumerate() {
            assert!((f32::from_bits(decoded1[0][i]) - *data).abs() < 1e-3);
            assert!((f32::from_bits(decoded2[0][i]) - *data).abs() < 1e-3);
            assert!((f32::from_bits(decoded3[0][i]) - *data).abs() < 1e-3);
        }
    }

    #[test]
    fn test_encode_filter_exp_zero() {
        const DATA: [[f32; 4]; 1] = [[0.0, -0.0, 1.1754944e-38, -1.1754944e-38]];
        const EXPECTED: [[u32; 4]; 1] = [[0xf2000000, 0xf2000000, 0x8e000000, 0x8e000000]];

        let mut encoded = [[0u32; 4]; 1];
        encode_filter_exp::<4>(encoded.iter_mut(), 15, DATA.iter(), EncodeExpMode::Separate);

        assert_eq!(encoded, EXPECTED);

        let mut decoded = encoded;
        decode_filter_exp(decoded.as_flattened_mut());

        assert!(decoded.iter().flatten().all(|d| f32::from_bits(*d) == 0.0));
    }

    #[test]
    fn test_encode_filter_exp_overflow() {
        // at bits=24, values with an all-ones mantissa round up to 2^23 which must be clamped
        const DATA: [[f32; 1]; 4] = [
            [0.99999994], // largest float below 1.0
            [-0.99999994],
            [255.99998], // largest float below 256.0
            [1.0],
        ];
        const EXPECTED: [[u32; 1]; 4] = [
            [0xe97fffff],
            [0xe9800000], // -2^23 is representable as is
            [0xf17fffff],
            [0xea400000],
        ];

        let mut encoded = [[0u32; 1]; 4];
        encode_filter_exp::<1>(encoded.iter_mut(), 24, DATA.iter(), EncodeExpMode::Separate);

        assert_eq!(encoded, EXPECTED);

        let mut decoded = encoded;
        decode_filter_exp(decoded.as_flattened_mut());

        assert_eq!(
            decoded.map(|v| v.map(f32::from_bits)),
            [[0.9999999], [-1.0], [255.99997], [1.0]]
        );
    }

    #[test]
    fn test_encode_filter_exp_zero_shared() {
        const DATA: [[f32; 2]; 2] = [[0.0, 0.1], [-0.025, -0.0]];

        // shared exponents (vector)
        const EXPECTED1: [[u32; 2]; 2] = [[0xef000000, 0xef003333], [0xedffcccd, 0xed000000]];

        // shared exponents (component)
        const EXPECTED2: [[u32; 2]; 2] = [[0xed000000, 0xef003333], [0xedffcccd, 0xef000000]];

        let mut encoded1 = [[0u32; 2]; 2];
        encode_filter_exp::<2>(encoded1.iter_mut(), 15, DATA.iter(), EncodeExpMode::SharedVector);

        let mut encoded2 = [[0u32; 2]; 2];
        encode_filter_exp::<2>(encoded2.iter_mut(), 15, DATA.iter(), EncodeExpMode::SharedComponent);

        assert_eq!(encoded1, EXPECTED1);
        assert_eq!(encoded2, EXPECTED2);

        for mut decoded in [encoded1, encoded2] {
            decode_filter_exp(decoded.as_flattened_mut());

            let decoded = decoded.map(|v| v.map(f32::from_bits));

            for (decoded, data) in decoded.iter().flatten().zip(DATA.iter().flatten()) {
                assert!((decoded - data).abs() < 1e-5);
            }

            // zeroes should be preserved exactly
            assert!(decoded[0][0] == 0.0 && decoded[1][1] == 0.0);
        }
    }

    #[test]
    fn test_encode_filter_exp_clamp() {
        const DATA: [[f32; 2]; 2] = [[1.0, -23.4], [-0.1, 11.0]];

        // separate exponents: each component gets its own value
        // note: third value is exponent clamped
        const EXPECTED: [[u32; 2]; 2] = [[0xf3002000, 0xf7ffd133], [0xf2fff99a, 0xf6002c00]];

        let mut encoded = [[0u32; 2]; 2];
        encode_filter_exp::<2>(encoded.iter_mut(), 15, DATA.iter(), EncodeExpMode::Clamped);
        assert_eq!(encoded, EXPECTED);

        let mut decoded = encoded;
        decode_filter_exp(decoded.as_flattened_mut());

        for (decoded, data) in decoded.iter().flatten().zip(DATA.iter().flatten()) {
            assert!((f32::from_bits(*decoded) - *data).abs() < 1e-3);
        }
    }

    #[test]
    fn test_encode_filter_color_8() {
        const DATA: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.25],
            [0.4, 0.4, 0.4, 0.75],
        ];

        const EXPECTED: [[u8; 4]; 4] = [
            [0x40, 0x7f, 0xc1, 0xff],
            [0x7f, 0x00, 0x7f, 0xc0],
            [0x40, 0x81, 0xc0, 0xa0],
            [0x66, 0x00, 0x00, 0xdf],
        ];

        let mut encoded = [[0u8; 4]; 4];
        encode_filter_color_8(encoded.iter_mut(), 8, DATA.iter());

        assert_eq!(encoded, EXPECTED);

        let mut decoded = encoded;
        decode_filter_color_8(&mut decoded);

        for (dat, dec) in DATA.iter().flatten().zip(decoded.iter().flatten()) {
            assert!((*dec as f32 / 255.0 - dat).abs() < 1e-2);
        }

        // ensure grayscale is preserved
        assert!(decoded[3][0] == decoded[3][1] && decoded[3][0] == decoded[3][2]);
    }

    #[test]
    fn test_encode_filter_color_12() {
        const DATA: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.25],
            [0.4, 0.4, 0.4, 0.75],
        ];

        const EXPECTED: [[u16; 4]; 4] = [
            [0x0400, 0x07ff, 0xfc01, 0x0fff],
            [0x07ff, 0x0000, 0x07ff, 0x0c00],
            [0x0400, 0xf801, 0xfc00, 0x0a00],
            [0x0666, 0x0000, 0x0000, 0x0dff],
        ];

        let mut encoded = [[0u16; 4]; 4];
        encode_filter_color_16(encoded.iter_mut(), 12, DATA.iter());

        assert_eq!(encoded, EXPECTED);

        let mut decoded = encoded;
        decode_filter_color_16(&mut decoded);

        for (dat, dec) in DATA.iter().flatten().zip(decoded.iter().flatten()) {
            assert!((*dec as f32 / 65535.0 - dat).abs() < 1e-3);
        }

        // ensure grayscale is preserved
        assert!(decoded[3][0] == decoded[3][1] && decoded[3][0] == decoded[3][2]);
    }

    fn random_vectors(count: usize) -> Vec<[f32; 4]> {
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as f32 / 65535.0 * 2.0 - 1.0
        };

        (0..count)
            .map(|_| {
                let v = [random(), random(), random(), random()];
                let length = v.iter().map(|c| c * c).sum::<f32>().sqrt();
                v.map(|c| c * zero_inverse(length))
            })
            .collect()
    }

    // The fast and the scalar decoders can round differently
    macro_rules! assert_decoded_near {
        ($fast:expr, $scalar:expr, $type:ty) => {
            for (f, s) in $fast.as_flattened().iter().zip($scalar.as_flattened()) {
                assert!((*f as $type as i32 - *s as $type as i32).abs() <= 1, "{f} {s}");
            }
        };
    }

    // Covers every tail size
    const RANDOM_COUNTS: std::ops::Range<usize> = 400..404;

    #[test]
    fn test_decode_filter_oct_scalar() {
        for count in RANDOM_COUNTS {
            // only xyz has to be a unit vector, w is preserved
            let data = random_vectors(count).into_iter().map(|v| {
                let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let s = zero_inverse(length);
                [v[0] * s, v[1] * s, v[2] * s, v[3]]
            });
            let data: Vec<_> = data.collect();

            for bits in [4, 8] {
                let mut fast = vec![[0u8; 4]; count];
                encode_filter_oct_8(fast.iter_mut(), bits, data.iter());
                let mut scalar = fast.clone();

                decode_filter_oct_8(&mut fast);
                decode_filter_oct_scalar_8(&mut scalar);

                assert_decoded_near!(fast, scalar, i8);
            }

            for bits in [8, 12, 16] {
                let mut fast = vec![[0u16; 4]; count];
                encode_filter_oct_16(fast.iter_mut(), bits, data.iter());
                let mut scalar = fast.clone();

                decode_filter_oct_16(&mut fast);
                decode_filter_oct_scalar_16(&mut scalar);

                assert_decoded_near!(fast, scalar, i16);
            }
        }
    }

    #[test]
    fn test_decode_filter_quat_scalar() {
        for count in RANDOM_COUNTS {
            let data = random_vectors(count);

            for bits in [8, 12, 16] {
                let mut fast = vec![[0u16; 4]; count];
                encode_filter_quat(fast.iter_mut(), bits, data.iter());
                let mut scalar = fast.clone();

                decode_filter_quat(&mut fast);
                decode_filter_quat_scalar(&mut scalar);

                assert_decoded_near!(fast, scalar, i16);
            }
        }
    }

    #[test]
    fn test_decode_filter_color_scalar() {
        for count in RANDOM_COUNTS {
            let data: Vec<_> = random_vectors(count).iter().map(|v| v.map(f32::abs)).collect();

            for bits in [4, 8] {
                let mut fast = vec![[0u8; 4]; count];
                encode_filter_color_8(fast.iter_mut(), bits, data.iter());
                let mut scalar = fast.clone();

                decode_filter_color_8(&mut fast);
                decode_filter_color_scalar_8(&mut scalar);

                assert_decoded_near!(fast, scalar, u8);
            }

            for bits in [8, 12, 16] {
                let mut fast = vec![[0u16; 4]; count];
                encode_filter_color_16(fast.iter_mut(), bits, data.iter());
                let mut scalar = fast.clone();

                decode_filter_color_16(&mut fast);
                decode_filter_color_scalar_16(&mut scalar);

                assert_decoded_near!(fast, scalar, u16);
            }
        }
    }
}
