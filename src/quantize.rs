/// Quantizes a float in [0..1] range into an n-bit fixed point unorm value.
///
/// Assumes reconstruction function `q / (2^n-1)`, which is the case for fixed-function normalized fixed point conversion.
///
/// Maximum reconstruction error: `1/2^(n+1)`
pub fn quantize_unorm(mut v: f32, n: i32) -> i32 {
    let scale = ((1 << n) - 1) as f32;

    v = if v >= 0.0 { v } else { 0.0 };
    v = if v <= 1.0 { v } else { 1.0 };

    (v * scale + 0.5) as i32
}

/// Quantizes a float in [-1..1] range into an n-bit fixed point snorm value.
///
/// Assumes reconstruction function `q / (2^(n-1)-1)`, which is the case for fixed-function normalized fixed point conversion (except early OpenGL versions).
///
/// Maximum reconstruction error: `1/2^n`
pub fn quantize_snorm(mut v: f32, n: u32) -> i32 {
    let scale = ((1 << (n - 1)) - 1) as f32;

    let round = if v >= 0.0 { 0.5 } else { -0.5 };

    v = if v >= -1.0 { v } else { -1.0 };
    v = if v <= 1.0 { v } else { 1.0 };

    (v * scale + round) as i32
}

/// Quantizes a float into half-precision (as defined by IEEE-754 fp16) floating point value.
///
/// Generates +-inf for overflow, preserves NaN, flushes denormals to zero, rounds to nearest.
///
/// Representable magnitude range: `[6e-5; 65504]`
///
/// Maximum relative reconstruction error: `5e-4`
pub fn quantize_half(v: f32) -> u16 {
    let ui: u32 = f32::to_bits(v);

    let s = (ui >> 16) & 0x8000;
    let em = ui & 0x7fffffff;

    /* bias exponent and round to nearest; 112 is relative exponent bias (127-15) */
    let mut h = (em.wrapping_sub(112 << 23).wrapping_add(1 << 12)) >> 13;

    /* underflow: flush to zero; 113 encodes exponent -14 */
    h = if em < (113 << 23) { 0 } else { h };

    /* overflow: infinity; 143 encodes exponent 16 */
    h = if em >= (143 << 23) { 0x7c00 } else { h };

    /* NaN; note that we convert all types of NaN to qNaN */
    h = if em > (255 << 23) { 0x7e00 } else { h };

    (s | h) as u16
}

/// Quantizes a float into a floating point value with a limited number of significant mantissa bits, preserving the IEEE-754 fp32 binary representation
///
/// Preserves infinities/NaN, flushes denormals to zero, rounds to nearest.
///
/// Assumes `n` is in a valid mantissa precision range, which is 1..23
pub fn quantize_float(v: f32, n: i32) -> f32 {
    let mut ui: u32 = f32::to_bits(v);

    let mask: u32 = (1 << (23 - n)) - 1;
    let round = (1 << (23 - n)) >> 1;

    let e = ui & 0x7f800000;
    let rui = (ui + round) & (!mask);

    // round all numbers except inf/nan; this is important to make sure nan doesn't overflow into -0
    ui = if e == 0x7f800000 { ui } else { rui };

    // flush denormals to zero
    ui = if e == 0 { 0 } else { ui };

    f32::from_bits(ui)
}

/// Reverse quantization of a half-precision (as defined by IEEE-754 fp16) floating point value
///
/// Preserves Inf/NaN, flushes denormals to zero
pub fn dequantize_half(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let em = (h & 0x7fff) as u32;

    // bias exponent and pad mantissa with 0; 112 is relative exponent bias (127-15)
    let mut r = (em + (112 << 10)) << 13;

    // denormal: flush to zero
    r = if em < (1 << 10) { 0 } else { r };

    // infinity/NaN; note that we preserve NaN payload as a byproduct of unifying inf/nan cases
    // 112 is an exponent bias fixup; since we already applied it once, applying it twice converts 31 to 255
    r += if em >= (31 << 10) { 112 << 23 } else { 0 };

    let ui = s | r;

    f32::from_bits(ui)
}

/// Splits a finite value into a mantissa in `[0.5, 1)` and an exponent, equivalent to C `frexpf`
#[cfg(feature = "experimental")]
fn frexp(v: f32) -> (f32, i32) {
    let ui = v.to_bits();
    let e = (ui >> 23) & 0xff;

    if v == 0.0 || e == 255 {
        (v, 0)
    } else if e == 0 {
        // denormal: renormalize first
        let (fr, exp) = frexp(v * (1u32 << 24) as f32);
        (fr, exp - 24)
    } else {
        (f32::from_bits((ui & 0x807fffff) | (126 << 23)), e as i32 - 126)
    }
}

/// Returns `2^e`, equivalent to C `ldexpf(1.f, e)`
#[cfg(feature = "experimental")]
fn exp2(e: i32) -> f32 {
    if e > 127 {
        f32::INFINITY
    } else if e >= -126 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else if e >= -149 {
        f32::from_bits(1 << (e + 149))
    } else {
        0.0
    }
}

/// Experimental: Computes shared exponent suitable for mesh/cluster position quantization.
///
/// Given mesh or cluster bounds, computes a shared exponent that can be used to quantize any position inside the bounds to a 24-bit integer grid.
/// The resulting output can be stored as a compact bit-stream to be decoded directly in shaders, or to be used as an input to RT BVH builders,
/// for example via `D3D12_VERTEX_FORMAT_COMPRESSED1` in DXR2 (`max_bits` = 16).
///
/// To quantize positions, compute:
/// ```text
/// scale = pow(2, exponent)
/// iv = int(round(v / scale))
/// ```
/// The resulting integer can be stored as signed 24-bit, or as an unsigned offset from a signed 24-bit anchor value, shared between all positions.
///
/// # Arguments
///
/// * `minv`/`maxv`: specify the axis-aligned bounding box of the mesh or cluster
/// * `min_exp`: specifies the minimum value for the returned exponent, limiting precision to reduce size; e.g. `min_exp` = -10 will produce minimum error of 1mm given metric units
/// * `max_bits`: specifies the maximum allowed number of bits for the quantized integer range (offset from anchor is an unsigned integer up to `2^max_bits-1`)
#[cfg(feature = "experimental")]
pub fn compute_position_exponent(minv: &[f32; 3], maxv: &[f32; 3], min_exp: i32, max_bits: i32) -> i32 {
    assert!(min_exp >= -126);
    assert!((2..=24).contains(&max_bits));

    let mut exp = min_exp;

    // compute max absolute component to ensure that individual endpoints fit on a 24-bit signed grid
    let mut maxc = 0.0;

    for k in 0..3 {
        maxc = if maxc < minv[k].abs() { minv[k].abs() } else { maxc };
        maxc = if maxc < maxv[k].abs() { maxv[k].abs() } else { maxc };
    }

    let (maxc_fr, maxc_exp) = frexp(maxc);

    // maxc is representable as 2^(maxc_exp-24) * 24-bit *unsigned* integer
    // we have to use a 24-bit *signed* grid, so we have to chop off the last bit
    // however, rounding in the corner case (mantissa is 1.111...) may increase the exponent by 1 so we need to offset it
    let maxc_off = 23 - (maxc_fr >= 1.0 - f32::EPSILON / 2.0) as i32;

    exp = exp.max(maxc_exp - maxc_off);

    // compute effective range with conservative rounding, to allow for some ambiguity in the caller's rounding direction
    let scale = exp2(-exp);
    let mut range = 0.0;

    for k in 0..3 {
        let a = (minv[k] * scale).floor();
        let v = (maxv[k] * scale).ceil();
        range = if range < v - a { v - a } else { range };
    }

    // range must be representable as max_bits unsigned integer
    let (range_fr, range_exp) = frexp(range);

    exp += if range_exp > max_bits { range_exp - max_bits } else { 0 };

    // correct range if we are at the rounding boundary that would push us to overflow max_bits
    exp += (range_exp > max_bits && range_fr >= 1.0 - 1.0 / ((1 << max_bits) - 1) as f32) as i32;

    exp
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_quantize_float() {
        assert_eq!(quantize_float(1.2345, 23), 1.2345);

        assert_eq!(quantize_float(1.2345, 16), 1.2344971);
        assert_eq!(quantize_float(1.2345, 8), 1.234375);
        assert_eq!(quantize_float(1.2345, 4), 1.25);
        assert_eq!(quantize_float(1.2345, 1), 1.0);

        assert_eq!(quantize_float(1.0, 0), 1.0);

        assert_eq!(quantize_float(1.0 / 0.0, 0), 1.0 / 0.0);
        assert_eq!(quantize_float(-1.0 / 0.0, 0), -1.0 / 0.0);

        let nanf = quantize_float(f32::NAN, 8);
        assert!(nanf.is_nan());
    }

    #[test]
    fn test_quantize_half() {
        // normal
        assert_eq!(quantize_half(1.2345), 0x3cf0);

        // overflow
        assert_eq!(quantize_half(65535.0), 0x7c00);
        assert_eq!(quantize_half(-65535.0), 0xfc00);

        // large
        assert_eq!(quantize_half(65000.0), 0x7bef);
        assert_eq!(quantize_half(-65000.0), 0xfbef);

        // small
        assert_eq!(quantize_half(0.125), 0x3000);
        assert_eq!(quantize_half(-0.125), 0xb000);

        // very small
        assert_eq!(quantize_half(1e-4), 0x068e);
        assert_eq!(quantize_half(-1e-4), 0x868e);

        // underflow
        assert_eq!(quantize_half(1e-5), 0x0000);
        assert_eq!(quantize_half(-1e-5), 0x8000);

        // exponent underflow
        assert_eq!(quantize_half(1e-20), 0x0000);
        assert_eq!(quantize_half(-1e-20), 0x8000);

        // exponent overflow
        assert_eq!(quantize_half(1e20), 0x7c00);
        assert_eq!(quantize_half(-1e20), 0xfc00);

        // inf
        assert_eq!(quantize_half(1.0 / 0.0), 0x7c00);
        assert_eq!(quantize_half(-1.0 / 0.0), 0xfc00);

        // nan
        let nanh = quantize_half(f32::NAN);
        assert!(nanh == 0x7e00 || nanh == 0xfe00);
    }

    #[test]
    fn test_dequantize_half() {
        // normal
        assert_eq!(dequantize_half(0x3cf0), 1.234375);

        // large
        assert_eq!(dequantize_half(0x7bef), 64992.0);
        assert_eq!(dequantize_half(0xfbef), -64992.0);

        // small
        assert_eq!(dequantize_half(0x3000), 0.125);
        assert_eq!(dequantize_half(0xb000), -0.125);

        // very small
        assert_eq!(dequantize_half(0x068e), 1.00016594e-4);
        assert_eq!(dequantize_half(0x868e), -1.00016594e-4);

        // denormal
        assert_eq!(dequantize_half(0x00ff), 0.0);
        assert_eq!(dequantize_half(0x80ff), 0.0); // actually this is -0.0
        assert_eq!(1.0 / dequantize_half(0x80ff), -1.0 / 0.0);

        // inf
        assert_eq!(dequantize_half(0x7c00), 1.0 / 0.0);
        assert_eq!(dequantize_half(0xfc00), -1.0 / 0.0);

        // nan
        let nanf = dequantize_half(0x7e00);
        assert!(nanf.is_nan());
    }

    #[cfg(feature = "experimental")]
    fn validate_position_exponent(minv: &[f32; 3], maxv: &[f32; 3], min_exponent: i32, max_bits: i32) -> i32 {
        let exponent = compute_position_exponent(minv, maxv, min_exponent, max_bits);

        const ANCHOR_MIN: i32 = -(1 << 23);
        const ANCHOR_MAX: i32 = (1 << 23) - 1;
        let range_max = (1 << max_bits) - 1;

        let scale = exp2(-exponent);

        for k in 0..3 {
            let lo = minv[k] * scale;
            let hi = maxv[k] * scale;

            // lo must fit in 24-bit signed under both round-to-nearest tie-break choices
            let lo_neg = (lo - 0.5).ceil() as i32; // round half toward -inf
            let lo_pos = (lo + 0.5).floor() as i32; // round half toward +inf
            assert!(ANCHOR_MIN <= lo_neg);
            assert!(lo_neg <= lo_pos);
            assert!(lo_pos <= ANCHOR_MAX);

            // hi must fit in 24-bit signed under both round-to-nearest tie-break choices
            let hi_neg = (hi - 0.5).ceil() as i32; // round half toward -inf
            let hi_pos = (hi + 0.5).floor() as i32; // round half toward +inf
            assert!(ANCHOR_MIN <= hi_neg);
            assert!(hi_neg <= hi_pos);
            assert!(hi_pos <= ANCHOR_MAX);

            // largest hi - smallest lo must fit in max_bits (covers both round-to-nearest tie-break choices)
            assert!((hi_pos - lo_neg) as u32 <= range_max);
        }

        exponent
    }

    #[cfg(feature = "experimental")]
    #[test]
    #[allow(clippy::approx_constant)]
    #[allow(clippy::excessive_precision)]
    fn test_compute_position_exponent() {
        const MINV: [f32; 3] = [-1.0, 2.0, 10.0];
        const MAXV: [f32; 3] = [1.0, 2.5, 20.0];

        assert_eq!(validate_position_exponent(&MINV, &MAXV, -16, 16), -12);
        assert_eq!(validate_position_exponent(&MINV, &MAXV, -10, 16), -10);

        const MINIRR: [f32; 3] = [-3.14159265, -2.7182818, -1.41321356];
        const MAXIRR: [f32; 3] = [3.14159265, 2.7182818, 1.41321356];

        assert_eq!(validate_position_exponent(&MINIRR, &MAXIRR, -16, 16), -13);

        const POINT: [f32; 3] = [1000000.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&POINT, &POINT, -16, 16), -3);

        const NEGPOINT: [f32; 3] = [-1000000.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&NEGPOINT, &NEGPOINT, -16, 16), -3);

        const ASYM_MIN: [f32; 3] = [0.0, -1000.0, 0.0];
        const ASYM_MAX: [f32; 3] = [1e-3, 1000.0, 1.0];
        assert_eq!(validate_position_exponent(&ASYM_MIN, &ASYM_MAX, -16, 16), -5);

        const ZERO: [f32; 3] = [0.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&ZERO, &ZERO, -16, 16), -16);

        const RANGE_MIN: [f32; 3] = [0.0, 0.0, 0.0];
        const RANGE_MAX: [f32; 3] = [65535.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&RANGE_MIN, &RANGE_MAX, 0, 16), 0);

        const RANGE_OVER: [f32; 3] = [65536.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&RANGE_MIN, &RANGE_OVER, 0, 16), 1);

        const RANGE_DGF_MIN: [f32; 3] = [0.4, 0.0, 0.0];
        const RANGE_DGF_MAX: [f32; 3] = [65535.5625, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&RANGE_DGF_MIN, &RANGE_DGF_MAX, 0, 16), 1);

        const RANGE_HALF_MIN: [f32; 3] = [-1.0, 0.0, 0.0];
        const RANGE_HALF_MAX: [f32; 3] = [131069.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&RANGE_HALF_MIN, &RANGE_HALF_MAX, 0, 16), 2);

        const ANCHOR_MAX: [f32; 3] = [8388607.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&ANCHOR_MAX, &ANCHOR_MAX, 0, 16), 0);

        const ANCHOR_OVER: [f32; 3] = [8388608.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&ANCHOR_OVER, &ANCHOR_OVER, 0, 16), 1);

        const ANCHOR_MIN: [f32; 3] = [-8388608.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&ANCHOR_MIN, &ANCHOR_MIN, 0, 16), 1); // note: symmetric range; 0 would be acceptable

        const POSUNIT: [f32; 3] = [1.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&POSUNIT, &POSUNIT, -23, 16), -22);

        const NEGUNIT: [f32; 3] = [-1.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&NEGUNIT, &NEGUNIT, -23, 16), -22); // note: symmetric range; -23 would be acceptable

        const TIES: [f32; 3] = [0.5, -0.5, 2.5];
        assert_eq!(validate_position_exponent(&TIES, &TIES, 0, 16), 0);

        const TIE_MIN: [f32; 3] = [-0.5, 0.0, 0.0];
        const TIE_MAX: [f32; 3] = [0.5, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&TIE_MIN, &TIE_MAX, 0, 16), 0);

        const BITS21_MAX: [f32; 3] = [2097151.0, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&RANGE_MIN, &BITS21_MAX, 0, 21), 0);

        const ANCHOR_HALF: [f32; 3] = [8388607.5, 0.0, 0.0];
        assert_eq!(validate_position_exponent(&ANCHOR_HALF, &ANCHOR_HALF, 0, 16), 1);
    }

    #[cfg(feature = "experimental")]
    #[test]
    fn test_frexp_exp2() {
        assert_eq!(frexp(0.0), (0.0, 0));
        assert_eq!(frexp(1.0), (0.5, 1));
        assert_eq!(frexp(-3.0), (-0.75, 2));
        assert_eq!(frexp(f32::MAX), (1.0 - f32::EPSILON / 2.0, 128));
        assert_eq!(frexp(f32::MIN_POSITIVE), (0.5, -125));
        assert_eq!(frexp(f32::from_bits(1)), (0.5, -148));

        assert_eq!(exp2(0), 1.0);
        assert_eq!(exp2(-1), 0.5);
        assert_eq!(exp2(127), 1.7014118e38);
        assert_eq!(exp2(-126), f32::MIN_POSITIVE);
        assert_eq!(exp2(-149), f32::from_bits(1));
        assert_eq!(exp2(-150), 0.0);
        assert_eq!(exp2(128), f32::INFINITY);
    }
}
