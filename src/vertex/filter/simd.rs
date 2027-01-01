//! SIMD implementation of vertex filter decoding
//!
//! The implementations are in separate modules with the same interface for each instruction set. They decode 4 elements at a time.
//!
//! Unlike in the original implementation, there is no SIMD version of the exponential filter: the compiler vectorizes the scalar
//! one, which gives the same results, and is faster on ARM (but ~10% slower on WASM).

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[path = "simd/sse.rs"]
mod arch;

#[cfg(target_arch = "aarch64")]
#[path = "simd/neon.rs"]
mod arch;

#[cfg(target_arch = "wasm32")]
#[path = "simd/wasm.rs"]
mod arch;

/// Marks types without padding, for which any bit pattern is valid.
trait Pod {}

impl Pod for u64 {}
impl Pod for [u8; 4] {}
impl Pod for [u16; 4] {}

fn to_u16x4(v: u64) -> [u16; 4] {
    [
        v as u16,
        (v >> 16) as u16,
        (v >> 32) as u16,
        (v >> 48) as u16,
    ]
}

#[inline(always)]
fn dispatch_simd<T>(process: impl Fn(&mut [T; 4]), data: &mut [T])
where
    T: Copy + Default,
{
    let (chunks, rest) = data.as_chunks_mut::<4>();

    for chunk in chunks {
        process(chunk);
    }

    if !rest.is_empty() {
        let mut tail = [T::default(); 4];
        tail[..rest.len()].copy_from_slice(rest);
        process(&mut tail);
        rest.copy_from_slice(&tail[..rest.len()]);
    }
}

macro_rules! impl_decode_filter {
    ($name:ident, $type:ty) => {
        pub fn $name(data: &mut [$type]) {
            // SAFETY: this module is only compiled if the required features are enabled for the entire program
            #[allow(unused_unsafe)] // WASM intrinsics are always safe
            dispatch_simd(|v| unsafe { arch::$name(v) }, data);
        }
    };
}

impl_decode_filter!(decode_filter_oct_simd_8, [u8; 4]);
impl_decode_filter!(decode_filter_oct_simd_16, [u16; 4]);
impl_decode_filter!(decode_filter_quat_simd, [u16; 4]);
impl_decode_filter!(decode_filter_color_simd_8, [u8; 4]);
impl_decode_filter!(decode_filter_color_simd_16, [u16; 4]);
