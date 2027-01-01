/// Vertex data that can be compared bitwise, to find equivalent vertices.
///
/// It's implemented for numbers, arrays, and tuples of up to 8 elements, so a key can consist of any combination of attributes.
/// Since attributes are listed explicitly, padding is never compared.
///
/// Floats are compared by their bits: unlike with `==`, `0.0` and `-0.0` are different, and a NaN is equal to itself.
///
/// It's also implemented for `&[u8]`, which can be used when the vertex layout is only known at runtime.
///
/// # Example
///
/// ```
/// use meshopt_rs::index::generator::generate_vertex_remap;
/// use meshopt_rs::vertex::{from_fn, from_slice};
///
/// struct Vertex {
///     position: [f32; 3],
///     uv: [f32; 2],
/// }
///
/// let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
/// let uvs = [[0.0, 0.0], [0.0, 0.0], [0.5, 0.0]];
/// let vertices: [Vertex; 3] = std::array::from_fn(|i| Vertex { position: positions[i], uv: uvs[i] });
///
/// let mut remap = [0; 3];
///
/// // interleaved vertices, comparing one or more attributes
/// assert_eq!(generate_vertex_remap(&mut remap, None, &from_slice(&vertices, |v| v.position)), 2);
/// assert_eq!(generate_vertex_remap(&mut remap, None, &from_slice(&vertices, |v| (v.position, v.uv))), 3);
///
/// // separate attributes
/// assert_eq!(generate_vertex_remap(&mut remap, None, &positions), 2);
/// assert_eq!(generate_vertex_remap(&mut remap, None, &from_fn(3, |i| (positions[i], uvs[i]))), 3);
///
/// // runtime layout
/// let (data, stride, size) = ([1, 2, 99, 1, 2, 98, 3, 4, 97], 3, 2);
/// let keys = from_fn(data.len() / stride, |i| &data[i * stride..][..size]);
/// assert_eq!(generate_vertex_remap(&mut remap, None, &keys), 2);
/// ```
pub trait VertexKey {
    type Bits: Eq + std::hash::Hash;

    /// Returns a value that's equal for two keys if and only if all of their bits are equal.
    fn to_bits(self) -> Self::Bits;
}

macro_rules! impl_int {
    ($($t:ty)*) => {
        $(impl VertexKey for $t {
            type Bits = $t;

            #[inline]
            fn to_bits(self) -> Self::Bits {
                self
            }
        })*
    };
}

impl_int!(u8 i8 u16 i16 u32 i32 u64 i64);

impl VertexKey for f32 {
    type Bits = u32;

    #[inline]
    fn to_bits(self) -> Self::Bits {
        f32::to_bits(self)
    }
}

impl VertexKey for f64 {
    type Bits = u64;

    #[inline]
    fn to_bits(self) -> Self::Bits {
        f64::to_bits(self)
    }
}

impl<'a> VertexKey for &'a [u8] {
    type Bits = &'a [u8];

    #[inline]
    fn to_bits(self) -> Self::Bits {
        self
    }
}

impl<T, const N: usize> VertexKey for [T; N]
where
    T: VertexKey,
{
    type Bits = [T::Bits; N];

    #[inline]
    fn to_bits(self) -> Self::Bits {
        self.map(T::to_bits)
    }
}

macro_rules! impl_tuple {
    ($($t:ident)*) => {
        impl<$($t: VertexKey),*> VertexKey for ($($t,)*) {
            type Bits = ($($t::Bits,)*);

            #[inline]
            #[allow(non_snake_case)]
            fn to_bits(self) -> Self::Bits {
                let ($($t,)*) = self;
                ($($t.to_bits(),)*)
            }
        }
    };
}

impl_tuple!(A B);
impl_tuple!(A B C);
impl_tuple!(A B C D);
impl_tuple!(A B C D E);
impl_tuple!(A B C D E F);
impl_tuple!(A B C D E F G);
impl_tuple!(A B C D E F G H);

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_vertex_key() {
        assert!(0.0f32.to_bits() != (-0.0f32).to_bits());
        assert!([0.0f32, 1.0].to_bits() != [-0.0f32, 1.0].to_bits());
        assert!([f32::NAN, 1.0].to_bits() == [f32::NAN, 1.0].to_bits());

        let key = ([1.0f32, 2.0], 3u16, [[4i8; 2]; 2]);
        assert!(key.to_bits() == key.to_bits());
        assert!(key.to_bits() != (key.0, 4u16, key.2).to_bits());
    }
}
