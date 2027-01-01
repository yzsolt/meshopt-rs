/// Random access to one vertex attribute (e.g. positions, normals or texture coordinates).
///
/// Replaces the pointer + stride parameters of the original implementation. It's implemented for slices, arrays and `Vec`s
/// of anything that can be converted into `T`, so separate attribute arrays can be used directly. For other layouts
/// (e.g. interleaved or quantized vertices), use [from_slice] or [from_fn].
///
/// # Example
///
/// ```
/// use meshopt_rs::cluster::compute_cluster_bounds;
/// use meshopt_rs::vertex::from_slice;
///
/// struct Vertex {
///     position: [f32; 3],
///     uv: [f32; 2],
/// }
///
/// let indices = [0, 1, 2];
/// let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
/// let vertices = positions.map(|position| Vertex { position, uv: [0.0; 2] });
///
/// let separate = compute_cluster_bounds(&indices, &positions);
/// let interleaved = compute_cluster_bounds(&indices, &from_slice(&vertices, |v| v.position));
///
/// assert_eq!(separate.center, interleaved.center);
/// ```
pub trait VertexSource<T> {
    /// Returns the number of vertices.
    fn vertex_count(&self) -> usize;

    /// Returns the attribute of a vertex. Panics if `index` is out of bounds.
    ///
    /// May be called several times for the same vertex, and should return the same value each time.
    fn vertex(&self, index: usize) -> T;
}

impl<T, U> VertexSource<T> for [U]
where
    U: Copy + Into<T>,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn vertex(&self, index: usize) -> T {
        self[index].into()
    }
}

impl<T, U, const N: usize> VertexSource<T> for [U; N]
where
    U: Copy + Into<T>,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        N
    }

    #[inline]
    fn vertex(&self, index: usize) -> T {
        self[index].into()
    }
}

impl<T, U> VertexSource<T> for Vec<U>
where
    U: Copy + Into<T>,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn vertex(&self, index: usize) -> T {
        self[index].into()
    }
}

impl<T, S> VertexSource<T> for &S
where
    S: VertexSource<T> + ?Sized,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        (**self).vertex_count()
    }

    #[inline]
    fn vertex(&self, index: usize) -> T {
        (**self).vertex(index)
    }
}

struct FromFn<F> {
    vertex_count: usize,
    f: F,
}

impl<T, F> VertexSource<T> for FromFn<F>
where
    F: Fn(usize) -> T,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    #[inline]
    fn vertex(&self, index: usize) -> T {
        (self.f)(index)
    }
}

/// Creates a [VertexSource] that calls `f` with the vertex index.
///
/// `f` must accept every index below `vertex_count`.
#[inline]
pub fn from_fn<T>(vertex_count: usize, f: impl Fn(usize) -> T) -> impl VertexSource<T> {
    FromFn { vertex_count, f }
}

/// Creates a [VertexSource] that reads an attribute of the elements of `vertices` using `f`.
#[inline]
pub fn from_slice<V, T>(vertices: &[V], f: impl Fn(&V) -> T) -> impl VertexSource<T> {
    from_fn(vertices.len(), move |index| f(&vertices[index]))
}

#[cfg(test)]
mod test {
    use super::*;

    #[derive(Clone, Copy)]
    struct Vec3(f32, f32, f32);

    impl From<Vec3> for [f32; 3] {
        fn from(v: Vec3) -> Self {
            [v.0, v.1, v.2]
        }
    }

    fn sum(source: &(impl VertexSource<[f32; 3]> + ?Sized)) -> [f32; 3] {
        (0..source.vertex_count())
            .map(|i| source.vertex(i))
            .fold([0.0; 3], |a, v| [a[0] + v[0], a[1] + v[1], a[2] + v[2]])
    }

    #[test]
    fn test_vertex_source() {
        let array = [Vec3(1.0, 2.0, 3.0), Vec3(4.0, 5.0, 6.0)];
        let quantized: [[u8; 3]; 2] = [[2, 4, 6], [8, 10, 12]];

        const EXPECTED: [f32; 3] = [5.0, 7.0, 9.0];

        assert_eq!(sum(&array), EXPECTED);
        assert_eq!(sum(&array[..]), EXPECTED);
        assert_eq!(sum(&array.to_vec()), EXPECTED);
        assert_eq!(sum(&&array), EXPECTED);
        assert_eq!(sum(&from_slice(&array, |v| [v.0, v.1, v.2])), EXPECTED);
        assert_eq!(sum(&from_fn(2, |i| quantized[i].map(|c| c as f32 / 2.0))), EXPECTED);
    }
}
