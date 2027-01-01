/// Random access to one vertex attribute (e.g. positions, normals or texture coordinates).
///
/// Replaces the pointer + stride parameters of the original implementation. It's implemented for slices, arrays and `Vec`s
/// of `T`, so separate attribute arrays can be used directly. For other layouts (e.g. interleaved or quantized vertices)
/// and types, use [from_slice] or [from_fn].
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
pub trait VertexAttribSource<T> {
    /// Returns the number of vertices.
    fn vertex_count(&self) -> usize;

    /// Returns the attribute of a vertex. Panics if `index` is out of bounds.
    ///
    /// May be called several times for the same vertex, and should return the same value each time.
    fn at(&self, index: usize) -> T;
}

impl<T> VertexAttribSource<T> for [T]
where
    T: Copy,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        self[index]
    }
}

impl<T, const N: usize> VertexAttribSource<T> for [T; N]
where
    T: Copy,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        N
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        self[index]
    }
}

impl<T> VertexAttribSource<T> for Vec<T>
where
    T: Copy,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        self[index]
    }
}

impl<T, S> VertexAttribSource<T> for &S
where
    S: VertexAttribSource<T> + ?Sized,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        (**self).vertex_count()
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        (**self).at(index)
    }
}

struct FromFn<F> {
    vertex_count: usize,
    f: F,
}

impl<T, F> VertexAttribSource<T> for FromFn<F>
where
    F: Fn(usize) -> T,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        (self.f)(index)
    }
}

/// Creates a [VertexAttribSource] that calls `f` with the vertex index.
///
/// `f` must accept every index below `vertex_count`.
#[inline]
pub fn from_fn<T>(vertex_count: usize, f: impl Fn(usize) -> T) -> impl VertexAttribSource<T> {
    FromFn { vertex_count, f }
}

/// Creates a [VertexAttribSource] that reads an attribute of the elements of `vertices` using `f`.
#[inline]
pub fn from_slice<V, T>(vertices: &[V], f: impl Fn(&V) -> T) -> impl VertexAttribSource<T> {
    from_fn(vertices.len(), move |index| f(&vertices[index]))
}

#[cfg(test)]
mod test {
    use super::*;

    struct TestVertex {
        p: [f32; 3],
    }

    fn sum(source: &(impl VertexAttribSource<[f32; 3]> + ?Sized)) -> [f32; 3] {
        (0..source.vertex_count())
            .map(|i| source.at(i))
            .fold([0.0; 3], |a, v| [a[0] + v[0], a[1] + v[1], a[2] + v[2]])
    }

    #[test]
    fn test_vertex_source() {
        let array = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let vertices = array.map(|p| TestVertex { p });
        let quantized: [[u8; 3]; 2] = [[2, 4, 6], [8, 10, 12]];

        const EXPECTED: [f32; 3] = [5.0, 7.0, 9.0];

        assert_eq!(sum(&array), EXPECTED);
        assert_eq!(sum(&array[..]), EXPECTED);
        assert_eq!(sum(&array.to_vec()), EXPECTED);
        assert_eq!(sum(&&array), EXPECTED);
        assert_eq!(sum(&from_slice(&vertices, |v| v.p)), EXPECTED);
        assert_eq!(sum(&from_fn(2, |i| quantized[i].map(|c| c as f32 / 2.0))), EXPECTED);
    }
}
