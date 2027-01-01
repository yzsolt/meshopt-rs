use std::cell::Cell;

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

/// [VertexAttribSource] with attributes that can be updated.
///
/// For vertices that store several attributes, use [from_cells].
pub trait VertexAttribSourceMut<T>: VertexAttribSource<T> {
    /// Updates the attribute of a vertex. Panics if `index` is out of bounds.
    fn set(&mut self, index: usize, value: T);
}

impl<T> VertexAttribSourceMut<T> for [T]
where
    T: Copy,
{
    #[inline]
    fn set(&mut self, index: usize, value: T) {
        self[index] = value;
    }
}

impl<T, const N: usize> VertexAttribSourceMut<T> for [T; N]
where
    T: Copy,
{
    #[inline]
    fn set(&mut self, index: usize, value: T) {
        self[index] = value;
    }
}

impl<T> VertexAttribSourceMut<T> for Vec<T>
where
    T: Copy,
{
    #[inline]
    fn set(&mut self, index: usize, value: T) {
        self[index] = value;
    }
}

/// [VertexAttribSource] created by [from_fn].
pub struct FromFn<F> {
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
pub fn from_fn<T, F>(vertex_count: usize, f: F) -> FromFn<F>
where
    F: Fn(usize) -> T,
{
    FromFn { vertex_count, f }
}

/// Creates a [VertexAttribSource] that reads an attribute of the elements of `vertices` using `f`.
#[inline]
pub fn from_slice<V, T, F>(vertices: &[V], f: F) -> FromSlice<'_, V, F>
where
    F: Fn(&V) -> T,
{
    FromSlice { vertices, f }
}

/// [VertexAttribSource] created by [from_slice].
pub struct FromSlice<'a, V, F> {
    vertices: &'a [V],
    f: F,
}

impl<T, V, F> VertexAttribSource<T> for FromSlice<'_, V, F>
where
    F: Fn(&V) -> T,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        (self.f)(&self.vertices[index])
    }
}

/// [VertexAttribSourceMut] created by [from_cells].
pub struct FromCells<'a, V, G, S> {
    vertices: &'a [Cell<V>],
    get: G,
    set: S,
}

impl<T, V, G, S> VertexAttribSource<T> for FromCells<'_, V, G, S>
where
    V: Copy,
    G: Fn(&V) -> T,
{
    #[inline]
    fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[inline]
    fn at(&self, index: usize) -> T {
        (self.get)(&self.vertices[index].get())
    }
}

impl<T, V, G, S> VertexAttribSourceMut<T> for FromCells<'_, V, G, S>
where
    V: Copy,
    G: Fn(&V) -> T,
    S: Fn(&mut V, T),
{
    #[inline]
    fn set(&mut self, index: usize, value: T) {
        let cell = &self.vertices[index];

        let mut vertex = cell.get();
        (self.set)(&mut vertex, value);
        cell.set(vertex);
    }
}

/// Creates a [VertexAttribSourceMut] that reads and updates an attribute of the elements of `vertices` using `get` and `set`.
///
/// Cells allow several sources to update different attributes of the same vertices.
///
/// # Example
///
/// ```
/// use meshopt_rs::vertex::{VertexAttribSourceMut, from_cells};
/// use std::cell::Cell;
///
/// #[derive(Clone, Copy, Default)]
/// struct Vertex {
///     position: [f32; 3],
///     uv: [f32; 2],
/// }
///
/// let mut vertices = vec![Vertex::default(); 3];
/// let cells = Cell::from_mut(&mut vertices[..]).as_slice_of_cells();
///
/// let mut positions = from_cells(cells, |v| v.position, |v, position| v.position = position);
/// let mut uvs = from_cells(cells, |v| v.uv, |v, uv| v.uv = uv);
///
/// positions.set(1, [1.0, 2.0, 3.0]);
/// uvs.set(1, [0.5, 1.0]);
///
/// assert_eq!(vertices[1].position, [1.0, 2.0, 3.0]);
/// assert_eq!(vertices[1].uv, [0.5, 1.0]);
/// ```
#[inline]
pub fn from_cells<V, T, G, S>(vertices: &[Cell<V>], get: G, set: S) -> FromCells<'_, V, G, S>
where
    V: Copy,
    G: Fn(&V) -> T,
    S: Fn(&mut V, T),
{
    FromCells { vertices, get, set }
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
