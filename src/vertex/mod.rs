pub mod buffer;
pub mod cache;
pub mod fetch;
pub mod filter;
mod source;

pub use source::{VertexAttribSource, from_fn, from_slice};

#[derive(Debug)]
pub enum DecodeError {
    InvalidHeader,
    UnsupportedVersion,
    ExtraBytes,
    UnexpectedEof,
    InvalidChannelType,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VertexEncodingVersion {
    /// Decodable by all versions
    V0,
    /// Decodable by 0.23+
    #[default]
    V1,
}

impl From<VertexEncodingVersion> for u8 {
    fn from(value: VertexEncodingVersion) -> Self {
        match value {
            VertexEncodingVersion::V0 => 0,
            VertexEncodingVersion::V1 => 1,
        }
    }
}

impl TryFrom<u8> for VertexEncodingVersion {
    type Error = DecodeError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::V0),
            1 => Ok(Self::V1),
            _ => Err(DecodeError::UnsupportedVersion),
        }
    }
}

pub trait Vertex<const ATTR_COUNT: usize = 0> {
    const HAS_COLORS: bool = false;

    fn pos(&self) -> [f32; 3];

    fn attrs(&self) -> [f32; ATTR_COUNT] {
        [0f32; ATTR_COUNT]
    }

    fn colors(&self) -> [f32; 3] {
        [0f32; 3]
    }
}

impl Vertex for [f32; 3] {
    #[inline]
    fn pos(&self) -> [f32; 3] {
        *self
    }
}

/// Vertex with positions and attributes that can be updated.
pub trait VertexMut<const ATTR_COUNT: usize = 0>: Vertex<ATTR_COUNT> {
    fn set_pos(&mut self, pos: [f32; 3]);

    /// Must be implemented if `ATTR_COUNT` isn't 0.
    fn set_attrs(&mut self, attrs: [f32; ATTR_COUNT]) {
        let _ = attrs;
        assert!(ATTR_COUNT == 0, "vertices with attributes must implement set_attrs");
    }
}

impl VertexMut for [f32; 3] {
    #[inline]
    fn set_pos(&mut self, pos: [f32; 3]) {
        *self = pos;
    }
}

pub(crate) fn calc_pos_extents(vertices: impl Iterator<Item = [f32; 3]>) -> ([f32; 3], f32) {
    let mut minv = [f32::MAX; 3];
    let mut maxv = [-f32::MAX; 3];

    for v in vertices {
        for j in 0..3 {
            // note: min/max could change the sign of zeros
            minv[j] = if minv[j] > v[j] { v[j] } else { minv[j] };
            maxv[j] = if maxv[j] < v[j] { v[j] } else { maxv[j] };
        }
    }

    let extent = 0f32
        .max(maxv[0] - minv[0])
        .max(maxv[1] - minv[1])
        .max(maxv[2] - minv[2]);

    (minv, extent)
}

#[derive(Default)]
pub(crate) struct TriangleAdjacency {
    pub counts: Vec<u32>,
    pub offsets: Vec<u32>,
    pub data: Vec<u32>,
}

pub(crate) fn build_triangle_adjacency(adjacency: &mut TriangleAdjacency, indices: &[u32], vertex_count: usize) {
    let face_count = indices.len() / 3;

    // allocate arrays
    adjacency.counts = vec![0; vertex_count];
    adjacency.offsets = vec![0; vertex_count];
    adjacency.data = vec![0; indices.len()];

    // fill triangle counts
    for index in indices {
        let index = *index as usize;
        adjacency.counts[index] += 1;
    }

    // fill offset table
    let mut offset = 0;

    for i in 0..vertex_count {
        adjacency.offsets[i] = offset;
        offset += adjacency.counts[i];
    }

    assert!(offset as usize == indices.len());

    // fill triangle data
    for i in 0..face_count {
        for j in 0..3 {
            let a = indices[i * 3 + j] as usize;
            let o = &mut adjacency.offsets[a];
            adjacency.data[*o as usize] = i as u32;
            *o += 1;
        }
    }

    // fix offsets that have been disturbed by the previous pass
    for i in 0..vertex_count {
        assert!(adjacency.offsets[i] >= adjacency.counts[i]);

        adjacency.offsets[i] -= adjacency.counts[i];
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_calc_pos_extents_zero_sign() {
        // the first one of equal values should be kept
        let (minv, extent) = calc_pos_extents([[0.0, -0.0, 0.0], [-0.0, 0.0, 1.0]].into_iter());

        assert_eq!(minv.map(f32::to_bits), [0.0f32, -0.0, 0.0].map(f32::to_bits));
        assert_eq!(extent, 1.0);
    }
}
