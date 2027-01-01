//! **Experimental** tangent space generation

// This work is based on:
// Morten Mikkelsen. Simulation of wrinkled surfaces revisited. 2008
// Matthias Teschner, Bruno Heidelberger, Matthias Mueller, Danat Pomeranets, Markus Gross. Optimized Spatial Hashing for Collision Detection of Deformable Objects. 2003
// Cecil Hastings Jr. Approximations for digital computers. 1955

use crate::hash::BuildNoopHasher;
use crate::util::zero_inverse;
use crate::vertex::Vertex;

use bitflags::bitflags;

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Default)]
struct Tangent {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

// position is in `pos`, normal and texture coordinates are in `attrs`
fn normal(attrs: &[f32; 5]) -> [f32; 3] {
    [attrs[0], attrs[1], attrs[2]]
}

fn uv(attrs: &[f32; 5]) -> [f32; 2] {
    [attrs[3], attrs[4]]
}

// unindexed inputs use consecutive vertices
#[inline(always)]
fn corner_vertex(indices: Option<&[u32]>, corner: usize) -> usize {
    match indices {
        Some(indices) => indices[corner] as usize,
        None => corner,
    }
}

fn compute_face_tangents<V>(result: &mut [Tangent], indices: Option<&[u32]>, vertices: &[V])
where
    V: Vertex<5>,
{
    for (i, result) in result.iter_mut().enumerate() {
        let a = &vertices[corner_vertex(indices, i * 3 + 0)];
        let b = &vertices[corner_vertex(indices, i * 3 + 1)];
        let c = &vertices[corner_vertex(indices, i * 3 + 2)];

        let pa = a.pos();
        let pb = b.pos();
        let pc = c.pos();

        let ta = uv(&a.attrs());
        let tb = uv(&b.attrs());
        let tc = uv(&c.attrs());

        // compute face tangents using chain rule, see eq. 42
        let dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let dt1 = [tb[0] - ta[0], tb[1] - ta[1]];
        let dt2 = [tc[0] - ta[0], tc[1] - ta[1]];

        let rx = dt2[1] * dp1[0] - dt1[1] * dp2[0];
        let ry = dt2[1] * dp1[1] - dt1[1] * dp2[1];
        let rz = dt2[1] * dp1[2] - dt1[1] * dp2[2];

        // .w stores orientation (+1/-1) or 0 for degenerate triangles, see eq. 48
        let det = dt1[0] * dt2[1] - dt1[1] * dt2[0];
        let rw = if det == 0.0 {
            0.0
        } else if det > 0.0 {
            1.0
        } else {
            -1.0
        };

        // treat zero area triangles as degenerate even if their UVs aren't for consistency
        let rw = if pa == pb { 0.0 } else { rw };
        let rw = if pa == pc { 0.0 } else { rw };
        let rw = if pb == pc { 0.0 } else { rw };

        let rl = (rx * rx + ry * ry + rz * rz).sqrt();
        let rs = if rl != 0.0 { rw / rl } else { 0.0 };

        result.x = rx * rs;
        result.y = ry * rs;
        result.z = rz * rs;
        result.w = rw;
    }
}

struct VertexKey {
    pos: [f32; 3],
    attrs: [f32; 5],
}

impl PartialEq for VertexKey {
    fn eq(&self, other: &Self) -> bool {
        // note: this compares floats, so negative zero is equal to zero, and vertices with NaNs are never equal
        self.pos == other.pos && self.attrs == other.attrs
    }
}

impl Eq for VertexKey {}

impl Hash for VertexKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let [mut x, mut y, mut z] = self.pos.map(f32::to_bits);
        let n = normal(&self.attrs).map(f32::to_bits);
        let t = uv(&self.attrs).map(f32::to_bits);

        // replace negative zero with zero
        x = if x == 0x80000000 { 0 } else { x };
        y = if y == 0x80000000 { 0 } else { y };
        z = if z == 0x80000000 { 0 } else { z };

        // scramble bits to make sure that integer coordinates have entropy in lower bits
        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        // mix in normal bits
        x ^= if n[0] == 0x80000000 { 0 } else { n[0] >> 15 };
        y ^= if n[1] == 0x80000000 { 0 } else { n[1] >> 15 };
        z ^= if n[2] == 0x80000000 { 0 } else { n[2] >> 15 };

        // collect texture coordinate bits (simplified -0 handling and scrambling)
        let mut w = (t[0] ^ t[1]) & 0x7fffffff;
        w ^= w >> 13;

        // Optimized Spatial Hashing for Collision Detection of Deformable Objects
        state.write_u32(
            x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791) ^ w.wrapping_mul(50331653),
        );
    }
}

fn build_vertex_remap<V>(remap: &mut [u32], vertices: &[V])
where
    V: Vertex<5>,
{
    let mut vertex_table = HashMap::with_capacity_and_hasher(vertices.len(), BuildNoopHasher::default());

    for (i, (vertex, remap)) in vertices.iter().zip(remap).enumerate() {
        let key = VertexKey {
            pos: vertex.pos(),
            attrs: vertex.attrs(),
        };

        *remap = *vertex_table.entry(key).or_insert(i as u32);
    }
}

struct CornerAdjacency {
    offsets: Vec<u32>,
    data: Vec<u32>,
}

fn build_corner_adjacency(
    indices: Option<&[u32]>,
    index_count: usize,
    remap: &[u32],
    vertex_count: usize,
) -> CornerAdjacency {
    let mut adjacency = CornerAdjacency {
        offsets: vec![0; vertex_count + 1],
        data: vec![0; index_count],
    };

    let face_count = index_count / 3;
    let offsets = &mut adjacency.offsets[1..];

    // fill corner counts
    for i in 0..index_count {
        let v = remap[corner_vertex(indices, i)] as usize;

        offsets[v] += 1;
    }

    // fill offset table
    let mut offset = 0;

    for o in offsets.iter_mut() {
        let count = *o;
        *o = offset;
        offset += count;
    }

    assert_eq!(offset as usize, index_count);

    // fill corner data
    for i in 0..face_count {
        for k in 0..3 {
            let v = remap[corner_vertex(indices, i * 3 + k)] as usize;

            // encode corner index in the low 2 bits
            adjacency.data[offsets[v] as usize] = ((i << 2) | k) as u32;
            offsets[v] += 1;
        }
    }

    // finalize offsets
    assert_eq!(adjacency.offsets[0], 0);
    assert_eq!(adjacency.offsets[vertex_count] as usize, index_count);

    adjacency
}

fn follow2(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }

    index
}

fn merge_tangent_groups(
    groups: &mut [u32],
    facegroups: &mut [u32],
    facesign: &mut [u8],
    data: &[u32],
    indices: Option<&[u32]>,
    remap: &[u32],
) {
    const NEXT: [u32; 4] = [1, 2, 0, 1];

    for i in 0..data.len() {
        let ti = data[i] >> 2;
        let cib = ti * 3 + NEXT[(data[i] & 3) as usize + 0];
        let cic = ti * 3 + NEXT[(data[i] & 3) as usize + 1];

        let nib = remap[corner_vertex(indices, cib as usize)];
        let nic = remap[corner_vertex(indices, cic as usize)];

        for j in (i + 1)..data.len() {
            let tj = data[j] >> 2;
            let cjb = tj * 3 + NEXT[(data[j] & 3) as usize + 0];
            let cjc = tj * 3 + NEXT[(data[j] & 3) as usize + 1];

            let njb = remap[corner_vertex(indices, cjb as usize)];
            let njc = remap[corner_vertex(indices, cjc as usize)];

            // merge tangent groups if triangles are adjacent and orientations agree or either one is degenerate
            if (njb == nic || njc == nib) && (facesign[ti as usize] | facesign[tj as usize]) != 3 {
                // if either triangle is degenerate, it could have been assigned to a concrete orientation; we need to confirm that via facegroups
                if (facesign[ti as usize] & facesign[tj as usize]) == 0 {
                    let gti = follow2(facegroups, ti) as usize;
                    let gtj = follow2(facegroups, tj) as usize;

                    // skip merge if orientations diverge; otherwise, union the groups with gti as the root
                    if gti != gtj {
                        if (facesign[gti] | facesign[gtj]) == 3 {
                            continue;
                        }

                        facegroups[gtj] = gti as u32;
                        facesign[gti] |= facesign[gtj];
                    }
                }

                // union tangent groups for individual corners with gi as the root; the orientations must match due to facegroups check above
                let gi = follow2(groups, ti * 3 + (data[i] & 3));
                let gj = follow2(groups, tj * 3 + (data[j] & 3));

                if gi != gj {
                    groups[gj as usize] = gi;
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::approx_constant)]
#[allow(clippy::excessive_precision)]
fn optacos(x: f32) -> f32 {
    // approximation for acos(x) = sqrt(1 - abs(x)) * 2-degree polynomial, max error ~5e-4
    let mut ax = x.abs();
    ax = if ax > 1.0 { 1.0 } else { ax };
    let mut r = 1.570337 + ax * (-0.2053972 + ax * 0.05147786);
    r *= (1.0 - ax).sqrt();
    if x < 0.0 { 3.1415926 - r } else { r }
}

fn accumulate_tangent_groups<V>(
    result: &mut [[f32; 4]],
    groups: &[u32],
    indices: Option<&[u32]>,
    remap: &[u32],
    face_tangents: &[Tangent],
    vertices: &[V],
    options: TangentOptions,
) where
    V: Vertex<5>,
{
    const NEXT: [usize; 4] = [1, 2, 0, 1];

    for (i, t) in face_tangents.iter().enumerate() {
        if t.w == 0.0 {
            continue;
        }

        for k in 0..3 {
            let r = &mut result[groups[i * 3 + k] as usize];

            let a = remap[corner_vertex(indices, i * 3 + k)] as usize;
            let b = remap[corner_vertex(indices, i * 3 + NEXT[k])] as usize;
            let c = remap[corner_vertex(indices, i * 3 + NEXT[k + 1])] as usize;

            let pa = vertices[a].pos();
            let pb = vertices[b].pos();
            let pc = vertices[c].pos();

            let n = normal(&vertices[a].attrs());

            // reproject tangent vector onto vertex normal
            let sd = t.x * n[0] + t.y * n[1] + t.z * n[2];
            let sx = t.x - n[0] * sd;
            let sy = t.y - n[1] * sd;
            let sz = t.z - n[2] * sd;
            let sl = (sx * sx + sy * sy + sz * sz).sqrt();

            // compute incident angle for weighting, in tangent plane
            // note: this step is absent from the paper, reference implementation computes angle after projecting edges to tangent plane...
            let mut dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let mut dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];

            let dp1d = dp1[0] * n[0] + dp1[1] * n[1] + dp1[2] * n[2];
            let dp2d = dp2[0] * n[0] + dp2[1] * n[1] + dp2[2] * n[2];

            for j in 0..3 {
                dp1[j] -= n[j] * dp1d;
                dp2[j] -= n[j] * dp2d;
            }

            let dp1l = dp1[0] * dp1[0] + dp1[1] * dp1[1] + dp1[2] * dp1[2];
            let dp2l = dp2[0] * dp2[0] + dp2[1] * dp2[1] + dp2[2] * dp2[2];
            let dpl = (dp1l * dp2l).sqrt();

            let cosa = (dp1[0] * dp2[0] + dp1[1] * dp2[1] + dp1[2] * dp2[2]) * zero_inverse(dpl);
            let angle = optacos(cosa); // optacos handles clamping to [-1..1]

            // accumulate renormalized tangent weighted by angle
            let mut w = angle * zero_inverse(sl);

            // weight larger adjacent triangles more to reduce interpolation artifacts from slivers; this deviates from reference implementation for higher quality
            if !options.contains(TangentOptions::TangentCompatible) {
                w *= dpl;
            }

            r[0] += sx * w;
            r[1] += sy * w;
            r[2] += sz * w;
        }
    }
}

bitflags! {
    /// Tangent generation options
    #[derive(Clone, Copy)]
    pub struct TangentOptions: u32 {
        /// Produce tangents compatible with MikkTSpace (same weighting and fallbacks) at the cost of reduced quality. Not recommended unless normal maps are baked.
        const TangentCompatible = 1 << 0;

        /// Experimental: For vertices only connected to degenerate triangles, output zero tangents instead of an arbitrary fallback.
        const TangentZeroFallback = 1 << 1;
    }
}

/// Experimental: Generates tangent space.
///
/// Computes per-corner tangent vectors; for each corner, computes normalized tangent vector (xyz) and orientation (w, +/-1).
/// Bitangent can be reconstructed via `cross(normal, tangent.xyz) * tangent.w`.
///
/// To apply tangents to the mesh, either deindex and reindex it with the tangent stream, or copy tangents to existing vertex data while duplicating
/// vertices with different tangent vectors (e.g. on UV mirror seams).
///
/// Input can be indexed or unindexed (`indices` is `None`); this does not affect the resulting tangents, but indexed inputs are ~30% faster to process.
///
/// # Arguments
///
/// * `result`: must contain enough space for the output tangent data (one element per index, or per vertex if the input is unindexed)
/// * `indices`: can be `None` if the input is unindexed
/// * `vertices`: [Vertex::attrs] should return the unit normal, followed by the texture coordinates (`[nx, ny, nz, u, v]`)
pub fn generate_tangents<V>(result: &mut [[f32; 4]], indices: Option<&[u32]>, vertices: &[V], options: TangentOptions)
where
    V: Vertex<5>,
{
    let index_count = indices.map_or(vertices.len(), |indices| indices.len());

    assert!(index_count.is_multiple_of(3));
    assert!(result.len() >= index_count);

    let result = &mut result[..index_count];

    let face_count = index_count / 3;

    // compute vertex remap to unique vertex index
    let mut remap = vec![0u32; vertices.len()];
    build_vertex_remap(&mut remap, vertices);

    // build adjacency information
    let adjacency = build_corner_adjacency(indices, index_count, &remap, vertices.len());

    // compute per-triangle tangents
    let mut face_tangents = vec![Tangent::default(); face_count];
    compute_face_tangents(&mut face_tangents, indices, vertices);

    // compute per-corner tangent groups: triangles adjacent to the same vertex with the same orientation are merged in strips
    let mut groups: Vec<u32> = (0..index_count as u32).collect();

    // compute per-face orientation groups: degenerate triangles are merged with adjacent non-degenerate ones and inherit their orientation, stored as a bitmask
    let mut facegroups: Vec<u32> = (0..face_count as u32).collect();
    let mut facesign: Vec<u8> = face_tangents
        .iter()
        .map(|t| (t.w > 0.0) as u8 | ((t.w < 0.0) as u8) << 1)
        .collect();

    for offsets in adjacency.offsets.windows(2) {
        if offsets[1] != offsets[0] {
            merge_tangent_groups(
                &mut groups,
                &mut facegroups,
                &mut facesign,
                &adjacency.data[offsets[0] as usize..offsets[1] as usize],
                indices,
                &remap,
            );
        }
    }

    for i in 0..index_count {
        groups[i] = follow2(&mut groups, i as u32);
    }

    // accumulate tangents into their own respective groups
    result.fill([0.0; 4]);
    accumulate_tangent_groups(result, &groups, indices, &remap, &face_tangents, vertices, options);

    // finalize tangent signs for each face using facegroups
    for (i, result) in result.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let fg = follow2(&mut facegroups, i as u32) as usize;
        let w = if (facesign[fg] & 1) != 0 { 1.0 } else { -1.0 }; // note: if face is degenerate, we canonicalize to -1 for consistency

        for r in result {
            r[3] = w;
        }
    }

    // finalize tangent vectors by normalizing roots and propagating the rest
    for i in 0..index_count {
        if groups[i] as usize == i {
            let r = &mut result[i];
            let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let s = zero_inverse(l);

            r[0] *= s;
            r[1] *= s;
            r[2] *= s;

            if !options.contains(TangentOptions::TangentZeroFallback) {
                r[0] = if s == 0.0 { 1.0 } else { r[0] }; // for isolated degenerate triangles, use (1, 0, 0) tangent for consistency
            }
        }
    }

    for i in 0..index_count {
        if groups[i] as usize != i {
            let [x, y, z, _] = result[groups[i] as usize]; // .w was set per face earlier
            result[i][..3].copy_from_slice(&[x, y, z]);
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    struct TestVertex {
        p: [f32; 3],
        n: [f32; 3],
        t: [f32; 2],
    }

    impl Vertex<5> for TestVertex {
        fn pos(&self) -> [f32; 3] {
            self.p
        }

        fn attrs(&self) -> [f32; 5] {
            [self.n[0], self.n[1], self.n[2], self.t[0], self.t[1]]
        }
    }

    fn vertex(p: [f32; 3], n: [f32; 3], t: [f32; 2]) -> TestVertex {
        TestVertex { p, n, t }
    }

    #[test]
    fn test_tangents_basic() {
        const NL: [f32; 3] = [-0.28, 0.0, 0.96];
        const NR: [f32; 3] = [0.28, 0.0, 0.96];

        // unindexed quad with matching corner data for shared diagonal
        let vertices = [
            vertex([0.0, 0.0, 0.0], NL, [0.0, 0.0]), // diag 1
            vertex([1.0, 0.0, 0.0], NR, [1.0, 0.0]),
            vertex([1.0, 1.0, 0.0], NR, [1.0, 1.0]), // diag 2
            vertex([0.0, 0.0, 0.0], NL, [0.0, 0.0]), // diag 1
            vertex([1.0, 1.0, 0.0], NR, [1.0, 1.0]), // diag 2
            vertex([0.0, 1.0, 0.0], NL, [0.0, 1.0]),
        ];

        // unindexed input
        let mut tangents = [[0.0; 4]; 6];
        generate_tangents(&mut tangents, None, &vertices, TangentOptions::empty());

        // (1, 0, 0) reprojected onto tilted normals
        const LEFT: [f32; 4] = [0.96, 0.0, 0.28, 1.0];
        const RIGHT: [f32; 4] = [0.96, 0.0, -0.28, 1.0];

        const EXPECTED: [[f32; 4]; 6] = [LEFT, RIGHT, RIGHT, LEFT, RIGHT, LEFT];

        for (tangent, expected) in tangents.iter().zip(&EXPECTED) {
            for k in 0..4 {
                assert!((tangent[k] - expected[k]).abs() < 1e-3);
            }
        }

        // shared vertices get the same tangent vector
        assert_eq!(tangents[0], tangents[3]); // diag 1
        assert_eq!(tangents[2], tangents[4]); // diag 2
    }

    #[test]
    fn test_tangent_degenerate() {
        const N: [f32; 3] = [0.0, 0.0, 1.0];

        let vertices = [
            vertex([0.0, 0.0, 0.0], N, [0.0, 0.0]),
            vertex([1.0, 1.0, 0.0], N, [1.0, 1.0]),
            vertex([2.0, 2.0, 0.0], N, [2.0, 2.0]),
            vertex([-1.0, -2.0, 1.0], N, [0.0, -2.0]),
            vertex([0.0, 1.0, 1.0], N, [1.0, 0.0]),
            vertex([-1.0, 0.0, 0.0], N, [1.0, 0.0]),
        ];

        #[rustfmt::skip]
        let indices = [
            0, 3, 1, // outer, positive
            0, 1, 2, // inner, degenerate UVs
            1, 4, 2, // outer, positive
            2, 5, 0, // outer, negative
        ];

        let mut tangents = [[0.0; 4]; 12];
        generate_tangents(
            &mut tangents,
            Some(&indices),
            &vertices,
            TangentOptions::TangentCompatible,
        );

        const VX: f32 = 0.0836;
        const VY: f32 = 0.9965;
        const EXPECTED: [[f32; 4]; 12] = [
            // outer, positive
            [1.0, 0.0, 0.0, 1.0], // 0
            [1.0, 0.0, 0.0, 1.0], // 3
            [VX, VY, 0.0, 1.0],   // 1
            // inner, degenerate UVs
            [1.0, 0.0, 0.0, 1.0], // 0
            [VX, VY, 0.0, 1.0],   // 1
            [0.0, 1.0, 0.0, 1.0], // 2
            // outer, positive
            [VX, VY, 0.0, 1.0],   // 1
            [0.0, 1.0, 0.0, 1.0], // 4
            [0.0, 1.0, 0.0, 1.0], // 2
            // outer, negative
            [-1.0, 0.0, 0.0, -1.0], // 2 (split)
            [-1.0, 0.0, 0.0, -1.0], // 5
            [-1.0, 0.0, 0.0, -1.0], // 0 (split)
        ];

        for (tangent, expected) in tangents.iter().zip(&EXPECTED) {
            for k in 0..4 {
                assert!((tangent[k] - expected[k]).abs() < 1e-3);
            }
        }
    }
}
