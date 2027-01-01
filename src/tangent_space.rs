//! Tangent space and normal generation

// This work is based on:
// Morten Mikkelsen. Simulation of wrinkled surfaces revisited. 2008
// Matthias Teschner, Bruno Heidelberger, Matthias Mueller, Danat Pomeranets, Markus Gross. Optimized Spatial Hashing for Collision Detection of Deformable Objects. 2003
// Cecil Hastings Jr. Approximations for digital computers. 1955

use crate::INVALID_INDEX;
use crate::hash::{NoopHasher, hash_buckets, hash_lookup};
use crate::util::zero_inverse;
use crate::vertex::{VertexAttribSource, from_fn};

use bitflags::bitflags;

use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Default)]
struct Tangent {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

// unindexed inputs use consecutive vertices
#[inline(always)]
fn corner_vertex(indices: Option<&[u32]>, corner: usize) -> usize {
    match indices {
        Some(indices) => indices[corner] as usize,
        None => corner,
    }
}

fn compute_face_tangents<P, U>(result: &mut [Tangent], indices: Option<&[u32]>, positions: &P, uvs: &U)
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
    U: VertexAttribSource<[f32; 2]> + ?Sized,
{
    for (i, result) in result.iter_mut().enumerate() {
        let a = corner_vertex(indices, i * 3 + 0);
        let b = corner_vertex(indices, i * 3 + 1);
        let c = corner_vertex(indices, i * 3 + 2);

        let pa = positions.at(a);
        let pb = positions.at(b);
        let pc = positions.at(c);

        let ta = uvs.at(a);
        let tb = uvs.at(b);
        let tc = uvs.at(c);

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

#[cfg(feature = "experimental")]
#[derive(Clone, Copy, Default)]
struct Normal {
    x: f32,
    y: f32,
    z: f32,
    id: i32,
}

#[cfg(feature = "experimental")]
fn compute_face_normals<P>(result: &mut [Normal], indices: Option<&[u32]>, positions: &P)
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    for (i, result) in result.iter_mut().enumerate() {
        let pa = positions.at(corner_vertex(indices, i * 3 + 0));
        let pb = positions.at(corner_vertex(indices, i * 3 + 1));
        let pc = positions.at(corner_vertex(indices, i * 3 + 2));

        let dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];

        let nx = dp1[1] * dp2[2] - dp1[2] * dp2[1];
        let ny = dp1[2] * dp2[0] - dp1[0] * dp2[2];
        let nz = dp1[0] * dp2[1] - dp1[1] * dp2[0];

        let nl = (nx * nx + ny * ny + nz * nz).sqrt();
        let ns = zero_inverse(nl);

        result.x = nx * ns;
        result.y = ny * ns;
        result.z = nz * ns;
        result.id = (nl != 0.0) as i32;
    }
}

// note: attributes are the normal and texture coordinates; only the position is used when ATTR_COUNT is 0
struct VertexKey<const ATTR_COUNT: usize> {
    pos: [f32; 3],
    attrs: [f32; ATTR_COUNT],
}

impl<const ATTR_COUNT: usize> PartialEq for VertexKey<ATTR_COUNT> {
    fn eq(&self, other: &Self) -> bool {
        // note: this compares floats, so negative zero is equal to zero, and vertices with NaNs are never equal
        self.pos == other.pos && self.attrs == other.attrs
    }
}

impl<const ATTR_COUNT: usize> Eq for VertexKey<ATTR_COUNT> {}

impl<const ATTR_COUNT: usize> Hash for VertexKey<ATTR_COUNT> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let [mut x, mut y, mut z] = self.pos.map(f32::to_bits);

        // replace negative zero with zero
        x = if x == 0x80000000 { 0 } else { x };
        y = if y == 0x80000000 { 0 } else { y };
        z = if z == 0x80000000 { 0 } else { z };

        // scramble bits to make sure that integer coordinates have entropy in lower bits
        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        if ATTR_COUNT == 0 {
            state.write_u32(x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791));
            return;
        }

        let attrs = self.attrs.map(f32::to_bits);
        let (n, t) = attrs.split_at(3);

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

fn build_vertex_remap<V, const ATTR_COUNT: usize>(remap: &mut [u32], vertices: &V)
where
    V: VertexAttribSource<VertexKey<ATTR_COUNT>>,
{
    let mut vertex_table = vec![INVALID_INDEX; hash_buckets(vertices.vertex_count())];

    for (i, remap) in remap.iter_mut().enumerate() {
        let entry = hash_lookup::<NoopHasher, _>(&mut vertex_table, &vertices.at(i), |i| vertices.at(i as usize));

        if *entry == INVALID_INDEX {
            *entry = i as u32;
        }

        *remap = *entry;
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

#[cfg(feature = "experimental")]
fn merge_normal_groups(
    groups: &mut [u32],
    data: &[u32],
    indices: Option<&[u32]>,
    remap: &[u32],
    face_normals: &[Normal],
    crease_cutoff: f32,
) {
    const NEXT: [u32; 4] = [1, 2, 0, 1];

    for i in 0..data.len() {
        let ti = data[i] >> 2;
        let cib = ti * 3 + NEXT[(data[i] & 3) as usize + 0];
        let cic = ti * 3 + NEXT[(data[i] & 3) as usize + 1];

        let nib = remap[corner_vertex(indices, cib as usize)];
        let nic = remap[corner_vertex(indices, cic as usize)];

        let fi = face_normals[ti as usize];

        for j in (i + 1)..data.len() {
            let tj = data[j] >> 2;
            let cjb = tj * 3 + NEXT[(data[j] & 3) as usize + 0];
            let cjc = tj * 3 + NEXT[(data[j] & 3) as usize + 1];

            let njb = remap[corner_vertex(indices, cjb as usize)];
            let njc = remap[corner_vertex(indices, cjc as usize)];

            let fj = face_normals[tj as usize];

            // merge normal groups if triangles are adjacent and normal angle is below crease threshold
            if (njb == nic || njc == nib) && fi.x * fj.x + fi.y * fj.y + fi.z * fj.z > crease_cutoff && fi.id == fj.id {
                // union normal groups for individual corners with gi as the root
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

fn accumulate_tangents<P, N>(
    result: &mut [[f32; 4]],
    groups: &[u32],
    indices: Option<&[u32]>,
    face_tangents: &[Tangent],
    positions: &P,
    normals: &N,
    options: TangentOptions,
) where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
    N: VertexAttribSource<[f32; 3]> + ?Sized,
{
    const NEXT: [usize; 4] = [1, 2, 0, 1];

    for (i, t) in face_tangents.iter().enumerate() {
        if t.w == 0.0 {
            continue;
        }

        for k in 0..3 {
            let r = &mut result[groups[i * 3 + k] as usize];

            let a = corner_vertex(indices, i * 3 + k);
            let b = corner_vertex(indices, i * 3 + NEXT[k]);
            let c = corner_vertex(indices, i * 3 + NEXT[k + 1]);

            let pa = positions.at(a);
            let pb = positions.at(b);
            let pc = positions.at(c);

            let n = normals.at(a);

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

#[cfg(feature = "experimental")]
fn accumulate_normals<P>(
    result: &mut [[f32; 3]],
    groups: &[u32],
    indices: Option<&[u32]>,
    face_normals: &[Normal],
    positions: &P,
) where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    const NEXT: [usize; 4] = [1, 2, 0, 1];

    for (i, n) in face_normals.iter().enumerate() {
        for k in 0..3 {
            let r = &mut result[groups[i * 3 + k] as usize];

            let a = corner_vertex(indices, i * 3 + k);
            let b = corner_vertex(indices, i * 3 + NEXT[k]);
            let c = corner_vertex(indices, i * 3 + NEXT[k + 1]);

            let pa = positions.at(a);
            let pb = positions.at(b);
            let pc = positions.at(c);

            // compute incident angle for weighting
            let dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];

            let dp1l = dp1[0] * dp1[0] + dp1[1] * dp1[1] + dp1[2] * dp1[2];
            let dp2l = dp2[0] * dp2[0] + dp2[1] * dp2[1] + dp2[2] * dp2[2];
            let dpl = (dp1l * dp2l).sqrt();

            let cosa = (dp1[0] * dp2[0] + dp1[1] * dp2[1] + dp1[2] * dp2[2]) * zero_inverse(dpl);
            let angle = optacos(cosa); // optacos handles clamping to [-1..1]

            // accumulate normal weighted by angle and edge length product; this weighting scheme matches the default scheme used for tangents
            let w = angle * dpl;

            r[0] += n.x * w;
            r[1] += n.y * w;
            r[2] += n.z * w;
        }
    }
}

#[cfg(feature = "experimental")]
fn smooth_normals(result: &mut [[f32; 3]], scratch: &mut [[f32; 4]], groups: &[u32], alpha: f32) {
    const NEXT: [usize; 3] = [1, 2, 0];

    scratch.fill([0.0; 4]);

    // for each triangle, accumulate normal deltas alongside each edge in both directions
    for face in groups.as_chunks::<3>().0 {
        for k in 0..3 {
            let ga = face[k] as usize;
            let gb = face[NEXT[k]] as usize;

            let na = result[ga];
            let nb = result[gb];

            // normal alignment is symmetric; we compute it once per edge and use dp^2 for stronger alignment
            let dp = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
            let w = if dp > 0.0 { dp * dp } else { 0.0 };

            let nx = (nb[0] - na[0]) * w;
            let ny = (nb[1] - na[1]) * w;
            let nz = (nb[2] - na[2]) * w;

            // accumulate deltas; the last component is used to compute delta averages below
            let sa = &mut scratch[ga];
            sa[0] += nx;
            sa[1] += ny;
            sa[2] += nz;
            sa[3] += 1.0;

            let sb = &mut scratch[gb];
            sb[0] -= nx;
            sb[1] -= ny;
            sb[2] -= nz;
            sb[3] += 1.0;
        }
    }

    // apply average delta to group roots and renormalize the results
    for (i, (r, s)) in result.iter_mut().zip(scratch).enumerate() {
        if groups[i] as usize == i && s[3] > 0.0 {
            let sw = alpha / s[3];
            let rx = r[0] + s[0] * sw;
            let ry = r[1] + s[1] * sw;
            let rz = r[2] + s[2] * sw;

            let rl = (rx * rx + ry * ry + rz * rz).sqrt();
            let rs = zero_inverse(rl);

            r[0] = rx * rs;
            r[1] = ry * rs;
            r[2] = rz * rs;
        }
    }
}

bitflags! {
    /// Tangent generation options
    #[derive(Clone, Copy)]
    pub struct TangentOptions: u32 {
        /// Produce tangents compatible with MikkTSpace (same weighting and fallbacks) at the cost of reduced quality. Not recommended unless normal maps are baked.
        const TangentCompatible = 1 << 0;

        /// For vertices only connected to degenerate triangles, output zero tangents instead of an arbitrary fallback.
        const TangentZeroFallback = 1 << 1;
    }
}

/// Generates tangent space.
///
/// Computes per-corner tangent vectors; for each corner, computes normalized tangent vector (xyz) and orientation (w, +/-1).
/// Bitangent can be reconstructed via `cross(normal, tangent.xyz) * tangent.w`.
///
/// To apply tangents to the mesh, either deindex and reindex it with the tangent stream, or copy tangents to existing vertex data while duplicating
/// vertices with different tangent vectors (e.g. on UV mirror seams).
///
/// Input can be indexed or unindexed (`indices` is `None`); this does not affect the resulting tangents, but indexed inputs are faster to process.
///
/// # Arguments
///
/// * `result`: must contain enough space for the output tangent data (one element per index, or per vertex if the input is unindexed)
/// * `indices`: can be `None` if the input is unindexed
/// * `positions`, `normals` and `uvs`: must have the same number of vertices; normals should be unit length
pub fn generate_tangents<P, N, U>(
    result: &mut [[f32; 4]],
    indices: Option<&[u32]>,
    positions: &P,
    normals: &N,
    uvs: &U,
    options: TangentOptions,
) where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
    N: VertexAttribSource<[f32; 3]> + ?Sized,
    U: VertexAttribSource<[f32; 2]> + ?Sized,
{
    let vertex_count = positions.vertex_count();
    let index_count = indices.map_or(vertex_count, |indices| indices.len());

    assert!(index_count.is_multiple_of(3));
    assert!(normals.vertex_count() == vertex_count && uvs.vertex_count() == vertex_count);
    assert!(result.len() >= index_count);

    let result = &mut result[..index_count];

    let face_count = index_count / 3;

    // compute vertex remap to unique vertex index
    let mut remap = vec![0u32; vertex_count];
    let keys = from_fn(vertex_count, |i| {
        let [nx, ny, nz] = normals.at(i);
        let [u, v] = uvs.at(i);

        VertexKey {
            pos: positions.at(i),
            attrs: [nx, ny, nz, u, v],
        }
    });
    build_vertex_remap(&mut remap, &keys);

    // build adjacency information
    let adjacency = build_corner_adjacency(indices, index_count, &remap, vertex_count);

    // compute per-triangle tangents
    let mut face_tangents = vec![Tangent::default(); face_count];
    compute_face_tangents(&mut face_tangents, indices, positions, uvs);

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
    accumulate_tangents(result, &groups, indices, &face_tangents, positions, normals, options);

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

            // for isolated degenerate triangles, use (1, 0, 0) tangent for consistency
            r[0] = if l == 0.0 && !options.contains(TangentOptions::TangentZeroFallback) {
                1.0
            } else {
                r[0]
            };
        }
    }

    for i in 0..index_count {
        if groups[i] as usize != i {
            let [x, y, z, _] = result[groups[i] as usize]; // .w was set per face earlier
            result[i][..3].copy_from_slice(&[x, y, z]);
        }
    }
}

/// Experimental: Generates normals.
///
/// Computes per-corner normal vectors; normals are averaged across soft edges, using crease angle to determine which edges are hard.
///
/// To apply normals to the mesh, either deindex and reindex it with the normal stream, or copy normals to existing vertex data while duplicating
/// vertices with different normal vectors (on normal seams).
///
/// Input can be indexed or unindexed (`indices` is `None`); this does not affect the resulting normals, but indexed inputs are faster to process.
///
/// # Arguments
///
/// * `result`: must contain enough space for the output normal data (one element per index, or per vertex if the input is unindexed)
/// * `indices`: can be `None` if the input is unindexed
/// * `crease_angle`: specifies the angle in radians below which normals are averaged across edges
/// * `smoothing`: specifies the amount of smoothing to apply to resulting normals as a post-process; larger smoothing values take longer, with the recommended range being `0.0..=5.0`
#[cfg(feature = "experimental")]
#[allow(clippy::approx_constant)]
pub fn generate_normals<P>(
    result: &mut [[f32; 3]],
    indices: Option<&[u32]>,
    positions: &P,
    crease_angle: f32,
    smoothing: f32,
) where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let vertex_count = positions.vertex_count();
    let index_count = indices.map_or(vertex_count, |indices| indices.len());

    assert!(index_count.is_multiple_of(3));
    assert!(result.len() >= index_count);
    assert!((0.0..=3.1415927).contains(&crease_angle));
    assert!(smoothing >= 0.0);

    let result = &mut result[..index_count];

    let face_count = index_count / 3;
    let crease_cutoff = crease_angle.cos();

    // compute vertex remap to unique vertex index
    let mut remap = vec![0u32; vertex_count];
    let keys = from_fn(vertex_count, |i| VertexKey {
        pos: positions.at(i),
        attrs: [],
    });
    build_vertex_remap(&mut remap, &keys);

    // build adjacency information
    let adjacency = build_corner_adjacency(indices, index_count, &remap, vertex_count);

    // compute per-triangle normals
    let mut face_normals = vec![Normal::default(); face_count];
    compute_face_normals(&mut face_normals, indices, positions);

    // compute per-corner normal groups: triangles adjacent to the same vertex with similar normals are merged in strips
    let mut groups: Vec<u32> = (0..index_count as u32).collect();

    for offsets in adjacency.offsets.windows(2) {
        if offsets[1] != offsets[0] {
            merge_normal_groups(
                &mut groups,
                &adjacency.data[offsets[0] as usize..offsets[1] as usize],
                indices,
                &remap,
                &face_normals,
                crease_cutoff,
            );
        }
    }

    for i in 0..index_count {
        groups[i] = follow2(&mut groups, i as u32);
    }

    // accumulate normals into their own respective groups
    result.fill([0.0; 3]);
    accumulate_normals(result, &groups, indices, &face_normals, positions);

    // normalize accumulated normals; we need to do this before smoothing as smoothing expects normalized inputs
    for (i, r) in result.iter_mut().enumerate() {
        if groups[i] as usize == i {
            let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let s = zero_inverse(l);

            r[0] *= s;
            r[1] *= s;
            r[2] *= s;
        }
    }

    if smoothing > 0.0 {
        let passes = (smoothing.ceil() as i32).min(10); // clamp to avoid pathological cases

        let mut scratch = vec![[0.0; 4]; index_count];

        for pass in 0..passes {
            let rem = smoothing - pass as f32;
            let alpha = 0.5 * if rem < 1.0 { rem } else { 1.0 };

            smooth_normals(result, &mut scratch, &groups, alpha);
        }
    }

    // finalize normal vectors by propagating the rest
    for i in 0..index_count {
        if groups[i] as usize != i {
            result[i] = result[groups[i] as usize];
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    use crate::vertex::from_slice;

    #[cfg(feature = "experimental")]
    use std::f32::consts::PI;

    struct TestVertex {
        p: [f32; 3],
        n: [f32; 3],
        t: [f32; 2],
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
        generate_tangents(
            &mut tangents,
            None,
            &from_slice(&vertices, |v| v.p),
            &from_slice(&vertices, |v| v.n),
            &from_slice(&vertices, |v| v.t),
            TangentOptions::empty(),
        );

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
            &from_slice(&vertices, |v| v.p),
            &from_slice(&vertices, |v| v.n),
            &from_slice(&vertices, |v| v.t),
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

    #[cfg(feature = "experimental")]
    #[test]
    fn test_normals_basic() {
        const VERTICES: [[f32; 3]; 4] = [
            [-1.0, -0.57735, 0.0],
            [1.0, -0.57735, 0.0],
            [0.0, 1.15470, 0.0],
            [0.0, 0.0, 0.38],
        ];

        // flattened tetrahedron (apex is closer to the base so that we can get soft side edges)
        const INDICES: [u32; 12] = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];

        let mut normals = [[0.0; 3]; 12];
        generate_normals(&mut normals, Some(&INDICES), &VERTICES, PI / 3.0, 0.0);

        const BASE: [f32; 3] = [0.0, 0.0, -1.0];
        const SIDE0: [f32; 3] = [-0.2707, -0.1563, 0.9499];
        const SIDE1: [f32; 3] = [0.2707, -0.1563, 0.9499];
        const SIDE2: [f32; 3] = [0.0, 0.3126, 0.9499];
        const APEX: [f32; 3] = [0.0, 0.0, 1.0];

        const EXPECTED: [[f32; 3]; 12] = [
            BASE, BASE, BASE, SIDE0, SIDE1, APEX, SIDE1, SIDE2, APEX, SIDE2, SIDE0, APEX,
        ];

        for (normal, expected) in normals.iter().zip(&EXPECTED) {
            for k in 0..3 {
                assert!((normal[k] - expected[k]).abs() < 1e-3);
            }
        }

        // shared vertices around soft side edges get the same normal vector
        assert_eq!(normals[3], normals[10]); // side0
        assert_eq!(normals[4], normals[6]); // side1
        assert_eq!(normals[7], normals[9]); // side2
        assert_eq!(normals[5], normals[8]); // apex
        assert_eq!(normals[5], normals[11]); // apex
    }

    #[cfg(feature = "experimental")]
    #[test]
    fn test_normals_degenerate() {
        const VERTICES: [[f32; 3]; 5] = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
        ];

        // degenerate triangle connects the triangles across a hard edge
        const INDICES: [u32; 9] = [0, 1, 2, 0, 2, 3, 0, 3, 4];

        let mut normals = [[0.0; 3]; 9];
        generate_normals(&mut normals, Some(&INDICES), &VERTICES, PI * 3.0 / 4.0, 0.0);

        const NEGATIVE: [f32; 3] = [0.0, 0.0, -1.0];
        const ZERO: [f32; 3] = [0.0, 0.0, 0.0];
        const POSITIVE: [f32; 3] = [0.0, 0.0, 1.0];
        const EXPECTED: [[f32; 3]; 9] = [
            NEGATIVE, NEGATIVE, NEGATIVE, ZERO, ZERO, ZERO, POSITIVE, POSITIVE, POSITIVE,
        ];

        for (normal, expected) in normals.iter().zip(&EXPECTED) {
            for k in 0..3 {
                assert!((normal[k] - expected[k]).abs() < 1e-3);
            }
        }
    }
}
