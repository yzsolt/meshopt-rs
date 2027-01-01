//! Computes meshlet and cluster bounds, optimizes meshlets

use crate::quantize::quantize_snorm;
use crate::util::zero_inverse;
use crate::vertex::VertexSource;

const UNUSED: i16 = -1;

/// This must be <= 256 since meshlet indices are stored as bytes
const MESHLET_MAX_VERTICES: usize = 256;

/// A reasonable limit is around 2 * `MESHLET_MAX_VERTICES` or less
const MESHLET_MAX_TRIANGLES: usize = 512;

/// Bounds returned by `compute_cluster/meshlet_bounds`.
///
/// `cone_axis_s8` and `cone_cutoff_s8` are stored in 8-bit SNORM format; decode them using `x/127.0`.
///
/// * Bounding sphere: useful for backface culling
/// * Normal cone: useful for backface culling
#[derive(Default)]
pub struct Bounds {
    /// Bounding sphere center
    pub center: [f32; 3],
    /// Bounding sphere radius
    pub radius: f32,
    /// Normal cone apex
    pub cone_apex: [f32; 3],
    /// Normal cone axis
    pub cone_axis: [f32; 3],
    /// Normal cone cutoff
    ///
    /// Can be calculated from angle using `cos(angle/2)`.
    pub cone_cutoff: f32,
    /// Normal cone axis
    pub cone_axis_s8: [i8; 3],
    /// Normal cone cutoff
    pub cone_cutoff_s8: i8,
}

fn compute_bounding_sphere<Point>(
    points: &Point,
    radii: Option<&[f32]>,
    axis_count: usize,
    indices: Option<&[u32]>,
) -> [f32; 4]
where
    Point: VertexSource<[f32; 3]> + ?Sized,
{
    #[rustfmt::skip]
    const AXES: [[f32; 3]; 7] = [
        // X, Y, Z
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],

        // XYZ, -XYZ, X-YZ, XY-Z; normalized to unit length
        [0.57735026, 0.57735026, 0.57735026],
        [-0.57735026, 0.57735026, 0.57735026],
        [0.57735026, -0.57735026, 0.57735026],
        [0.57735026, 0.57735026, -0.57735026],
    ];

    let count = indices.map_or(points.vertex_count(), |indices| indices.len());

    assert!(count > 0);
    assert!(axis_count <= AXES.len());

    let index_at = |i: usize| indices.map_or(i, |indices| indices[i] as usize);
    let radius_at = |i: usize| radii.map_or(0.0, |radii| radii[i]);

    // find extremum points along all axes; for each axis we get a pair of points with min/max coordinates
    let mut pmin = [0usize; 7];
    let mut pmax = [0usize; 7];
    let mut tmin = [f32::MAX; 7];
    let mut tmax = [-f32::MAX; 7];

    for i in 0..count {
        let v = index_at(i);
        let p = points.vertex(v);
        let r = radius_at(v);

        for axis in 0..axis_count {
            let ax = &AXES[axis];

            let tp = ax[0] * p[0] + ax[1] * p[1] + ax[2] * p[2];
            let tpmin = tp - r;
            let tpmax = tp + r;

            if tpmin < tmin[axis] {
                pmin[axis] = v;
                tmin[axis] = tpmin;
            }
            if tpmax > tmax[axis] {
                pmax[axis] = v;
                tmax[axis] = tpmax;
            }
        }
    }

    // find the pair of points with largest distance
    let mut paxis = 0;
    let mut paxisdr = 0.0;

    for axis in 0..axis_count {
        let p1 = points.vertex(pmin[axis]);
        let p2 = points.vertex(pmax[axis]);
        let r1 = radius_at(pmin[axis]);
        let r2 = radius_at(pmax[axis]);

        let d2 =
            (p2[0] - p1[0]) * (p2[0] - p1[0]) + (p2[1] - p1[1]) * (p2[1] - p1[1]) + (p2[2] - p1[2]) * (p2[2] - p1[2]);
        let dr = d2.sqrt() + r1 + r2;

        if dr > paxisdr {
            paxisdr = dr;
            paxis = axis;
        }
    }

    // use the longest segment as the initial sphere diameter
    let p1 = points.vertex(pmin[paxis]);
    let p2 = points.vertex(pmax[paxis]);
    let r1 = radius_at(pmin[paxis]);
    let r2 = radius_at(pmax[paxis]);

    let paxisd =
        ((p2[0] - p1[0]) * (p2[0] - p1[0]) + (p2[1] - p1[1]) * (p2[1] - p1[1]) + (p2[2] - p1[2]) * (p2[2] - p1[2]))
            .sqrt();
    let paxisk = if paxisd > 0.0 {
        (paxisd + r2 - r1) / (2.0 * paxisd)
    } else {
        0.0
    };

    let mut center: [f32; 3] = [
        p1[0] + (p2[0] - p1[0]) * paxisk,
        p1[1] + (p2[1] - p1[1]) * paxisk,
        p1[2] + (p2[2] - p1[2]) * paxisk,
    ];
    let mut radius = paxisdr / 2.0;

    // iteratively adjust the sphere up until all points fit
    for i in 0..count {
        let v = index_at(i);
        let p = points.vertex(v);
        let r = radius_at(v);

        let d2 = (p[0] - center[0]) * (p[0] - center[0])
            + (p[1] - center[1]) * (p[1] - center[1])
            + (p[2] - center[2]) * (p[2] - center[2]);
        let d = d2.sqrt();

        if d + r > radius {
            let k = if d > 0.0 { (d + r - radius) / (2.0 * d) } else { 0.0 };

            center[0] += k * (p[0] - center[0]);
            center[1] += k * (p[1] - center[1]);
            center[2] += k * (p[2] - center[2]);
            radius = (radius + d + r) / 2.0;
        }
    }

    [center[0], center[1], center[2], radius]
}

#[derive(Clone, Copy, Default)]
struct Plane {
    n: [f32; 3],
    d: f32,
}

impl From<Plane> for [f32; 3] {
    fn from(plane: Plane) -> Self {
        plane.n
    }
}

fn compute_cluster_bounds_inner<P>(indices: &[u32], corners: &[u32], positions: &P) -> Bounds
where
    P: VertexSource<[f32; 3]> + ?Sized,
{
    // compute triangle normals (.d completes plane equation)
    let mut normals = [Plane::default(); MESHLET_MAX_TRIANGLES];
    let mut triangles = 0;

    for abc in indices.chunks_exact(3) {
        let (a, b, c) = (abc[0] as usize, abc[1] as usize, abc[2] as usize);

        let p0 = positions.vertex(a);
        let p1 = positions.vertex(b);
        let p2 = positions.vertex(c);

        let p10 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let p20 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let normalx = p10[1] * p20[2] - p10[2] * p20[1];
        let normaly = p10[2] * p20[0] - p10[0] * p20[2];
        let normalz = p10[0] * p20[1] - p10[1] * p20[0];

        let area = (normalx * normalx + normaly * normaly + normalz * normalz).sqrt();

        // no need to include degenerate triangles - they will be invisible anyway
        if area == 0.0 {
            continue;
        }

        let normalx = normalx / area;
        let normaly = normaly / area;
        let normalz = normalz / area;

        // record triangle normals; normal and corner 0 define a plane equation
        normals[triangles] = Plane {
            n: [normalx, normaly, normalz],
            d: -(normalx * p0[0] + normaly * p0[1] + normalz * p0[2]),
        };
        triangles += 1;
    }

    let mut bounds = Bounds::default();

    // degenerate cluster, no valid triangles => trivial reject (cone data is 0)
    if triangles == 0 {
        return bounds;
    }

    // compute cluster bounding sphere; we'll use the center to determine normal cone apex as well
    let psphere = compute_bounding_sphere(positions, None, 7, Some(corners));

    let center = [psphere[0], psphere[1], psphere[2]];

    // treating triangle normals as points, find the bounding sphere - the sphere center determines the optimal cone axis
    let nsphere = compute_bounding_sphere(&normals[0..triangles], None, 3, None);

    let mut axis = [nsphere[0], nsphere[1], nsphere[2]];
    let axislength = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let invaxislength = zero_inverse(axislength);

    axis[0] *= invaxislength;
    axis[1] *= invaxislength;
    axis[2] *= invaxislength;

    // compute a tight cone around all normals, mindp = cos(angle/2)
    let mut mindp = 1.0;

    for Plane { n: normal, .. } in &normals[0..triangles] {
        let dp = normal[0] * axis[0] + normal[1] * axis[1] + normal[2] * axis[2];

        mindp = dp.min(mindp);
    }

    // fill bounding sphere info; note that below we can return bounds without cone information for degenerate cones
    bounds.center = center;
    bounds.radius = psphere[3];

    // degenerate cluster, normal cone is larger than a hemisphere => trivial accept
    // note that if mindp is positive but close to 0, the triangle intersection code below gets less stable
    // we arbitrarily decide that if a normal cone is ~168 degrees wide or more, the cone isn't useful
    if mindp <= 0.1 {
        bounds.cone_cutoff = 1.0;
        bounds.cone_cutoff_s8 = 127;
        return bounds;
    }

    let mut maxt = 0.0;

    // we need to find the point on center-t*axis ray that lies in negative half-space of all triangles
    for Plane { n: normal, d } in &normals[0..triangles] {
        // dot(center-t*axis-corner, trinormal) = 0
        // dot(center-corner, trinormal) - t * dot(axis, trinormal) = 0
        let dc = center[0] * normal[0] + center[1] * normal[1] + center[2] * normal[2] + d;
        let dn = axis[0] * normal[0] + axis[1] * normal[1] + axis[2] * normal[2];

        // dn should be larger than mindp cutoff above
        assert!(dn > 0.0);
        let t = dc / dn;

        maxt = t.max(maxt);
    }

    // cone apex should be in the negative half-space of all cluster triangles by construction
    bounds.cone_apex[0] = center[0] - axis[0] * maxt;
    bounds.cone_apex[1] = center[1] - axis[1] * maxt;
    bounds.cone_apex[2] = center[2] - axis[2] * maxt;

    // note: this axis is the axis of the normal cone, but our test for perspective camera effectively negates the axis
    bounds.cone_axis[0] = axis[0];
    bounds.cone_axis[1] = axis[1];
    bounds.cone_axis[2] = axis[2];

    // cos(a) for normal cone is mindp; we need to add 90 degrees on both sides and invert the cone
    // which gives us -cos(a+90) = -(-sin(a)) = sin(a) = sqrt(1 - cos^2(a))
    bounds.cone_cutoff = (1.0 - mindp * mindp).sqrt();

    // quantize axis & cutoff to 8-bit SNORM format
    bounds.cone_axis_s8[0] = quantize_snorm(bounds.cone_axis[0], 8).try_into().unwrap();
    bounds.cone_axis_s8[1] = quantize_snorm(bounds.cone_axis[1], 8).try_into().unwrap();
    bounds.cone_axis_s8[2] = quantize_snorm(bounds.cone_axis[2], 8).try_into().unwrap();

    // for the 8-bit test to be conservative, we need to adjust the cutoff by measuring the max. error
    let cone_axis_s8_e0 = (bounds.cone_axis_s8[0] as f32 / 127.0 - bounds.cone_axis[0]).abs();
    let cone_axis_s8_e1 = (bounds.cone_axis_s8[1] as f32 / 127.0 - bounds.cone_axis[1]).abs();
    let cone_axis_s8_e2 = (bounds.cone_axis_s8[2] as f32 / 127.0 - bounds.cone_axis[2]).abs();

    // note that we need to round this up instead of rounding to nearest, hence +1
    let cone_cutoff_s8 =
        (127.0 * (bounds.cone_cutoff + cone_axis_s8_e0 + cone_axis_s8_e1 + cone_axis_s8_e2) + 1.0) as i32;

    bounds.cone_cutoff_s8 = if cone_cutoff_s8 > 127 {
        127
    } else {
        cone_cutoff_s8.try_into().unwrap()
    };

    bounds
}

/// Creates bounding volumes that can be used for frustum, backface and occlusion culling.
///
/// For backface culling with orthographic projection, use the following formula to reject backfacing clusters:
/// ```glsl
/// dot(view, cone_axis) >= cone_cutoff
/// ```
///
/// For perspective projection, you can use the formula that needs cone apex in addition to axis & cutoff:
/// ```glsl
/// dot(normalize(cone_apex - camera_position), cone_axis) >= cone_cutoff
/// ```
///
/// Alternatively, you can use the formula that doesn't need cone apex and uses bounding sphere instead:
/// ```glsl
/// dot(normalize(center - camera_position), cone_axis) >= cone_cutoff + radius / length(center - camera_position)
/// ```
/// or an equivalent formula that doesn't have a singularity at center = camera_position:
/// ```glsl
/// dot(center - camera_position, cone_axis) >= cone_cutoff * length(center - camera_position) + radius
/// ```
///
/// The formula that uses the apex is slightly more accurate but needs the apex; if you are already using bounding sphere
/// to do frustum/occlusion culling, the formula that doesn't use the apex may be preferable (for derivation see
/// Real-Time Rendering 4th Edition, section 19.3).
///
/// # Arguments
///
/// * `indices`: should have at most 256 unique vertex indices, `indices.len() / 3` must not exceed implementation limits (<= 512)
/// * `positions`: should specify all vertices in the entire mesh, not cluster or meshlet
pub fn compute_cluster_bounds<P>(indices: &[u32], positions: &P) -> Bounds
where
    P: VertexSource<[f32; 3]> + ?Sized,
{
    assert!(indices.len().is_multiple_of(3));
    assert!(indices.len() / 3 <= MESHLET_MAX_TRIANGLES);

    let vertex_count = positions.vertex_count();

    let mut cache = [u32::MAX; 512];

    let mut corners = [0u32; MESHLET_MAX_TRIANGLES * 3 + 1]; // +1 for branchless slot
    let mut corner_count = 0;

    for v in indices {
        assert!((*v as usize) < vertex_count);

        let c = &mut cache[*v as usize & 511];

        // branchless append if vertex isn't in cache
        corners[corner_count] = *v;
        corner_count += (*c != *v) as usize;
        *c = *v;
    }

    compute_cluster_bounds_inner(indices, &corners[0..corner_count], positions)
}

/// Creates bounding volumes that can be used for frustum, backface and occlusion culling.
///
/// Same as [compute_cluster_bounds] but with meshlets as input.
pub fn compute_meshlet_bounds<P>(meshlet_vertices: &[u32], meshlet_triangles: &[u8], positions: &P) -> Bounds
where
    P: VertexSource<[f32; 3]> + ?Sized,
{
    assert!(meshlet_triangles.len().is_multiple_of(3));

    let triangle_count = meshlet_triangles.len() / 3;
    assert!(triangle_count <= MESHLET_MAX_TRIANGLES);

    let vertex_count = positions.vertex_count();

    let mut indices = [0u32; MESHLET_MAX_TRIANGLES * 3];
    let mut corner_count = 0;

    for (i, t) in meshlet_triangles.iter().enumerate() {
        let t = *t as usize;
        let index = meshlet_vertices[t];
        assert!((index as usize) < vertex_count);

        indices[i] = index;

        // meshlet_vertices should only contain vertices used by triangle indices, which is the case for any well formed meshlet
        corner_count = corner_count.max(t + 1);
    }

    compute_cluster_bounds_inner(
        &indices[0..meshlet_triangles.len()],
        &meshlet_vertices[0..corner_count],
        positions,
    )
}

/// Creates bounding sphere around a set of points or a set of spheres; returns the center and radius of the sphere, with other fields of the result set to 0.
///
/// # Arguments
///
/// * `positions`: sphere centers (or points, if `radii` is `None`)
/// * `radii`: when it's not `None`, it should have a non-negative radius for each element of `positions`
pub fn compute_sphere_bounds<P>(positions: &P, radii: Option<&[f32]>) -> Bounds
where
    P: VertexSource<[f32; 3]> + ?Sized,
{
    assert!(radii.is_none_or(|radii| radii.len() == positions.vertex_count()));

    let mut bounds = Bounds::default();

    if positions.vertex_count() == 0 {
        return bounds;
    }

    let psphere = compute_bounding_sphere(positions, radii, 7, None);

    bounds.center = [psphere[0], psphere[1], psphere[2]];
    bounds.radius = psphere[3];

    bounds
}

fn optimize_meshlet_inner(meshlet_vertices: &mut [u32], meshlet_triangles: &mut [u8], level: u32) {
    let triangle_count = meshlet_triangles.len() / 3;
    let vertex_count = meshlet_vertices.len();

    assert!(triangle_count <= MESHLET_MAX_TRIANGLES);
    assert!(vertex_count <= MESHLET_MAX_VERTICES);
    assert!(level <= 9);

    let indices = meshlet_triangles;
    let vertices = meshlet_vertices;

    // cache tracks vertex timestamps (corresponding to triangle index! all 3 vertices are added at the same time and never removed)
    let mut cache = [0u8; MESHLET_MAX_VERTICES];

    // note that we start from a value that means all vertices aren't in cache
    let mut cache_last: u8 = 128;
    const CACHE_CUTOFF: u8 = 3; // 3 triangles = ~5..9 vertices depending on reuse

    // vertex valence is used to prioritize triangles for level>0
    // note: we use 8-bit counters for performance; for outlier vertices the valence is incorrect but that just affects the heuristic
    let mut valence = [0u8; MESHLET_MAX_VERTICES];

    for index in &indices[..triangle_count * 3] {
        assert!((*index as usize) < vertex_count);

        valence[*index as usize] = valence[*index as usize].wrapping_add(1);
    }

    for i in 0..triangle_count {
        let mut next = -1;
        let mut next_score = -1;
        let mut edges = 0;

        for j in i..triangle_count {
            let a = indices[j * 3 + 0] as usize;
            let b = indices[j * 3 + 1] as usize;
            let c = indices[j * 3 + 2] as usize;
            assert!(a < vertex_count && b < vertex_count && c < vertex_count);

            // compute cache distance using unsigned 8-bit subtraction, so cache timestamp overflow is handled gracefully
            let ad = cache_last.wrapping_sub(cache[a]);
            let bd = cache_last.wrapping_sub(cache[b]);
            let cd = cache_last.wrapping_sub(cache[c]);

            let match_ = (ad < CACHE_CUTOFF) as i32 + (bd < CACHE_CUTOFF) as i32 + (cd < CACHE_CUTOFF) as i32;

            if level > 0 {
                // prefer low minimum valence
                let vmin = valence[a].min(valence[b]).min(valence[c]) as i32;

                // prefer vertices with smaller cache distance and valence to improve traversal locality
                let score = match_ * 1024 + (1023 - ad as i32 - bd as i32 - cd as i32);
                let score = score * 256 + (255 - vmin);

                next = if score > next_score { j as i32 } else { next };
                next_score = if score > next_score { score } else { next_score };

                // terminate after finding enough edge matches
                if match_ >= 2 {
                    edges += 1;

                    if edges >= level {
                        break;
                    }
                }
            } else {
                let score = match_;

                next = if score > next_score { j as i32 } else { next };
                next_score = if score > next_score { score } else { next_score };

                // settle for a first edge match, which makes the function ~linear in practice
                if match_ >= 2 {
                    break;
                }
            }
        }

        assert!(next >= 0);

        let a = indices[next as usize * 3 + 0];
        let b = indices[next as usize * 3 + 1];
        let c = indices[next as usize * 3 + 2];

        // shift triangles before the next one forward so that we always keep an ordered partition
        // note: this could have swapped triangles [i] and [next] but that distorts the order and may skew the output sequence
        let count = (next as usize - i) * 3;
        indices.copy_within((i * 3)..(i * 3 + count), (i + 1) * 3);

        indices[i * 3 + 0] = a;
        indices[i * 3 + 1] = b;
        indices[i * 3 + 2] = c;

        // cache timestamp is the same between all vertices of each triangle to reduce overflow
        cache_last = cache_last.wrapping_add(1);
        cache[a as usize] = cache_last;
        cache[b as usize] = cache_last;
        cache[c as usize] = cache_last;

        // update vertex valences for scoring heuristic
        for v in [a, b, c] {
            valence[v as usize] = valence[v as usize].wrapping_sub(1);
        }
    }

    // rotate triangles to maximize compressibility; only done at level >= 1 for compatibility
    if level >= 1 {
        cache[..vertex_count].fill(0);

        for i in 0..triangle_count {
            let mut a = indices[i * 3 + 0];
            let mut b = indices[i * 3 + 1];
            let mut c = indices[i * 3 + 2];

            let used = [a, b, c].map(|v| cache[v as usize] != 0);

            // if only the middle vertex has been used, rotate triangle to ensure new vertices are always sequential
            if used == [false, true, false] {
                // abc -> bca
                (a, b, c) = (b, c, a);
            } else if used == [false, false, false] {
                // out of three edges, the edge ab can not be reused by subsequent triangles in some encodings
                // if subsequent triangles don't share edges ca or bc, we can rotate the triangle to fix this
                let mut needab = false;
                let mut needbc = false;
                let mut needca = false;

                for j in (i + 1)..triangle_count.min(i + CACHE_CUTOFF as usize + 1) {
                    let oa = indices[j * 3 + 0];
                    let ob = indices[j * 3 + 1];
                    let oc = indices[j * 3 + 2];

                    // note: edge comparisons are reversed as reused edges are flipped
                    needab |= (oa == b && ob == a) || (ob == b && oc == a) || (oc == b && oa == a);
                    needbc |= (oa == c && ob == b) || (ob == c && oc == b) || (oc == c && oa == b);
                    needca |= (oa == a && ob == c) || (ob == a && oc == c) || (oc == a && oa == c);
                }

                if needab && !needbc {
                    // abc -> bca
                    (a, b, c) = (b, c, a);
                } else if needab && !needca {
                    // abc -> cab
                    (a, b, c) = (c, a, b);
                } else if !needab && needbc && !needca {
                    // abc -> cab: put bc at most recent FIFO position
                    (a, b, c) = (c, a, b);
                }
            }

            indices[i * 3 + 0] = a;
            indices[i * 3 + 1] = b;
            indices[i * 3 + 2] = c;

            cache[a as usize] = 1;
            cache[b as usize] = 1;
            cache[c as usize] = 1;
        }
    }

    // reorder meshlet vertices for access locality assuming index buffer is scanned sequentially
    let mut order = [0u32; MESHLET_MAX_VERTICES];

    let mut remap = [UNUSED; MESHLET_MAX_VERTICES];

    let mut vertex_offset = 0;

    for i in 0..triangle_count * 3 {
        let r = &mut remap[indices[i] as usize];

        if *r == UNUSED {
            *r = vertex_offset as i16;
            order[vertex_offset] = vertices[indices[i] as usize];
            vertex_offset += 1;
        }

        indices[i] = *r as u8;
    }

    assert!(vertex_offset <= vertex_count);
    vertices[0..vertex_offset].copy_from_slice(&order[0..vertex_offset]);
}

/// Reorders meshlet vertices and triangles to maximize locality which can improve rasterizer throughput or ray tracing performance when using fast-build modes.
///
/// # Arguments
///
/// * `meshlet_vertices` and `meshlet_triangles`: must refer to meshlet data; when [`build_meshlets`](crate::cluster::build_meshlets) is used, these need to be computed from [Meshlet::vertex_offset](crate::cluster::Meshlet::vertex_offset) and [Meshlet::triangle_offset](crate::cluster::Meshlet::triangle_offset)
pub fn optimize_meshlet(meshlet_vertices: &mut [u32], meshlet_triangles: &mut [u8]) {
    optimize_meshlet_inner(meshlet_vertices, meshlet_triangles, 0);
}

/// Reorders meshlet vertices and triangles to maximize locality, with higher levels resulting in smaller compressed size at the cost of optimization time.
///
/// At level 0 the result is equivalent to [optimize_meshlet]; levels >= 1 may rotate triangle corners to improve compression (which can change provoking vertex and affect opacity micromap data).
///
/// # Arguments
///
/// * `level`: should be in the range `0..=9` with 0 equivalent to [optimize_meshlet] and 9 being the slowest; the sweet spot for compression ratio is around 3
pub fn optimize_meshlet_level(meshlet_vertices: &mut [u32], meshlet_triangles: &mut [u8], level: u32) {
    optimize_meshlet_inner(meshlet_vertices, meshlet_triangles, level);
}

/// Extracts meshlet-local vertex and triangle indices from absolute cluster indices.
///
/// Fills `triangles` and `vertices` such that `vertices[triangles[i]] == indices[i]`, and returns the number of unique vertices.
///
/// # Arguments
///
/// * `vertices`: must contain enough space for the resulting references (up to 256 elements)
/// * `triangles`: must contain enough space for local indices (`indices.len()` elements)
/// * `indices`: should have at most 256 unique vertex indices, `indices.len() / 3` must not exceed implementation limits (<= 512)
pub fn extract_meshlet_indices(vertices: &mut [u32], triangles: &mut [u8], indices: &[u32]) -> usize {
    assert!(indices.len().is_multiple_of(3));
    assert!(indices.len() / 3 <= MESHLET_MAX_TRIANGLES);
    assert!(triangles.len() >= indices.len());

    let mut unique = 0;

    // direct mapped cache for fast lookups based on low index bits; inspired by vk_lod_clusters from NVIDIA
    let mut cache = [-1i16; 1024];

    for (v, triangle) in indices.iter().zip(triangles.iter_mut()) {
        let key = *v as usize & (cache.len() - 1);
        let c = cache[key];

        // fast path: vertex has been seen before
        if c >= 0 && vertices[c as usize] == *v {
            *triangle = c as u8;
            continue;
        }

        // fast path: vertex has never been seen before
        if c < 0 {
            assert!(unique < MESHLET_MAX_VERTICES);
            cache[key] = unique as i16;
            *triangle = unique as u8;
            vertices[unique] = *v;
            unique += 1;
            continue;
        }

        // slow path: collision with a different vertex, so we need to look through all vertices
        let pos = vertices[..unique].iter().position(|o| o == v).unwrap_or(unique);

        if pos == unique {
            assert!(unique < MESHLET_MAX_VERTICES);
            vertices[unique] = *v;
            unique += 1;
        }

        cache[key] = pos as i16;
        *triangle = pos as u8;
    }

    assert!(unique <= MESHLET_MAX_VERTICES);
    unique
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_extract_meshlet() {
        // 15 and 1039 collide in low 10 bits
        let indices = [0, 7, 15, 1039, 7, 15];

        let mut vertices = [0; 4];
        let mut triangles = [0; 6];
        let unique = extract_meshlet_indices(&mut vertices, &mut triangles, &indices);
        assert_eq!(unique, 4);

        // verify the invariant: vertices[triangles[i]] == indices[i]
        for (t, i) in triangles.iter().zip(indices) {
            assert_eq!(vertices[*t as usize], i);
        }

        assert_eq!(vertices, [0, 7, 15, 1039]);
        assert_eq!(triangles, [0, 1, 2, 3, 1, 2]);
    }

    #[test]
    fn test_cluster_bounds_degenerate() {
        let vbd = [[0.0; 3]; 3];
        let ibd = [0, 0, 0];
        let ib1 = [0, 1, 2];

        // all of the bounds below are degenerate as they use 0 triangles, one topology-degenerate triangle and one position-degenerate triangle respectively
        let bounds0 = compute_cluster_bounds::<[[f32; 3]; 0]>(&[], &[]);
        let boundsd = compute_cluster_bounds(&ibd, &vbd);
        let bounds1 = compute_cluster_bounds(&ib1, &vbd);

        assert!(bounds0.center == [0.0, 0.0, 0.0] && bounds0.radius == 0.0);
        assert!(boundsd.center == [0.0, 0.0, 0.0] && boundsd.radius == 0.0);
        assert!(bounds1.center == [0.0, 0.0, 0.0] && bounds1.radius == 0.0);

        let vb1 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let ib2 = [0, 1, 2, 0, 2, 1];

        // these bounds have a degenerate cone since the cluster has two triangles with opposite normals
        let bounds2 = compute_cluster_bounds(&ib2, &vb1);

        assert!(bounds2.cone_apex == [0.0, 0.0, 0.0]);
        assert!(bounds2.cone_axis == [0.0, 0.0, 0.0]);
        assert!(bounds2.cone_cutoff == 1.0);
        assert!(bounds2.cone_axis_s8 == [0, 0, 0]);
        assert!(bounds2.cone_cutoff_s8 == 127);

        // however, the bounding sphere needs to be in tact (here we only check bbox for simplicity)
        assert!(bounds2.center[0] - bounds2.radius <= 0.0 && bounds2.center[0] + bounds2.radius >= 1.0);
        assert!(bounds2.center[1] - bounds2.radius <= 0.0 && bounds2.center[1] + bounds2.radius >= 1.0);
        assert!(bounds2.center[2] - bounds2.radius <= 0.0 && bounds2.center[2] + bounds2.radius >= 1.0);
    }

    #[test]
    fn test_sphere_bounds() {
        let vb = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
        ];
        let vbr = [0.0, 1.0, 2.0, 3.0];

        // without the radius, the center is inside the tetrahedron
        let bounds = compute_sphere_bounds(&vb, None);
        assert!((bounds.center[0] - 0.5).abs() < 1e-2);
        assert!((bounds.center[1] - 0.5).abs() < 1e-2);
        assert!((bounds.center[2] - 0.5).abs() < 1e-2);
        assert!(bounds.radius < 0.87);

        // when using the radius, the last sphere envelops the entire set
        let bounds = compute_sphere_bounds(&vb, Some(&vbr));
        assert!((bounds.center[0] - 1.0).abs() < 1e-2);
        assert!((bounds.center[1] - 0.0).abs() < 1e-2);
        assert!((bounds.center[2] - 1.0).abs() < 1e-2);
        assert!((bounds.radius - 3.0).abs() < 1e-2);
    }

    #[test]
    fn test_optimize_meshlet_large() {
        // triangle strip that's long enough for the internal 8-bit timestamps to overflow
        let mut mv: Vec<u32> = (0..202).collect();
        let mut mt: Vec<u8> = (0..200).flat_map(|i| [i, i + 1, i + 2]).collect();

        optimize_meshlet(&mut mv, &mut mt);

        // the strip is already in optimal order
        assert!(mv.iter().copied().eq(0..202));
        assert!(mt.iter().copied().eq((0..200).flat_map(|i| [i, i + 1, i + 2])));
    }

    #[test]
    fn test_optimize_meshlet_unused_vertices() {
        let mut mv = [10, 11, 12, 13];
        let mut mt = [3, 1, 2];

        optimize_meshlet(&mut mv, &mut mt);

        assert_eq!(mv[..3], [13, 11, 12]);
        assert_eq!(mt, [0, 1, 2]);
    }
}
