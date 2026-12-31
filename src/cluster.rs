//! Meshlet building and cluster bounds generation

// This work is based on:
// Graham Wihlidal. Optimizing the Graphics Pipeline with Compute. 2016
// Matthaeus Chajdas. GeometryFX 1.2 - Cluster Culling. 2016
// Jack Ritter. An Efficient Bounding Sphere. 1990
// Thomas Larsson. Fast and Tight Fitting Bounding Spheres. 2008
// Ingo Wald, Vlastimil Havran. On building fast kd-Trees for Ray Tracing, and on doing that in O(N log N). 2006

use crate::quantize::quantize_snorm;
use crate::util::zero_inverse;
use crate::vertex::{TriangleAdjacency, Vertex, build_triangle_adjacency};

const UNUSED: i16 = -1;

/// This must be <= 256 since meshlet indices are stored as bytes
const MESHLET_MAX_VERTICES: usize = 256;

/// A reasonable limit is around 2 * `MESHLET_MAX_VERTICES` or less
const MESHLET_MAX_TRIANGLES: usize = 512;

/// We keep a limited number of seed triangles and add a few triangles per finished meshlet
const MESHLET_MAX_SEEDS: usize = 256;
const MESHLET_ADD_SEEDS: usize = 4;

/// To avoid excessive recursion for malformed inputs, we limit the maximum depth of the tree
const MESHLET_MAX_TREE_DEPTH: i32 = 50;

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

/// Meshlet is a small mesh cluster (subset) that consists of:
/// - triangles, an 8-bit micro triangle (index) buffer, that for each triangle specifies three local vertices to use;
/// - vertices, a 32-bit vertex indirection buffer, that for each local vertex specifies which mesh vertex to fetch vertex attributes from.
///
/// For efficiency, meshlet triangles and vertices are packed into two large arrays; this structure contains offsets and counts to access the data.
#[derive(Clone, Default)]
pub struct Meshlet {
    /* offsets within meshlet_vertices and meshlet_triangles arrays with meshlet data */
    pub vertex_offset: u32,
    pub triangle_offset: u32,

    /* number of vertices and triangles used in the meshlet; data is stored in consecutive range [offset..offset+count) for vertices and [offset..offset+count*3) for triangles */
    pub vertex_count: u32,
    pub triangle_count: u32,
}

impl Meshlet {
    pub fn vertices<'a>(&self, vertices: &'a [u32]) -> &'a [u32] {
        let offset = self.vertex_offset as usize;
        let count = self.vertex_count as usize;

        &vertices[offset..offset + count]
    }

    pub fn vertices_mut<'a>(&self, vertices: &'a mut [u32]) -> &'a mut [u32] {
        let offset = self.vertex_offset as usize;
        let count = self.vertex_count as usize;

        &mut vertices[offset..offset + count]
    }

    pub fn triangles<'a>(&self, triangles: &'a [u8]) -> &'a [u8] {
        let offset = self.triangle_offset as usize;
        let count = self.triangle_count as usize;

        &triangles[offset..offset + count * 3]
    }

    pub fn triangles_mut<'a>(&self, triangles: &'a mut [u8]) -> &'a mut [u8] {
        let offset = self.triangle_offset as usize;
        let count = self.triangle_count as usize;

        &mut triangles[offset..offset + count * 3]
    }
}

fn build_triangle_adjacency_sparse(adjacency: &mut TriangleAdjacency, indices: &[u32], vertex_count: usize) {
    let face_count = indices.len() / 3;

    // sparse mode can build adjacency more quickly by ignoring unused vertices, using a bit to mark visited vertices
    const SPARSE_SEEN: u32 = 1 << 31;
    assert!(indices.len() < SPARSE_SEEN as usize);

    // allocate arrays
    // note: zeroed memory is typically provided lazily by the OS, so counts of unused vertices don't have to be touched
    adjacency.counts = vec![0; vertex_count];
    adjacency.offsets = vec![0; vertex_count];
    adjacency.data = vec![0; indices.len()];

    // fill triangle counts
    for index in indices {
        adjacency.counts[*index as usize] += 1;
    }

    // fill offset table; uses `SPARSE_SEEN` bit to tag visited vertices
    let mut offset = 0;

    for index in indices {
        let v = *index as usize;

        if (adjacency.counts[v] & SPARSE_SEEN) == 0 {
            adjacency.offsets[v] = offset;
            offset += adjacency.counts[v];
            adjacency.counts[v] |= SPARSE_SEEN;
        }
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
    // also fix counts (that were marked with `SPARSE_SEEN` by the first pass)
    for index in indices {
        let v = *index as usize;

        if (adjacency.counts[v] & SPARSE_SEEN) != 0 {
            adjacency.counts[v] &= !SPARSE_SEEN;

            assert!(adjacency.offsets[v] >= adjacency.counts[v]);
            adjacency.offsets[v] -= adjacency.counts[v];
        }
    }
}

fn clear_used(used: &mut [i16], vertex_count: usize, indices: &[u32]) {
    // for sparse inputs, it's faster to only clear vertices referenced by the index buffer
    if vertex_count <= indices.len() {
        used.fill(UNUSED);
    } else {
        for index in indices {
            used[*index as usize] = UNUSED;
        }
    }
}

fn compute_bounding_sphere<Point>(points: &[Point], radii: Option<&[f32]>, axis_count: usize) -> [f32; 4]
where
    Point: Vertex,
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

    assert!(!points.is_empty());
    assert!(axis_count <= AXES.len());

    let radius_at = |i: usize| radii.map_or(0.0, |radii| radii[i]);

    // find extremum points along all axes; for each axis we get a pair of points with min/max coordinates
    let mut pmin = [0usize; 7];
    let mut pmax = [0usize; 7];
    let mut tmin = [f32::MAX; 7];
    let mut tmax = [-f32::MAX; 7];

    for (i, p) in points.iter().enumerate() {
        let p = p.pos();
        let r = radius_at(i);

        for axis in 0..axis_count {
            let ax = &AXES[axis];

            let tp = ax[0] * p[0] + ax[1] * p[1] + ax[2] * p[2];
            let tpmin = tp - r;
            let tpmax = tp + r;

            if tpmin < tmin[axis] {
                pmin[axis] = i;
                tmin[axis] = tpmin;
            }
            if tpmax > tmax[axis] {
                pmax[axis] = i;
                tmax[axis] = tpmax;
            }
        }
    }

    // find the pair of points with largest distance
    let mut paxis = 0;
    let mut paxisdr = 0.0;

    for axis in 0..axis_count {
        let p1 = points[pmin[axis]].pos();
        let p2 = points[pmax[axis]].pos();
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
    let p1 = points[pmin[paxis]].pos();
    let p2 = points[pmax[paxis]].pos();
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
    for (i, p) in points.iter().enumerate() {
        let p = p.pos();
        let r = radius_at(i);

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

#[derive(Clone, Default)]
struct Cone {
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
}

impl Vertex for Cone {
    fn pos(&self) -> [f32; 3] {
        [self.px, self.py, self.pz]
    }
}

fn get_meshlet_score(distance: f32, spread: f32, cone_weight: f32, expected_radius: f32) -> f32 {
    let cone = 1.0 - spread * cone_weight;
    let cone_clamped = cone.max(1e-3);

    (1.0 + distance / expected_radius * (1.0 - cone_weight)) * cone_clamped
}

fn get_meshlet_cone(acc: &Cone, triangle_count: u32) -> Cone {
    let mut result = acc.clone();

    let center_scale = zero_inverse(triangle_count as f32);

    result.px *= center_scale;
    result.py *= center_scale;
    result.pz *= center_scale;

    let axis_length = result.nx * result.nx + result.ny * result.ny + result.nz * result.nz;
    let axis_scale = if axis_length == 0.0 {
        0.0
    } else {
        1.0 / axis_length.sqrt()
    };

    result.nx *= axis_scale;
    result.ny *= axis_scale;
    result.nz *= axis_scale;

    result
}

fn compute_triangle_cones<V>(triangles: &mut [Cone], indices: &[u32], vertices: &[V]) -> f32
where
    V: Vertex,
{
    let face_count = indices.len() / 3;

    let mut mesh_area = 0.0;

    for i in 0..face_count {
        let a = indices[i * 3 + 0];
        let b = indices[i * 3 + 1];
        let c = indices[i * 3 + 2];

        let p0 = vertices[a as usize].pos();
        let p1 = vertices[b as usize].pos();
        let p2 = vertices[c as usize].pos();

        let p10 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let p20 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let normalx = p10[1] * p20[2] - p10[2] * p20[1];
        let normaly = p10[2] * p20[0] - p10[0] * p20[2];
        let normalz = p10[0] * p20[1] - p10[1] * p20[0];

        let area = (normalx * normalx + normaly * normaly + normalz * normalz).sqrt();
        let invarea = zero_inverse(area);

        triangles[i].px = (p0[0] + p1[0] + p2[0]) / 3.0;
        triangles[i].py = (p0[1] + p1[1] + p2[1]) / 3.0;
        triangles[i].pz = (p0[2] + p1[2] + p2[2]) / 3.0;

        triangles[i].nx = normalx * invarea;
        triangles[i].ny = normaly * invarea;
        triangles[i].nz = normalz * invarea;

        mesh_area += area;
    }

    mesh_area
}

#[allow(clippy::too_many_arguments)]
fn append_meshlet(
    meshlet: &mut Meshlet,
    abc: [u32; 3],
    used: &mut [i16],
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    meshlet_offset: usize,
    max_vertices: usize,
    max_triangles: usize,
    split: bool,
) -> bool {
    let [a, b, c] = abc;

    let av = used[a as usize];
    let bv = used[b as usize];
    let cv = used[c as usize];

    let used_extra = [av, bv, cv].iter().filter(|v| **v == UNUSED).count();

    let mut result = false;

    if meshlet.vertex_count as usize + used_extra > max_vertices
        || meshlet.triangle_count as usize >= max_triangles
        || split
    {
        meshlets[meshlet_offset] = meshlet.clone();

        for j in 0..meshlet.vertex_count {
            used[meshlet_vertices[meshlet.vertex_offset as usize + j as usize] as usize] = UNUSED;
        }

        meshlet.vertex_offset += meshlet.vertex_count;
        meshlet.triangle_offset += meshlet.triangle_count * 3;
        meshlet.vertex_count = 0;
        meshlet.triangle_count = 0;

        result = true;
    }

    // note: `used` has to be re-read for each vertex, as degenerate triangles can refer to the same vertex multiple times
    if used[a as usize] == UNUSED {
        used[a as usize] = meshlet.vertex_count as i16;
        meshlet_vertices[(meshlet.vertex_offset + meshlet.vertex_count) as usize] = a;
        meshlet.vertex_count += 1;
    }

    if used[b as usize] == UNUSED {
        used[b as usize] = meshlet.vertex_count as i16;
        meshlet_vertices[(meshlet.vertex_offset + meshlet.vertex_count) as usize] = b;
        meshlet.vertex_count += 1;
    }

    if used[c as usize] == UNUSED {
        used[c as usize] = meshlet.vertex_count as i16;
        meshlet_vertices[(meshlet.vertex_offset + meshlet.vertex_count) as usize] = c;
        meshlet.vertex_count += 1;
    }

    let offset = (meshlet.triangle_offset + meshlet.triangle_count * 3) as usize;
    meshlet_triangles[offset..offset + 3].copy_from_slice(&[
        used[a as usize] as u8,
        used[b as usize] as u8,
        used[c as usize] as u8,
    ]);
    meshlet.triangle_count += 1;

    result
}

#[derive(Clone, Copy, Default)]
struct KdNode {
    node_type: KdNodeType,
    /// * leaves: number of points including this one
    /// * branches: left subtree = skip 1, right subtree = skip 1 + children
    children: u32,
}

#[derive(Clone, Copy)]
enum KdNodeType {
    Branch { axis: u8, split: f32 },
    Leaf { index: u32 },
}

impl Default for KdNodeType {
    fn default() -> Self {
        Self::Leaf { index: !0u32 }
    }
}

fn kd_tree_partition<Point>(indices: &mut [u32], points: &[Point], axis: u32, pivot: f32) -> usize
where
    Point: Vertex,
{
    let mut m = 0;

    // invariant: elements in range [0, m) are < pivot, elements in range [m, i) are >= pivot
    for i in 0..indices.len() {
        let v = points[indices[i] as usize].pos()[axis as usize];

        // swap(m, i) unconditionally
        indices.swap(m, i);

        // when v >= pivot, we swap i with m without advancing it, preserving invariants
        m += (v < pivot) as usize;
    }

    m
}

fn kd_tree_build_leaf(offset: usize, nodes: &mut [KdNode], indices: &[u32]) -> usize {
    let result = &mut nodes[offset];

    *result = KdNode {
        node_type: KdNodeType::Leaf { index: indices[0] },
        children: indices.len() as u32,
    };

    // all remaining points are stored in nodes immediately following the leaf
    for i in 1..indices.len() {
        let tail = &mut nodes[offset + i];

        *tail = KdNode {
            node_type: KdNodeType::Leaf { index: indices[i] },
            children: !0u32, // bogus value to prevent misuse
        };
    }

    offset + indices.len()
}

fn kd_tree_build<Point>(
    offset: usize,
    nodes: &mut [KdNode],
    points: &[Point],
    indices: &mut [u32],
    leaf_size: usize,
    depth: i32,
) -> usize
where
    Point: Vertex,
{
    assert!(!indices.is_empty());

    if indices.len() <= leaf_size {
        return kd_tree_build_leaf(offset, nodes, indices);
    }

    let mut mean = [0f32; 3];
    let mut vars = [0f32; 3];
    let mut runc = 1.0;
    let mut runs = 1.0;

    // gather statistics on the points in the subtree using Welford's algorithm
    for i in 0..indices.len() {
        let point = points[indices[i] as usize].pos();

        for k in 0..3 {
            let delta = point[k] - mean[k];
            mean[k] += delta * runs;
            vars[k] += delta * (point[k] - mean[k]);
        }

        runc += 1.0;
        runs = 1.0 / runc;
    }

    // split axis is one where the variance is largest
    let axis: u32 = if vars[0] >= vars[1] && vars[0] >= vars[2] {
        0
    } else if vars[1] >= vars[2] {
        1
    } else {
        2
    };

    let split = mean[axis as usize];
    let middle = kd_tree_partition(indices, points, axis, split);

    // when the partition is degenerate simply consolidate the points into a single node
    // this also ensures recursion depth is bounded on pathological inputs
    if middle <= leaf_size / 2 || middle >= indices.len() - leaf_size / 2 || depth >= MESHLET_MAX_TREE_DEPTH {
        return kd_tree_build_leaf(offset, nodes, indices);
    }

    {
        let result = &mut nodes[offset];
        result.node_type = KdNodeType::Branch {
            axis: axis as u8,
            split,
        };
    }

    // left subtree is right after our node
    let next_offset = kd_tree_build(offset + 1, nodes, points, &mut indices[0..middle], leaf_size, depth + 1);

    // distance to the right subtree is represented explicitly
    assert!(next_offset - offset > 1);
    {
        let result = &mut nodes[offset];
        result.children = (next_offset - offset - 1) as u32;
    }

    kd_tree_build(next_offset, nodes, points, &mut indices[middle..], leaf_size, depth + 1)
}

#[allow(clippy::too_many_arguments)]
fn kd_tree_nearest<Point>(
    nodes: &mut [KdNode],
    root: u32,
    points: &[Point],
    emitted_flags: &[bool],
    position: &[f32; 3],
    result: &mut u32,
    limit: &mut f32,
) where
    Point: Vertex,
{
    let KdNode { node_type, children } = nodes[root as usize];

    if children == 0 {
        return;
    }

    match node_type {
        KdNodeType::Leaf { .. } => {
            let mut inactive = true;

            for i in 0..children {
                match nodes[root as usize + i as usize].node_type {
                    KdNodeType::Leaf { index } => {
                        if emitted_flags[index as usize] {
                            continue;
                        }

                        inactive = false;

                        let point: [f32; 3] = points[index as usize].pos();

                        let dx = point[0] - position[0];
                        let dy = point[1] - position[1];
                        let dz = point[2] - position[2];
                        let distance = (dx * dx + dy * dy + dz * dz).sqrt();

                        if distance < *limit {
                            *result = index;
                            *limit = distance;
                        }
                    }
                    KdNodeType::Branch { .. } => panic!(),
                }
            }

            // deactivate leaves that no longer have items to emit
            if inactive {
                nodes[root as usize].children = 0;
            }
        }
        KdNodeType::Branch { axis, split } => {
            // branch; we order recursion to process the node that search position is in first
            let delta = position[axis as usize] - split;
            let first = if delta <= 0.0 { 0 } else { children };
            let second = first ^ children;

            // deactivate branches that no longer have items to emit to accelerate traversal
            // note that we do this *before* recursing which delays deactivation but keeps tail calls
            if (nodes[(root + 1 + first) as usize].children | nodes[(root + 1 + second) as usize].children) == 0 {
                nodes[root as usize].children = 0;
            }

            // recursion depth is bounded by tree depth (which is limited by construction)
            kd_tree_nearest(nodes, root + 1 + first, points, emitted_flags, position, result, limit);

            // only process the other node if it can have a match based on closest distance so far
            if delta.abs() <= *limit {
                kd_tree_nearest(nodes, root + 1 + second, points, emitted_flags, position, result, limit);
            }
        }
    }
}

#[derive(Clone, Default)]
struct BvhBox {
    min: [f32; 3],
    max: [f32; 3],
}

fn box_merge(box_: &mut BvhBox, other: &BvhBox) -> f32 {
    for k in 0..3 {
        box_.min[k] = if other.min[k] < box_.min[k] {
            other.min[k]
        } else {
            box_.min[k]
        };
        box_.max[k] = if other.max[k] > box_.max[k] {
            other.max[k]
        } else {
            box_.max[k]
        };
    }

    let sx = box_.max[0] - box_.min[0];
    let sy = box_.max[1] - box_.min[1];
    let sz = box_.max[2] - box_.min[2];
    sx * sy + sx * sz + sy * sz
}

#[inline(always)]
fn radix_float(v: u32) -> u32 {
    // if sign bit is 0, flip sign bit
    // if sign bit is 1, flip everything
    let mask = ((v as i32) >> 31) as u32 | 0x80000000;
    v ^ mask
}

fn compute_histogram(hist: &mut [[u32; 3]; 1024], data: &[f32]) {
    // compute 3 10-bit histograms in parallel (dropping 2 LSB)
    for v in data {
        let id = radix_float(v.to_bits()) as usize;

        hist[(id >> 2) & 1023][0] += 1;
        hist[(id >> 12) & 1023][1] += 1;
        hist[(id >> 22) & 1023][2] += 1;
    }

    let mut sum = [0; 3];

    // replace histogram data with prefix histogram sums in-place
    for h in hist {
        let sav = *h;

        h.copy_from_slice(&sum);

        sum[0] += sav[0];
        sum[1] += sav[1];
        sum[2] += sav[2];
    }

    assert!(sum.iter().all(|s| *s as usize == data.len()));
}

fn radix_pass(destination: &mut [u32], source: &[u32], keys: &[f32], hist: &mut [[u32; 3]; 1024], pass: usize) {
    let bitoff = pass * 10 + 2; // drop 2 LSB to be able to use 3 10-bit passes

    for s in source {
        let id = (radix_float(keys[*s as usize].to_bits()) >> bitoff) & 1023;

        let h = &mut hist[id as usize][pass];
        destination[*h as usize] = *s;
        *h += 1;
    }
}

fn bvh_prepare<V>(boxes: &mut [BvhBox], centroids: &mut [f32], indices: &[u32], face_count: usize, vertices: &[V])
where
    V: Vertex,
{
    for i in 0..face_count {
        let a = indices[i * 3 + 0] as usize;
        let b = indices[i * 3 + 1] as usize;
        let c = indices[i * 3 + 2] as usize;
        assert!(a < vertices.len() && b < vertices.len() && c < vertices.len());

        let va = vertices[a].pos();
        let vb = vertices[b].pos();
        let vc = vertices[c].pos();

        let box_ = &mut boxes[i];

        for k in 0..3 {
            box_.min[k] = if va[k] < vb[k] { va[k] } else { vb[k] };
            box_.min[k] = if vc[k] < box_.min[k] { vc[k] } else { box_.min[k] };

            box_.max[k] = if va[k] > vb[k] { va[k] } else { vb[k] };
            box_.max[k] = if vc[k] > box_.max[k] { vc[k] } else { box_.max[k] };

            centroids[i + face_count * k] = (box_.min[k] + box_.max[k]) / 2.0;
        }
    }
}

fn bvh_count_vertices(order: &[u32], used: &mut [i16], indices: &[u32], mut out: Option<&mut [u32]>) -> usize {
    // count number of unique vertices
    let mut used_vertices = 0;
    for (i, index) in order.iter().enumerate() {
        let index = *index as usize;
        let a = indices[index * 3 + 0] as usize;
        let b = indices[index * 3 + 1] as usize;
        let c = indices[index * 3 + 2] as usize;

        used_vertices += (used[a] < 0) as usize + (used[b] < 0) as usize + (used[c] < 0) as usize;
        used[a] = 1;
        used[b] = 1;
        used[c] = 1;

        if let Some(out) = &mut out {
            out[i] = used_vertices as u32;
        }
    }

    // reset used[] for future invocations
    for index in order {
        let index = *index as usize;
        let a = indices[index * 3 + 0] as usize;
        let b = indices[index * 3 + 1] as usize;
        let c = indices[index * 3 + 2] as usize;

        used[a] = UNUSED;
        used[b] = UNUSED;
        used[c] = UNUSED;
    }

    used_vertices
}

fn bvh_pack_leaf(boundary: &mut [u8]) {
    // mark meshlet boundary for future reassembly
    assert!(!boundary.is_empty());

    boundary[0] = 1;
    boundary[1..].fill(0);
}

fn bvh_pack_tail(
    boundary: &mut [u8],
    order: &[u32],
    used: &mut [i16],
    indices: &[u32],
    max_vertices: usize,
    max_triangles: usize,
) {
    let count = order.len();
    let mut i = 0;

    while i < count {
        let chunk = if i + max_triangles <= count {
            max_triangles
        } else {
            count - i
        };

        if bvh_count_vertices(&order[i..i + chunk], used, indices, None) <= max_vertices {
            bvh_pack_leaf(&mut boundary[i..i + chunk]);
            i += chunk;
            continue;
        }

        // chunk is vertex bound, split it into smaller meshlets
        assert!(chunk > max_vertices / 3);

        bvh_pack_leaf(&mut boundary[i..i + max_vertices / 3]);
        i += max_vertices / 3;
    }
}

fn bvh_divisible(count: usize, min: usize, max: usize) -> bool {
    // count is representable as a sum of values in [min..max] if if it in range of [k*min..k*min+k*(max-min)]
    // equivalent to ceil(count / max) <= floor(count / min), but the form below allows using idiv (see nv_cluster_builder)
    // we avoid expensive integer divisions in the common case where min is <= max/2
    if min * 2 <= max {
        count >= min
    } else {
        count % min <= (count / min) * (max - min)
    }
}

fn bvh_compute_area(areas: &mut [f32], boxes: &[BvhBox], order: &[u32]) {
    let count = order.len();

    let mut accuml = BvhBox {
        min: [f32::MAX; 3],
        max: [-f32::MAX; 3],
    };
    let mut accumr = accuml.clone();

    for i in 0..count {
        areas[i] = box_merge(&mut accuml, &boxes[order[i] as usize]);
        areas[i + count] = box_merge(&mut accumr, &boxes[order[count - 1 - i] as usize]);
    }
}

#[allow(clippy::too_many_arguments)]
fn bvh_pivot(
    areas: &[f32],
    vertices: Option<&[u32]>,
    count: usize,
    step: usize,
    min: usize,
    max: usize,
    fill: f32,
    maxfill: usize,
    out_cost: &mut f32,
) -> usize {
    let aligned = count >= min * 2 && bvh_divisible(count, min, max);
    let end = if aligned { count - min } else { count - 1 };

    let rmaxfill = 1.0 / maxfill as i32 as f32;

    // find best split that minimizes SAH
    let mut bestsplit = 0;
    let mut bestcost = f32::MAX;

    for i in (min - 1..end).step_by(step) {
        let lsplit = i + 1;
        let rsplit = count - (i + 1);

        if !bvh_divisible(lsplit, min, max) {
            continue;
        }
        if aligned && !bvh_divisible(rsplit, min, max) {
            continue;
        }

        // areas[x] = inclusive surface area of boxes[0..x]
        // areas[count-1-x] = inclusive surface area of boxes[x..count-1]
        let larea = areas[i];
        let rarea = areas[(count - 1 - (i + 1)) + count];
        let mut cost = larea * lsplit as i32 as f32 + rarea * rsplit as i32 as f32;

        if cost > bestcost {
            continue;
        }

        // use vertex fill when splitting vertex limited clusters; note that we use the same (left->right) vertex count
        // using bidirectional vertex counts is a little more expensive to compute and produces slightly worse results in practice
        let lfill = vertices.map_or(lsplit, |vertices| vertices[i] as usize);
        let rfill = vertices.map_or(rsplit, |vertices| vertices[i] as usize);

        // fill cost; use floating point math to round up to maxfill to avoid expensive integer modulo
        let lrest = ((lfill + maxfill - 1) as i32 as f32 * rmaxfill) as i32 * maxfill as i32 - lfill as i32;
        let rrest = ((rfill + maxfill - 1) as i32 as f32 * rmaxfill) as i32 * maxfill as i32 - rfill as i32;

        cost += fill * (lrest as f32 * larea + rrest as f32 * rarea);

        if cost < bestcost {
            bestcost = cost;
            bestsplit = i + 1;
        }
    }

    *out_cost = bestcost;
    bestsplit
}

fn bvh_partition(target: &mut [u32], order: &[u32], sides: &[u8], split: usize) {
    let mut l = 0;
    let mut r = split;

    for index in order {
        let side = sides[*index as usize] as usize;
        target[if side != 0 { r } else { l }] = *index;
        l += 1;
        l -= side;
        r += side;
    }

    assert!(l == split && r == order.len());
}

/// Scratch memory used by `bvh_split`; the contents aren't preserved between the calls
struct BvhScratch {
    /// 2 floats per triangle for pivoting
    areas: Vec<f32>,
    /// 1 uint per triangle for pivoting and partitioning
    temp: Vec<u32>,
    /// 1 byte per triangle for partitioning
    sides: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn bvh_split(
    boxes: &[BvhBox],
    axes: [&mut [u32]; 3],
    boundary: &mut [u8],
    depth: i32,
    scratch: &mut BvhScratch,
    used: &mut [i16],
    indices: &[u32],
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    fill_weight: f32,
) {
    let count = axes[0].len();

    if count <= max_triangles && bvh_count_vertices(axes[0], used, indices, None) <= max_vertices {
        return bvh_pack_leaf(boundary);
    }

    // we can use step=1 unconditionally but to reduce the cost for min=max case we use step=max
    let step = if min_triangles == max_triangles && count > max_triangles {
        max_triangles
    } else {
        1
    };

    // if we could not pack the meshlet, we must be vertex bound
    let mint = if count <= max_triangles && max_vertices / 3 < min_triangles {
        max_vertices / 3
    } else {
        min_triangles
    };
    let maxfill = if count <= max_triangles {
        max_vertices
    } else {
        max_triangles
    };

    // find best split that minimizes SAH
    let mut bestk = None;
    let mut bestsplit = 0;
    let mut bestcost = f32::MAX;

    for k in 0..3 {
        bvh_compute_area(&mut scratch.areas, boxes, axes[k]);

        let vertices = if count <= max_triangles {
            // for vertex bound clusters, count number of unique vertices for each split
            bvh_count_vertices(axes[k], used, indices, Some(&mut scratch.temp));
            Some(&scratch.temp[..count])
        } else {
            None
        };

        let mut axiscost = f32::MAX;
        let axissplit = bvh_pivot(
            &scratch.areas,
            vertices,
            count,
            step,
            mint,
            max_triangles,
            fill_weight,
            maxfill,
            &mut axiscost,
        );

        if axissplit != 0 && axiscost < bestcost {
            bestk = Some(k);
            bestcost = axiscost;
            bestsplit = axissplit;
        }
    }

    // this may happen if SAH costs along the admissible splits are NaN, or due to imbalanced splits on pathological inputs
    let Some(bestk) = bestk.filter(|_| depth < MESHLET_MAX_TREE_DEPTH) else {
        return bvh_pack_tail(boundary, axes[0], used, indices, max_vertices, max_triangles);
    };

    // mark sides of split for partitioning
    for index in &axes[bestk][..bestsplit] {
        scratch.sides[*index as usize] = 0;
    }

    for index in &axes[bestk][bestsplit..] {
        scratch.sides[*index as usize] = 1;
    }

    // partition all axes into two sides, maintaining order
    for k in 0..3 {
        if k == bestk {
            continue;
        }

        let temp = &mut scratch.temp[..count];
        temp.copy_from_slice(axes[k]);
        bvh_partition(axes[k], temp, &scratch.sides, bestsplit);
    }

    let [orderx, ordery, orderz] = axes;
    let (orderxl, orderxr) = orderx.split_at_mut(bestsplit);
    let (orderyl, orderyr) = ordery.split_at_mut(bestsplit);
    let (orderzl, orderzr) = orderz.split_at_mut(bestsplit);
    let (boundaryl, boundaryr) = boundary.split_at_mut(bestsplit);

    // recursion depth is bounded due to max depth check above
    bvh_split(
        boxes,
        [orderxl, orderyl, orderzl],
        boundaryl,
        depth + 1,
        scratch,
        used,
        indices,
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );
    bvh_split(
        boxes,
        [orderxr, orderyr, orderzr],
        boundaryr,
        depth + 1,
        scratch,
        used,
        indices,
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );
}

/// Returns worst case size requirement for [build_meshlets].
pub fn build_meshlets_bound(index_count: usize, max_vertices: usize, max_triangles: usize) -> usize {
    assert!(index_count.is_multiple_of(3));
    assert!((3..=MESHLET_MAX_VERTICES).contains(&max_vertices));
    assert!((1..=MESHLET_MAX_TRIANGLES).contains(&max_triangles));

    // meshlet construction is limited by max vertices and max triangles per meshlet
    // the worst case is that the input is an unindexed stream since this equally stresses both limits
    // note that we assume that in the worst case, we leave 2 vertices unpacked in each meshlet - if we have space for 3 we can pack any triangle
    let max_vertices_conservative = max_vertices - 2;
    let meshlet_limit_vertices = index_count.div_ceil(max_vertices_conservative);
    let meshlet_limit_triangles = (index_count / 3).div_ceil(max_triangles);

    if meshlet_limit_vertices > meshlet_limit_triangles {
        meshlet_limit_vertices
    } else {
        meshlet_limit_triangles
    }
}

/// Splits the mesh into a set of meshlets where each meshlet has a micro index buffer indexing into meshlet vertices that refer to the original vertex buffer.
///
/// The resulting data can be used to render meshes using NVidia programmable mesh shading pipeline, or in other cluster-based renderers.
/// For maximum efficiency the index buffer being converted has to be optimized for vertex cache first.
/// When targeting mesh shading hardware, for maximum efficiency meshlets should be further optimized using [optimize_meshlet].
///
/// # Arguments
///
/// * `meshlets`: must contain enough space for all meshlets, worst case size can be computed with [build_meshlets_bound]
/// * `meshlet_vertices`: must contain enough space for all meshlets, worst case is `indices.len()` elements (**not** `vertex_count`!)
/// * `meshlet_triangles`: must contain enough space for all meshlets, worst case is `indices.len()` elements
/// * `max_vertices` and `max_triangles`: must not exceed implementation limits (`max_vertices` <= 256, `max_triangles` <= 512)
pub fn build_meshlets_scan(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[u32],
    vertex_count: usize,
    max_vertices: usize,
    max_triangles: usize,
) -> usize {
    assert!(indices.len().is_multiple_of(3));
    assert!((3..=MESHLET_MAX_VERTICES).contains(&max_vertices));
    assert!((1..=MESHLET_MAX_TRIANGLES).contains(&max_triangles));

    // index of the vertex in the meshlet, `UNUSED` if the vertex isn't used
    let mut used = vec![0; vertex_count];
    clear_used(&mut used, vertex_count, indices);

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0;

    for abc in indices.as_chunks().0 {
        // appends triangle to the meshlet and writes previous meshlet to the output if full
        meshlet_offset += append_meshlet(
            &mut meshlet,
            *abc,
            &mut used,
            meshlets,
            meshlet_vertices,
            meshlet_triangles,
            meshlet_offset,
            max_vertices,
            max_triangles,
            false,
        ) as usize;
    }

    if meshlet.triangle_count > 0 {
        meshlets[meshlet_offset] = meshlet.clone();
        meshlet_offset += 1;
    }

    assert!(meshlet_offset <= build_meshlets_bound(indices.len(), max_vertices, max_triangles));
    assert!(
        (meshlet.triangle_offset + meshlet.triangle_count * 3) as usize <= indices.len()
            && (meshlet.vertex_offset + meshlet.vertex_count) as usize <= indices.len()
    );

    meshlet_offset
}

#[allow(clippy::too_many_arguments)]
fn get_neighbor_triangle(
    meshlet: &Meshlet,
    meshlet_cone: &Cone,
    meshlet_vertices: &[u32],
    indices: &[u32],
    adjacency: &TriangleAdjacency,
    triangles: &[Cone],
    used: &[i16],
    meshlet_expected_radius: f32,
    cone_weight: f32,
) -> Option<usize> {
    // live triangle counts; note, we alias `adjacency.counts` as we remove triangles after emitting them so the counts always match
    let live_triangles = &adjacency.counts;

    let mut best_triangle = None;
    let mut best_priority = 5;
    let mut best_score = f32::MAX;

    for i in 0..meshlet.vertex_count {
        let index = meshlet_vertices[meshlet.vertex_offset as usize + i as usize] as usize;

        let neighbors_size = adjacency.counts[index] as usize;
        let neighbouts_offset = adjacency.offsets[index] as usize;
        let neighbors = &adjacency.data[neighbouts_offset..neighbouts_offset + neighbors_size];

        for triangle in neighbors {
            let triangle = *triangle as usize;

            let [a, b, c] = &indices[triangle * 3..triangle * 3 + 3].try_into().unwrap();

            let a = *a as usize;
            let b = *b as usize;
            let c = *c as usize;

            let extra = [used[a], used[b], used[c]].iter().filter(|v| **v == UNUSED).count();
            assert!(extra <= 2);

            let priority = if extra == 0 {
                // triangles that don't add new vertices to meshlets are max. priority
                0
            } else if live_triangles[a] == 1 || live_triangles[b] == 1 || live_triangles[c] == 1 {
                // artificially increase the priority of dangling triangles as they're expensive to add to new meshlets
                1
            } else if (live_triangles[a] == 2) as usize
                + (live_triangles[b] == 2) as usize
                + (live_triangles[c] == 2) as usize
                >= 2
            {
                // if two vertices have live count of 2, removing this triangle will make another triangle dangling which is good for overall flow
                1 + extra
            } else {
                // otherwise adjust priority to be after the above cases, 3 or 4 based on used[] count
                2 + extra
            };

            // since topology-based priority is always more important than the score, we can skip scoring in some cases
            if priority > best_priority {
                continue;
            }

            let tri_cone = &triangles[triangle];

            let dx = tri_cone.px - meshlet_cone.px;
            let dy = tri_cone.py - meshlet_cone.py;
            let dz = tri_cone.pz - meshlet_cone.pz;
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            let spread = tri_cone.nx * meshlet_cone.nx + tri_cone.ny * meshlet_cone.ny + tri_cone.nz * meshlet_cone.nz;

            let score = get_meshlet_score(distance, spread, cone_weight, meshlet_expected_radius);

            // note that topology-based priority is always more important than the score
            // this helps maintain reasonable effectiveness of meshlet data and reduces scoring cost
            if priority < best_priority || score < best_score {
                best_triangle = Some(triangle);
                best_priority = priority;
                best_score = score;
            }
        }
    }

    best_triangle
}

fn append_seed_triangles(
    seeds: &mut [u32],
    meshlet: &Meshlet,
    meshlet_vertices: &[u32],
    indices: &[u32],
    adjacency: &TriangleAdjacency,
    triangles: &[Cone],
    corner: &[f32; 3],
) -> usize {
    let live_triangles = &adjacency.counts;

    let mut best_seeds = [!0u32; MESHLET_ADD_SEEDS];
    let mut best_live = [!0u32; MESHLET_ADD_SEEDS];
    let mut best_score = [f32::MAX; MESHLET_ADD_SEEDS];

    for i in 0..meshlet.vertex_count {
        let index = meshlet_vertices[(meshlet.vertex_offset + i) as usize] as usize;

        let mut best_neighbor = !0u32;
        let mut best_neighbor_live = !0u32;

        // find the neighbor with the smallest live metric
        let neighbors_offset = adjacency.offsets[index] as usize;
        let neighbors_size = adjacency.counts[index] as usize;
        let neighbors = &adjacency.data[neighbors_offset..neighbors_offset + neighbors_size];

        for triangle in neighbors {
            let t = *triangle as usize;
            let a = indices[t * 3 + 0] as usize;
            let b = indices[t * 3 + 1] as usize;
            let c = indices[t * 3 + 2] as usize;

            let live = live_triangles[a] + live_triangles[b] + live_triangles[c];

            if live < best_neighbor_live {
                best_neighbor = *triangle;
                best_neighbor_live = live;
            }
        }

        // add the neighbor to the list of seeds; the list is unsorted and the replacement criteria is approximate
        if best_neighbor == !0u32 {
            continue;
        }

        let tri = &triangles[best_neighbor as usize];
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let best_neighbor_score = (dx * dx + dy * dy + dz * dz).sqrt();

        for j in 0..MESHLET_ADD_SEEDS {
            // non-strict comparison reduces the number of duplicate seeds (triangles adjacent to multiple vertices)
            if best_neighbor_live < best_live[j]
                || (best_neighbor_live == best_live[j] && best_neighbor_score <= best_score[j])
            {
                best_seeds[j] = best_neighbor;
                best_live[j] = best_neighbor_live;
                best_score[j] = best_neighbor_score;
                break;
            }
        }
    }

    // add surviving seeds to the meshlet
    let mut seed_count = 0;

    for best_seed in best_seeds {
        if best_seed != !0u32 {
            seeds[seed_count] = best_seed;
            seed_count += 1;
        }
    }

    seed_count
}

fn prune_seed_triangles(seeds: &mut [u32], seed_count: usize, emitted_flags: &[bool]) -> usize {
    let mut result = 0;

    for i in 0..seed_count {
        let index = seeds[i];

        seeds[result] = index;
        result += !emitted_flags[index as usize] as usize;
    }

    result
}

fn select_seed_triangle(
    seeds: &[u32],
    indices: &[u32],
    triangles: &[Cone],
    live_triangles: &[u32],
    corner: &[f32; 3],
) -> Option<usize> {
    let mut best_seed = None;
    let mut best_live = !0u32;
    let mut best_score = f32::MAX;

    for index in seeds {
        let index = *index as usize;
        let a = indices[index * 3 + 0] as usize;
        let b = indices[index * 3 + 1] as usize;
        let c = indices[index * 3 + 2] as usize;

        let live = live_triangles[a] + live_triangles[b] + live_triangles[c];

        let tri = &triangles[index];
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let score = (dx * dx + dy * dy + dz * dz).sqrt();

        if live < best_live || (live == best_live && score < best_score) {
            best_seed = Some(index);
            best_live = live;
            best_score = score;
        }
    }

    best_seed
}

/// Splits the mesh into a set of meshlets, similarly to [build_meshlets], but allows to specify minimum and maximum number of triangles per meshlet.
///
/// Clusters between min and max triangle counts are split when the cluster size would have exceeded the expected cluster size by more than `split_factor`.
///
/// # Arguments
///
/// * `meshlets`: must contain enough space for all meshlets, worst case size can be computed with [build_meshlets_bound] using `min_triangles` (**not** max!)
/// * `meshlet_vertices`: must contain enough space for all meshlets, worst case is `indices.len()` elements (**not** `vertices.len()`!)
/// * `meshlet_triangles`: must contain enough space for all meshlets, worst case is `indices.len()` elements
/// * `max_vertices`, `min_triangles` and `max_triangles`: must not exceed implementation limits (`max_vertices` <= 256, `max_triangles` <= 512; `min_triangles` <= `max_triangles`)
/// * `cone_weight`: should be set to 0 when cone culling is not used, and a value between 0 and 1 otherwise to balance between cluster size and cone culling efficiency
/// * `split_factor`: should be set to a non-negative value; when greater than 0, clusters that have large bounds may be split unless they are under the `min_triangles` threshold
#[allow(clippy::too_many_arguments)]
pub fn build_meshlets_flex<V>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[u32],
    vertices: &[V],
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    cone_weight: f32,
    split_factor: f32,
) -> usize
where
    V: Vertex,
{
    assert!(indices.len().is_multiple_of(3));

    assert!((3..=MESHLET_MAX_VERTICES).contains(&max_vertices));
    assert!(min_triangles >= 1 && min_triangles <= max_triangles && max_triangles <= MESHLET_MAX_TRIANGLES);

    assert!((0.0..=1.0).contains(&cone_weight));
    assert!(split_factor >= 0.0);

    if indices.is_empty() {
        return 0;
    }

    let mut adjacency = TriangleAdjacency::default();
    if vertices.len() > indices.len() && indices.len() < (1 << 31) {
        build_triangle_adjacency_sparse(&mut adjacency, indices, vertices.len());
    } else {
        build_triangle_adjacency(&mut adjacency, indices, vertices.len());
    }

    let face_count = indices.len() / 3;

    let mut emitted_flags = vec![false; face_count];

    // for each triangle, precompute centroid & normal to use for scoring
    let mut triangles = vec![Cone::default(); face_count];
    let mesh_area = compute_triangle_cones(&mut triangles, indices, vertices);

    // assuming each meshlet is a square patch, expected radius is sqrt(expected area)
    let triangle_area_avg = if face_count == 0 {
        0.0
    } else {
        mesh_area / face_count as f32 * 0.5
    };
    let meshlet_expected_radius = (triangle_area_avg * max_triangles as f32).sqrt() * 0.5;

    // build a kd-tree for nearest neighbor lookup
    let mut kdindices: Vec<u32> = (0..face_count).map(|c| c as u32).collect();

    let mut nodes = vec![KdNode::default(); face_count * 2];
    kd_tree_build(0, &mut nodes, &triangles, &mut kdindices, /* leaf_size= */ 8, 0);

    // find a specific corner of the mesh to use as a starting point for meshlet flow
    let mut corner = [f32::MAX; 3];

    for tri in &triangles {
        corner[0] = if corner[0] > tri.px { tri.px } else { corner[0] };
        corner[1] = if corner[1] > tri.py { tri.py } else { corner[1] };
        corner[2] = if corner[2] > tri.pz { tri.pz } else { corner[2] };
    }

    // index of the vertex in the meshlet, `UNUSED` if the vertex isn't used
    let mut used = vec![0; vertices.len()];
    clear_used(&mut used, vertices.len(), indices);

    // initial seed triangle is the one closest to the corner
    let mut initial_seed = None;
    let mut initial_score = f32::MAX;

    for (i, tri) in triangles.iter().enumerate() {
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let score = (dx * dx + dy * dy + dz * dz).sqrt();

        if initial_seed.is_none() || score < initial_score {
            initial_seed = Some(i);
            initial_score = score;
        }
    }

    // seed triangles to continue meshlet flow
    let mut seeds = [0u32; MESHLET_MAX_SEEDS];
    let mut seed_count = 0;

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0;

    let mut meshlet_cone_acc = Cone::default();

    loop {
        let meshlet_cone = get_meshlet_cone(&meshlet_cone_acc, meshlet.triangle_count);

        // for the first triangle, we don't have a meshlet cone yet, so we use the initial seed
        // to continue the meshlet, we select an adjacent triangle based on connectivity and spatial scoring
        let mut best_triangle = if meshlet_offset == 0 && meshlet.triangle_count == 0 {
            initial_seed
        } else {
            get_neighbor_triangle(
                &meshlet,
                &meshlet_cone,
                meshlet_vertices,
                indices,
                &adjacency,
                &triangles,
                &used,
                meshlet_expected_radius,
                cone_weight,
            )
        };

        let mut split = false;

        // when we run out of adjacent triangles we need to switch to spatial search; we currently just pick the closest triangle irrespective of connectivity
        if best_triangle.is_none() {
            let position = [meshlet_cone.px, meshlet_cone.py, meshlet_cone.pz];
            let mut index = !0u32;
            let mut distance = f32::MAX;

            kd_tree_nearest(
                &mut nodes,
                0,
                &triangles,
                &emitted_flags,
                &position,
                &mut index,
                &mut distance,
            );

            if index != !0u32 {
                best_triangle = Some(index as usize);
            }

            split = meshlet.triangle_count as usize >= min_triangles
                && split_factor > 0.0
                && distance > meshlet_expected_radius * split_factor;
        }

        if let Some(mut best_triangle) = best_triangle {
            let best_extra = indices[best_triangle * 3..best_triangle * 3 + 3]
                .iter()
                .filter(|i| used[**i as usize] == UNUSED)
                .count();

            // if the best triangle doesn't fit into current meshlet, we re-select using seeds to maintain global flow
            if split
                || (meshlet.vertex_count as usize + best_extra > max_vertices
                    || meshlet.triangle_count as usize >= max_triangles)
            {
                seed_count = prune_seed_triangles(&mut seeds, seed_count, &emitted_flags);
                seed_count = seed_count.min(MESHLET_MAX_SEEDS - MESHLET_ADD_SEEDS);
                seed_count += append_seed_triangles(
                    &mut seeds[seed_count..],
                    &meshlet,
                    meshlet_vertices,
                    indices,
                    &adjacency,
                    &triangles,
                    &corner,
                );

                let best_seed =
                    select_seed_triangle(&seeds[..seed_count], indices, &triangles, &adjacency.counts, &corner);

                // we may not find a valid seed triangle if the mesh is disconnected as seeds are based on adjacency
                best_triangle = best_seed.unwrap_or(best_triangle);
            }

            let abc: [u32; 3] = indices[best_triangle * 3..best_triangle * 3 + 3].try_into().unwrap();

            // add meshlet to the output; when the current meshlet is full we reset the accumulated bounds
            if append_meshlet(
                &mut meshlet,
                abc,
                &mut used,
                meshlets,
                meshlet_vertices,
                meshlet_triangles,
                meshlet_offset,
                max_vertices,
                max_triangles,
                split,
            ) {
                meshlet_offset += 1;
                meshlet_cone_acc = Cone::default();
            }

            // remove emitted triangle from adjacency data
            // this makes sure that we spend less time traversing these lists on subsequent iterations
            // live triangle counts are updated as a byproduct of these adjustments
            for index in abc {
                let index = index as usize;

                let neighbors_offset = adjacency.offsets[index] as usize;
                let neighbors_size = adjacency.counts[index] as usize;
                let neighbors = &mut adjacency.data[neighbors_offset..neighbors_offset + neighbors_size];

                for i in 0..neighbors_size {
                    let tri = neighbors[i] as usize;

                    if tri == best_triangle {
                        neighbors[i] = neighbors[neighbors_size - 1];
                        adjacency.counts[index] -= 1;
                        break;
                    }
                }
            }

            // update aggregated meshlet cone data for scoring subsequent triangles
            meshlet_cone_acc.px += triangles[best_triangle].px;
            meshlet_cone_acc.py += triangles[best_triangle].py;
            meshlet_cone_acc.pz += triangles[best_triangle].pz;
            meshlet_cone_acc.nx += triangles[best_triangle].nx;
            meshlet_cone_acc.ny += triangles[best_triangle].ny;
            meshlet_cone_acc.nz += triangles[best_triangle].nz;

            assert!(!emitted_flags[best_triangle]);
            emitted_flags[best_triangle] = true;
        } else {
            break;
        }
    }

    if meshlet.triangle_count > 0 {
        meshlets[meshlet_offset] = meshlet.clone();
        meshlet_offset += 1;
    }

    assert!(meshlet_offset <= build_meshlets_bound(indices.len(), max_vertices, min_triangles));
    assert!(
        (meshlet.triangle_offset + meshlet.triangle_count * 3) as usize <= indices.len()
            && (meshlet.vertex_offset + meshlet.vertex_count) as usize <= indices.len()
    );

    meshlet_offset
}

/// Splits the mesh into a set of meshlets where each meshlet has a micro index buffer indexing into meshlet vertices that refer to the original vertex buffer.
///
/// The resulting data can be used to render meshes using NVidia programmable mesh shading pipeline, or in other cluster-based renderers.
/// For maximum efficiency the index buffer being converted has to be optimized for vertex cache first.
/// When targeting mesh shading hardware, for maximum efficiency meshlets should be further optimized using [optimize_meshlet].
///
/// # Arguments
///
/// * `meshlets`: must contain enough space for all meshlets, worst case size can be computed with [build_meshlets_bound]
/// * `meshlet_vertices`: must contain enough space for all meshlets, worst case is `indices.len()` elements (**not** `vertices.len()`!)
/// * `meshlet_triangles`: must contain enough space for all meshlets, worst case is `indices.len()` elements
/// * `max_vertices` and `max_triangles`: must not exceed implementation limits (`max_vertices` <= 256, `max_triangles` <= 512)
/// * `cone_weight`: should be set to 0 when cone culling is not used, and a value between 0 and 1 otherwise to balance between cluster size and cone culling efficiency
#[allow(clippy::too_many_arguments)]
pub fn build_meshlets<V>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[u32],
    vertices: &[V],
    max_vertices: usize,
    max_triangles: usize,
    cone_weight: f32,
) -> usize
where
    V: Vertex,
{
    build_meshlets_flex(
        meshlets,
        meshlet_vertices,
        meshlet_triangles,
        indices,
        vertices,
        max_vertices,
        max_triangles,
        max_triangles,
        cone_weight,
        0.0,
    )
}

/// Meshlet builder that produces clusters optimized for raytracing.
///
/// Splits the mesh into a set of meshlets, similarly to [build_meshlets], but optimizes cluster subdivision for raytracing and allows to specify minimum and maximum number of triangles per meshlet.
///
/// # Arguments
///
/// * `meshlets`: must contain enough space for all meshlets, worst case size can be computed with [build_meshlets_bound] using `min_triangles` (**not** max!)
/// * `meshlet_vertices`: must contain enough space for all meshlets, worst case is `indices.len()` elements (**not** `vertices.len()`!)
/// * `meshlet_triangles`: must contain enough space for all meshlets, worst case is `indices.len()` elements
/// * `max_vertices`, `min_triangles` and `max_triangles`: must not exceed implementation limits (`max_vertices` <= 256, `max_triangles` <= 512; `min_triangles` <= `max_triangles`)
/// * `fill_weight`: allows to prioritize clusters that are closer to maximum size at some cost to SAH quality; 0.5 is a safe default
#[allow(clippy::too_many_arguments)]
pub fn build_meshlets_spatial<V>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[u32],
    vertices: &[V],
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    fill_weight: f32,
) -> usize
where
    V: Vertex,
{
    assert!(indices.len().is_multiple_of(3));

    assert!((3..=MESHLET_MAX_VERTICES).contains(&max_vertices));
    assert!(min_triangles >= 1 && min_triangles <= max_triangles && max_triangles <= MESHLET_MAX_TRIANGLES);

    if indices.is_empty() {
        return 0;
    }

    let face_count = indices.len() / 3;

    // compute bounding boxes and centroids for sorting
    let mut boxes = vec![BvhBox::default(); face_count];
    let mut centroids = vec![0f32; face_count * 3];
    bvh_prepare(&mut boxes, &mut centroids, indices, face_count, vertices);

    let mut axes = vec![0u32; face_count * 3];
    let mut temp = vec![0u32; face_count];

    for (order, keys) in axes
        .chunks_exact_mut(face_count)
        .zip(centroids.chunks_exact(face_count))
    {
        let mut hist = [[0u32; 3]; 1024];
        compute_histogram(&mut hist, keys);

        // 3-pass radix sort computes the resulting order into axes
        for (i, t) in temp.iter_mut().enumerate() {
            *t = i as u32;
        }

        radix_pass(order, &temp, keys, &mut hist, 0);
        radix_pass(&mut temp, order, keys, &mut hist, 1);
        radix_pass(order, &temp, keys, &mut hist, 2);
    }

    // index of the vertex in the meshlet, `UNUSED` if the vertex isn't used
    let mut used = vec![0; vertices.len()];
    clear_used(&mut used, vertices.len(), indices);

    let mut boundary = vec![0u8; face_count];

    let mut scratch = BvhScratch {
        areas: vec![0.0; face_count * 2],
        temp,
        sides: vec![0; face_count],
    };

    let (orderx, orderyz) = axes.split_at_mut(face_count);
    let (ordery, orderz) = orderyz.split_at_mut(face_count);

    bvh_split(
        &boxes,
        [orderx, ordery, orderz],
        &mut boundary,
        0,
        &mut scratch,
        &mut used,
        indices,
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );

    // compute the desired number of meshlets; note that on some meshes with a lot of vertex bound clusters this might go over the bound
    let mut meshlet_count = 0;
    for b in &boundary {
        assert!(*b <= 1);
        meshlet_count += *b as usize;
    }

    let meshlet_bound = build_meshlets_bound(indices.len(), max_vertices, min_triangles);

    // pack triangles into meshlets according to the order and boundaries marked by bvh_split
    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0;
    let mut meshlet_pending = meshlet_count;

    for i in 0..face_count {
        assert!(boundary[i] <= 1);
        let mut split = i > 0 && boundary[i] == 1;

        // while we are over the limit, we ignore boundary[] data and disable splits until we free up enough space
        if split && meshlet_count > meshlet_bound && meshlet_offset + meshlet_pending >= meshlet_bound {
            split = false;
        }

        let index = orderx[i] as usize;
        assert!(index < face_count);

        let abc = [
            indices[index * 3 + 0],
            indices[index * 3 + 1],
            indices[index * 3 + 2],
        ];

        // appends triangle to the meshlet and writes previous meshlet to the output if full
        meshlet_offset += append_meshlet(
            &mut meshlet,
            abc,
            &mut used,
            meshlets,
            meshlet_vertices,
            meshlet_triangles,
            meshlet_offset,
            max_vertices,
            max_triangles,
            split,
        ) as usize;
        meshlet_pending -= boundary[i] as usize;
    }

    if meshlet.triangle_count > 0 {
        meshlets[meshlet_offset] = meshlet.clone();
        meshlet_offset += 1;
    }

    assert!(meshlet_offset <= meshlet_bound);
    assert!(
        (meshlet.triangle_offset + meshlet.triangle_count * 3) as usize <= indices.len()
            && (meshlet.vertex_offset + meshlet.vertex_count) as usize <= indices.len()
    );

    meshlet_offset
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
/// * `indices`: `indices.len() / 3` must not exceed implementation limits (<= 512)
/// * `vertices`: should specify all vertices in the entire mesh, not cluster or meshlet
pub fn compute_cluster_bounds<V>(indices: &[u32], vertices: &[V]) -> Bounds
where
    V: Vertex,
{
    assert!(indices.len().is_multiple_of(3));
    assert!(indices.len() / 3 <= MESHLET_MAX_TRIANGLES);

    // compute triangle normals and gather triangle corners
    let mut normals: [[f32; 3]; MESHLET_MAX_TRIANGLES] = [Default::default(); MESHLET_MAX_TRIANGLES];
    let mut corners: [[[f32; 3]; 3]; MESHLET_MAX_TRIANGLES] = [Default::default(); MESHLET_MAX_TRIANGLES];
    let mut triangles = 0;

    let vertex_count = vertices.len();

    for abc in indices.chunks_exact(3) {
        let (a, b, c) = (abc[0] as usize, abc[1] as usize, abc[2] as usize);

        assert!(a < vertex_count && b < vertex_count && c < vertex_count);

        let p0 = vertices[a].pos();
        let p1 = vertices[b].pos();
        let p2 = vertices[c].pos();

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

        // record triangle normals & corners for future use; normal and corner 0 define a plane equation
        normals[triangles][0] = normalx / area;
        normals[triangles][1] = normaly / area;
        normals[triangles][2] = normalz / area;

        corners[triangles][0].copy_from_slice(&p0);
        corners[triangles][1].copy_from_slice(&p1);
        corners[triangles][2].copy_from_slice(&p2);

        triangles += 1;
    }

    let mut bounds = Bounds::default();

    // degenerate cluster, no valid triangles => trivial reject (cone data is 0)
    if triangles == 0 {
        return bounds;
    }

    // compute cluster bounding sphere; we'll use the center to determine normal cone apex as well
    let psphere = compute_bounding_sphere(corners[0..triangles].as_flattened(), None, 7);

    let center = [psphere[0], psphere[1], psphere[2]];

    // treating triangle normals as points, find the bounding sphere - the sphere center determines the optimal cone axis
    let nsphere = compute_bounding_sphere(&normals[0..triangles], None, 3);

    let mut axis = [nsphere[0], nsphere[1], nsphere[2]];
    let axislength = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let invaxislength = zero_inverse(axislength);

    axis[0] *= invaxislength;
    axis[1] *= invaxislength;
    axis[2] *= invaxislength;

    // compute a tight cone around all normals, mindp = cos(angle/2)
    let mut mindp = 1.0;

    for normal in &normals[0..triangles] {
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
    for i in 0..triangles {
        // dot(center-t*axis-corner, trinormal) = 0
        // dot(center-corner, trinormal) - t * dot(axis, trinormal) = 0
        let corner = corners[i][0];
        let cx = center[0] - corner[0];
        let cy = center[1] - corner[1];
        let cz = center[2] - corner[2];

        let normal = normals[i];
        let dc = cx * normal[0] + cy * normal[1] + cz * normal[2];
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
/// Same as [compute_cluster_bounds] but with meshlets as input.
pub fn compute_meshlet_bounds<V>(meshlet_vertices: &[u32], meshlet_triangles: &[u8], vertices: &[V]) -> Bounds
where
    V: Vertex,
{
    assert!(meshlet_triangles.len().is_multiple_of(3));

    let triangle_count = meshlet_triangles.len() / 3;
    assert!(triangle_count <= MESHLET_MAX_TRIANGLES);

    let mut indices = [0u32; MESHLET_MAX_TRIANGLES * 3];

    for (i, index) in meshlet_triangles.iter().enumerate() {
        let index = meshlet_vertices[*index as usize];
        assert!((index as usize) < vertices.len());

        indices[i] = index;
    }

    compute_cluster_bounds(&indices[0..meshlet_triangles.len()], vertices)
}

/// Creates bounding sphere around a set of points or a set of spheres; returns the center and radius of the sphere, with other fields of the result set to 0.
///
/// # Arguments
///
/// * `positions`: sphere centers (or points, if `radii` is `None`)
/// * `radii`: when it's not `None`, it should have a non-negative radius for each element of `positions`
pub fn compute_sphere_bounds<V>(positions: &[V], radii: Option<&[f32]>) -> Bounds
where
    V: Vertex,
{
    assert!(radii.is_none_or(|radii| radii.len() == positions.len()));

    let mut bounds = Bounds::default();

    if positions.is_empty() {
        return bounds;
    }

    let psphere = compute_bounding_sphere(positions, radii, 7);

    bounds.center = [psphere[0], psphere[1], psphere[2]];
    bounds.radius = psphere[3];

    bounds
}

/// Reorders meshlet vertices and triangles to maximize locality which can improve rasterizer throughput or ray tracing performance when using fast-build modes.
///
/// # Arguments
///
/// * `meshlet_vertices` and `meshlet_triangles`: must refer to meshlet data; when [`build_meshlets`] is used, these need to be computed from [Meshlet::vertex_offset] and [Meshlet::triangle_offset]
pub fn optimize_meshlet(meshlet_vertices: &mut [u32], meshlet_triangles: &mut [u8]) {
    let triangle_count = meshlet_triangles.len() / 3;
    let vertex_count = meshlet_vertices.len();

    assert!(triangle_count <= MESHLET_MAX_TRIANGLES);
    assert!(vertex_count <= MESHLET_MAX_VERTICES);

    let indices = meshlet_triangles;
    let vertices = meshlet_vertices;

    // cache tracks vertex timestamps (corresponding to triangle index! all 3 vertices are added at the same time and never removed)
    let mut cache = [0u8; MESHLET_MAX_VERTICES];

    // note that we start from a value that means all vertices aren't in cache
    let mut cache_last: u8 = 128;
    const CACHE_CUTOFF: u8 = 3; // 3 triangles = ~5..9 vertices depending on reuse

    for i in 0..triangle_count {
        let mut next = -1;
        let mut next_match = -1;

        for (j, abc) in indices[i * 3..].as_chunks::<3>().0.iter().enumerate() {
            assert!(abc.iter().all(|e| (*e as usize) < vertices.len()));

            // score each triangle by how many vertices are in cache
            // note: the distance is computed using unsigned 8-bit values, so cache timestamp overflow is handled gracefully
            let sum = abc
                .iter()
                .map(|i| (cache_last.wrapping_sub(cache[*i as usize]) < CACHE_CUTOFF) as i32)
                .sum();

            if sum > next_match {
                next = (i + j) as i32;
                next_match = sum;

                // note that we could end up with all 3 vertices in the cache, but 2 is enough for ~strip traversal
                if next_match >= 2 {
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
    }

    // rotate triangles to maximize compressibility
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
            }
        }

        indices[i * 3 + 0] = a;
        indices[i * 3 + 1] = b;
        indices[i * 3 + 2] = c;

        cache[a as usize] = 1;
        cache[b as usize] = 1;
        cache[c as usize] = 1;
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

#[cfg(test)]
mod test {
    use super::*;

    struct TestVertex {
        x: f32,
        y: f32,
        z: f32,
    }

    impl Vertex for TestVertex {
        fn pos(&self) -> [f32; 3] {
            [self.x, self.y, self.z]
        }
    }

    fn vb_from_slice(slice: &[f32]) -> Vec<TestVertex> {
        slice
            .chunks_exact(3)
            .map(|v| TestVertex {
                x: v[0],
                y: v[1],
                z: v[2],
            })
            .collect()
    }

    #[test]
    fn test_cluster_bounds_degenerate() {
        let vbd = vb_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ibd = [0, 0, 0];
        let ib1 = [0, 1, 2];

        // all of the bounds below are degenerate as they use 0 triangles, one topology-degenerate triangle and one position-degenerate triangle respectively
        let bounds0 = compute_cluster_bounds::<TestVertex>(&[], &[]);
        let boundsd = compute_cluster_bounds(&ibd, &vbd);
        let bounds1 = compute_cluster_bounds(&ib1, &vbd);

        assert!(bounds0.center == [0.0, 0.0, 0.0] && bounds0.radius == 0.0);
        assert!(boundsd.center == [0.0, 0.0, 0.0] && boundsd.radius == 0.0);
        assert!(bounds1.center == [0.0, 0.0, 0.0] && bounds1.radius == 0.0);

        let vb1 = vb_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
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
    fn test_meshlets_empty() {
        let vbd = vb_from_slice(&[0.0; 4 * 3]);

        let mut ml = [Meshlet::default()];
        let mut mv = [0u32; 4];
        let mut mt = [0u8; 8];
        let mc = build_meshlets(&mut ml, &mut mv, &mut mt, &[], &vbd, 64, 64, 0.0);
        assert_eq!(mc, 0);
    }

    #[test]
    fn test_meshlets_dense() {
        let vbd = vb_from_slice(&[0.0; 4 * 3]);
        let ibd = [0, 2, 1, 1, 2, 3];

        let mut ml = [Meshlet::default()];
        let mut mv = [0u32; 4];
        let mut mt = [0u8; 8];
        let mc = build_meshlets(&mut ml, &mut mv, &mut mt, &ibd, &vbd, 64, 64, 0.0);

        assert_eq!(mc, 1);
        assert_eq!(ml[0].triangle_count, 2);
        assert_eq!(ml[0].vertex_count, 4);

        let tri0 = [mv[mt[0] as usize], mv[mt[1] as usize], mv[mt[2] as usize]];
        let tri1 = [mv[mt[3] as usize], mv[mt[4] as usize], mv[mt[5] as usize]];

        // technically triangles could also be flipped in the meshlet but for now just assume they aren't
        assert_eq!(tri0, ibd[0..3]);
        assert_eq!(tri1, ibd[3..6]);
    }

    #[test]
    fn test_meshlets_sparse() {
        let vbd = vb_from_slice(&[0.0; 16 * 3]);
        let ibd = [0, 7, 15, 15, 7, 3];

        let mut ml = [Meshlet::default()];
        let mut mv = [0u32; 4];
        let mut mt = [0u8; 8];
        let mc = build_meshlets(&mut ml, &mut mv, &mut mt, &ibd, &vbd, 64, 64, 0.0);

        assert_eq!(mc, 1);
        assert_eq!(ml[0].triangle_count, 2);
        assert_eq!(ml[0].vertex_count, 4);

        let tri0 = [mv[mt[0] as usize], mv[mt[1] as usize], mv[mt[2] as usize]];
        let tri1 = [mv[mt[3] as usize], mv[mt[4] as usize], mv[mt[5] as usize]];

        // technically triangles could also be flipped in the meshlet but for now just assume they aren't
        assert_eq!(tri0, ibd[0..3]);
        assert_eq!(tri1, ibd[3..6]);
    }

    #[test]
    fn test_meshlets_degenerate() {
        let vbd = vb_from_slice(&[0.0; 4 * 3]);
        let ibd = [0, 0, 1];

        let mut ml = [Meshlet::default()];
        let mut mv = [0u32; 4];
        let mut mt = [0u8; 3];
        let mc = build_meshlets(&mut ml, &mut mv, &mut mt, &ibd, &vbd, 64, 64, 0.0);

        // repeated vertices should only be added to the meshlet once
        assert_eq!(mc, 1);
        assert_eq!(ml[0].triangle_count, 1);
        assert_eq!(ml[0].vertex_count, 2);
        assert_eq!(mv[..2], [0, 1]);
        assert_eq!(mt, [0, 0, 1]);
    }

    #[test]
    fn test_meshlets_flex() {
        // two tetrahedrons far apart
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            10.0, 0.0, 0.0, 11.0, 0.0, 0.0, 10.0, 1.0, 0.0, 10.0, 0.0, 1.0,
        ]);

        #[rustfmt::skip]
        let ib = [
            0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2,
            4, 5, 6, 4, 6, 7, 4, 7, 5, 5, 7, 6,
        ];

        // up to 2 meshlets with min_triangles=4
        assert_eq!(build_meshlets_bound(2 * 4 * 3, 16, 4), 2);

        let mut ml = [Meshlet::default(), Meshlet::default()];
        let mut mv = [0u32; 2 * 16];
        let mut mt = [0u8; 2 * 8 * 3]; // 2 meshlets with up to 8 triangles

        // with regular function, we should get one meshlet (maxt=8) or two (maxt=4)
        assert_eq!(build_meshlets(&mut ml, &mut mv, &mut mt, &ib, &vb, 16, 8, 0.0), 1);
        assert_eq!(ml[0].triangle_count, 8);
        assert_eq!(ml[0].vertex_count, 8);

        assert_eq!(build_meshlets(&mut ml, &mut mv, &mut mt, &ib, &vb, 16, 4, 0.0), 2);
        assert_eq!(ml[0].triangle_count, 4);
        assert_eq!(ml[0].vertex_count, 4);
        assert_eq!(ml[1].triangle_count, 4);
        assert_eq!(ml[1].vertex_count, 4);

        // with flex function and mint=4 maxt=8 we should get one meshlet if split_factor is zero, or large enough to accomodate both
        // however, with a smaller split factor we should get two meshlets
        for (split_factor, count) in [(0.0, 1), (10.0, 1), (1.0, 2)] {
            assert_eq!(
                build_meshlets_flex(&mut ml, &mut mv, &mut mt, &ib, &vb, 16, 4, 8, 0.0, split_factor),
                count
            );

            for m in &ml[0..count] {
                assert_eq!(m.triangle_count as usize, 8 / count);
                assert_eq!(m.vertex_count as usize, 8 / count);
            }
        }
    }

    #[test]
    fn test_meshlets_spatial() {
        // two tetrahedrons far apart
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            10.0, 0.0, 0.0, 11.0, 0.0, 0.0, 10.0, 1.0, 0.0, 10.0, 0.0, 1.0,
        ]);

        #[rustfmt::skip]
        let ib = [
            0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2,
            4, 5, 6, 4, 6, 7, 4, 7, 5, 5, 7, 6,
        ];

        // up to 2 meshlets with min_triangles=4
        assert_eq!(build_meshlets_bound(2 * 4 * 3, 16, 4), 2);

        let mut ml = [Meshlet::default(), Meshlet::default()];
        let mut mv = [0u32; 2 * 16];
        let mut mt = [0u8; 2 * 8 * 3]; // 2 meshlets with up to 8 triangles

        // with strict limits, we should get one meshlet (maxt=8) or two (maxt=4)
        assert_eq!(
            build_meshlets_spatial(&mut ml, &mut mv, &mut mt, &ib, &vb, 16, 8, 8, 0.0),
            1
        );
        assert_eq!(ml[0].triangle_count, 8);
        assert_eq!(ml[0].vertex_count, 8);

        assert_eq!(
            build_meshlets_spatial(&mut ml, &mut mv, &mut mt, &ib, &vb, 16, 4, 4, 0.0),
            2
        );
        assert_eq!(ml[0].triangle_count, 4);
        assert_eq!(ml[0].vertex_count, 4);
        assert_eq!(ml[1].triangle_count, 4);
        assert_eq!(ml[1].vertex_count, 4);

        // with maxv=4 we should get two meshlets since we can't accomodate both
        assert_eq!(
            build_meshlets_spatial(&mut ml, &mut mv, &mut mt, &ib, &vb, 4, 4, 8, 0.0),
            2
        );
        assert_eq!(ml[0].triangle_count, 4);
        assert_eq!(ml[0].vertex_count, 4);
        assert_eq!(ml[1].triangle_count, 4);
        assert_eq!(ml[1].vertex_count, 4);
    }

    #[test]
    fn test_meshlets_spatial_deep() {
        const N: usize = 400;
        const MAX_VERTICES: usize = 4;
        const MAX_TRIANGLES: usize = 4;

        let mut vb = vec![[0f32; 3]; N + 1];
        let mut ib = [0u32; N * 3];

        for i in 0..N {
            vb[i + 1] = [1.2f32.powf(i as f32); 3];

            ib[i * 3 + 0] = 0;
            ib[i * 3 + 1] = i as u32 + 1;
            ib[i * 3 + 2] = i as u32 + 1;
        }

        let max_meshlets = build_meshlets_bound(N * 3, MAX_VERTICES, MAX_TRIANGLES);
        let mut ml = vec![Meshlet::default(); max_meshlets];
        let mut mv = [0u32; N * 3];
        let mut mt = [0u8; N * 3];

        let result = build_meshlets_spatial(
            &mut ml,
            &mut mv,
            &mut mt,
            &ib,
            &vb,
            MAX_VERTICES,
            MAX_TRIANGLES,
            MAX_TRIANGLES,
            0.0,
        );
        assert_eq!(result, N);
    }

    #[test]
    fn test_meshlets_max() {
        // 16x16 grid of vertices, 15x15 grid of triangles
        let vb: Vec<_> = (0..16 * 16).map(|i| [(i % 16) as f32, (i / 16) as f32, 0.0]).collect();
        let mut ib = Vec::new();

        for y in 0..15 {
            for x in 0..15 {
                ib.extend_from_slice(&[
                    (y + 0) * 16 + (x + 0),
                    (y + 0) * 16 + (x + 1),
                    (y + 1) * 16 + (x + 0),
                    (y + 1) * 16 + (x + 0),
                    (y + 0) * 16 + (x + 1),
                    (y + 1) * 16 + (x + 1),
                ]);
            }
        }

        let mut ml = [Meshlet::default()];
        let mut mv = [0u32; 16 * 16];
        let mut mt = [0u8; 15 * 15 * 2 * 3];

        let mc = build_meshlets(&mut ml, &mut mv, &mut mt, &ib, &vb, 256, 512, 0.0);
        assert_eq!(mc, 1);
        assert_eq!(ml[0].triangle_count, 450);
        assert_eq!(ml[0].vertex_count, 256);

        optimize_meshlet(ml[0].vertices_mut(&mut mv), ml[0].triangles_mut(&mut mt));

        // check sequential ordering of remapped indices
        let mut vmax = -1;

        for i in &mt[0..450 * 3] {
            assert!(*i as i32 <= vmax + 1);
            vmax = vmax.max(*i as i32);
        }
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
