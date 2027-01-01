//! Mesh and point cloud simplification

// This work is based on:
// Michael Garland and Paul S. Heckbert. Surface simplification using quadric error metrics. 1997
// Michael Garland. Quadric-based polygonal surface simplification. 1999
// Peter Lindstrom. Out-of-Core Simplification of Large Polygonal Models. 2000
// Matthias Teschner, Bruno Heidelberger, Matthias Mueller, Danat Pomeranets, Markus Gross. Optimized Spatial Hashing for Collision Detection of Deformable Objects. 2003
// Peter Van Sandt, Yannis Chronis, Jignesh M. Patel. Efficiently Searching In-Memory Sorted Arrays: Revenge of the Interpolation Search? 2019
// Hugues Hoppe. New Quadric Metric for Simplifying Meshes with Appearance Attributes. 1999
// Hugues Hoppe, Steve Marschner. Efficient Minimization of New Quadric Metric for Simplifying Meshes with Appearance Attributes. 2000

use bitflags::bitflags;

use crate::INVALID_INDEX;
use crate::Vector3;
use crate::hash::BuildNoopHasher;
use crate::util::zero_inverse;
use crate::vertex::{VertexAttribSource, VertexAttribSourceMut, calc_pos_extents, from_fn};

use std::collections::{HashMap, hash_map::Entry};
use std::fmt::Debug;
use std::ops::AddAssign;

const MAX_ATTRIBUTES: usize = 32;

#[derive(Clone, Default)]
struct Edge {
    next: u32,
    prev: u32,
}

#[derive(Default)]
struct EdgeAdjacency {
    offsets: Vec<u32>,
    data: Vec<Edge>,
}

fn prepare_edge_adjacency(adjacency: &mut EdgeAdjacency, index_count: usize, vertex_count: usize) {
    adjacency.offsets = vec![0; vertex_count + 1];
    adjacency.data = vec![Edge::default(); index_count];
}

fn update_edge_adjacency(adjacency: &mut EdgeAdjacency, indices: &[u32], vertex_count: usize, remap: Option<&[u32]>) {
    let face_count = indices.len() / 3;

    let offsets = &mut adjacency.offsets[1..vertex_count + 1];

    // fill edge counts
    offsets.fill(0);

    for index in indices {
        let v = if let Some(r) = remap {
            r[*index as usize] as usize
        } else {
            *index as usize
        };
        assert!(v < vertex_count);

        offsets[v] += 1;
    }

    // fill offset table
    let mut offset = 0;

    for count in offsets.iter_mut() {
        let c = *count;
        *count = offset;
        offset += c;
    }

    assert_eq!(offset as usize, indices.len());

    // fill edge data
    for i in 0..face_count {
        let mut a = indices[i * 3 + 0];
        let mut b = indices[i * 3 + 1];
        let mut c = indices[i * 3 + 2];

        if let Some(r) = remap {
            a = r[a as usize];
            b = r[b as usize];
            c = r[c as usize];
        }

        adjacency.data[offsets[a as usize] as usize].next = b;
        adjacency.data[offsets[a as usize] as usize].prev = c;
        offsets[a as usize] += 1;

        adjacency.data[offsets[b as usize] as usize].next = c;
        adjacency.data[offsets[b as usize] as usize].prev = a;
        offsets[b as usize] += 1;

        adjacency.data[offsets[c as usize] as usize].next = a;
        adjacency.data[offsets[c as usize] as usize].prev = b;
        offsets[c as usize] += 1;
    }

    // finalize offsets
    adjacency.offsets[0] = 0;
    assert_eq!(*adjacency.offsets.last().unwrap() as usize, indices.len());
}

mod hash {
    use std::hash::{Hash, Hasher};

    #[derive(Clone)]
    pub struct VertexPosition(pub [f32; 3]);

    impl Hash for VertexPosition {
        fn hash<H: Hasher>(&self, state: &mut H) {
            let [x, y, z] = self.0;
            let [x, y, z] = [f32::to_bits(x), f32::to_bits(y), f32::to_bits(z)];

            // replace negative zero with zero
            let x = if x == 0x80000000 { 0 } else { x };
            let y = if y == 0x80000000 { 0 } else { y };
            let z = if z == 0x80000000 { 0 } else { z };

            // scramble bits to make sure that integer coordinates have entropy in lower bits
            let x = x ^ (x >> 17);
            let y = y ^ (y >> 17);
            let z = z ^ (z >> 17);

            // Optimized Spatial Hashing for Collision Detection of Deformable Objects
            state.write_u32((x.wrapping_mul(73856093)) ^ (y.wrapping_mul(19349663)) ^ (z.wrapping_mul(83492791)));
        }
    }

    impl PartialEq for VertexPosition {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    impl Eq for VertexPosition {}

    #[derive(PartialEq, Eq, Debug)]
    pub struct RemapId(pub u32);

    impl Hash for RemapId {
        fn hash<H: Hasher>(&self, state: &mut H) {
            state.write_u32(self.0.wrapping_mul(0x5bd1e995));
        }
    }
}

fn build_position_remap<P>(
    remap: &mut [u32],
    wedge: Option<&mut [u32]>,
    positions: &P,
    vertex_count: usize,
    sparse_remap: Option<&[u32]>,
) where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let mut table = HashMap::with_capacity_and_hasher(vertex_count, BuildNoopHasher::default());

    // build forward remap: for each vertex, which other (canonical) vertex does it map to?
    // we use position equivalence for this, and remap vertices to other existing vertices
    for index in 0..vertex_count {
        let ri = sparse_remap.map_or(index, |remap| remap[index] as usize);
        let vp = positions.at(ri);

        remap[index] = match table.entry(hash::VertexPosition(vp)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                entry.insert(index as u32);
                index as u32
            }
        };
    }

    let Some(wedge) = wedge else {
        return;
    };

    // build wedge table: for each vertex, which other vertex is the next wedge that also maps to the same vertex?
    // entries in table form a (cyclic) wedge loop per vertex; for manifold vertices, wedge[i] == remap[i] == i
    for (i, w) in wedge.iter_mut().enumerate() {
        *w = i as u32;
    }

    for (i, ri) in remap.iter().enumerate() {
        let ri = *ri as usize;

        if ri != i {
            let r = ri;

            wedge[i] = wedge[r];
            wedge[r] = i as u32;
        }
    }
}

fn build_sparse_remap(indices: &mut [u32], vertex_count: usize) -> Vec<u32> {
    // use a bit set to compute the precise number of unique vertices
    let mut filter = vec![0u8; vertex_count.div_ceil(8)];

    let mut unique = 0;
    for index in indices.iter().map(|i| *i as usize) {
        assert!(index < vertex_count);

        unique += ((filter[index / 8] & (1 << (index % 8))) == 0) as usize;
        filter[index / 8] |= 1 << (index % 8);
    }

    let mut remap = vec![0u32; unique];
    let mut offset = 0;

    // temporary map dense => sparse
    let mut revremap = HashMap::with_capacity_and_hasher(unique, BuildNoopHasher::default());

    // fill remap, using revremap as a helper, and rewrite indices in the same pass
    for index in indices {
        *index = match revremap.entry(hash::RemapId(*index)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                remap[offset] = *index;
                entry.insert(offset as u32);
                offset += 1;
                offset as u32 - 1
            }
        };
    }

    assert_eq!(offset, unique);

    remap
}

#[derive(Clone, Copy, PartialEq)]
enum VertexKind {
    Manifold, // not on an attribute seam, not on any boundary
    Border,   // not on an attribute seam, has exactly two open edges
    Seam,     // on an attribute seam with exactly two attribute seam edges
    Complex,  // none of the above; these vertices can move as long as all wedges move to the target vertex
    Fringe,   // complex vertex on a geometric border; can only move to another fringe vertex
    Locked,   // none of the above; these vertices can't move
}

impl VertexKind {
    pub fn index(&self) -> usize {
        match *self {
            VertexKind::Manifold => 0,
            VertexKind::Border => 1,
            VertexKind::Seam => 2,
            VertexKind::Complex => 3,
            VertexKind::Fringe => 4,
            VertexKind::Locked => 5,
        }
    }
}

const KIND_COUNT: usize = 6;

// manifold vertices can collapse onto anything
// border/seam vertices can collapse onto border/seam respectively, or locked
// complex vertices can collapse onto complex/locked
// fringe vertices can only collapse onto fringe vertices; border, manifold and complex vertices can collapse onto them
// a rule of thumb is that collapsing kind A into kind B preserves the kind B in the target vertex
// for example, while we could collapse Complex into Manifold, this would mean the target vertex isn't Manifold anymore
const CAN_COLLAPSE: [[bool; KIND_COUNT]; KIND_COUNT] = [
    [true, true, true, true, true, true],
    [false, true, false, false, true, true],
    [false, false, true, false, false, true],
    [false, false, false, true, true, true],
    [false, false, false, false, true, false],
    [false, false, false, false, false, false],
];

// if a vertex is manifold or seam, adjoining edges are guaranteed to have an opposite edge
// note that for seam edges, the opposite edge isn't present in the attribute-based topology
// but is present if you consider a position-only mesh variant
// while many complex collapses have the opposite edge, since complex vertices collapse to the
// same wedge, keeping opposite edges separate improves the quality by considering both targets
const HAS_OPPOSITE: [[bool; KIND_COUNT]; KIND_COUNT] = [
    [true, true, true, true, true, true],
    [true, false, true, false, false, false],
    [true, true, true, false, false, true],
    [true, false, false, false, false, false],
    [true, false, false, false, false, false],
    [true, false, true, false, false, false],
];

fn has_edge(adjacency: &EdgeAdjacency, a: u32, b: u32) -> bool {
    let start = adjacency.offsets[a as usize] as usize;
    let end = adjacency.offsets[a as usize + 1] as usize;

    let edges = &adjacency.data[start..end];

    edges.iter().any(|d| d.next == b)
}

fn has_edge_remap(adjacency: &EdgeAdjacency, a: u32, b: u32, remap: &[u32], wedge: &[u32]) -> bool {
    let mut v = a as usize;

    loop {
        let start = adjacency.offsets[v] as usize;
        let end = adjacency.offsets[v + 1] as usize;

        if adjacency.data[start..end]
            .iter()
            .any(|edge| remap[edge.next as usize] == remap[b as usize])
        {
            return true;
        }

        v = wedge[v] as usize;

        if v == a as usize {
            break;
        }
    }

    false
}

#[allow(clippy::too_many_arguments)]
fn classify_vertices(
    result: &mut [VertexKind],
    loop_: &mut [u32],
    loopback: &mut [u32],
    vertex_count: usize,
    adjacency: &EdgeAdjacency,
    remap: &[u32],
    wedge: &[u32],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    sparse_remap: Option<&[u32]>,
    options: SimplificationOptions,
) {
    // incoming & outgoing open edges: `INVALID_INDEX` if no open edges, i if there are more than 1
    // note that this is the same data as required in loop[] arrays; loop[] data is only used for border/seam by default
    // in permissive mode we also use it to guide complex-complex collapses, so we fill it for all vertices
    let openinc = loopback;
    let openout = loop_;

    #[allow(clippy::needless_range_loop)]
    for vertex in 0..vertex_count {
        let start = adjacency.offsets[vertex] as usize;
        let end = adjacency.offsets[vertex + 1] as usize;

        let edges = &adjacency.data[start..end];

        for edge in edges {
            let target = edge.next;

            if target as usize == vertex {
                // degenerate triangles have two distinct edges instead of three, and the self edge
                // is bi-directional by definition; this can break border/seam classification by "closing"
                // the open edge from another triangle and falsely marking the vertex as manifold
                // instead we mark the vertex as having >1 open edges which turns it into locked/complex
                openinc[vertex] = vertex as u32;
                openout[vertex] = vertex as u32;
            } else if !has_edge(adjacency, target, vertex as u32) {
                openinc[target as usize] = if openinc[target as usize] == INVALID_INDEX {
                    vertex as u32
                } else {
                    target
                };
                openout[vertex] = if openout[vertex] == INVALID_INDEX {
                    target
                } else {
                    vertex as u32
                };
            }
        }
    }

    for i in 0..vertex_count {
        if remap[i] == i as u32 {
            if wedge[i] == i as u32 {
                // no attribute seam, need to check if it's manifold
                let openi = openinc[i];
                let openo = openout[i];

                // note: we classify any vertices with no open edges as manifold
                // this is technically incorrect - if 4 triangles share an edge, we'll classify vertices as manifold
                // it's unclear if this is a problem in practice
                if openi == INVALID_INDEX && openo == INVALID_INDEX {
                    result[i] = VertexKind::Manifold;
                } else if openi != INVALID_INDEX
                    && openo != INVALID_INDEX
                    && remap[openi as usize] == remap[openo as usize]
                    && openi != i as u32
                {
                    // classify half-seams as seams (the branch below would mis-classify them as borders)
                    // half-seam is a single vertex that connects to both vertices of a potential seam
                    // treating these as seams allows collapsing the "full" seam vertex onto them
                    result[i] = VertexKind::Seam;
                } else if openi != i as u32 && openo != i as u32 {
                    result[i] = VertexKind::Border;
                } else {
                    result[i] = VertexKind::Locked;
                }
            } else if wedge[wedge[i] as usize] == i as u32 {
                // attribute seam; need to distinguish between Seam and Locked
                let w = wedge[i] as usize;
                let openiv = openinc[i] as usize;
                let openov = openout[i] as usize;
                let openiw = openinc[w] as usize;
                let openow = openout[w] as usize;

                // seam should have one open half-edge for each vertex, and the edges need to "connect" - point to the same vertex post-remap
                if openiv != INVALID_INDEX as usize
                    && openiv != i
                    && openov != INVALID_INDEX as usize
                    && openov != i
                    && openiw != INVALID_INDEX as usize
                    && openiw != w
                    && openow != INVALID_INDEX as usize
                    && openow != w
                    && remap[openiv] == remap[openow]
                    && remap[openov] == remap[openiw]
                    && remap[openiv] != remap[openov]
                {
                    result[i] = VertexKind::Seam;
                } else {
                    // mismatched seam endpoints or disconnected seam; we don't have classification available
                    result[i] = VertexKind::Locked;
                }
            } else {
                // more than one vertex maps to this one; we don't have classification available
                result[i] = VertexKind::Locked;
            }
        } else {
            assert!(remap[i] < i as u32);

            result[i] = result[remap[i] as usize];
        }
    }

    if options.contains(SimplificationOptions::SimplifyPermissive) {
        for i in 0..vertex_count {
            if result[i] == VertexKind::Seam || result[i] == VertexKind::Locked {
                if remap[i] as usize != i {
                    // only process primary vertices; wedges will be updated to match the primary vertex
                    result[i] = result[remap[i] as usize];
                    continue;
                }

                let mut v = i;

                // vertex_lock may protect any wedge, not just the primary vertex, so we switch to complex only if no wedges are protected
                let mut protect = false;

                loop {
                    let rv = sparse_remap.map_or(v, |sparse_remap| sparse_remap[v] as usize);
                    protect |= vertex_lock
                        .is_some_and(|lock| lock[rv].contains(SimplificationVertexFlags::SimplifyVertexProtect));
                    v = wedge[v] as usize;

                    if v == i {
                        break;
                    }
                }

                // check if any adjoining edge doesn't have an opposite edge (indicating vertex is on the border)
                let mut border = false;

                loop {
                    let start = adjacency.offsets[v] as usize;
                    let end = adjacency.offsets[v + 1] as usize;

                    for edge in &adjacency.data[start..end] {
                        border |= !has_edge_remap(adjacency, edge.next, v as u32, remap, wedge);
                    }

                    v = wedge[v] as usize;

                    if v == i {
                        break;
                    }
                }

                // border vertices with attribute discontinuities can only collapse along the border, so they need a separate tagging
                if !protect {
                    result[i] = if border {
                        VertexKind::Fringe
                    } else {
                        VertexKind::Complex
                    };
                }
            }
        }
    }

    if let Some(vertex_lock) = vertex_lock {
        // vertex_lock may lock any wedge, not just the primary vertex, so we need to lock the primary vertex and relock any wedges
        for i in 0..vertex_count {
            let ri = sparse_remap.map_or(i, |sparse_remap| sparse_remap[i] as usize);

            if vertex_lock[ri].contains(SimplificationVertexFlags::SimplifyVertexLock) {
                result[remap[i] as usize] = VertexKind::Locked;
            }
        }

        for i in 0..vertex_count {
            if result[remap[i] as usize] == VertexKind::Locked {
                result[i] = VertexKind::Locked;
            }
        }
    }

    if options.contains(SimplificationOptions::SimplifyLockBorder) {
        for r in &mut result[0..vertex_count] {
            if *r == VertexKind::Border || *r == VertexKind::Fringe {
                *r = VertexKind::Locked;
            }
        }
    }
}

fn rescale_positions<P>(
    result: &mut [Vector3],
    positions: &P,
    sparse_remap: Option<&[u32]>,
    out_offset: Option<&mut [f32; 3]>,
) -> f32
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let (minv, extent) = if let Some(remap) = sparse_remap {
        for (v, r) in remap.iter().map(|ri| positions.at(*ri as usize)).zip(result.iter_mut()) {
            *r = Vector3 {
                x: v[0],
                y: v[1],
                z: v[2],
            };
        }

        calc_pos_extents(remap.iter().map(|ri| positions.at(*ri as usize)))
    } else {
        let vertex_count = positions.vertex_count();

        for (v, r) in (0..vertex_count).map(|i| positions.at(i)).zip(result.iter_mut()) {
            *r = Vector3 {
                x: v[0],
                y: v[1],
                z: v[2],
            };
        }

        calc_pos_extents((0..vertex_count).map(|i| positions.at(i)))
    };

    let scale = zero_inverse(extent);

    for pos in result {
        pos.x = (pos.x - minv[0]) * scale;
        pos.y = (pos.y - minv[1]) * scale;
        pos.z = (pos.z - minv[2]) * scale;
    }

    if let Some(out_offset) = out_offset {
        *out_offset = minv;
    }

    extent
}

fn rescale_attributes<A, const ATTR_COUNT: usize>(
    attributes: &A,
    vertex_count: usize,
    attribute_weights: &[f32; ATTR_COUNT],
    sparse_remap: Option<&[u32]>,
) -> Vec<[f32; ATTR_COUNT]>
where
    A: VertexAttribSource<[f32; ATTR_COUNT]> + ?Sized,
{
    let mut vertex_weighted_attrs = vec![[0f32; ATTR_COUNT]; vertex_count];

    for (i, weighted_attrs) in vertex_weighted_attrs.iter_mut().enumerate() {
        let ri = sparse_remap.map_or(i, |remap| remap[i] as usize);
        let attrs = attributes.at(ri);

        for k in 0..ATTR_COUNT {
            weighted_attrs[k] = attrs[k] * attribute_weights[k];
        }
    }

    vertex_weighted_attrs
}

/// Data needed to update the original vertices after simplification
#[derive(Default)]
struct VertexUpdate<const ATTR_COUNT: usize> {
    vertex_positions: Vec<Vector3>,
    vertex_attributes: Vec<[f32; ATTR_COUNT]>,
    sparse_remap: Option<Vec<u32>>,
    vertex_scale: f32,
    vertex_offset: [f32; 3],
    vertex_kind: Vec<VertexKind>,
    vertex_update: Vec<bool>,
}

fn finalize_vertices<P, A, const ATTR_COUNT: usize>(
    positions: &mut P,
    attributes: &mut A,
    attribute_weights: &[f32; ATTR_COUNT],
    update: &VertexUpdate<ATTR_COUNT>,
    vertex_lock: Option<&[SimplificationVertexFlags]>,
) where
    P: VertexAttribSourceMut<[f32; 3]> + ?Sized,
    A: VertexAttribSourceMut<[f32; ATTR_COUNT]> + ?Sized,
{
    for (i, p) in update.vertex_positions.iter().enumerate() {
        if !update.vertex_update[i] {
            continue;
        }

        let ri = update.sparse_remap.as_ref().map_or(i, |remap| remap[i] as usize);

        // updating externally locked vertices is not allowed
        if vertex_lock.is_some_and(|lock| lock[ri].contains(SimplificationVertexFlags::SimplifyVertexLock)) {
            continue;
        }

        // moving locked vertices may result in floating point drift
        if update.vertex_kind[i] != VertexKind::Locked {
            positions.set(
                ri,
                [
                    p.x * update.vertex_scale + update.vertex_offset[0],
                    p.y * update.vertex_scale + update.vertex_offset[1],
                    p.z * update.vertex_scale + update.vertex_offset[2],
                ],
            );
        }

        if ATTR_COUNT > 0 {
            let sa = &update.vertex_attributes[i];
            let mut va = attributes.at(ri);

            for k in 0..ATTR_COUNT {
                // attributes with zero weights are not updated
                if attribute_weights[k] > 0.0 {
                    va[k] = sa[k] / attribute_weights[k];
                }
            }

            attributes.set(ri, va);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CollapseUnion {
    data: u32,
}

impl Debug for CollapseUnion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CollapseUnion")
            .field("bidi/errorui", &self.bidi())
            .field("error", &self.error())
            .finish()
    }
}

impl CollapseUnion {
    pub fn from_bidi(bidi: u32) -> Self {
        Self { data: bidi }
    }

    pub fn bidi(&self) -> bool {
        self.data != 0
    }

    pub fn error(&self) -> f32 {
        f32::from_bits(self.data)
    }

    pub fn set_error(&mut self, error: f32) {
        self.data = error.to_bits();
    }

    pub fn errorui(&self) -> u32 {
        self.data
    }
}

#[derive(Clone, Default, Debug)]
struct Collapse {
    v0: u32,
    v1: u32,
    u: CollapseUnion,
}

#[derive(Clone, Copy, Default, Debug)]
struct Quadric {
    // a00*x^2 + a11*y^2 + a22*z^2 + 2*a10*xy + 2*a20*xz + 2*a21*yz + 2*b0*x + 2*b1*y + 2*b2*z + c
    a00: f32,
    a11: f32,
    a22: f32,
    a10: f32,
    a20: f32,
    a21: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    c: f32,
    w: f32,
}

impl AddAssign for Quadric {
    fn add_assign(&mut self, other: Self) {
        self.a00 += other.a00;
        self.a11 += other.a11;
        self.a22 += other.a22;
        self.a10 += other.a10;
        self.a20 += other.a20;
        self.a21 += other.a21;
        self.b0 += other.b0;
        self.b1 += other.b1;
        self.b2 += other.b2;
        self.c += other.c;
        self.w += other.w;
    }
}

impl Quadric {
    fn from_plane(a: f32, b: f32, c: f32, d: f32, w: f32) -> Self {
        let aw = a * w;
        let bw = b * w;
        let cw = c * w;
        let dw = d * w;

        Self {
            a00: a * aw,
            a11: b * bw,
            a22: c * cw,
            a10: a * bw,
            a20: a * cw,
            a21: b * cw,
            b0: a * dw,
            b1: b * dw,
            b2: c * dw,
            c: d * dw,
            w,
        }
    }

    fn from_point(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self {
            a00: w,
            a11: w,
            a22: w,
            a10: 0.0,
            a20: 0.0,
            a21: 0.0,
            b0: -x * w,
            b1: -y * w,
            b2: -z * w,
            c: (x * x + y * y + z * z) * w,
            w,
        }
    }

    pub fn from_triangle(p0: &Vector3, p1: &Vector3, p2: &Vector3, weight: f32) -> Self {
        let p10 = Vector3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
        let p20 = Vector3::new(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);

        // normal = cross(p1 - p0, p2 - p0)
        let mut normal = Vector3::new(
            p10.y * p20.z - p10.z * p20.y,
            p10.z * p20.x - p10.x * p20.z,
            p10.x * p20.y - p10.y * p20.x,
        );
        let area = normal.normalize();

        let distance = normal.x * p0.x + normal.y * p0.y + normal.z * p0.z;

        // we use sqrtf(area) so that the error is scaled linearly; this tends to improve silhouettes
        Self::from_plane(normal.x, normal.y, normal.z, -distance, area.sqrt() * weight)
    }

    pub fn from_triangle_edge(p0: &Vector3, p1: &Vector3, p2: &Vector3, weight: f32) -> Self {
        let p10 = Vector3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);

        // edge length; keep squared length around for projection correction
        let lengthsq = p10.length_squared();
        let length = lengthsq.sqrt();

        // p20p = length of projection of p2-p0 onto p1-p0; note that p10 is unnormalized so we need to correct it later
        let p20 = Vector3::new(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
        let p20p = p20.x * p10.x + p20.y * p10.y + p20.z * p10.z;

        // perp = perpendicular vector from p2 to line segment p1-p0
        // note: since p10 is unnormalized we need to correct the projection; we scale p20 instead to take advantage of normalize below
        let mut perp = Vector3::new(
            p20.x * lengthsq - p10.x * p20p,
            p20.y * lengthsq - p10.y * p20p,
            p20.z * lengthsq - p10.z * p20p,
        );
        perp.normalize();

        let distance = perp.x * p0.x + perp.y * p0.y + perp.z * p0.z;

        // note: the weight is scaled linearly with edge length; this has to match the triangle weight
        Self::from_plane(perp.x, perp.y, perp.z, -distance, length * weight)
    }

    fn from_attributes<const ATTR_COUNT: usize>(
        g: &mut [QuadricGrad; ATTR_COUNT],
        p0: &Vector3,
        p1: &Vector3,
        p2: &Vector3,
        va0: &[f32; ATTR_COUNT],
        va1: &[f32; ATTR_COUNT],
        va2: &[f32; ATTR_COUNT],
    ) -> Self {
        // for each attribute we want to encode the following function into the quadric:
        // (eval(pos) - attr)^2
        // where eval(pos) interpolates attribute across the triangle like so:
        // eval(pos) = pos.x * gx + pos.y * gy + pos.z * gz + gw
        // where gx/gy/gz/gw are gradients
        let p10 = *p1 - *p0;
        let p20 = *p2 - *p0;

        // normal = cross(p1 - p0, p2 - p0)
        let normal = Vector3 {
            x: p10.y * p20.z - p10.z * p20.y,
            y: p10.z * p20.x - p10.x * p20.z,
            z: p10.x * p20.y - p10.y * p20.x,
        };
        let area = normal.length() * 0.5;

        // quadric is weighted with the square of edge length (= area)
        // this equalizes the units with the positional error (which, after normalization, is a square of distance)
        // as a result, a change in weighted attribute of 1 along distance d is approximately equivalent to a change in position of d
        let w = area;

        // we compute gradients using barycentric coordinates; barycentric coordinates can be computed as follows:
        // v = (d11 * d20 - d01 * d21) / denom
        // w = (d00 * d21 - d01 * d20) / denom
        // u = 1 - v - w
        // here v0, v1 are triangle edge vectors, v2 is a vector from point to triangle corner, and dij = dot(vi, vj)
        // note: v2 and d20/d21 can not be evaluated here as v2 is effectively an unknown variable; we need these only as variables for derivation of gradients
        let v0 = &p10;
        let v1 = &p20;
        let d00 = v0.length_squared();
        let d01 = v0.x * v1.x + v0.y * v1.y + v0.z * v1.z;
        let d11 = v1.length_squared();
        let denom = d00 * d11 - d01 * d01;
        let denomr = zero_inverse(denom);

        // precompute gradient factors
        // these are derived by directly computing derivative of eval(pos) = a0 * u + a1 * v + a2 * w and factoring out expressions that are shared between attributes
        let gx1 = (d11 * v0.x - d01 * v1.x) * denomr;
        let gx2 = (d00 * v1.x - d01 * v0.x) * denomr;
        let gy1 = (d11 * v0.y - d01 * v1.y) * denomr;
        let gy2 = (d00 * v1.y - d01 * v0.y) * denomr;
        let gz1 = (d11 * v0.z - d01 * v1.z) * denomr;
        let gz2 = (d00 * v1.z - d01 * v0.z) * denomr;

        let mut q = Quadric {
            w,
            ..Default::default()
        };

        for (k, gg) in g.iter_mut().enumerate() {
            let a0 = va0[k];
            let a1 = va1[k];
            let a2 = va2[k];

            // compute gradient of eval(pos) for x/y/z/w
            // the formulas below are obtained by directly computing derivative of eval(pos) = a0 * u + a1 * v + a2 * w
            let gx = gx1 * (a1 - a0) + gx2 * (a2 - a0);
            let gy = gy1 * (a1 - a0) + gy2 * (a2 - a0);
            let gz = gz1 * (a1 - a0) + gz2 * (a2 - a0);
            let gw = a0 - p0.x * gx - p0.y * gy - p0.z * gz;

            // quadric encodes (eval(pos)-attr)^2; this means that the resulting expansion needs to compute, for example, pos.x * pos.y * K
            // since quadrics already encode factors for pos.x * pos.y, we can accumulate almost everything in basic quadric fields
            // note: for simplicity we scale all factors by weight here instead of outside the loop
            q.a00 += w * (gx * gx);
            q.a11 += w * (gy * gy);
            q.a22 += w * (gz * gz);

            q.a10 += w * (gy * gx);
            q.a20 += w * (gz * gx);
            q.a21 += w * (gz * gy);

            q.b0 += w * (gx * gw);
            q.b1 += w * (gy * gw);
            q.b2 += w * (gz * gw);

            q.c += w * (gw * gw);

            // the only remaining sum components are ones that depend on attr; these will be addded during error evaluation, see quadricError
            gg.gx = w * gx;
            gg.gy = w * gy;
            gg.gz = w * gz;
            gg.gw = w * gw;
        }

        q
    }

    pub fn eval(&self, v: &Vector3) -> f32 {
        let mut rx = (self.b0 + self.a10 * v.y) * 2.0;
        let mut ry = (self.b1 + self.a21 * v.z) * 2.0;
        let mut rz = (self.b2 + self.a20 * v.x) * 2.0;

        rx += self.a00 * v.x;
        ry += self.a11 * v.y;
        rz += self.a22 * v.z;

        self.c + rx * v.x + ry * v.y + rz * v.z
    }

    pub fn error(&self, v: &Vector3) -> f32 {
        let r = self.eval(v);
        let s = zero_inverse(self.w);

        r.abs() * s
    }

    pub fn error_grad<const ATTR_COUNT: usize>(
        &self,
        g: &[QuadricGrad; ATTR_COUNT],
        v: &Vector3,
        va: &[f32; ATTR_COUNT],
        clamped: bool,
    ) -> f32 {
        let mut r = self.eval(v);

        // see [Quadric::from_attributes] for general derivation; here we need to add the parts of (eval(pos) - attr)^2 that depend on attr
        for (a, gg) in va.iter().zip(g.iter()) {
            let g = v.x * gg.gx + v.y * gg.gy + v.z * gg.gz + gg.gw;

            r += a * (a * self.w - 2.0 * g);
        }

        // note: unlike position error, we do not normalize by self.w to retain edge scaling as described in [Quadric::from_attributes]
        // we do support clamping, with the error limited to the cumulative weight (= area), which makes perceptual error map to position error more closely
        let e = r.abs();

        if clamped {
            if e < self.w { e } else { self.w }
        } else {
            e
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct QuadricGrad {
    // gx*x + gy*y + gz*z + gw
    gx: f32,
    gy: f32,
    gz: f32,
    gw: f32,
}

impl AddAssign for QuadricGrad {
    fn add_assign(&mut self, other: Self) {
        self.gx += other.gx;
        self.gy += other.gy;
        self.gz += other.gz;
        self.gw += other.gw;
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Reservoir {
    x: f32,
    y: f32,
    z: f32,
    r: f32,
    g: f32,
    b: f32,
    w: f32,
}

fn quadric_volume_gradient(p0: &Vector3, p1: &Vector3, p2: &Vector3) -> QuadricGrad {
    let p10 = Vector3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    let p20 = Vector3::new(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);

    // normal = cross(p1 - p0, p2 - p0)
    let mut normal = Vector3::new(
        p10.y * p20.z - p10.z * p20.y,
        p10.z * p20.x - p10.x * p20.z,
        p10.x * p20.y - p10.y * p20.x,
    );
    let area = normal.normalize() * 0.5;

    QuadricGrad {
        gx: normal.x * area,
        gy: normal.y * area,
        gz: normal.z * area,
        gw: (-p0.x * normal.x - p0.y * normal.y - p0.z * normal.z) * area,
    }
}

fn quadric_solve(q: &Quadric, gv: &QuadricGrad) -> Option<Vector3> {
    // solve A*p = -b where A is the quadric matrix and b is the linear term
    let (a00, a11, a22) = (q.a00, q.a11, q.a22);
    let (a10, a20, a21) = (q.a10, q.a20, q.a21);
    let (x0, x1, x2) = (-q.b0, -q.b1, -q.b2);

    let eps = 1e-6 * q.w;

    // LDL decomposition: A = LDL^T
    let d0 = a00;
    let l10 = a10 / d0;
    let l20 = a20 / d0;

    let d1 = a11 - a10 * l10;
    let dl21 = a21 - a20 * l10;
    let l21 = dl21 / d1;

    let d2 = a22 - a20 * l20 - dl21 * l21;

    // solve L*y = x
    let y0 = x0;
    let y1 = x1 - l10 * y0;
    let y2 = x2 - l20 * y0 - l21 * y1;

    // solve D*z = y
    let z0 = y0 / d0;
    let z1 = y1 / d1;
    let z2 = y2 / d2;

    // augment system with linear constraint GV using Lagrange multiplier
    let (a30, a31, a32) = (gv.gx, gv.gy, gv.gz);
    let x3 = -gv.gw;

    let l30 = a30 / d0;
    let dl31 = a31 - a30 * l10;
    let l31 = dl31 / d1;
    let dl32 = a32 - a30 * l20 - dl31 * l21;
    let l32 = dl32 / d2;
    let d3 = 0.0 - a30 * l30 - dl31 * l31 - dl32 * l32;

    let y3 = x3 - l30 * y0 - l31 * y1 - l32 * y2;
    let z3 = if d3.abs() > eps { y3 / d3 } else { 0.0 }; // if d3 is zero, we can ignore the constraint

    // substitute L^T*p = z
    let lambda = z3;
    let pz = z2 - l32 * lambda;
    let py = z1 - l21 * pz - l31 * lambda;
    let px = z0 - l10 * py - l20 * pz - l30 * lambda;

    (d0.abs() > eps && d1.abs() > eps && d2.abs() > eps).then_some(Vector3::new(px, py, pz))
}

fn quadric_reduce_attributes<const ATTR_COUNT: usize>(q: &mut Quadric, a: &Quadric, g: &[QuadricGrad; ATTR_COUNT]) {
    // update vertex quadric with attribute quadric; multiply by vertex weight to minimize normalized error
    q.a00 += a.a00 * q.w;
    q.a11 += a.a11 * q.w;
    q.a22 += a.a22 * q.w;
    q.a10 += a.a10 * q.w;
    q.a20 += a.a20 * q.w;
    q.a21 += a.a21 * q.w;
    q.b0 += a.b0 * q.w;
    q.b1 += a.b1 * q.w;
    q.b2 += a.b2 * q.w;

    let iaw = if a.w == 0.0 { 0.0 } else { q.w / a.w };

    // update linear system based on attribute gradients (BB^T/a)
    for g in g {
        q.a00 -= (g.gx * g.gx) * iaw;
        q.a11 -= (g.gy * g.gy) * iaw;
        q.a22 -= (g.gz * g.gz) * iaw;
        q.a10 -= (g.gx * g.gy) * iaw;
        q.a20 -= (g.gx * g.gz) * iaw;
        q.a21 -= (g.gy * g.gz) * iaw;

        q.b0 -= (g.gx * g.gw) * iaw;
        q.b1 -= (g.gy * g.gw) * iaw;
        q.b2 -= (g.gz * g.gw) * iaw;
    }
}

fn fill_face_quadrics(
    vertex_quadrics: &mut [Quadric],
    mut volume_gradients: Option<&mut [QuadricGrad]>,
    indices: &[u32],
    vertex_positions: &[Vector3],
    remap: &[u32],
) {
    for i in indices.chunks_exact(3) {
        let (i0, i1, i2) = (i[0] as usize, i[1] as usize, i[2] as usize);

        let q = Quadric::from_triangle(&vertex_positions[i0], &vertex_positions[i1], &vertex_positions[i2], 1.0);

        vertex_quadrics[remap[i0] as usize] += q;
        vertex_quadrics[remap[i1] as usize] += q;
        vertex_quadrics[remap[i2] as usize] += q;

        if let Some(volume_gradients) = volume_gradients.as_deref_mut() {
            let gv = quadric_volume_gradient(&vertex_positions[i0], &vertex_positions[i1], &vertex_positions[i2]);

            volume_gradients[remap[i0] as usize] += gv;
            volume_gradients[remap[i1] as usize] += gv;
            volume_gradients[remap[i2] as usize] += gv;
        }
    }
}

fn fill_vertex_quadrics(
    vertex_quadrics: &mut [Quadric],
    vertex_positions: &[Vector3],
    remap: &[u32],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    sparse_remap: Option<&[u32]>,
    options: SimplificationOptions,
) {
    // by default, we use a very small weight to improve triangulation and numerical stability without affecting the shape or error
    let factor = if options.contains(SimplificationOptions::SimplifyRegularizeLight) {
        1e-2
    } else if options.contains(SimplificationOptions::SimplifyRegularize) {
        1e-1
    } else {
        1e-7
    };

    for (i, p) in vertex_positions.iter().enumerate() {
        if remap[i] as usize != i {
            continue;
        }

        // increase regularization weight for vertices marked as priority; for now we only examine the primary vertex
        let ri = sparse_remap.map_or(i, |sparse_remap| sparse_remap[i] as usize);
        let priority =
            vertex_lock.is_some_and(|lock| lock[ri].contains(SimplificationVertexFlags::SimplifyVertexPriority));

        let w = vertex_quadrics[i].w * if priority { 1.0 } else { factor };

        let q = Quadric::from_point(p.x, p.y, p.z, w);

        vertex_quadrics[i] += q;
    }
}

fn fill_edge_quadrics(
    vertex_quadrics: &mut [Quadric],
    indices: &[u32],
    vertex_positions: &[Vector3],
    remap: &[u32],
    vertex_kind: &[VertexKind],
    loop_: &[u32],
    loopback: &[u32],
) {
    for i in indices.chunks_exact(3) {
        const NEXT: [usize; 4] = [1, 2, 0, 1];

        for e in 0..3 {
            let i0 = i[e] as usize;
            let i1 = i[NEXT[e]] as usize;

            let k0 = vertex_kind[i0];
            let k1 = vertex_kind[i1];

            // early out: manifold vertices never lie on a border
            if k0 == VertexKind::Manifold || k1 == VertexKind::Manifold {
                continue;
            }

            // one of the vertices must be border/seam/fringe; additional checks help validate the border
            if k0 != VertexKind::Border
                && k0 != VertexKind::Seam
                && k0 != VertexKind::Fringe
                && k1 != VertexKind::Border
                && k1 != VertexKind::Seam
                && k1 != VertexKind::Fringe
            {
                continue;
            }

            // if i0/i1 are border/seam we check if they are on the same edge loop
            // note that we need to add the error even for edges that connect e.g. border & locked
            // if we don't do that, the adjacent border->border edge won't have correct errors for corners
            if (k0 == VertexKind::Border || k0 == VertexKind::Seam) && loop_[i0] != i1 as u32 {
                continue;
            }

            if (k1 == VertexKind::Border || k1 == VertexKind::Seam) && loopback[i1] != i0 as u32 {
                continue;
            }

            // fringe vertices don't have proper edge loops, so we need to add edge quadrics to fringe-fringe or fringe-locked edges
            // note that border-fringe edges are still processed, guarded by the loop check above
            if (k0 == VertexKind::Fringe || k1 == VertexKind::Fringe)
                && (k0 == VertexKind::Complex || k1 == VertexKind::Complex)
            {
                continue;
            }

            let i2 = i[NEXT[e + 1]] as usize;

            // we try hard to maintain border edge geometry; seam edges can move more freely
            // due to topological restrictions on collapses, seam quadrics slightly improve collapse structure but aren't critical
            const EDGE_WEIGHT_SEAM: f32 = 0.5; // applied twice due to opposite edges
            const EDGE_WEIGHT_BORDER: f32 = 10.0;

            let edge_weight = if k0 == VertexKind::Seam || k1 == VertexKind::Seam {
                EDGE_WEIGHT_SEAM
            } else {
                EDGE_WEIGHT_BORDER
            };

            let mut q = Quadric::from_triangle_edge(
                &vertex_positions[i0],
                &vertex_positions[i1],
                &vertex_positions[i2],
                edge_weight,
            );

            let mut qt = Quadric::from_triangle(
                &vertex_positions[i0],
                &vertex_positions[i1],
                &vertex_positions[i2],
                edge_weight,
            );

            // mix edge quadric with triangle quadric to stabilize collapses in both directions; both quadrics inherit edge weight so that their error is added
            qt.w = 0.0;
            q += qt;

            vertex_quadrics[remap[i0] as usize] += q;
            vertex_quadrics[remap[i1] as usize] += q;
        }
    }
}

fn opposite_vertex(adjacency: &EdgeAdjacency, a: usize, b: usize, remap: &[u32], wedge: &[u32]) -> Option<usize> {
    let mut v = a;
    let mut r = INVALID_INDEX;

    loop {
        let edges = &adjacency.data[adjacency.offsets[v] as usize..adjacency.offsets[v + 1] as usize];

        for edge in edges {
            if remap[edge.next as usize] == remap[b] {
                r = if r == INVALID_INDEX { edge.prev } else { a as u32 };
            }
        }

        v = wedge[v] as usize;

        if v == a {
            break;
        }
    }

    // we only return the opposite vertex if it's unique
    if r == a as u32 || r == INVALID_INDEX {
        None
    } else {
        Some(r as usize)
    }
}

fn fill_fold_quadrics(
    vertex_quadrics: &mut [Quadric],
    adjacency: &EdgeAdjacency,
    vertex_positions: &[Vector3],
    remap: &[u32],
    wedge: &[u32],
) {
    for i0 in 0..vertex_positions.len() {
        for edge in &adjacency.data[adjacency.offsets[i0] as usize..adjacency.offsets[i0 + 1] as usize] {
            let i1 = edge.next as usize;
            let i2 = edge.prev as usize;

            // since we only process paired edges each edge should occur twice; skip redundant edges
            if remap[i1] > remap[i0] {
                continue;
            }

            let Some(i3) = opposite_vertex(adjacency, i1, i0, remap, wedge) else {
                continue;
            };

            let [v0, v1, v2, v3] = [i0, i1, i2, i3].map(|i| vertex_positions[i]);

            let p10 = Vector3::new(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
            let p20 = Vector3::new(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
            let p30 = Vector3::new(v3.x - v0.x, v3.y - v0.y, v3.z - v0.z);

            let normal = Vector3::new(
                p10.y * p20.z - p10.z * p20.y,
                p10.z * p20.x - p10.x * p20.z,
                p10.x * p20.y - p10.y * p20.x,
            );
            let opposite = Vector3::new(
                p30.y * p10.z - p30.z * p10.y,
                p30.z * p10.x - p30.x * p10.z,
                p30.x * p10.y - p30.y * p10.x,
            );
            let nl = (normal.x * normal.x + normal.y * normal.y + normal.z * normal.z).sqrt();
            let ol = (opposite.x * opposite.x + opposite.y * opposite.y + opposite.z * opposite.z).sqrt();

            // identify folds by checking dihedral angle against a somewhat arbitrary ~30 degree cutoff
            if normal.x * opposite.x + normal.y * opposite.y + normal.z * opposite.z >= -0.85 * nl * ol {
                continue;
            }

            // use both triangles for symmetry since we won't visit this edge again
            let mut q = Quadric::from_triangle_edge(&v0, &v1, &v2, 1.0);
            let qo = Quadric::from_triangle_edge(&v0, &v1, &v3, 1.0);
            q += qo;

            vertex_quadrics[remap[i0] as usize] += q;
            vertex_quadrics[remap[i1] as usize] += q;
        }
    }
}

fn add_grads<const ATTR_COUNT: usize>(g: &mut [QuadricGrad; ATTR_COUNT], r: &[QuadricGrad; ATTR_COUNT]) {
    for (gg, rr) in g.iter_mut().zip(r.iter()) {
        *gg += *rr;
    }
}

fn fill_attribute_quadrics<const ATTR_COUNT: usize>(
    attribute_quadrics: &mut [Quadric],
    attribute_gradients: &mut [[QuadricGrad; ATTR_COUNT]],
    indices: &[u32],
    vertex_positions: &[Vector3],
    vertex_attributes: &[[f32; ATTR_COUNT]],
) {
    for i in indices.as_chunks::<3>().0 {
        let [i0, i1, i2] = i;
        let [i0, i1, i2] = [*i0 as usize, *i1 as usize, *i2 as usize];

        let mut g = [QuadricGrad::default(); ATTR_COUNT];
        let qa = Quadric::from_attributes(
            &mut g,
            &vertex_positions[i0],
            &vertex_positions[i1],
            &vertex_positions[i2],
            &vertex_attributes[i0],
            &vertex_attributes[i1],
            &vertex_attributes[i2],
        );

        attribute_quadrics[i0] += qa;
        attribute_quadrics[i1] += qa;
        attribute_quadrics[i2] += qa;

        add_grads(&mut attribute_gradients[i0], &g);
        add_grads(&mut attribute_gradients[i1], &g);
        add_grads(&mut attribute_gradients[i2], &g);
    }
}

// does triangle ABC flip when C is replaced with D?
fn has_triangle_flip(a: &Vector3, b: &Vector3, c: &Vector3, d: &Vector3) -> bool {
    let eb = Vector3::new(b.x - a.x, b.y - a.y, b.z - a.z);
    let ec = Vector3::new(c.x - a.x, c.y - a.y, c.z - a.z);
    let ed = Vector3::new(d.x - a.x, d.y - a.y, d.z - a.z);

    let nbc = Vector3::new(
        eb.y * ec.z - eb.z * ec.y,
        eb.z * ec.x - eb.x * ec.z,
        eb.x * ec.y - eb.y * ec.x,
    );
    let nbd = Vector3::new(
        eb.y * ed.z - eb.z * ed.y,
        eb.z * ed.x - eb.x * ed.z,
        eb.x * ed.y - eb.y * ed.x,
    );

    let ndp = nbc.x * nbd.x + nbc.y * nbd.y + nbc.z * nbd.z;
    let abc = nbc.x * nbc.x + nbc.y * nbc.y + nbc.z * nbc.z;
    let abd = nbd.x * nbd.x + nbd.y * nbd.y + nbd.z * nbd.z;

    // scale is cos(angle); somewhat arbitrarily set to ~75 degrees
    // note that the "pure" check is ndp <= 0 (90 degree cutoff) but that allows flipping through a series of close-to-90 collapses
    ndp <= 0.25 * (abc * abd).sqrt()
}

fn has_triangle_flips(
    adjacency: &EdgeAdjacency,
    vertex_positions: &[Vector3],
    collapse_remap: &[u32],
    i0: usize,
    i1: usize,
) -> bool {
    assert_eq!(collapse_remap[i0] as usize, i0);
    assert_eq!(collapse_remap[i1] as usize, i1);

    let v0 = vertex_positions[i0];
    let v1 = vertex_positions[i1];

    let start = adjacency.offsets[i0] as usize;
    let end = adjacency.offsets[i0 + 1] as usize;
    let edges = &adjacency.data[start..end];

    for edge in edges {
        let a = collapse_remap[edge.next as usize] as usize;
        let b = collapse_remap[edge.prev as usize] as usize;

        // skip triangles that will get collapsed by i0->i1 collapse or already got collapsed previously
        if a == i1 || b == i1 || a == b {
            continue;
        }

        // early-out when at least one triangle flips due to a collapse
        if has_triangle_flip(&vertex_positions[a], &vertex_positions[b], &v0, &v1) {
            return true;
        }
    }

    false
}

fn has_triangle_flips_at(adjacency: &EdgeAdjacency, vertex_positions: &[Vector3], i0: usize, v1: &Vector3) -> bool {
    let v0 = vertex_positions[i0];

    let start = adjacency.offsets[i0] as usize;
    let end = adjacency.offsets[i0 + 1] as usize;
    let edges = &adjacency.data[start..end];

    for edge in edges {
        let (a, b) = (edge.next as usize, edge.prev as usize);

        if has_triangle_flip(&vertex_positions[a], &vertex_positions[b], &v0, v1) {
            return true;
        }
    }

    false
}

fn get_neighborhood_radius(adjacency: &EdgeAdjacency, vertex_positions: &[Vector3], i0: usize) -> f32 {
    let v0 = &vertex_positions[i0];

    let start = adjacency.offsets[i0] as usize;
    let end = adjacency.offsets[i0 + 1] as usize;
    let edges = &adjacency.data[start..end];

    let mut result = 0.0f32;

    for edge in edges {
        let va = &vertex_positions[edge.next as usize];
        let vb = &vertex_positions[edge.prev as usize];

        let da = (va.x - v0.x) * (va.x - v0.x) + (va.y - v0.y) * (va.y - v0.y) + (va.z - v0.z) * (va.z - v0.z);
        let db = (vb.x - v0.x) * (vb.x - v0.x) + (vb.y - v0.y) * (vb.y - v0.y) + (vb.z - v0.z) * (vb.z - v0.z);

        result = result.max(da);
        result = result.max(db);
    }

    result.sqrt()
}

fn get_complex_target(v: u32, target: u32, remap: &[u32], loop_: &[u32], loopback: &[u32]) -> u32 {
    let r = remap[target as usize];

    let next = loop_[v as usize];
    let prev = loopback[v as usize];

    // use loop metadata to guide complex collapses towards the correct wedge
    // this works for edges on attribute discontinuities because loop/loopback track the single half-edge without a pair, similar to seams
    if next != INVALID_INDEX && remap[next as usize] == r {
        next
    } else if prev != INVALID_INDEX && remap[prev as usize] == r {
        prev
    } else {
        target
    }
}

fn bound_edge_collapses(adjacency: &EdgeAdjacency, index_count: usize, vertex_kind: &[VertexKind]) -> usize {
    let mut dual_count = 0;

    for (k, w) in vertex_kind.iter().zip(adjacency.offsets.windows(2)) {
        let c = w[1] - w[0];

        dual_count += if *k == VertexKind::Manifold || *k == VertexKind::Seam {
            c as usize
        } else {
            0
        };
    }

    assert!(dual_count <= index_count);

    // pad capacity by 3 so that we can check for overflow once per triangle instead of once per edge
    (index_count - dual_count / 2) + 3
}

fn pick_edge_collapses(
    collapses: &mut [Collapse],
    collapse_capacity: usize,
    indices: &[u32],
    remap: &[u32],
    vertex_kind: &[VertexKind],
    loop_: &[u32],
    loopback: &[u32],
) -> usize {
    let mut collapse_count = 0;

    for i in indices.chunks_exact(3) {
        const NEXT: [usize; 3] = [1, 2, 0];

        for e in 0..3 {
            let i0 = i[e] as usize;
            let i1 = i[NEXT[e]] as usize;

            // this should never happen as boundEdgeCollapses should give an upper bound for the collapse count, but in an unlikely event it does we can just drop extra collapses
            if collapse_count + 3 > collapse_capacity {
                break;
            }

            // this can happen either when input has a zero-length edge, or when we perform collapses for complex
            // topology w/seams and collapse a manifold vertex that connects to both wedges onto one of them
            // we leave edges like this alone since they may be important for preserving mesh integrity
            if remap[i0] == remap[i1] {
                continue;
            }

            let k0 = vertex_kind[i0];
            let k1 = vertex_kind[i1];

            // the edge has to be collapsible in at least one direction
            if !(CAN_COLLAPSE[k0.index()][k1.index()] || CAN_COLLAPSE[k1.index()][k0.index()]) {
                continue;
            }

            // manifold and seam edges should occur twice (i0->i1 and i1->i0) - skip redundant edges
            if HAS_OPPOSITE[k0.index()][k1.index()] && remap[i1] > remap[i0] {
                continue;
            }

            // two vertices are on a border or a seam, but there's no direct edge between them
            // this indicates that they belong to two different edge loops and we should not collapse this edge
            // loop[] and loopback[] track half edges so we only need to check one of them
            if (k0 == VertexKind::Border || k0 == VertexKind::Seam)
                && k1 != VertexKind::Manifold
                && loop_[i0] as usize != i1
            {
                continue;
            }
            if (k1 == VertexKind::Border || k1 == VertexKind::Seam)
                && k0 != VertexKind::Manifold
                && loopback[i1] as usize != i0
            {
                continue;
            }

            // edge can be collapsed in either direction - we will pick the one with minimum error
            // note: we evaluate error later during collapse ranking, here we just tag the edge as bidirectional
            if CAN_COLLAPSE[k0.index()][k1.index()] & CAN_COLLAPSE[k1.index()][k0.index()] {
                let c = Collapse {
                    v0: i0 as u32,
                    v1: i1 as u32,
                    u: CollapseUnion::from_bidi(1),
                };
                collapses[collapse_count] = c;
                collapse_count += 1;
            } else {
                // edge can only be collapsed in one direction
                let e0 = if CAN_COLLAPSE[k0.index()][k1.index()] { i0 } else { i1 };
                let e1 = if CAN_COLLAPSE[k0.index()][k1.index()] { i1 } else { i0 };

                let c = Collapse {
                    v0: e0 as u32,
                    v1: e1 as u32,
                    u: CollapseUnion::from_bidi(0),
                };
                collapses[collapse_count] = c;
                collapse_count += 1;
            }
        }
    }

    collapse_count
}

#[allow(clippy::too_many_arguments)]
fn rank_edge_collapses<const ATTR_COUNT: usize>(
    collapses: &mut [Collapse],
    vertex_positions: &[Vector3],
    vertex_attributes: &[[f32; ATTR_COUNT]],
    vertex_quadrics: &[Quadric],
    attribute_quadrics: &[Quadric],
    attribute_gradients: &[[QuadricGrad; ATTR_COUNT]],
    remap: &[u32],
    wedge: &[u32],
    vertex_kind: &[VertexKind],
    loop_: &[u32],
    loopback: &[u32],
    clamped: bool,
) {
    for c in collapses {
        let i0 = c.v0;
        let i1 = c.v1;
        let bidi = c.u.bidi();

        let mut ei = vertex_quadrics[remap[i0 as usize] as usize].error(&vertex_positions[i1 as usize]);
        let mut ej = if bidi {
            vertex_quadrics[remap[i1 as usize] as usize].error(&vertex_positions[i0 as usize])
        } else {
            f32::MAX
        };

        if ATTR_COUNT > 0 {
            ei += attribute_quadrics[i0 as usize].error_grad(
                &attribute_gradients[i0 as usize],
                &vertex_positions[i1 as usize],
                &vertex_attributes[i1 as usize],
                clamped,
            );
            ej += if bidi {
                attribute_quadrics[i1 as usize].error_grad(
                    &attribute_gradients[i1 as usize],
                    &vertex_positions[i0 as usize],
                    &vertex_attributes[i0 as usize],
                    clamped,
                )
            } else {
                0.0
            };

            // seam edges need to aggregate attribute errors between primary and secondary edges, as attribute quadrics are separate
            if vertex_kind[i0 as usize] == VertexKind::Seam {
                // for seam collapses we need to find the seam pair; this is a bit tricky since we need to rely on edge loops as target vertex may be locked (and thus have more than two wedges)
                let s0 = wedge[i0 as usize];
                let mut s1 = if loop_[i0 as usize] == i1 {
                    loopback[s0 as usize]
                } else {
                    loop_[s0 as usize]
                };

                assert!(wedge[s0 as usize] == i0); // s0 may be equal to i0 for half-seams
                assert!(s1 != INVALID_INDEX && remap[s1 as usize] == remap[i1 as usize]);

                // note: this should never happen due to the assertion above, but when disabled if we ever hit this case we'll get a memory safety issue; for now play it safe
                if s1 == INVALID_INDEX {
                    s1 = wedge[i1 as usize];
                }

                ei += attribute_quadrics[s0 as usize].error_grad(
                    &attribute_gradients[s0 as usize],
                    &vertex_positions[s1 as usize],
                    &vertex_attributes[s1 as usize],
                    clamped,
                );
                ej += if bidi {
                    attribute_quadrics[s1 as usize].error_grad(
                        &attribute_gradients[s1 as usize],
                        &vertex_positions[s0 as usize],
                        &vertex_attributes[s0 as usize],
                        clamped,
                    )
                } else {
                    0.0
                };
            } else {
                // complex edges can have multiple wedges, so we need to aggregate errors for all wedges based on the selected target
                if vertex_kind[i0 as usize] == VertexKind::Complex || vertex_kind[i0 as usize] == VertexKind::Fringe {
                    let mut v = wedge[i0 as usize];

                    while v != i0 {
                        let t = get_complex_target(v, i1, remap, loop_, loopback);

                        ei += attribute_quadrics[v as usize].error_grad(
                            &attribute_gradients[v as usize],
                            &vertex_positions[t as usize],
                            &vertex_attributes[t as usize],
                            clamped,
                        );
                        v = wedge[v as usize];
                    }
                }

                if (vertex_kind[i1 as usize] == VertexKind::Complex || vertex_kind[i1 as usize] == VertexKind::Fringe)
                    && bidi
                {
                    let mut v = wedge[i1 as usize];

                    while v != i1 {
                        let t = get_complex_target(v, i0, remap, loop_, loopback);

                        ej += attribute_quadrics[v as usize].error_grad(
                            &attribute_gradients[v as usize],
                            &vertex_positions[t as usize],
                            &vertex_attributes[t as usize],
                            clamped,
                        );
                        v = wedge[v as usize];
                    }
                }
            }
        }

        // pick edge direction with minimal error (branchless)
        let rev = bidi & (ej < ei);

        c.v0 = if rev { i1 } else { i0 };
        c.v1 = if rev { i0 } else { i1 };
        c.u.set_error(if ej < ei { ej } else { ei });
    }
}

fn sort_edge_collapses(sort_order: &mut [u32], collapses: &[Collapse]) {
    // we use counting sort to order collapses by error; since the exact sort order is not as critical,
    // only top 12 bits of exponent+mantissa (8 bits of exponent and 4 bits of mantissa) are used.
    // to avoid excessive stack usage, we clamp the exponent range as collapses with errors much higher than 1 are not useful.
    const SORT_BITS: u32 = 12;
    const SORT_BINS: u32 = 2048 + 512; // exponent range [-127, 32)

    // fill histogram for counting sort
    let mut histogram = [0u32; SORT_BINS as usize];

    for c in collapses {
        // skip sign bit since error is non-negative
        let error = c.u.errorui();
        let mut key = (error << 1) >> (32 - SORT_BITS);
        key = if key < SORT_BINS { key } else { SORT_BINS - 1 };

        histogram[key as usize] += 1;
    }

    // compute offsets based on histogram data
    let mut histogram_sum = 0;

    for h in &mut histogram {
        let count = *h;
        *h = histogram_sum;
        histogram_sum += count;
    }

    assert_eq!(histogram_sum as usize, collapses.len());

    // compute sort order based on offsets
    for (i, c) in collapses.iter().enumerate() {
        // skip sign bit since error is non-negative
        let error = c.u.errorui();
        let key = (error << 1) >> (32 - SORT_BITS);
        let key = if key < SORT_BINS { key } else { SORT_BINS - 1 } as usize;

        sort_order[histogram[key] as usize] = i as u32;
        histogram[key] += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn perform_edge_collapses<const ATTR_COUNT: usize>(
    collapse_remap: &mut [u32],
    collapse_locked: &mut [bool],
    collapses: &[Collapse],
    collapse_count: usize,
    collapse_order: &[u32],
    remap: &[u32],
    wedge: &[u32],
    vertex_kind: &[VertexKind],
    loop_: &[u32],
    loopback: &[u32],
    vertex_positions: &[Vector3],
    adjacency: &EdgeAdjacency,
    triangle_collapse_goal: usize,
    error_limit: f32,
    result_error: &mut f32,
) -> usize {
    let mut edge_collapses = 0;
    let mut triangle_collapses = 0;

    // most collapses remove 2 triangles; use this to establish a bound on the pass in terms of error limit
    // note that edge_collapse_goal is an estimate; triangle_collapse_goal will be used to actually limit collapses
    let mut edge_collapse_goal = triangle_collapse_goal / 2;

    for order in collapse_order.iter().take(collapse_count) {
        let c = collapses[*order as usize].clone();

        let error = c.u.error();

        if error > error_limit {
            break;
        }

        if triangle_collapses >= triangle_collapse_goal {
            break;
        }

        // we limit the error in each pass based on the error of optimal last collapse; since many collapses will be locked
        // as they will share vertices with other successful collapses, we need to increase the acceptable error by some factor
        let error_goal = if edge_collapse_goal < collapse_count {
            1.5 * collapses[collapse_order[edge_collapse_goal] as usize].u.error()
        } else {
            f32::MAX
        };

        // on average, each collapse is expected to lock 6 other collapses; to avoid degenerate passes on meshes with odd
        // topology, we only abort if we got over 1/6 collapses accordingly.
        if error > error_goal && error > *result_error && triangle_collapses > triangle_collapse_goal / 6 {
            break;
        }

        let i0 = c.v0 as usize;
        let i1 = c.v1 as usize;

        let r0 = remap[i0] as usize;
        let r1 = remap[i1] as usize;

        let kind = vertex_kind[i0];

        // we don't collapse vertices that had source or target vertex involved in a collapse
        // it's important to not move the vertices twice since it complicates the tracking/remapping logic
        // it's important to not move other vertices towards a moved vertex to preserve error since we don't re-rank collapses mid-pass
        if collapse_locked[r0] || collapse_locked[r1] {
            continue;
        }

        if has_triangle_flips(adjacency, vertex_positions, collapse_remap, r0, r1) {
            // adjust collapse goal since this collapse is invalid and shouldn't factor into error goal
            edge_collapse_goal += 1;
            continue;
        }

        assert_eq!(collapse_remap[r0] as usize, r0);
        assert_eq!(collapse_remap[r1] as usize, r1);

        match kind {
            VertexKind::Complex | VertexKind::Fringe => {
                collapse_remap[i0] = i1 as u32;

                // remap all vertices in the complex to the target vertex, using the same ranking that we used to evaluate the collapses
                let mut v = wedge[i0] as usize;

                while v != i0 {
                    collapse_remap[v] = get_complex_target(v as u32, i1 as u32, remap, loop_, loopback);
                    v = wedge[v] as usize;
                }
            }
            VertexKind::Seam => {
                // for seam collapses we need to move the seam pair together; this is a bit tricky since we need to rely on edge loops as target vertex may be locked (and thus have more than two wedges)
                let s0 = wedge[i0] as usize;
                let mut s1 = if loop_[i0] as usize == i1 {
                    loopback[s0]
                } else {
                    loop_[s0]
                };

                assert!(wedge[s0] as usize == i0); // s0 may be equal to i0 for half-seams
                assert!(s1 != INVALID_INDEX && remap[s1 as usize] as usize == r1);

                // additional asserts to verify that the seam pair is consistent
                assert!(kind != vertex_kind[i1] || s1 == wedge[i1]);
                assert!(loop_[i0] as usize == i1 || loopback[i0] as usize == i1);
                assert!(loop_[s0] == s1 || loopback[s0] == s1);

                // note: this should never happen due to the assertion above, but when disabled if we ever hit this case we'll get a memory safety issue; for now play it safe
                s1 = if s1 != INVALID_INDEX { s1 } else { wedge[i1] };

                collapse_remap[i0] = i1 as u32;
                collapse_remap[s0] = s1;
            }
            _ => {
                assert_eq!(wedge[i0] as usize, i0);

                collapse_remap[i0] = i1 as u32;
            }
        }

        // note: we technically don't need to lock r1 if it's a locked vertex, as it can't move and its quadric won't be used
        // however, this results in slightly worse error on some meshes because the locked collapses get an unfair advantage wrt scheduling
        collapse_locked[r0] = true;
        collapse_locked[r1] = true;

        // border edges collapse 1 triangle, other edges collapse 2 or more
        // fringe edges often collapse 1 but may also collapse 2 because they don't respect loops, so we conservatively assume 2
        triangle_collapses += if kind == VertexKind::Border { 1 } else { 2 };
        edge_collapses += 1;

        *result_error = result_error.max(c.u.error());
    }

    edge_collapses
}

#[allow(clippy::too_many_arguments)]
fn update_quadrics<const ATTR_COUNT: usize>(
    collapse_remap: &[u32],
    vertex_count: usize,
    vertex_quadrics: &mut [Quadric],
    mut volume_gradients: Option<&mut [QuadricGrad]>,
    attribute_quadrics: &mut [Quadric],
    attribute_gradients: &mut [[QuadricGrad; ATTR_COUNT]],
    vertex_positions: &[Vector3],
    remap: &[u32],
    vertex_error: &mut f32,
) {
    for (i, cr) in collapse_remap
        .iter()
        .map(|cr| *cr as usize)
        .enumerate()
        .take(vertex_count)
    {
        if cr == i {
            continue;
        }

        let i0 = i;
        let i1 = cr;

        let r0 = remap[i0] as usize;
        let r1 = remap[i1] as usize;

        // ensure we only update vertex_quadrics once: primary vertex must be moved if any wedge is moved
        if i0 == r0 {
            vertex_quadrics[r1] += vertex_quadrics[r0];

            if let Some(volume_gradients) = volume_gradients.as_deref_mut() {
                volume_gradients[r1] += volume_gradients[r0];
            }
        }

        if ATTR_COUNT > 0 {
            attribute_quadrics[i1] += attribute_quadrics[i0];

            let copy = attribute_gradients[i0];
            add_grads(&mut attribute_gradients[i1], &copy);

            if i0 == r0 {
                // when attributes are used, distance error needs to be recomputed as collapses don't track it; it is safe to do this after the quadric adjustment
                let derr = vertex_quadrics[r0].error(&vertex_positions[r1]);
                *vertex_error = vertex_error.max(derr);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_positions<const ATTR_COUNT: usize>(
    vertex_positions: &mut [Vector3],
    vertex_quadrics: &[Quadric],
    volume_gradients: Option<&[QuadricGrad]>,
    attribute_quadrics: &[Quadric],
    attribute_gradients: &[[QuadricGrad; ATTR_COUNT]],
    remap: &[u32],
    wedge: &[u32],
    adjacency: &EdgeAdjacency,
    vertex_kind: &[VertexKind],
    vertex_update: &[bool],
) {
    #[cfg(feature = "trace")]
    let mut stats = [0usize; 6];

    for i in 0..vertex_positions.len() {
        if !vertex_update[i] {
            continue;
        }

        // moving vertices on an attribute discontinuity may result in extrapolating UV outside of the chart bounds
        // moving vertices on a border requires a stronger edge quadric to preserve the border geometry
        if vertex_kind[i] != VertexKind::Manifold && vertex_kind[i] != VertexKind::Complex {
            continue;
        }

        if remap[i] as usize != i {
            vertex_positions[i] = vertex_positions[remap[i] as usize];
            continue;
        }

        #[cfg(feature = "trace")]
        {
            stats[0] += 1;
        }

        let vp = vertex_positions[i];

        let mut q = vertex_quadrics[i];
        let mut gv = QuadricGrad::default();

        // add a point quadric for regularization to stabilize the solution
        let r = Quadric::from_point(vp.x, vp.y, vp.z, q.w * 1e-4);
        q += r;

        if ATTR_COUNT > 0 {
            // optimal point simultaneously minimizes attribute quadrics for all wedges
            let mut v = i;

            loop {
                quadric_reduce_attributes(&mut q, &attribute_quadrics[v], &attribute_gradients[v]);
                v = wedge[v] as usize;

                if v == i {
                    break;
                }
            }

            // minimizing attribute quadrics results in volume loss so we incorporate volume gradient as a constraint
            if let Some(volume_gradients) = volume_gradients {
                gv = volume_gradients[i];
            }
        }

        let Some(p) = quadric_solve(&q, &gv) else {
            #[cfg(feature = "trace")]
            {
                stats[2] += 1;
            }
            continue;
        };

        // reject updates that move the vertex too far from its neighborhood
        // this detects and fixes most cases when the quadric is not well-defined
        let nr = get_neighborhood_radius(adjacency, vertex_positions, i);
        let dp = (p.x - vp.x) * (p.x - vp.x) + (p.y - vp.y) * (p.y - vp.y) + (p.z - vp.z) * (p.z - vp.z);

        if dp > nr * nr {
            #[cfg(feature = "trace")]
            {
                stats[3] += 1;
            }
            continue;
        }

        // reject updates that would flip a neighboring triangle, as we do for edge collapse
        if has_triangle_flips_at(adjacency, vertex_positions, i, &p) {
            #[cfg(feature = "trace")]
            {
                stats[4] += 1;
            }
            continue;
        }

        // reject updates that increase positional error too much; allow some tolerance to improve attribute quality
        if vertex_quadrics[i].error(&p) > vertex_quadrics[i].error(&vp) * 1.5 + 1e-6 {
            #[cfg(feature = "trace")]
            {
                stats[5] += 1;
            }
            continue;
        }

        #[cfg(feature = "trace")]
        {
            stats[1] += 1;
        }
        vertex_positions[i] = p;
    }

    #[cfg(feature = "trace")]
    println!(
        "updated {}/{} positions; failed solve {} bounds {} flip {} error {}",
        stats[1], stats[0], stats[2], stats[3], stats[4], stats[5]
    );
}

fn solve_attributes<const ATTR_COUNT: usize>(
    vertex_positions: &[Vector3],
    vertex_attributes: &mut [[f32; ATTR_COUNT]],
    attribute_quadrics: &[Quadric],
    attribute_gradients: &[[QuadricGrad; ATTR_COUNT]],
    remap: &[u32],
    wedge: &[u32],
    vertex_kind: &[VertexKind],
    vertex_update: &[bool],
) {
    for i in 0..vertex_positions.len() {
        if !vertex_update[i] {
            continue;
        }

        if remap[i] as usize != i {
            continue;
        }

        for k in 0..ATTR_COUNT {
            let mut shared = None;

            // for complex vertices, preserve attribute continuity and use highest weight wedge if values were shared
            if vertex_kind[i] == VertexKind::Complex || vertex_kind[i] == VertexKind::Fringe {
                shared = Some(i);

                let mut v = wedge[i] as usize;

                while v != i {
                    if vertex_attributes[v][k] != vertex_attributes[i][k] {
                        shared = None;
                    } else if shared.is_some_and(|shared| attribute_quadrics[v].w > attribute_quadrics[shared].w) {
                        shared = Some(v);
                    }

                    v = wedge[v] as usize;
                }
            }

            // update attributes for all wedges
            let mut v = i;

            loop {
                let r = shared.unwrap_or(v);

                let p = &vertex_positions[i]; // same for all wedges
                let a = &attribute_quadrics[r];
                let g = &attribute_gradients[r][k];

                let iw = if a.w == 0.0 { 0.0 } else { 1.0 / a.w };
                let av = (g.gx * p.x + g.gy * p.y + g.gz * p.z + g.gw) * iw;

                vertex_attributes[v][k] = av;
                v = wedge[v] as usize;

                if v == i {
                    break;
                }
            }
        }
    }
}

fn remap_index_buffer(indices: &mut [u32], collapse_remap: &[u32], remap: &[u32]) -> usize {
    let mut write = 0;

    for i in (0..indices.len()).step_by(3) {
        let v0 = collapse_remap[indices[i + 0] as usize];
        let v1 = collapse_remap[indices[i + 1] as usize];
        let v2 = collapse_remap[indices[i + 2] as usize];

        // we never move the vertex twice during a single pass
        assert_eq!(collapse_remap[v0 as usize], v0);
        assert_eq!(collapse_remap[v1 as usize], v1);
        assert_eq!(collapse_remap[v2 as usize], v2);

        // collapse zero area triangles even if they are not topologically degenerate
        // this is required to cleanup manifold->seam collapses when a vertex is collapsed onto a seam pair
        // as well as complex collapses and some other cases where cross wedge collapses are performed
        let r0 = remap[v0 as usize];
        let r1 = remap[v1 as usize];
        let r2 = remap[v2 as usize];

        if r0 != r1 && r0 != r2 && r1 != r2 {
            indices[write + 0] = v0;
            indices[write + 1] = v1;
            indices[write + 2] = v2;
            write += 3;
        }
    }

    write
}

fn remap_edge_loops(loop_: &mut [u32], collapse_remap: &[u32]) {
    for i in 0..loop_.len() {
        // note: this is a no-op for vertices that were remapped
        // ideally we would clear the loop entries for those for consistency, even though they aren't going to be used
        // however, the remapping process needs loop information for remapped vertices, so this would require a separate pass
        if loop_[i] != INVALID_INDEX {
            let l = loop_[i];
            let r = collapse_remap[l as usize];

            // i == r is a special case when the seam edge is collapsed in a direction opposite to where loop goes
            loop_[i] = if i == r as usize {
                if loop_[l as usize] != INVALID_INDEX {
                    collapse_remap[loop_[l as usize] as usize]
                } else {
                    INVALID_INDEX
                }
            } else {
                r
            };
        }
    }
}

fn follow(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }

    index
}

fn build_components(components: &mut [u32], vertex_count: usize, indices: &[u32], remap: &[u32]) -> usize {
    for (i, c) in components.iter_mut().enumerate().take(vertex_count) {
        *c = i as u32;
    }

    // compute a unique (but not sequential!) index for each component via union-find
    for (i, _) in indices.iter().enumerate().step_by(3) {
        const NEXT: [usize; 4] = [1, 2, 0, 1];

        for e in 0..3 {
            let i0 = indices[i + e];
            let i1 = indices[i + NEXT[e]];

            let mut r0 = remap[i0 as usize];
            let mut r1 = remap[i1 as usize];

            r0 = follow(components, r0);
            r1 = follow(components, r1);

            // merge components with larger indices into components with smaller indices
            // this guarantees that the root of the component is always the one with the smallest index
            if r0 != r1 {
                components[r0.max(r1) as usize] = r0.min(r1);
            }
        }
    }

    // make sure each element points to the component root *before* we renumber the components
    for i in 0..vertex_count {
        if remap[i] as usize == i {
            components[i] = follow(components, i as u32);
        }
    }

    let mut next_component = 0;

    // renumber components using sequential indices
    // a sequential pass is sufficient because component root always has the smallest index
    // note: it is unsafe to use follow() in this pass because we're replacing component links with sequential indices inplace
    for i in 0..vertex_count {
        if remap[i] as usize == i {
            let root = components[i] as usize;
            assert!(root <= i); // make sure we already computed the component for non-roots
            components[i] = if root == i {
                next_component += 1;
                next_component - 1
            } else {
                components[root]
            };
        } else {
            assert!((remap[i] as usize) < i); // make sure we already computed the component
            components[i] = components[remap[i] as usize];
        }
    }

    next_component as usize
}

fn measure_components(
    component_errors: &mut [f32],
    component_count: usize,
    components: &[u32],
    vertex_positions: &[Vector3],
) {
    component_errors.fill(0.0);

    // compute approximate sphere center for each component as an average
    for i in 0..vertex_positions.len() {
        let c = components[i] as usize;
        assert!((components[i] as usize) < component_count);

        let v = vertex_positions[i]; // copy avoids aliasing issues

        component_errors[c * 4 + 0] += v.x;
        component_errors[c * 4 + 1] += v.y;
        component_errors[c * 4 + 2] += v.z;
        component_errors[c * 4 + 3] += 1.0; // weight
    }

    // complete the center computation, and reinitialize [3] as a radius
    for i in 0..component_count {
        let w = component_errors[i * 4 + 3];
        let iw = zero_inverse(w);

        component_errors[i * 4 + 0] *= iw;
        component_errors[i * 4 + 1] *= iw;
        component_errors[i * 4 + 2] *= iw;
        component_errors[i * 4 + 3] = 0.0; // radius
    }

    // compute squared radius for each component
    for i in 0..vertex_positions.len() {
        let c = components[i] as usize;

        let dx = vertex_positions[i].x - component_errors[c * 4 + 0];
        let dy = vertex_positions[i].y - component_errors[c * 4 + 1];
        let dz = vertex_positions[i].z - component_errors[c * 4 + 2];
        let r = dx * dx + dy * dy + dz * dz;

        component_errors[c * 4 + 3] = r.max(component_errors[c * 4 + 3]);
    }

    // we've used the output buffer as scratch space, so we need to move the results to proper indices
    for i in 0..component_count {
        // note: we keep the squared error to make it match quadric error metric
        component_errors[i] = component_errors[i * 4 + 3];
    }
}

fn prune_components(
    indices: &mut [u32],
    components: &[u32],
    component_errors: &[f32],
    component_count: usize,
    error_cutoff: f32,
    nexterror: &mut f32,
) -> usize {
    let _ = component_count;

    let mut write = 0;
    let mut min_error = f32::MAX;

    for i in (0..indices.len()).step_by(3) {
        let v0 = indices[i + 0];
        let v1 = indices[i + 1];
        let v2 = indices[i + 2];
        let c = components[v0 as usize];
        assert!(c == components[v1 as usize] && c == components[v2 as usize]);

        let component_error = component_errors[c as usize];

        if component_error > error_cutoff {
            min_error = min_error.min(component_error);

            indices[write + 0] = v0;
            indices[write + 1] = v1;
            indices[write + 2] = v2;
            write += 3;
        }
    }

    #[cfg(feature = "trace")]
    {
        let pruned_components = component_errors
            .iter()
            .take(component_count)
            .filter(|ce| **ce >= *nexterror && **ce <= error_cutoff)
            .count();

        println!(
            "pruned {} triangles in {} components (goal {:e}); next {:e}",
            (indices.len() - write) / 3,
            pruned_components,
            error_cutoff.sqrt(),
            if min_error < f32::MAX {
                min_error.sqrt()
            } else {
                min_error * 2.0
            }
        );
    }

    // update next error with the smallest error of the remaining components
    *nexterror = min_error;

    write
}

#[derive(PartialEq, Eq, Clone, Copy, Default)]
struct VertexId(u32);

impl std::hash::Hash for VertexId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let mut h = self.0;

        // MurmurHash2 finalizer
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1e995);
        h ^= h >> 15;

        state.write_u32(h);
    }
}

fn compute_vertex_ids(
    vertex_ids: &mut [VertexId],
    vertex_positions: &[Vector3],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    grid_size: i32,
) {
    assert!((1..=1024).contains(&grid_size));
    let cell_scale = (grid_size - 1) as f32;

    for (i, (pos, id)) in vertex_positions.iter().zip(vertex_ids.iter_mut()).enumerate() {
        let xi = (pos.x * cell_scale + 0.5) as i32;
        let yi = (pos.y * cell_scale + 0.5) as i32;
        let zi = (pos.z * cell_scale + 0.5) as i32;

        *id = VertexId(
            if vertex_lock.is_some_and(|lock| lock[i].contains(SimplificationVertexFlags::SimplifyVertexLock)) {
                (1 << 30) | i as u32
            } else {
                ((xi << 20) | (yi << 10) | zi) as u32
            },
        );
    }
}

fn count_triangles(vertex_ids: &[VertexId], indices: &[u32]) -> usize {
    let mut result = 0;

    for abc in indices.chunks_exact(3) {
        let id0 = vertex_ids[abc[0] as usize];
        let id1 = vertex_ids[abc[1] as usize];
        let id2 = vertex_ids[abc[2] as usize];

        result += ((id0 != id1) && (id0 != id2) && (id1 != id2)) as usize;
    }

    result
}

fn fill_vertex_cells(
    table: &mut HashMap<VertexId, u32, BuildNoopHasher>,
    vertex_cells: &mut [u32],
    vertex_ids: &[VertexId],
) -> usize {
    let mut result: usize = 0;

    for i in 0..vertex_ids.len() {
        vertex_cells[i] = match table.entry(vertex_ids[i]) {
            Entry::Occupied(entry) => vertex_cells[*entry.get() as usize],
            Entry::Vacant(entry) => {
                entry.insert(i as u32);
                result += 1;
                result as u32 - 1
            }
        };
    }

    result
}

fn count_vertex_cells(table: &mut HashMap<VertexId, u32, BuildNoopHasher>, vertex_ids: &[VertexId]) -> usize {
    table.clear();

    let mut result = 0;

    for id in vertex_ids {
        result += match table.entry(*id) {
            Entry::Occupied(mut entry) => {
                *entry.get_mut() = id.0;
                0
            }
            Entry::Vacant(entry) => {
                entry.insert(id.0);
                1
            }
        };
    }

    result
}

fn fill_cell_quadrics(
    cell_quadrics: &mut [Quadric],
    indices: &[u32],
    vertex_positions: &[Vector3],
    vertex_cells: &[u32],
) {
    for abc in indices.chunks_exact(3) {
        let i0 = abc[0] as usize;
        let i1 = abc[1] as usize;
        let i2 = abc[2] as usize;

        let c0 = vertex_cells[i0] as usize;
        let c1 = vertex_cells[i1] as usize;
        let c2 = vertex_cells[i2] as usize;

        let single_cell = (c0 == c1) & (c0 == c2);

        let q = Quadric::from_triangle(
            &vertex_positions[i0],
            &vertex_positions[i1],
            &vertex_positions[i2],
            if single_cell { 3.0 } else { 1.0 },
        );

        if single_cell {
            cell_quadrics[c0] += q;
        } else {
            cell_quadrics[c0] += q;
            cell_quadrics[c1] += q;
            cell_quadrics[c2] += q;
        }
    }
}

fn fill_cell_reservoirs(
    cell_reservoirs: &mut [Reservoir],
    vertex_positions: &[Vector3],
    vertex_colors: Option<&dyn VertexAttribSource<[f32; 3]>>,
    vertex_cells: &[u32],
) {
    for ((i, cell), vp) in vertex_cells.iter().enumerate().zip(vertex_positions.iter()) {
        let r = &mut cell_reservoirs[*cell as usize];

        let color = vertex_colors.map_or([0f32; 3], |colors| colors.at(i));

        r.x += vp.x;
        r.y += vp.y;
        r.z += vp.z;
        r.r += color[0];
        r.g += color[1];
        r.b += color[2];
        r.w += 1.0;
    }

    for r in cell_reservoirs {
        let iw = zero_inverse(r.w);

        r.x *= iw;
        r.y *= iw;
        r.z *= iw;
        r.r *= iw;
        r.g *= iw;
        r.b *= iw;
    }
}

fn fill_cell_remap(
    cell_remap: &mut [u32],
    cell_errors: &mut [f32],
    vertex_cells: &[u32],
    cell_quadrics: &[Quadric],
    vertex_positions: &[Vector3],
) {
    for ((i, c), v) in vertex_cells.iter().enumerate().zip(vertex_positions.iter()) {
        let cell = *c as usize;
        let error = cell_quadrics[cell].error(v);

        if cell_remap[cell] == INVALID_INDEX || cell_errors[cell] > error {
            cell_remap[cell] = i as u32;
            cell_errors[cell] = error;
        }
    }
}

fn fill_cell_remap2(
    cell_remap: &mut [u32],
    cell_errors: &mut [f32],
    vertex_cells: &[u32],
    cell_reservoirs: &[Reservoir],
    vertex_positions: &[Vector3],
    vertex_colors: Option<&dyn VertexAttribSource<[f32; 3]>>,
    color_weight: f32,
) {
    for ((i, c), vp) in vertex_cells.iter().enumerate().zip(vertex_positions.iter()) {
        let cell = *c as usize;
        let r = &cell_reservoirs[cell];

        let color = vertex_colors.map_or([0f32; 3], |colors| colors.at(i));

        let pos_error = (vp.x - r.x) * (vp.x - r.x) + (vp.y - r.y) * (vp.y - r.y) + (vp.z - r.z) * (vp.z - r.z);
        let col_error = (color[0] - r.r) * (color[0] - r.r)
            + (color[1] - r.g) * (color[1] - r.g)
            + (color[2] - r.b) * (color[2] - r.b);
        let error = pos_error + color_weight * col_error;

        if cell_remap[cell] == INVALID_INDEX || cell_errors[cell] > error {
            cell_remap[cell] = i as u32;
            cell_errors[cell] = error;
        }
    }
}

fn filter_triangles(
    destination: &mut [u32],
    tritable: &mut HashMap<hash::VertexPosition, u32, BuildNoopHasher>,
    indices: &[u32],
    vertex_cells: &[u32],
    cell_remap: &[u32],
) -> usize {
    let mut result = 0;

    for idx in indices.chunks_exact(3) {
        let c0 = vertex_cells[idx[0] as usize] as usize;
        let c1 = vertex_cells[idx[1] as usize] as usize;
        let c2 = vertex_cells[idx[2] as usize] as usize;

        if c0 != c1 && c0 != c2 && c1 != c2 {
            let a = cell_remap[c0];
            let b = cell_remap[c1];
            let c = cell_remap[c2];

            let mut abc = [a, b, c];

            if b < a && b < c {
                abc.rotate_left(1);
            } else if c < a && c < b {
                abc.rotate_right(1);
            };

            destination[result * 3..result * 3 + 3].copy_from_slice(&abc);

            let p = hash::VertexPosition([
                f32::from_bits(abc[0]),
                f32::from_bits(abc[1]),
                f32::from_bits(abc[2]),
            ]);

            match tritable.entry(p) {
                Entry::Occupied(_entry) => {}
                Entry::Vacant(entry) => {
                    entry.insert(result as u32);
                    result += 1;
                }
            }
        }
    }

    result * 3
}

fn interpolate(y: f32, x0: f32, y0: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    // three point interpolation from "revenge of interpolation search" paper
    let num = (y1 - y) * (x1 - x2) * (x1 - x0) * (y2 - y0);
    let den = (y2 - y) * (x1 - x2) * (y0 - y1) + (y0 - y) * (x1 - x0) * (y1 - y2);
    x1 + if den == 0.0 { 0.0 } else { num / den }
}

bitflags! {
    #[derive(Clone, Copy)]
    pub struct SimplificationOptions: u32 {
        /// Do not move vertices that are located on the topological border (vertices on triangle edges that don't have a paired triangle). Useful for simplifying portions of the larger mesh.
        const SimplifyLockBorder = 1 << 0;

        /// Improve simplification performance assuming input indices are a sparse subset of the mesh. Note that error becomes relative to subset extents.
        const SimplifySparse = 1 << 1;

        /// Treat error limit and resulting error as absolute instead of relative to mesh extents.
        const SimplifyErrorAbsolute = 1 << 2;

        /// Remove disconnected parts of the mesh during simplification incrementally, regardless of the topological restrictions inside components.
        const SimplifyPrune = 1 << 3;

        /// Produce more regular triangle sizes and shapes during simplification, at some cost to geometric and attribute quality.
        const SimplifyRegularize = 1 << 4;

        /// Allow collapses across attribute discontinuities, except for vertices that are tagged with [`SimplificationVertexFlags::SimplifyVertexProtect`] in `vertex_lock`.
        const SimplifyPermissive = 1 << 5;

        /// Produce more regular triangle sizes and shapes during simplification, at a small cost to geometric and attribute quality.
        const SimplifyRegularizeLight = 1 << 6;

        /// Experimental: Try to preserve fold lines between opposite-facing triangles, at a small performance cost.
        const SimplifyPreserveFolds = 1 << 7;

        /// Experimental: Clamp attribute error to match position error scale and avoid extreme error values in areas with high attribute variance.
        const SimplifyErrorClamped = 1 << 8;
    }
}

bitflags! {
    /// Simplification vertex flags/locks, for use in `vertex_lock` slices in simplification functions
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SimplificationVertexFlags: u8 {
        /// Do not move this vertex.
        const SimplifyVertexLock = 1 << 0;

        /// Protect attribute discontinuity at this vertex; must be used together with [`SimplificationOptions::SimplifyPermissive`] option.
        const SimplifyVertexProtect = 1 << 1;

        /// Increase priority for this vertex, making it more likely that it's preserved during simplification.
        const SimplifyVertexPriority = 1 << 2;
    }
}

/// Reduces the number of triangles in the mesh, attempting to preserve mesh appearance as much as possible.
///
/// The algorithm tries to preserve mesh topology and can stop short of the target goal based on topology constraints or target error.
/// If not all attributes from the input mesh are needed, it's recommended to reindex the mesh without them prior to simplification.
///
/// Returns the number of indices after simplification, with destination containing new index data.
/// The resulting index buffer references vertices from the original vertex buffer.
/// If the original vertex data isn't needed, creating a compact vertex buffer using [optimize_vertex_fetch](crate::vertex::fetch::optimize_vertex_fetch) is recommended.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the target index buffer, worst case is `indices.len()` elements (**not** `target_index_count`)!
/// * `target_error`: represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)
/// * `result_error`: can be None; when it's not None, it will contain the resulting (relative/absolute) error after simplification
pub fn simplify<P>(
    destination: &mut [u32],
    indices: &[u32],
    positions: &P,
    target_index_count: usize,
    target_error: f32,
    options: SimplificationOptions,
    result_error: Option<&mut f32>,
) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    simplify_edge(
        destination,
        indices,
        positions,
        &from_fn(positions.vertex_count(), |_| []),
        &[],
        None,
        target_index_count,
        target_error,
        options,
        result_error,
        None,
    )
}

/// Mesh simplifier with attribute metric
///
/// Reduces the number of triangles in the mesh, attempting to preserve mesh appearance as much as possible.
/// Similar to [`simplify`], but incorporates attribute values into the error metric used to prioritize simplification order.
/// The algorithm tries to preserve mesh topology and can stop short of the target goal based on topology constraints or target error.
/// If not all attributes from the input mesh are needed, it's recommended to reindex the mesh without them prior to simplification.
///
/// Returns the number of indices after simplification, with destination containing new index data.
/// The resulting index buffer references vertices from the original vertex buffer.
/// If the original vertex data isn't needed, creating a compact vertex buffer using [optimize_vertex_fetch](crate::vertex::fetch::optimize_vertex_fetch) is recommended.
/// Note that the number of attributes affects memory requirements and running time, so only include attributes with weight > 0.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the target index buffer, worst case is `indices.len()` elements (**not** `target_index_count`)!
/// * `ATTR_COUNT`: must be <= 32
/// * `attributes`: should have the same number of vertices as `positions`
/// * `attribute_weights`: the weights determine relative priority of attributes between each other and wrt position
/// * `vertex_lock`: when `Some`, it should have a value for each vertex composed of [`SimplificationVertexFlags`]
/// * `target_error`: represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)
/// * `result_error`: can be None; when it's not None, it will contain the resulting (relative/absolute) error after simplification
#[allow(clippy::too_many_arguments)]
pub fn simplify_with_attributes<P, A, const ATTR_COUNT: usize>(
    destination: &mut [u32],
    indices: &[u32],
    positions: &P,
    attributes: &A,
    attribute_weights: &[f32; ATTR_COUNT],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplificationOptions,
    result_error: Option<&mut f32>,
) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
    A: VertexAttribSource<[f32; ATTR_COUNT]> + ?Sized,
{
    simplify_edge(
        destination,
        indices,
        positions,
        attributes,
        attribute_weights,
        vertex_lock,
        target_index_count,
        target_error,
        options,
        result_error,
        None,
    )
}

/// Mesh simplifier with position/attribute update
///
/// Reduces the number of triangles in the mesh, attempting to preserve mesh appearance as much as possible.
/// Similar to [`simplify_with_attributes`], but destructively updates positions and attribute values for optimal appearance.
/// The algorithm tries to preserve mesh topology and can stop short of the target goal based on topology constraints or target error.
/// If not all attributes from the input mesh are needed, it's recommended to reindex the mesh without them prior to simplification.
///
/// Returns the number of indices after simplification, `indices` are destructively updated with new index data.
///
/// The updated index buffer references vertices from the original vertex buffer, however the vertex positions and attributes are updated in-place.
/// Creating a compact vertex buffer using [optimize_vertex_fetch](crate::vertex::fetch::optimize_vertex_fetch) is recommended; if the original vertex data is needed, it should be copied before simplification.
/// Note that the number of attributes affects memory requirements and running time. Attributes with zero weights are not updated.
///
/// # Arguments
///
/// * `ATTR_COUNT`: must be <= 32
/// * `attributes`: should have the same number of vertices as `positions`
/// * `attribute_weights`: the weights determine relative priority of attributes between each other and wrt position
/// * `vertex_lock`: when `Some`, it should have a value for each vertex composed of [`SimplificationVertexFlags`]
/// * `target_error`: represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)
/// * `result_error`: can be None; when it's not None, it will contain the resulting (relative/absolute) error after simplification
#[allow(clippy::too_many_arguments)]
pub fn simplify_with_update<P, A, const ATTR_COUNT: usize>(
    indices: &mut [u32],
    positions: &mut P,
    attributes: &mut A,
    attribute_weights: &[f32; ATTR_COUNT],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplificationOptions,
    result_error: Option<&mut f32>,
) -> usize
where
    P: VertexAttribSourceMut<[f32; 3]> + ?Sized,
    A: VertexAttribSourceMut<[f32; ATTR_COUNT]> + ?Sized,
{
    let indices_copy = indices.to_vec();
    let mut update = VertexUpdate::default();

    let result_count = simplify_edge(
        indices,
        &indices_copy,
        positions,
        attributes,
        attribute_weights,
        vertex_lock,
        target_index_count,
        target_error,
        options,
        result_error,
        Some(&mut update),
    );

    finalize_vertices(positions, attributes, attribute_weights, &update, vertex_lock);

    result_count
}

#[allow(clippy::too_many_arguments)]
fn simplify_edge<P, A, const ATTR_COUNT: usize>(
    destination: &mut [u32],
    indices: &[u32],
    positions: &P,
    attributes: &A,
    attribute_weights: &[f32; ATTR_COUNT],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplificationOptions,
    result_error: Option<&mut f32>,
    update: Option<&mut VertexUpdate<ATTR_COUNT>>,
) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
    A: VertexAttribSource<[f32; ATTR_COUNT]> + ?Sized,
{
    const {
        assert!(ATTR_COUNT < MAX_ATTRIBUTES);
    }

    assert!(indices.len().is_multiple_of(3));
    assert!(target_index_count <= indices.len());
    assert!(target_error >= 0.0);
    assert!(attributes.vertex_count() == positions.vertex_count());
    assert!(attribute_weights.iter().all(|w| *w >= 0.0));

    let result = &mut destination[0..indices.len()];
    result.copy_from_slice(indices);

    // build an index remap and update indices/vertex_count to minimize the subsequent work
    // note: as a consequence, errors will be computed relative to the subset extent
    let (vertex_count, sparse_remap) = if options.contains(SimplificationOptions::SimplifySparse) {
        let remap = build_sparse_remap(result, positions.vertex_count());
        (remap.len(), Some(remap))
    } else {
        (positions.vertex_count(), None)
    };
    let sparse_remap = sparse_remap.as_deref();

    // build adjacency information
    let mut adjacency = EdgeAdjacency::default();
    prepare_edge_adjacency(&mut adjacency, indices.len(), vertex_count);
    update_edge_adjacency(&mut adjacency, result, vertex_count, None);

    // build position remap that maps each vertex to the one with identical position
    // wedge table stores next vertex with identical position for each vertex
    let mut remap = vec![0u32; vertex_count];
    let mut wedge = vec![0u32; vertex_count];
    build_position_remap(&mut remap, Some(&mut wedge), positions, vertex_count, sparse_remap);

    // classify vertices; vertex kind determines collapse rules, see `CAN_COLLAPSE`
    let mut vertex_kind = vec![VertexKind::Manifold; vertex_count];
    let mut loop_ = vec![INVALID_INDEX; vertex_count];
    let mut loopback = vec![INVALID_INDEX; vertex_count];
    classify_vertices(
        &mut vertex_kind,
        &mut loop_,
        &mut loopback,
        vertex_count,
        &adjacency,
        &remap,
        &wedge,
        vertex_lock,
        sparse_remap,
        options,
    );

    #[cfg(feature = "trace")]
    {
        let mut unique_positions = 0;
        for (i, remapped) in remap.iter().enumerate().take(vertex_count) {
            unique_positions += (*remapped as usize == i) as u32;
        }

        println!(
            "position remap: {} vertices => {unique_positions} positions",
            vertex_count,
        );

        let mut kinds = [0_u32; KIND_COUNT];
        for i in 0..vertex_count {
            kinds[vertex_kind[i].index()] += (remap[i] as usize == i) as u32;
        }

        println!(
            "kinds: manifold {}, border {}, seam {}, complex {}, fringe {}, locked {}",
            kinds[VertexKind::Manifold.index()],
            kinds[VertexKind::Border.index()],
            kinds[VertexKind::Seam.index()],
            kinds[VertexKind::Complex.index()],
            kinds[VertexKind::Fringe.index()],
            kinds[VertexKind::Locked.index()],
        );
    }

    let mut vertex_positions = vec![Vector3::default(); vertex_count]; // TODO: spare init?
    let mut vertex_offset = [0.0; 3];
    let vertex_scale = rescale_positions(&mut vertex_positions, positions, sparse_remap, Some(&mut vertex_offset));

    let mut vertex_attributes = if ATTR_COUNT > 0 {
        rescale_attributes(attributes, vertex_count, attribute_weights, sparse_remap)
    } else {
        Vec::new()
    };

    let mut vertex_quadrics = vec![Quadric::default(); vertex_count];

    let (mut attribute_quadrics, mut attribute_gradients) = if ATTR_COUNT > 0 {
        (
            vec![Quadric::default(); vertex_count],
            vec![[QuadricGrad::default(); ATTR_COUNT]; vertex_count],
        )
    } else {
        (Vec::new(), Vec::new())
    };

    // attributes with zero weights don't affect the solution, so the volume constraint isn't needed if there are no others
    let mut volume_gradients = if update.is_some() && attribute_weights.iter().any(|w| *w > 0.0) {
        Some(vec![QuadricGrad::default(); vertex_count])
    } else {
        None
    };

    fill_face_quadrics(
        &mut vertex_quadrics,
        volume_gradients.as_deref_mut(),
        result,
        &vertex_positions,
        &remap,
    );
    fill_vertex_quadrics(
        &mut vertex_quadrics,
        &vertex_positions,
        &remap,
        vertex_lock,
        sparse_remap,
        options,
    );
    fill_edge_quadrics(
        &mut vertex_quadrics,
        result,
        &vertex_positions,
        &remap,
        &vertex_kind,
        &loop_,
        &loopback,
    );

    if options.contains(SimplificationOptions::SimplifyPreserveFolds) {
        fill_fold_quadrics(&mut vertex_quadrics, &adjacency, &vertex_positions, &remap, &wedge);
    }

    if ATTR_COUNT > 0 {
        fill_attribute_quadrics::<ATTR_COUNT>(
            &mut attribute_quadrics,
            &mut attribute_gradients,
            result,
            &vertex_positions,
            &vertex_attributes,
        );
    }

    let mut components = Vec::new();
    let mut component_errors = Vec::new();
    let mut component_count = 0;
    let mut component_nexterror = 0.0;

    if options.contains(SimplificationOptions::SimplifyPrune) {
        components = vec![0u32; vertex_count];
        component_count = build_components(&mut components, vertex_count, result, &remap);

        component_errors = vec![0f32; component_count * 4]; // overallocate for temporary use inside measure_components
        measure_components(
            &mut component_errors,
            component_count,
            &components,
            &vertex_positions[..vertex_count],
        );

        component_nexterror = component_errors
            .iter()
            .take(component_count)
            .copied()
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(f32::MAX);
    }

    let collapse_capacity = bound_edge_collapses(&adjacency, indices.len(), &vertex_kind);
    // TODO: skip init?
    let mut edge_collapses = vec![Collapse::default(); collapse_capacity];
    let mut collapse_order = vec![0u32; collapse_capacity];
    let mut collapse_remap = vec![0u32; vertex_count];
    let mut collapse_locked = vec![false; vertex_count];

    let mut result_count = indices.len();
    let mut result_error_max = 0.0;
    let mut vertex_error = 0.0;

    // `target_error` input is linear; we need to adjust it to match `Quadric::error` units
    let error_scale = if options.contains(SimplificationOptions::SimplifyErrorAbsolute) {
        vertex_scale
    } else {
        1.0
    };
    let error_limit = (target_error * target_error) / (error_scale * error_scale);

    while result_count > target_index_count {
        // note: throughout the simplification process adjacency structure reflects welded topology for result-in-progress
        update_edge_adjacency(&mut adjacency, &result[0..result_count], vertex_count, Some(&remap));

        let edge_collapse_count = pick_edge_collapses(
            &mut edge_collapses,
            collapse_capacity,
            &result[0..result_count],
            &remap,
            &vertex_kind,
            &loop_,
            &loopback,
        );
        assert!(edge_collapse_count <= collapse_capacity);

        // no edges can be collapsed any more due to topology restrictions
        if edge_collapse_count == 0 {
            break;
        }

        rank_edge_collapses(
            &mut edge_collapses[0..edge_collapse_count],
            &vertex_positions,
            &vertex_attributes,
            &vertex_quadrics,
            &attribute_quadrics,
            &attribute_gradients,
            &remap,
            &wedge,
            &vertex_kind,
            &loop_,
            &loopback,
            options.contains(SimplificationOptions::SimplifyErrorClamped),
        );

        sort_edge_collapses(&mut collapse_order, &edge_collapses[0..edge_collapse_count]);

        let triangle_collapse_goal = (result_count - target_index_count) / 3;

        for (i, r) in collapse_remap.iter_mut().enumerate() {
            *r = i as u32;
        }

        collapse_locked.fill(false);

        let collapses = perform_edge_collapses::<ATTR_COUNT>(
            &mut collapse_remap,
            &mut collapse_locked,
            &edge_collapses,
            edge_collapse_count,
            &collapse_order,
            &remap,
            &wedge,
            &vertex_kind,
            &loop_,
            &loopback,
            &vertex_positions,
            &adjacency,
            triangle_collapse_goal,
            error_limit,
            &mut result_error_max,
        );

        // no edges can be collapsed any more due to hitting the error limit or triangle collapse limit
        if collapses == 0 {
            break;
        }

        update_quadrics(
            &collapse_remap,
            vertex_count,
            &mut vertex_quadrics,
            volume_gradients.as_deref_mut(),
            &mut attribute_quadrics,
            &mut attribute_gradients,
            &vertex_positions,
            &remap,
            &mut vertex_error,
        );

        // update_quadrics will update vertex error if we use attributes, but if we don't then result_error and vertex_error are equivalent
        vertex_error = if ATTR_COUNT == 0 {
            result_error_max
        } else {
            vertex_error
        };

        // note: we update loops following edge collapses, but after this we might still have stale loop data
        // this can happen when a triangle with a loop edge gets collapsed along a non-loop edge
        // that works since a loop that points to a vertex that is no longer connected is not affecting collapse logic
        remap_edge_loops(&mut loop_, &collapse_remap);
        remap_edge_loops(&mut loopback, &collapse_remap);

        result_count = remap_index_buffer(&mut result[0..result_count], &collapse_remap, &remap);

        if options.contains(SimplificationOptions::SimplifyPrune)
            && result_count > target_index_count
            && component_nexterror <= vertex_error
        {
            result_count = prune_components(
                &mut result[0..result_count],
                &components,
                &component_errors,
                component_count,
                vertex_error,
                &mut component_nexterror,
            );
        }
    }

    // at this point, component_nexterror might be stale: component it references may have been removed through a series of edge collapses
    let mut component_nextstale = true;

    // we're done with the regular simplification but we're still short of the target; try pruning more aggressively towards error_limit
    while options.contains(SimplificationOptions::SimplifyPrune)
        && result_count > target_index_count
        && component_nexterror <= error_limit
    {
        let component_cutoff = error_limit.min(component_nexterror * 1.5);

        // track maximum error in eligible components as we are increasing resulting error
        let mut component_maxerror = 0.0;
        for ce in component_errors.iter().copied().take(component_count) {
            if ce > component_maxerror && ce <= component_cutoff {
                component_maxerror = ce;
            }
        }

        let new_count = prune_components(
            &mut result[0..result_count],
            &components,
            &component_errors,
            component_count,
            component_cutoff,
            &mut component_nexterror,
        );
        if new_count == result_count && !component_nextstale {
            break;
        }

        component_nextstale = false; // prune_components guarantees next error is up to date
        result_count = new_count;
        result_error_max = result_error_max.max(component_maxerror);
        vertex_error = vertex_error.max(component_maxerror);
    }

    // if solve is requested, output the data needed to update the input vertices
    if let Some(update) = update {
        let mut vertex_update = collapse_locked; // reuse as scratch space
        vertex_update.fill(false);

        // limit quadric solve to vertices that are still used in the result
        for v in &result[0..result_count] {
            let v = *v as usize;

            // mark the vertex for finalize_vertices and root vertex for solve_*
            vertex_update[remap[v] as usize] = true;
            vertex_update[v] = true;
        }

        // edge adjacency may be stale as we haven't updated it after last series of edge collapses
        update_edge_adjacency(&mut adjacency, &result[0..result_count], vertex_count, Some(&remap));

        solve_positions(
            &mut vertex_positions,
            &vertex_quadrics,
            volume_gradients.as_deref(),
            &attribute_quadrics,
            &attribute_gradients,
            &remap,
            &wedge,
            &adjacency,
            &vertex_kind,
            &vertex_update,
        );

        if ATTR_COUNT > 0 {
            solve_attributes(
                &vertex_positions,
                &mut vertex_attributes,
                &attribute_quadrics,
                &attribute_gradients,
                &remap,
                &wedge,
                &vertex_kind,
                &vertex_update,
            );
        }

        *update = VertexUpdate {
            vertex_positions,
            vertex_attributes,
            sparse_remap: sparse_remap.map(|remap| remap.to_vec()),
            vertex_scale,
            vertex_offset,
            vertex_kind,
            vertex_update,
        };
    }

    // convert resulting indices back into the dense space of the larger mesh
    if let Some(remap) = sparse_remap {
        for result in result {
            *result = remap[*result as usize];
        }
    }

    // result_error is quadratic; we need to remap it back to linear
    if let Some(result_error) = result_error {
        *result_error = result_error_max.sqrt() * error_scale;
    }

    result_count
}

/// Reduces the number of triangles in the mesh, sacrificing mesh appearance for simplification performance.
///
/// The algorithm doesn't preserve mesh topology but can stop short of the target goal based on target error.
///
/// Returns the number of indices after simplification, with destination containing new index data
/// The resulting index buffer references vertices from the original vertex buffer.
/// If the original vertex data isn't needed, creating a compact vertex buffer using [optimize_vertex_fetch](crate::vertex::fetch::optimize_vertex_fetch) is recommended.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the target index buffer, worst case is `indices.len()` elements (**not** `target_index_count`)!
/// * `vertex_lock`: when `Some`, it should have a value for each vertex; vertices that can't be moved should set [`SimplificationVertexFlags::SimplifyVertexLock`] consistently for all indices with the same position
/// * `target_error`: represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation; value range [0..1]
/// * `result_error`: can be None; when it's not None, it will contain the resulting (relative) error after simplification
pub fn simplify_sloppy<P>(
    destination: &mut [u32],
    indices: &[u32],
    positions: &P,
    vertex_lock: Option<&[SimplificationVertexFlags]>,
    target_index_count: usize,
    target_error: f32,
    result_error: Option<&mut f32>,
) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    assert!(indices.len().is_multiple_of(3));
    assert!(target_index_count <= indices.len());
    assert!(target_error >= 0.0);

    let vertex_count = positions.vertex_count();

    // we expect to get ~2 triangles/vertex in the output
    let target_cell_count = target_index_count / 6;

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(&mut vertex_positions, positions, None, None);

    // find the optimal grid size using guided binary search
    #[cfg(feature = "trace")]
    {
        println!("source: {} vertices, {} triangles", vertex_count, indices.len() / 3,);
        println!(
            "target: {target_cell_count} cells, {} triangles",
            target_index_count / 3,
        );
    }

    let mut vertex_ids = vec![VertexId::default(); vertex_count];

    const INTERPOLATION_PASSES: i32 = 5;

    // invariant: # of triangles in min_grid <= target_count
    let mut min_grid = (1.0 / target_error.clamp(1e-3, 1.0)) as i32;
    let mut max_grid: i32 = 1025;
    let mut min_triangles = 0;
    let mut max_triangles = indices.len() / 3;

    // when we're error-limited, we compute the triangle count for the min. size; this accelerates convergence and provides the correct answer when we can't use a larger grid
    if min_grid > 1 || vertex_lock.is_some() {
        compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, min_grid);
        min_triangles = count_triangles(&vertex_ids, indices);
    }

    // instead of starting in the middle, let's guess as to what the answer might be! triangle count usually grows as a square of grid size...
    let mut next_grid_size = ((target_cell_count as f32).sqrt() + 0.5) as i32;

    for pass in 0..10 + INTERPOLATION_PASSES {
        if min_triangles >= target_index_count / 3 || max_grid - min_grid <= 1 {
            break;
        }

        // we clamp the prediction of the grid size to make sure that the search converges
        let mut grid_size = next_grid_size;
        grid_size = if grid_size <= min_grid {
            min_grid + 1
        } else if grid_size >= max_grid {
            max_grid - 1
        } else {
            grid_size
        };

        compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, grid_size);
        let triangles = count_triangles(&vertex_ids, indices);

        #[cfg(feature = "trace")]
        println!(
            "pass {pass} ({}): grid size {grid_size}, triangles {triangles}, {}",
            match pass {
                0 => "guess",
                1..=INTERPOLATION_PASSES => "lerp",
                _ => "binary",
            },
            if triangles <= target_index_count / 3 {
                "under"
            } else {
                "over"
            }
        );

        let tip = interpolate(
            (target_index_count / 3) as f32,
            min_grid as f32,
            min_triangles as f32,
            grid_size as f32,
            triangles as f32,
            max_grid as f32,
            max_triangles as f32,
        );

        if triangles <= target_index_count / 3 {
            min_grid = grid_size;
            min_triangles = triangles;
        } else {
            max_grid = grid_size;
            max_triangles = triangles;
        }

        // we start by using interpolation search - it usually converges faster
        // however, interpolation search has a worst case of O(N) so we switch to binary search after a few iterations which converges in O(logN)
        next_grid_size = if pass < INTERPOLATION_PASSES {
            (tip + 0.5) as i32
        } else {
            (min_grid + max_grid) / 2
        };
    }

    if min_triangles == 0 {
        if let Some(result_error) = result_error {
            *result_error = 1.0;
        }

        return 0;
    }

    // build vertex->cell association by mapping all vertices with the same quantized position to the same cell
    let mut table = HashMap::with_capacity_and_hasher(vertex_count, BuildNoopHasher::default());

    let mut vertex_cells = vec![0; vertex_count];

    compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, min_grid);
    let cell_count = fill_vertex_cells(&mut table, &mut vertex_cells, &vertex_ids);

    // build a quadric for each target cell
    let mut cell_quadrics = vec![Quadric::default(); cell_count];

    fill_cell_quadrics(&mut cell_quadrics, indices, &vertex_positions, &vertex_cells);

    // for each target cell, find the vertex with the minimal error
    let mut cell_remap = vec![INVALID_INDEX; cell_count];
    let mut cell_errors = vec![0.0; cell_count];

    fill_cell_remap(
        &mut cell_remap,
        &mut cell_errors,
        &vertex_cells,
        &cell_quadrics,
        &vertex_positions,
    );

    // compute error
    let result_error_max = cell_errors.iter().copied().fold(0.0, f32::max);

    // vertex collapses often result in duplicate triangles; we need a table to filter them out
    let mut tritable = HashMap::with_capacity_and_hasher(min_triangles, BuildNoopHasher::default());

    let write = filter_triangles(destination, &mut tritable, indices, &vertex_cells, &cell_remap);

    #[cfg(feature = "trace")]
    println!(
        "result: grid size {min_grid}, {cell_count} cells, {} triangles ({min_triangles} unfiltered), error {:e}",
        write / 3,
        result_error_max.sqrt()
    );

    if let Some(result_error) = result_error {
        *result_error = result_error_max.sqrt();
    }

    write
}

/// Reduces the number of triangles in the mesh by removing small isolated parts of the mesh.
///
/// Returns the number of indices after simplification, with destination containing new index data.
/// The resulting index buffer references vertices from the original vertex buffer.
/// If the original vertex data isn't needed, creating a compact vertex buffer using [optimize_vertex_fetch](crate::vertex::fetch::optimize_vertex_fetch) is recommended.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the target index buffer, worst case is `indices.len()` elements
/// * `target_error`: represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation; value range [0..1]
pub fn simplify_prune<P>(destination: &mut [u32], indices: &[u32], positions: &P, target_error: f32) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    assert!(indices.len().is_multiple_of(3));
    assert!(target_error >= 0.0);

    let vertex_count = positions.vertex_count();

    let result = &mut destination[..indices.len()];
    result.copy_from_slice(indices);

    // build position remap that maps each vertex to the one with identical position
    let mut remap = vec![0u32; vertex_count];
    build_position_remap(&mut remap, None, positions, vertex_count, None);

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(&mut vertex_positions, positions, None, None);

    let mut components = vec![0u32; vertex_count];
    let component_count = build_components(&mut components, vertex_count, indices, &remap);

    let mut component_errors = vec![0f32; component_count * 4]; // overallocate for temporary use inside measure_components
    measure_components(&mut component_errors, component_count, &components, &vertex_positions);

    let mut component_nexterror = 0.0;
    prune_components(
        result,
        &components,
        &component_errors,
        component_count,
        target_error * target_error,
        &mut component_nexterror,
    )
}

/// Reduces the number of points in the cloud to reach the given target.
///
/// Returns the number of points after simplification, with destination containing new index data.
/// The resulting index buffer references vertices from the original vertex buffer.
/// If the original vertex data isn't needed, creating a compact vertex buffer using [optimize_vertex_fetch](crate::vertex::fetch::optimize_vertex_fetch) is recommended.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the target index buffer (`target_vertex_count` elements)
/// * `colors`: can be `None`; when it's not `None`, it should have a value for each vertex
/// * `color_weight`: determines relative priority of color wrt position; 1.0 is a safe default
pub fn simplify_points<P>(
    destination: &mut [u32],
    positions: &P,
    colors: Option<&dyn VertexAttribSource<[f32; 3]>>,
    target_vertex_count: usize,
    color_weight: f32,
) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let vertex_count = positions.vertex_count();

    assert!(target_vertex_count <= vertex_count);
    assert!(colors.is_none_or(|colors| colors.vertex_count() == vertex_count));

    let target_cell_count = target_vertex_count;

    if target_cell_count == 0 {
        return 0;
    }

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(&mut vertex_positions, positions, None, None);

    // find the optimal grid size using guided binary search
    #[cfg(feature = "trace")]
    {
        println!("source: {} vertices", vertex_count);
        println!("target: {target_cell_count} cells");
    }

    let mut vertex_ids = vec![VertexId::default(); vertex_count];

    let mut table = HashMap::with_capacity_and_hasher(vertex_count, BuildNoopHasher::default());

    const INTERPOLATION_PASSES: i32 = 5;

    // invariant: # of vertices in min_grid <= target_count
    let mut min_grid: i32 = 0;
    let mut max_grid: i32 = 1025;
    let mut min_vertices = 0;
    let mut max_vertices = vertex_count;

    // instead of starting in the middle, let's guess as to what the answer might be! surface point count usually grows as a square of grid size...
    let mut next_grid_size = ((target_cell_count as f32).sqrt() + 0.5) as i32;

    for pass in 0..10 + INTERPOLATION_PASSES {
        assert!(min_vertices < target_vertex_count);
        assert!(max_grid - min_grid > 1);

        // we clamp the prediction of the grid size to make sure that the search converges
        let mut grid_size = next_grid_size;
        grid_size = if grid_size <= min_grid {
            min_grid + 1
        } else if grid_size >= max_grid {
            max_grid - 1
        } else {
            grid_size
        };

        compute_vertex_ids(&mut vertex_ids, &vertex_positions, None, grid_size);
        let vertices = count_vertex_cells(&mut table, &vertex_ids);

        #[cfg(feature = "trace")]
        println!(
            "pass {pass} ({}): grid size {grid_size}, triangles {vertices}, {}",
            match pass {
                0 => "guess",
                1..=INTERPOLATION_PASSES => "lerp",
                _ => "binary",
            },
            if vertices <= target_vertex_count / 3 {
                "under"
            } else {
                "over"
            }
        );

        let tip = interpolate(
            target_vertex_count as f32,
            min_grid as f32,
            min_vertices as f32,
            grid_size as f32,
            vertices as f32,
            max_grid as f32,
            max_vertices as f32,
        );

        if vertices <= target_vertex_count {
            min_grid = grid_size;
            min_vertices = vertices;
        } else {
            max_grid = grid_size;
            max_vertices = vertices;
        }

        if vertices == target_vertex_count || max_grid - min_grid <= 1 {
            break;
        }

        // we start by using interpolation search - it usually converges faster
        // however, interpolation search has a worst case of O(N) so we switch to binary search after a few iterations which converges in O(logN)
        next_grid_size = if pass < INTERPOLATION_PASSES {
            (tip + 0.5) as i32
        } else {
            (min_grid + max_grid) / 2
        };
    }

    if min_vertices == 0 {
        return 0;
    }

    // build vertex->cell association by mapping all vertices with the same quantized position to the same cell
    let mut vertex_cells = vec![0; vertex_count];

    compute_vertex_ids(&mut vertex_ids, &vertex_positions, None, min_grid);
    table.clear();
    let cell_count = fill_vertex_cells(&mut table, &mut vertex_cells, &vertex_ids);

    // accumulate points into a reservoir for each target cell
    let mut cell_reservoirs = vec![Reservoir::default(); cell_count];

    fill_cell_reservoirs(&mut cell_reservoirs, &vertex_positions, colors, &vertex_cells);

    // for each target cell, find the vertex with the minimal error
    let mut cell_remap = vec![INVALID_INDEX; cell_count];
    let mut cell_errors = vec![0.0; cell_count];

    // we scale the color weight to bring it to the same scale as position so that error addition makes sense
    let color_weight_scaled = color_weight
        * if min_grid == 1 {
            1.0
        } else {
            1.0 / (min_grid - 1) as f32
        };

    fill_cell_remap2(
        &mut cell_remap,
        &mut cell_errors,
        &vertex_cells,
        &cell_reservoirs,
        &vertex_positions,
        colors,
        color_weight_scaled * color_weight_scaled,
    );

    // copy results to the output
    assert!(cell_count <= target_vertex_count);
    destination[0..cell_count].copy_from_slice(&cell_remap);

    #[cfg(feature = "trace")]
    {
        // compute error
        let mut result_error = 0.0f32;

        for cell_error in &cell_errors {
            result_error = result_error.max(*cell_error);
        }

        println!("result: {} cells, {} error", cell_errors.len(), result_error.sqrt());
    }

    cell_count
}

/// Returns the error scaling factor used by the simplifier to convert between absolute and relative extents
///
/// Absolute error must be **divided** by the scaling factor before passing it to [simplify] as `target_error`.
/// Relative error returned by [simplify] via `result_error` must be **multiplied** by the scaling factor to get absolute error.
pub fn simplify_scale<P>(positions: &P) -> f32
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let (_minv, extent) = calc_pos_extents((0..positions.vertex_count()).map(|i| positions.at(i)));

    extent
}

#[cfg(test)]
mod test {
    use super::*;

    use crate::vertex::{from_cells, from_slice};

    use std::cell::Cell;

    #[test]
    fn test_position_remap_negative_zero() {
        let vb = [
            [0.0, 1.0, 0.0],
            [-0.0, 1.0, 0.0],
            [0.0, -1.0, -0.0],
            [0.0, -1.0, 0.0],
        ];

        let mut remap = [0u32; 4];
        let mut wedge = [0u32; 4];
        build_position_remap(&mut remap, Some(&mut wedge), &vb, vb.len(), None);

        assert_eq!(remap, [0, 0, 2, 2]);
        assert_eq!(wedge, [1, 0, 3, 2]);
    }

    fn vb_from_slice(slice: &[f32]) -> &[[f32; 3]] {
        slice.as_chunks().0
    }

    fn vl_from_slice(slice: &[bool]) -> Vec<SimplificationVertexFlags> {
        slice
            .iter()
            .map(|locked| SimplificationVertexFlags::from_bits_truncate(*locked as u8))
            .collect()
    }

    fn vba_from_slice(slice: &[f32]) -> Vec<([f32; 3], f32)> {
        slice.chunks_exact(4).map(|v| ([v[0], v[1], v[2]], v[3])).collect()
    }

    #[test]
    fn test_simplify() {
        // 0
        // 1 2
        // 3 4 5
        #[rustfmt::skip]
        let ib = [
            0, 2, 1,
            1, 2, 3,
            3, 2, 4,
            2, 5, 4,
        ];

        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 4.0, 0.0,
            0.0, 1.0, 0.0,
            2.0, 2.0, 0.0,
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            4.0, 0.0, 0.0,
        ]);

        let expected = [0, 5, 3];

        let mut error = 1.0;
        let mut dst = vec![0; ib.len()];
        assert_eq!(
            simplify(
                &mut dst,
                &ib,
                &vb,
                3,
                1e-2,
                SimplificationOptions::empty(),
                Some(&mut error)
            ),
            3
        );
        assert!(error < 1e-4);
        assert_eq!(&dst[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_stuck() {
        let mut dst = vec![0; 16];

        // tetrahedron can't be simplified due to collapse error restrictions
        let vb1 = vb_from_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let ib1 = [0, 1, 2, 0, 2, 3, 0, 3, 1, 2, 1, 3];

        assert_eq!(
            simplify(&mut dst, &ib1, &vb1, 6, 0.001, SimplificationOptions::empty(), None),
            12
        );

        // 5-vertex strip can't be simplified due to topology restriction since middle triangle has flipped winding
        let vb2 = vb_from_slice(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.5, 1.0, 0.0, 1.5, 1.0, 0.0,
        ]);
        let ib2 = [0, 1, 3, 3, 1, 4, 1, 2, 4]; // ok
        let ib3 = [0, 1, 3, 1, 3, 4, 1, 2, 4]; // flipped

        assert_eq!(
            simplify(&mut dst, &ib2, &vb2, 6, 0.001, SimplificationOptions::empty(), None),
            6
        );
        assert_eq!(
            simplify(&mut dst, &ib3, &vb2, 6, 0.001, SimplificationOptions::empty(), None),
            9
        );

        // 4-vertex quad with a locked corner can't be simplified due to border error-induced restriction
        let vb4 = vb_from_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
        let ib4 = [0, 1, 3, 0, 3, 2];

        assert_eq!(
            simplify(&mut dst, &ib4, &vb4, 3, 0.001, SimplificationOptions::empty(), None),
            6
        );

        // 4-vertex quad with a locked corner can't be simplified due to border error-induced restriction
        let vb5 = vb_from_slice(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ]);
        let ib5 = [0, 1, 4, 0, 3, 2];

        assert_eq!(
            simplify(&mut dst, &ib5, &vb5, 3, 0.001, SimplificationOptions::empty(), None),
            6
        );
    }

    #[test]
    fn test_simplify_sloppy_stuck() {
        let mut dst = vec![0; 16];

        let vb = vb_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ib = [0, 1, 2, 0, 1, 2];

        // simplifying down to 0 triangles results in 0 immediately
        assert_eq!(simplify_sloppy(&mut dst, &ib[0..3], &vb, None, 0, 0.0, None), 0);

        // simplifying down to 2 triangles given that all triangles are degenerate results in 0 as well
        assert_eq!(simplify_sloppy(&mut dst, &ib, &vb, None, 6, 0.0, None), 0);
    }

    #[test]
    fn test_simplify_sloppy_locks() {
        // 0
        // 1 2
        // 3 4 5
        #[rustfmt::skip]
        let ib = [
            0, 2, 1,
            1, 2, 3,
            3, 2, 4,
            2, 5, 4,
        ];

        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 4.0, 0.0,
            0.0, 1.0, 0.0,
            2.0, 2.0, 0.0,
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            4.0, 0.0, 0.0,
        ]);

        // lock spine
        let locks = vl_from_slice(&[true, false, true, false, false, true]);

        #[rustfmt::skip]
        let expected = [
            0, 2, 1,
            1, 2, 5,
        ];

        let mut dst = vec![0; ib.len()];

        let mut error = f32::MAX;
        assert_eq!(
            simplify_sloppy(&mut dst, &ib, &vb, Some(&locks), 3, 1.0, Some(&mut error)),
            6
        );
        assert_eq!(error, 0.0);
        assert_eq!(&dst[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_points_stuck() {
        let mut dst = vec![0; 16];

        let vb = vb_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        // simplifying down to 0 points results in 0 immediately
        assert_eq!(simplify_points(&mut dst, &vb, None, 0, 0.0), 0);
    }

    #[test]
    fn test_simplify_points_colors() {
        // the middle point is closest to the average position, but the last one is closest to the average color
        let vb = vb_from_slice(&[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let colors = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.0, 0.0]];

        let mut dst = [0; 1];

        assert_eq!(simplify_points(&mut dst, &vb, None, 1, 100.0), 1);
        assert_eq!(dst, [1]);

        assert_eq!(simplify_points(&mut dst, &vb, Some(&colors), 1, 100.0), 1);
        assert_eq!(dst, [2]);
    }

    #[test]
    fn test_simplify_points_color_weight() {
        // first three points end up in the same cell; the color of the middle one is the furthest from the average, but
        // the weight is scaled by the cell size
        let vb = vb_from_slice(&[0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let colors = [
            [0.0, 0.0, 0.0],
            [0.15, 0.0, 0.0],
            [0.075, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ];

        let mut dst = [0; 2];

        assert_eq!(simplify_points(&mut dst, &vb, Some(&colors), 2, 1.0), 2);
        assert_eq!(dst, [1, 3]);
    }

    // performs collapses (v0, v1, error) between disconnected manifold vertices
    fn perform_test_collapses(
        collapses: &[(u32, u32, f32)],
        collapse_count: usize,
        triangle_collapse_goal: usize,
        mut result_error: f32,
    ) -> usize {
        const VERTEX_COUNT: usize = 9;

        let collapses: Vec<_> = collapses
            .iter()
            .map(|(v0, v1, error)| {
                let mut u = CollapseUnion::default();
                u.set_error(*error);
                Collapse { v0: *v0, v1: *v1, u }
            })
            .collect();
        let collapse_order: Vec<_> = (0..collapses.len() as u32).collect();
        let identity: Vec<_> = (0..VERTEX_COUNT as u32).collect();
        let adjacency = EdgeAdjacency {
            offsets: vec![0; VERTEX_COUNT + 1],
            data: Vec::new(),
        };

        perform_edge_collapses::<0>(
            &mut identity.clone(),
            &mut [false; VERTEX_COUNT],
            &collapses,
            collapse_count,
            &collapse_order,
            &identity,
            &identity,
            &[VertexKind::Manifold; VERTEX_COUNT],
            &[INVALID_INDEX; VERTEX_COUNT],
            &[INVALID_INDEX; VERTEX_COUNT],
            &[Vector3::default(); VERTEX_COUNT],
            &adjacency,
            triangle_collapse_goal,
            f32::MAX,
            &mut result_error,
        )
    }

    #[test]
    fn test_perform_edge_collapses_goal_bound() {
        // the second collapse has a higher error, but there aren't enough collapses in this pass to establish an error goal
        // entries after `collapse_count` are left over from a previous pass and must be ignored
        let collapses = [
            (0, 1, 1.0),
            (2, 3, 2.0),
            (0, 1, 0.0),
            (0, 1, 0.0),
            (0, 1, 0.0),
        ];

        assert_eq!(perform_test_collapses(&collapses, 2, 8, 0.0), 2);
    }

    #[test]
    fn test_perform_edge_collapses_error_goal() {
        // 0->2, 0->3 and 0->4 are skipped as 0 is already moved; the last two collapses exceed the error goal based on the first ones
        let collapses = [
            (0, 1, 1.0),
            (0, 2, 1.0),
            (0, 3, 1.0),
            (0, 4, 1.0),
            (5, 6, 2.0),
            (7, 8, 2.0),
        ];

        assert_eq!(perform_test_collapses(&collapses, collapses.len(), 6, 0.0), 1);

        // the pass shouldn't be terminated early if these collapses don't increase the resulting error
        assert_eq!(perform_test_collapses(&collapses, collapses.len(), 6, 2.0), 3);
    }

    #[test]
    fn test_simplify_flip() {
        // this mesh has been constructed by taking a tessellated irregular grid with a square cutout
        // and progressively collapsing edges until the only ones left violate border or flip constraints.
        // there is only one valid non-flip collapse, so we validate that we take it; when flips are allowed,
        // the wrong collapse is picked instead.
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            1.000000, 1.000000, -1.000000,
            1.000000, 1.000000, 1.000000,
            1.000000, -1.000000, 1.000000,
            1.000000, -0.200000, -0.200000,
            1.000000, 0.200000, -0.200000,
            1.000000, -0.200000, 0.200000,
            1.000000, 0.200000, 0.200000,
            1.000000, 0.500000, -0.500000,
            1.000000, -1.000000, 0.000000,
        ]);

        // the collapse we expect is 7 -> 0
        #[rustfmt::skip]
        let ib = [
            7, 4, 3,
            1, 2, 5,
            7, 1, 6,
            7, 8, 0, // gets removed
            7, 6, 4,
            8, 5, 2,
            8, 7, 3,
            8, 3, 5,
            5, 6, 1,
            7, 0, 1, // gets removed
        ];

        #[rustfmt::skip]
        let expected = [
            0, 4, 3,
            1, 2, 5,
            0, 1, 6,
            0, 6, 4,
            8, 5, 2,
            8, 0, 3,
            8, 3, 5,
            5, 6, 1,
        ];

        let mut dst = vec![0; ib.len()];

        assert_eq!(
            simplify(&mut dst, &ib, &vb, 3, 1e-3, SimplificationOptions::empty(), None),
            expected.len()
        );
        assert_eq!(&dst[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_scale() {
        let vb = vb_from_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);

        assert_eq!(simplify_scale(&vb), 3.0);
    }

    #[test]
    fn test_simplify_degenerate() {
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.000000, 0.000000, 0.000000,
            0.000000, 1.000000, 0.000000,
            0.000000, 2.000000, 0.000000,
            1.000000, 0.000000, 0.000000,
            2.000000, 0.000000, 0.000000,
            1.000000, 1.000000, 0.000000,
        ]);

        // 0 1 2
        // 3 5
        // 4

        #[rustfmt::skip]
        let ib = [
            0, 1, 3,
            3, 1, 5,
            1, 2, 5,
            3, 5, 4,
            1, 0, 1, // these two degenerate triangles create a fake reverse edge
            0, 3, 0, // which breaks border classification
        ];

        #[rustfmt::skip]
        let expected = [
            0, 1, 4,
		    4, 1, 2,
        ];

        let mut dst = vec![0; ib.len()];

        assert_eq!(
            simplify(&mut dst, &ib, &vb, 3, 1e-3, SimplificationOptions::empty(), None),
            expected.len()
        );
        assert_eq!(&dst[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_lock_border() {
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.000000, 0.000000, 0.000000,
            0.000000, 1.000000, 0.000000,
            0.000000, 2.000000, 0.000000,
            1.000000, 0.000000, 0.000000,
            1.000000, 1.000000, 0.000000,
            1.000000, 2.000000, 0.000000,
            2.000000, 0.000000, 0.000000,
            2.000000, 1.000000, 0.000000,
            2.000000, 2.000000, 0.000000,
        ]);

        // 0 1 2
        // 3 4 5
        // 6 7 8

        #[rustfmt::skip]
        let ib = [
            0, 1, 3,
            3, 1, 4,
            1, 2, 4,
            4, 2, 5,
            3, 4, 6,
            6, 4, 7,
            4, 5, 7,
            7, 5, 8,
        ];

        #[rustfmt::skip]
        let expected = [
            0, 1, 3,
            1, 2, 3,
            3, 2, 5,
            6, 3, 7,
            3, 5, 7,
            7, 5, 8,
        ];

        let mut dst = vec![0; ib.len()];

        assert_eq!(
            simplify(
                &mut dst,
                &ib,
                &vb,
                3,
                1e-3,
                SimplificationOptions::SimplifyLockBorder,
                None
            ),
            expected.len()
        );
        assert_eq!(&dst[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_attr() {
        let mut vb = [[[0f32; 3]; 2]; 8 * 3];

        for y in 0..8 {
            // first four rows are a blue gradient, next four rows are a yellow gradient
            let r = if y < 4 { 0.8 + y as f32 * 0.05 } else { 0.0 };
            let g = if y < 4 { 0.8 + y as f32 * 0.05 } else { 0.0 };
            let b = if y < 4 { 0.0 } else { 0.8 + (7 - y) as f32 * 0.05 };

            for x in 0..3 {
                let v = &mut vb[y * 3 + x];
                v[0][0] = x as f32;
                v[0][1] = y as f32;
                v[0][2] = 0.03 * x as f32 + 0.03 * (y % 2) as f32 + (x == 2 && y == 7) as u32 as f32 * 0.03;
                v[1][0] = r;
                v[1][1] = g;
                v[1][2] = b;
            }
        }

        let mut ib = [[0u32; 6]; 7 * 2];

        for y in 0..7 {
            for x in 0..2 {
                ib[y * 2 + x][0] = ((y + 0) * 3 + (x + 0)) as u32;
                ib[y * 2 + x][1] = ((y + 0) * 3 + (x + 1)) as u32;
                ib[y * 2 + x][2] = ((y + 1) * 3 + (x + 0)) as u32;
                ib[y * 2 + x][3] = ((y + 1) * 3 + (x + 0)) as u32;
                ib[y * 2 + x][4] = ((y + 0) * 3 + (x + 1)) as u32;
                ib[y * 2 + x][5] = ((y + 1) * 3 + (x + 1)) as u32;
            }
        }

        let ib = ib.iter().flatten().copied().collect::<Vec<_>>();

        let attr_weights = [0.5, 0.5, 0.5];

        // *0  1   *2
        //  3  4    5
        //  6  7    8
        // *9  10 *11
        // *12 13 *14
        //  15 16  17
        //  18 19  20
        // *21 22 *23
        let expected = [
            [0, 2, 11, 0, 11, 9],
            [9, 11, 12, 12, 11, 14],
            [12, 14, 23, 12, 23, 21],
        ];

        let mut actual = vec![0u32; ib.len()];

        assert_eq!(
            simplify_with_attributes(
                &mut actual,
                &ib,
                &from_slice(&vb, |v| v[0]),
                &from_slice(&vb, |v| v[1]),
                &attr_weights,
                None,
                6 * 3,
                1e-2,
                SimplificationOptions::empty(),
                None
            ),
            18
        );
        assert!(actual.iter().zip(expected.iter().flatten()).all(|(a, b)| a == b));
    }

    #[test]
    fn test_simplify_lock_flags() {
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 2.0, 0.0,
            1.0, 0.0, 0.0,
            1.0, 1.0, 0.0,
            1.0, 2.0, 0.0,
            2.0, 0.0, 0.0,
            2.0, 1.0, 0.0,
            2.0, 2.0, 0.0,
        ]);

        #[rustfmt::skip]
        let lock = [
            true, true, true,
            true, false, true,
            true, true, true,
        ];

        // 0 1 2
        // 3 4 5
        // 6 7 8

        #[rustfmt::skip]
        let ib = [
            0, 1, 3,
            3, 1, 4,
            1, 2, 4,
            4, 2, 5,
            3, 4, 6,
            6, 4, 7,
            4, 5, 7,
            7, 5, 8,
        ];

        #[rustfmt::skip]
        let expected = [
            0, 1, 3,
            1, 2, 3,
            3, 2, 5,
            6, 3, 7,
            3, 5, 7,
            7, 5, 8,
        ];

        let mut actual = vec![0u32; ib.len()];

        assert_eq!(
            simplify_with_attributes(
                &mut actual,
                &ib,
                &vb,
                &from_fn(vb.len(), |_| []),
                &[],
                Some(&vl_from_slice(&lock)),
                3,
                1e-3,
                SimplificationOptions::empty(),
                None
            ),
            18
        );
        assert_eq!(&actual[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_lock_flags_seam() {
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 2.0, 0.0,
            1.0, 0.0, 0.0,
            1.0, 1.0, 0.0,
            1.0, 1.0, 0.0,
            1.0, 2.0, 0.0,
            2.0, 0.0, 0.0,
            2.0, 1.0, 0.0,
            2.0, 1.0, 0.0,
            2.0, 2.0, 0.0,
        ]);

        #[rustfmt::skip]
        let lock0 = [
            true, false, false, true,
            false, false, false, false,
            true, false, false, true,
        ];

        #[rustfmt::skip]
        let lock1 = [
            true, false, false, true,
            true, false, false, true,
            true, false, false, true,
        ];

        #[rustfmt::skip]
        let lock2 = [
            true, false, true, true,
            true, false, true, true,
            true, false, true, true,
        ];

        #[rustfmt::skip]
        let lock3 = [
            true, true, false, true,
            true, true, false, true,
            true, true, false, true,
        ];

        // 0 1-2 3
        // 4 5-6 7
        // 8 9-10 11

        #[rustfmt::skip]
        let ib = [
            0, 1, 4,
            4, 1, 5,
            4, 5, 8,
            8, 5, 9,
            2, 3, 6,
            6, 3, 7,
            6, 7, 10,
            10, 7, 11,
        ];

        let mut res = vec![0u32; 24];

        // with no locks, we should be able to collapse the entire mesh (vertices 1-2 and 9-10 are locked but others can move towards them)
        assert_eq!(
            simplify_with_attributes(
                &mut res,
                &ib,
                &vb,
                &from_fn(vb.len(), |_| []),
                &[],
                None,
                0,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            0
        );

        // with corners locked, we should get two quads
        assert_eq!(
            simplify_with_attributes(
                &mut res,
                &ib,
                &vb,
                &from_fn(vb.len(), |_| []),
                &[],
                Some(&vl_from_slice(&lock0)),
                0,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            12
        );

        // with both sides locked, we can only collapse the seam spine
        assert_eq!(
            simplify_with_attributes(
                &mut res,
                &ib,
                &vb,
                &from_fn(vb.len(), |_| []),
                &[],
                Some(&vl_from_slice(&lock1)),
                0,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            18
        );

        // with seam spine locked, we can collapse nothing; note that we intentionally test two different lock configurations
        // they each lock only one side of the seam spine, which should be equivalent
        assert_eq!(
            simplify_with_attributes(
                &mut res,
                &ib,
                &vb,
                &from_fn(vb.len(), |_| []),
                &[],
                Some(&vl_from_slice(&lock2)),
                0,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            24
        );
        assert_eq!(
            simplify_with_attributes(
                &mut res,
                &ib,
                &vb,
                &from_fn(vb.len(), |_| []),
                &[],
                Some(&vl_from_slice(&lock3)),
                0,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            24
        );
    }

    #[test]
    fn test_simplify_sparse() {
        #[rustfmt::skip]
        let vb = vba_from_slice(&[
            0.0, 0.0, 100.0, 100.0,
            0.0, 1.0, 0.0, 0.5,
            0.0, 2.0, 100.0, 100.0,
            1.0, 0.0, 0.1, 0.5,
            1.0, 1.0, 0.1, 0.5,
            1.0, 2.0, 0.1, 0.0,
            2.0, 0.0, 100.0, 100.0,
            2.0, 1.0, 0.0, 0.5,
            2.0, 2.0, 100.0, 100.0,
        ]);

        let aw = [0.5];

        #[rustfmt::skip]
        let lock = [
            true, true, true,
            true, false, true,
            true, true, true,
        ];

        //   1
        // 3 4 5
        //   7

        #[rustfmt::skip]
        let ib = [
            3, 1, 4,
            1, 5, 4,
            3, 4, 7,
            4, 5, 7,
        ];

        // vertices 3-4-5 are slightly elevated along Z which guides the collapses when only using geometry
        #[rustfmt::skip]
        let expected = [
           	1, 5, 3,
	        3, 5, 7,
        ];

        let mut actual = vec![0u32; ib.len()];

        assert_eq!(
            simplify(
                &mut actual,
                &ib,
                &from_slice(&vb, |v| v.0),
                6,
                1e-3,
                SimplificationOptions::SimplifySparse,
                None
            ),
            6
        );
        assert_eq!(&actual[0..expected.len()], expected);

        // vertices 1-4-7 have a crease in the attribute value which guides the collapses the opposite way when weighing attributes sufficiently
        #[rustfmt::skip]
        let expecteda = [
            3, 1, 7,
            1, 5, 7,
        ];

        assert_eq!(
            simplify_with_attributes(
                &mut actual,
                &ib,
                &from_slice(&vb, |v| v.0),
                &from_slice(&vb, |v| [v.1]),
                &aw,
                Some(&vl_from_slice(&lock)),
                6,
                1e-1,
                SimplificationOptions::SimplifySparse,
                None
            ),
            6
        );
        assert_eq!(&actual[0..expecteda.len()], expecteda);
    }

    #[test]
    fn test_simplify_error_absolute() {
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 2.0, 0.0,
            1.0, 0.0, 0.0,
            1.0, 1.0, 1.0,
            1.0, 2.0, 0.0,
            2.0, 0.0, 0.0,
            2.0, 1.0, 0.0,
            2.0, 2.0, 0.0,
        ]);

        // 0 1 2
        // 3 4 5
        // 6 7 8

        #[rustfmt::skip]
        let ib = [
            0, 1, 3,
            3, 1, 4,
            1, 2, 4,
            4, 2, 5,
            3, 4, 6,
            6, 4, 7,
            4, 5, 7,
            7, 5, 8,
        ];

        let mut error = 0.0;
        let mut actual = vec![0u32; ib.len()];

        assert_eq!(
            simplify(
                &mut actual,
                &ib,
                &vb,
                18,
                2.0,
                SimplificationOptions::SimplifyLockBorder | SimplificationOptions::SimplifyErrorAbsolute,
                Some(&mut error)
            ),
            18
        );
        assert!((error - 0.85).abs() < 0.01);
    }

    #[test]
    fn test_simplify_seam() {
        #[rustfmt::skip]
        let vb = vba_from_slice(&[
            0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 1.0,
            0.0, 2.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 0.0,
            1.0, 1.0, 0.3, 0.0,
            1.0, 1.0, 0.3, 1.0,
            1.0, 2.0, 0.0, 1.0,
            2.0, 0.0, 0.0, 0.0,
            2.0, 1.0, 0.1, 0.0,
            2.0, 1.0, 0.1, 1.0,
            2.0, 2.0, 0.0, 1.0,
            3.0, 0.0, 0.0, 0.0,
            3.0, 1.0, 0.0, 0.0,
            3.0, 1.0, 0.0, 1.0,
            3.0, 2.0, 0.0, 1.0,
        ]);

        // 0   1-2   3
        // 4   5-6   7
        // 8   9-10 11
        // 12 13-14 15

        #[rustfmt::skip]
        let ib = [
            0, 1, 4,
            4, 1, 5,
            2, 3, 6,
            6, 3, 7,
            4, 5, 8,
            8, 5, 9,
            6, 7, 10,
            10, 7, 11,
            8, 9, 12,
            12, 9, 13,
            10, 11, 14,
            14, 11, 15,
        ];

        // note: vertices 1-2 and 13-14 are classified as locked, because they are on a seam & a border
        // 0   1-2   3
        //     5-6
        //     9-10
        // 12 13-14 15

        #[rustfmt::skip]
        let expected = [
            0, 1, 13,
            2, 3, 14,
            0, 13, 12,
            14, 3, 15,
        ];

        let mut error = 0.0;
        let mut actual = vec![0u32; ib.len()];

        assert_eq!(
            simplify(
                &mut actual,
                &ib,
                &from_slice(&vb, |v| v.0),
                12,
                1.0,
                SimplificationOptions::empty(),
                Some(&mut error)
            ),
            12
        );
        assert_eq!(&actual[0..expected.len()], expected);
        assert!((error - 0.1).abs() < 0.01); // note: the error is not zero because there is a difference in height between the seam vertices

        let aw = [1.0];
        assert_eq!(
            simplify_with_attributes(
                &mut actual,
                &ib,
                &from_slice(&vb, |v| v.0),
                &from_slice(&vb, |v| [v.1]),
                &aw,
                None,
                12,
                2.0,
                SimplificationOptions::empty(),
                Some(&mut error)
            ),
            12
        );
        assert_eq!(&actual[0..expected.len()], expected);
        assert!((error - 0.1).abs() < 0.01); // note: this is the same error as above because the attribute is constant on either side of the seam
    }

    #[test]
    fn test_simplify_seam_fake() {
        #[rustfmt::skip]
        let vb = vba_from_slice(&[
            0.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 2.0,
            0.0, 0.0, 0.0, 3.0,
        ]);

        #[rustfmt::skip]
        let ib = [
            0, 1, 2,
            2, 1, 3,
        ];

        let mut dest = ib;

        assert_eq!(
            simplify(
                &mut dest,
                &ib,
                &from_slice(&vb, |v| v.0),
                0,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            6
        );
    }

    #[test]
    fn test_simplify_seam_attr() {
        // xyz+attr
        #[rustfmt::skip]
        let vb = vba_from_slice(&[
            0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 2.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 1.0,
            1.0, 1.0, 0.0, 1.0,
            1.0, 1.0, 0.0, 1.0,
            1.0, 2.0, 0.0, 1.0,
            4.0, 0.0, 0.0, 2.0,
            4.0, 1.0, 0.0, 2.0,
            4.0, 1.0, 0.0, 2.0,
            4.0, 2.0, 0.0, 2.0,
        ]);

        // 0   1-2   3
        // 4   5-6   7
        // 8   9-10 11

        #[rustfmt::skip]
        let ib = [
            0, 1, 4,
            4, 1, 5,
            2, 3, 6,
            6, 3, 7,
            4, 5, 8,
            8, 5, 9,
            6, 7, 10,
            10, 7, 11,
        ];

        // note: vertices 1-2 and 9-10 are classified as locked, because they are on a seam & a border
        // 0   1-2   3
        // 4         7
        // 8   9-10 11
        #[rustfmt::skip]
        let expected = [
            0, 1, 4,
            2, 3, 7,
            4, 1, 8,
            8, 1, 9,
            2, 7, 10,
            10, 7, 11,
        ];

        let mut actual = ib;
        let mut error = 0.0;

        let aw = [1.0];
        assert_eq!(
            simplify_with_attributes(
                &mut actual,
                &ib,
                &from_slice(&vb, |v| v.0),
                &from_slice(&vb, |v| [v.1]),
                &aw,
                None,
                12,
                2.0,
                SimplificationOptions::SimplifyLockBorder,
                Some(&mut error)
            ),
            expected.len()
        );
        assert_eq!(actual[0..expected.len()], expected);
        assert!((error - 0.35).abs() < 0.01);
    }

    #[test]
    fn test_simplify_prune() {
        // 0
        // 1 2
        // 3 4 5
        // +
        // 6 7 8 (same position)
        #[rustfmt::skip]
        let mut ib = [
            3, 2, 4,
            0, 2, 1,
            1, 2, 3,
            2, 5, 4,
            6, 7, 8,
        ];

        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 4.0, 0.0,
            0.0, 1.0, 0.0,
            2.0, 2.0, 0.0,
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            4.0, 0.0, 0.0,
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
        ]);

        #[rustfmt::skip]
        let expected = [
            0,
            5,
            3,
        ];

        let mut dst = vec![0; ib.len()];

        let mut error = f32::MAX;
        assert_eq!(
            simplify(
                &mut dst,
                &ib,
                &vb,
                3,
                1e-2,
                SimplificationOptions::SimplifyPrune,
                Some(&mut error)
            ),
            expected.len()
        );
        assert!(error < 1e-4);
        assert_eq!(&dst[0..expected.len()], expected);

        // re-run prune with and without sparsity on a small subset to make sure the component code correctly handles sparse subsets
        ib[0..3].copy_from_slice(&dst[0..3]);
        assert_eq!(
            simplify(
                &mut dst,
                &ib[0..3],
                &vb,
                3,
                1e-2,
                SimplificationOptions::SimplifyPrune,
                Some(&mut error)
            ),
            expected.len()
        );
        ib[0..3].copy_from_slice(&dst[0..3]);
        assert_eq!(
            simplify(
                &mut dst,
                &ib[0..3],
                &vb,
                3,
                1e-2,
                SimplificationOptions::SimplifyPrune | SimplificationOptions::SimplifySparse,
                Some(&mut error)
            ),
            expected.len()
        );
        assert_eq!(&dst[0..expected.len()], expected);
    }

    #[test]
    fn test_simplify_prune_func() {
        #[rustfmt::skip]
        let ib = [
            0, 1, 2,
            3, 4, 5,
            6, 7, 8,
        ];

        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 2.0, 1.0,
            2.0, 0.0, 1.0,
            0.0, 0.0, 2.0,
            0.0, 4.0, 2.0,
            4.0, 0.0, 2.0,
        ]);

        let mut dst = [0u32; 9];

        assert_eq!(simplify_prune(&mut dst, &ib, &vb, 0.5), 3);
        assert_eq!(dst[..3], [6, 7, 8]);
    }

    const UPDATE_VB: [([f32; 3], f32); 5] = [
        ([0.0, 0.0, 0.0], 0.0),
        ([1.0, 1.0, 0.0], 0.0),
        ([2.0, 0.0, 0.0], 0.0),
        ([0.9, 0.2, 0.1], 0.2),
        ([1.1, 0.2, 0.1], 0.1),
    ];

    //     1
    //    3 4
    // 0       2
    #[rustfmt::skip]
    const UPDATE_IB: [u32; 15] = [
        0, 1, 3,
        3, 1, 4,
        4, 1, 2,
        0, 3, 2,
        3, 4, 2,
    ];

    #[test]
    fn test_simplify_update() {
        let mut vb = UPDATE_VB;
        let mut ib = UPDATE_IB;

        let cells = Cell::from_mut(&mut vb[..]).as_slice_of_cells();

        assert_eq!(
            simplify_with_update(
                &mut ib,
                &mut from_cells(cells, |v| v.0, |v, p| v.0 = p),
                &mut from_cells(cells, |v| [v.1], |v, [a]| v.1 = a),
                &[1.0],
                None,
                9,
                1.0,
                SimplificationOptions::empty(),
                None
            ),
            9
        );
        assert_eq!(ib[..9], [0, 1, 3, 3, 1, 2, 0, 3, 2]);

        // border vertices haven't moved but may have small floating point drift
        for v in &vb[..3] {
            assert!(v.1.abs() < 1e-6);
        }

        // center vertex got updated
        assert!((vb[3].0[0] - 0.88).abs() < 1e-2);
        assert!((vb[3].0[1] - 0.19).abs() < 1e-2);
        assert!((vb[3].0[2] - 0.11).abs() < 1e-2);
        assert!((vb[3].1 - 0.18).abs() < 1e-2);
    }

    #[test]
    fn test_simplify_update_locked() {
        for options in [
            SimplificationOptions::empty(),
            SimplificationOptions::SimplifySparse,
        ] {
            let mut vb = UPDATE_VB;
            let mut ib = UPDATE_IB;

            let cells = Cell::from_mut(&mut vb[..]).as_slice_of_cells();

            let mut vertex_lock = [SimplificationVertexFlags::empty(); 5];
            vertex_lock[3] = SimplificationVertexFlags::SimplifyVertexLock;

            assert_eq!(
                simplify_with_update(
                    &mut ib,
                    &mut from_cells(cells, |v| v.0, |v, p| v.0 = p),
                    &mut from_cells(cells, |v| [v.1], |v, [a]| v.1 = a),
                    &[1.0],
                    Some(&vertex_lock),
                    9,
                    1.0,
                    options,
                    None
                ),
                9
            );
            assert_eq!(ib[..9], [0, 1, 3, 3, 1, 2, 0, 3, 2]);

            for v in &vb[..3] {
                assert!(v.1.abs() < 1e-6);
            }

            // locking guarantees exact result
            assert_eq!(vb[3], UPDATE_VB[3]);
        }
    }

    #[test]
    fn test_simplify_folds() {
        #[rustfmt::skip]
        let vb = vb_from_slice(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0,
        ]);

        // 0 1 2
        // 3 4 5 + flipped versions
        #[rustfmt::skip]
        const IB: [u32; 24] = [
            0, 1, 3, 3, 1, 4, 1, 2, 4, 4, 2, 5,
            0, 3, 1, 3, 4, 1, 1, 4, 2, 4, 5, 2,
        ];

        let mut result = [0; 24];

        // without fold preservation, the errors for all collapses are close to zero because there are no open edges to prevent this
        assert_eq!(
            simplify(&mut result, &IB, &vb, 0, 1e-3, SimplificationOptions::empty(), None),
            0
        );
        assert_eq!(
            simplify(
                &mut result,
                &IB,
                &vb,
                0,
                1e-3,
                SimplificationOptions::SimplifyPreserveFolds,
                None
            ),
            12
        );

        assert_eq!(result[..12], [0, 2, 3, 3, 2, 5, 0, 3, 2, 3, 5, 2]);
    }
}
