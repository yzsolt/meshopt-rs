//! clusterlod - a small "library"/example built on top of meshoptimizer to generate cluster LOD hierarchies
//!
//! This is intended to either be used as is, or as a reference for implementing similar functionality in your engine.

#![allow(dead_code)]

// For reference, see the original Nanite paper:
// Brian Karis. Nanite: A Deep Dive. 2021

use meshopt_rs::{
    cluster::{
        Meshlet, build_meshlets_bound, build_meshlets_flex, build_meshlets_spatial, compute_cluster_bounds,
        compute_sphere_bounds,
    },
    index::generator::generate_position_remap,
    meshlet::utils::{extract_meshlet_indices, optimize_meshlet_level},
    partition::partition_clusters,
    simplify::{
        SimplificationOptions, SimplificationVertexFlags, simplify_scale, simplify_sloppy, simplify_with_attributes,
    },
    spatial_order::{spatial_cluster_points, spatial_sort_remap},
    vertex::{Vertex, from_slice},
};

use std::borrow::Cow;

#[derive(Clone, Default)]
pub struct ClodConfig {
    // configuration of each cluster; maps to build_meshlets_* parameters
    pub max_vertices: usize,
    pub min_triangles: usize,
    pub max_triangles: usize,

    // partitioning setup; maps to partition_clusters parameters (plus optional partition sorting)
    // note: partition size is the target size, not maximum; actual partitions may be up to 1/3 larger (e.g. target 24 results in maximum 32)
    pub partition_spatial: bool,
    pub partition_sort: bool,
    pub partition_size: usize,

    // clusterization setup; maps to build_meshlets_spatial / build_meshlets_flex
    pub cluster_spatial: bool,
    pub cluster_fill_weight: f32,
    pub cluster_split_factor: f32,

    // every level aims to reduce the number of triangles by ratio, and considers clusters that don't reach the threshold stuck
    pub simplify_ratio: f32,
    pub simplify_threshold: f32,

    // to compute the error of simplified clusters, we use the formula that combines previous accumulated error as follows:
    // max(previous_error * simplify_error_merge_previous, current_error) + current_error * simplify_error_merge_additive
    pub simplify_error_merge_previous: f32,
    pub simplify_error_merge_additive: f32,

    // amplify the error of clusters that go through sloppy simplification to account for appearance degradation
    pub simplify_error_factor_sloppy: f32,

    // limit error by edge length, aiming to remove subpixel triangles even if the attribute error is high
    pub simplify_error_edge_limit: f32,

    // clamp attribute error to match position error scale and avoid overly conservative LOD selection
    pub simplify_error_clamped: bool,

    // use permissive simplification instead of regular simplification (make sure to use attribute_protect_mask if this is set!)
    pub simplify_permissive: bool,

    // use permissive or sloppy simplification but only if regular simplification gets stuck
    pub simplify_fallback_permissive: bool,
    pub simplify_fallback_sloppy: bool,

    // use regularization during simplification to make triangle density more uniform, at some cost to overall triangle count; recommended for deformable objects
    pub simplify_regularize: bool,

    // try to preserve fold lines between opposite-facing triangles during simplification, at a small performance cost
    pub simplify_preserve_folds: bool,

    // dilate open borders for each cluster to try to mitigate area loss; most useful for foliage, should not be enabled everywhere
    // note: ClodMesh::vertices isn't changed; the output callback gets the dilated vertices, and should copy positions for each cluster as they will be overwritten by simplified clusters
    pub simplify_dilate_borders: bool,

    // should ClodCluster::bounds be computed based on the geometry of each cluster
    pub optimize_bounds: bool,

    // should ClodCluster::indices be optimized for locality; helps with rasterization performance and ray tracing performance in fast-build modes
    pub optimize_clusters: bool,
    pub optimize_clusters_level: u32,
}

// vertex with a position that can be updated, for border dilation
pub trait VertexMut: Vertex {
    fn set_pos(&mut self, pos: [f32; 3]);
}

pub struct ClodMesh<'a, V, const ATTR_COUNT: usize> {
    // input triangle indices
    pub indices: &'a [u32],

    // input vertices; attributes are used for attribute-aware simplification and permissive simplification
    pub vertices: &'a [V],

    // input vertex locks; allows to preserve additional seams (when not using attribute_protect_mask) or lock vertices via SimplificationVertexFlags
    pub vertex_lock: Option<&'a [SimplificationVertexFlags]>,

    // attribute weights for attribute-aware simplification; maps to simplify_with_attributes parameters
    // attributes that are only used by attribute_protect_mask should have a weight of 0
    pub attribute_weights: [f32; ATTR_COUNT],

    // attribute mask to flag attribute discontinuities for permissive simplification; mask (1<<K) corresponds to attribute K
    pub attribute_protect_mask: u32,
}

// To compute approximate (perspective) projection error of a cluster in screen space (0..1; multiply by screen height to get pixels):
// - camera_proj is projection[1][1], or cot(fovy/2); camera_znear is *positive* near plane distance
// - for simplicity, we ignore perspective distortion and use rotationally invariant projection size estimation
// - return: bounds.error / max(distance(bounds.center, camera_position) - bounds.radius, camera_znear) * (camera_proj * 0.5)
#[derive(Clone, Copy, Default)]
pub struct ClodBounds {
    // sphere bounds, in mesh coordinate space
    pub center: [f32; 3],
    pub radius: f32,

    // combined simplification error, in mesh coordinate space
    pub error: f32,
}

pub struct ClodCluster<'a> {
    // index of more refined group (with more triangles) that produced this cluster during simplification, or -1 for original geometry
    pub refined: i32,

    // cluster bounds; should only be used for culling, as bounds.error is not monotonic across DAG
    pub bounds: ClodBounds,

    // cluster indices; refer to the original mesh vertex buffer
    pub indices: &'a [u32],

    // cluster vertex count; indices has vertex_count unique entries
    pub vertex_count: usize,
}

#[derive(Clone, Copy)]
pub struct ClodGroup {
    // DAG level the group was generated at
    pub depth: usize,

    // simplified group bounds (reflects error for clusters with ClodCluster::refined == group id; error is f32::MAX for terminal groups)
    // cluster should be rendered if:
    // 1. ClodGroup::simplified for the group it's in is over error threshold
    // 2. cluster.refined is -1 *or* ClodGroup::simplified for groups[cluster.refined].simplified is at or under error threshold
    pub simplified: ClodBounds,
}

// when using BVH to determine cluster visibility, traverse the tree into nodes while bounds is over error threshold; for leaves,
// group clusters should be rendered if cluster.refined is -1 *or* ClodGroup::simplified for groups[cluster.refined].simplified is at or under error threshold
#[derive(Clone, Copy, Default)]
pub struct ClodNode {
    // BVH node bounds, reflecting worst case error for all groups in the subtree
    pub bounds: ClodBounds,

    // leaf node: index of the group this node represents (or -1 for internal nodes)
    pub group: i32,

    // internal node: children are at nodes[child_offset..child_offset+child_count)
    pub child_offset: u32,
    pub child_count: u32,
}

impl Vertex for ClodNode {
    fn pos(&self) -> [f32; 3] {
        self.bounds.center
    }
}

#[derive(Clone, Copy, Default)]
struct Cluster {
    vertices: usize,

    // offset into indices vector in the processing loop
    index_offset: usize,
    index_count: usize,

    refined: i32,

    bounds: ClodBounds,
}

impl Cluster {
    fn indices<'a>(&self, cluster_indices: &'a [u32]) -> &'a [u32] {
        &cluster_indices[self.index_offset..self.index_offset + self.index_count]
    }
}

fn bounds_compute(vertices: &[impl Vertex], indices: &[u32], error: f32) -> ClodBounds {
    let bounds = compute_cluster_bounds(indices, &from_slice(vertices, |v| v.pos()));

    ClodBounds {
        center: bounds.center,
        radius: bounds.radius,
        error,
    }
}

fn bounds_merge<'a>(bounds: impl Iterator<Item = &'a ClodBounds> + Clone) -> ClodBounds {
    let centers: Vec<_> = bounds.clone().map(|b| b.center).collect();
    let radii: Vec<_> = bounds.clone().map(|b| b.radius).collect();

    let merged = compute_sphere_bounds(&centers, Some(&radii));

    // merged bounds error must be conservative wrt cluster errors
    let error = bounds.fold(0.0f32, |error, b| error.max(b.error));

    ClodBounds {
        center: merged.center,
        radius: merged.radius,
        error,
    }
}

fn clusterize(
    clusters: &mut Vec<Cluster>,
    cluster_indices: &mut Vec<u32>,
    config: &ClodConfig,
    vertices: &[impl Vertex],
    indices: &[u32],
    refined: i32,
) {
    let max_meshlets = build_meshlets_bound(indices.len(), config.max_vertices, config.min_triangles);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; indices.len()];
    let mut meshlet_triangles = vec![0u8; indices.len()];

    let count = if config.cluster_spatial {
        build_meshlets_spatial(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            indices,
            &from_slice(vertices, |v| v.pos()),
            config.max_vertices,
            config.min_triangles,
            config.max_triangles,
            config.cluster_fill_weight,
        )
    } else {
        build_meshlets_flex(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            indices,
            &from_slice(vertices, |v| v.pos()),
            config.max_vertices,
            config.min_triangles,
            config.max_triangles,
            0.0,
            config.cluster_split_factor,
        )
    };
    meshlets.truncate(count);

    clusters.reserve(meshlets.len());
    cluster_indices.reserve(indices.len());

    for meshlet in &meshlets {
        if config.optimize_clusters {
            optimize_meshlet_level(
                meshlet.vertices_mut(&mut meshlet_vertices),
                meshlet.triangles_mut(&mut meshlet_triangles),
                config.optimize_clusters_level,
            );
        }

        let local_vertices = meshlet.vertices(&meshlet_vertices);
        let local_triangles = meshlet.triangles(&meshlet_triangles);

        // note: we discard meshlet-local indices; they can be recovered by the caller using clod_local_indices
        let index_offset = cluster_indices.len();
        cluster_indices.extend(local_triangles.iter().map(|v| local_vertices[*v as usize]));

        clusters.push(Cluster {
            vertices: meshlet.vertex_count as usize,
            index_offset,
            index_count: local_triangles.len(),
            refined,
            bounds: ClodBounds::default(),
        });
    }
}

fn partition(
    clusters: &mut Vec<Cluster>,
    config: &ClodConfig,
    vertices: &[impl Vertex],
    indices: &[u32],
    remap: &[u32],
) -> Vec<u32> {
    if clusters.len() <= config.partition_size {
        return vec![0, clusters.len() as u32];
    }

    // copy remapped cluster index data into a flat array for partitioning
    let mut cluster_counts = vec![0u32; clusters.len()];
    let mut cluster_indices = Vec::with_capacity(indices.len());

    for (cluster, cluster_count) in clusters.iter().zip(&mut cluster_counts) {
        *cluster_count = cluster.index_count as u32;

        cluster_indices.extend(cluster.indices(indices).iter().map(|index| remap[*index as usize]));
    }

    // partition clusters into groups; the output is a partition id per cluster
    let mut cluster_part = vec![0u32; clusters.len()];
    let partition_count = partition_clusters(
        &mut cluster_part,
        &cluster_indices,
        &cluster_counts,
        config.partition_spatial.then_some(vertices),
        remap.len(),
        config.partition_size,
    );

    if config.partition_sort {
        // compute partition points for sorting; any representative point will do, we use last cluster center for simplicity
        let mut partition_point = vec![[0f32; 3]; partition_count];
        for (cluster, part) in clusters.iter().zip(&cluster_part) {
            partition_point[*part as usize] = cluster.bounds.center;
        }

        // sort partitions spatially; the output is a remap table from old index (partition id) to new index
        let mut partition_remap = vec![0u32; partition_count];
        spatial_sort_remap(&mut partition_remap, &partition_point);

        for part in &mut cluster_part {
            *part = partition_remap[*part as usize];
        }
    }

    // count clusters in each partition and compute offsets via prefix sum
    let mut partition_offsets = vec![0u32; partition_count + 1];
    for part in &cluster_part {
        partition_offsets[*part as usize + 1] += 1;
    }

    for i in 1..=partition_count {
        partition_offsets[i] += partition_offsets[i - 1];
    }

    // distribute clusters into contiguous partitions
    let mut write = partition_offsets.clone();
    let mut result = vec![Cluster::default(); clusters.len()];
    for (cluster, part) in clusters.iter().zip(&cluster_part) {
        let write = &mut write[*part as usize];

        result[*write as usize] = *cluster;
        *write += 1;
    }

    *clusters = result;
    partition_offsets
}

fn lock_boundary(
    locks: &mut [SimplificationVertexFlags],
    clusters: &[Cluster],
    group_offsets: &[u32],
    cluster_indices: &[u32],
    remap: &[u32],
    vertex_lock: Option<&[SimplificationVertexFlags]>,
) {
    // for each remapped vertex, use an extra flag as temporary storage to indicate that the vertex has been used by a different group previously
    const SEEN: SimplificationVertexFlags = SimplificationVertexFlags::from_bits_retain(1 << 7);

    for lock in locks.iter_mut() {
        lock.remove(SimplificationVertexFlags::SimplifyVertexLock | SEEN);
    }

    for offsets in group_offsets.windows(2) {
        let group = &clusters[offsets[0] as usize..offsets[1] as usize];

        // mark all remapped vertices as locked if seen by a prior group
        for cluster in group {
            for v in cluster.indices(cluster_indices) {
                let r = remap[*v as usize] as usize;

                if locks[r].contains(SEEN) {
                    locks[r] |= SimplificationVertexFlags::SimplifyVertexLock;
                }
            }
        }

        // mark all remapped vertices as seen
        for cluster in group {
            for v in cluster.indices(cluster_indices) {
                let r = remap[*v as usize] as usize;

                locks[r] |= SEEN;
            }
        }
    }

    for i in 0..locks.len() {
        let r = remap[i] as usize;

        // consistently lock all vertices with the same position; keep protect bit if set
        locks[i] = (locks[r] & SimplificationVertexFlags::SimplifyVertexLock)
            | (locks[i] & SimplificationVertexFlags::SimplifyVertexProtect);

        if let Some(vertex_lock) = vertex_lock {
            locks[i] |= vertex_lock[i];
        }
    }
}

struct SloppyVertex {
    p: [f32; 3],
    id: u32,
}

fn simplify_fallback(
    vertices: &[impl Vertex],
    indices: &[u32],
    locks: &[SimplificationVertexFlags],
    target_count: usize,
    error: &mut f32,
) -> Vec<u32> {
    // deindex the mesh subset to avoid calling simplify_sloppy on the entire vertex buffer (which is prohibitively expensive without sparsity)
    let subset: Vec<_> = indices
        .iter()
        .map(|v| SloppyVertex {
            p: vertices[*v as usize].pos(),
            id: *v,
        })
        .collect();
    let subset_locks: Vec<_> = indices.iter().map(|v| locks[*v as usize]).collect();
    let subset_indices: Vec<_> = (0..indices.len() as u32).collect();

    let mut lod = vec![0u32; indices.len()];
    let size = simplify_sloppy(
        &mut lod,
        &subset_indices,
        &from_slice(&subset, |v| v.p),
        Some(&subset_locks),
        target_count,
        f32::MAX,
        Some(error),
    );
    lod.truncate(size);

    // convert error to absolute
    *error *= simplify_scale(&from_slice(&subset, |v| v.p));

    // restore original vertex indices
    for v in &mut lod {
        *v = subset[*v as usize].id;
    }

    lod
}

fn simplify<V, const ATTR_COUNT: usize>(
    lod: &mut Vec<u32>,
    config: &ClodConfig,
    mesh: &ClodMesh<V, ATTR_COUNT>,
    vertices: &[V],
    indices: &[u32],
    locks: &[SimplificationVertexFlags],
    target_count: usize,
    error: &mut f32,
) where
    V: Vertex + Vertex<ATTR_COUNT>,
{
    assert!(target_count <= indices.len());
    lod.resize(indices.len(), 0);

    let mut options = SimplificationOptions::SimplifySparse | SimplificationOptions::SimplifyErrorAbsolute;
    options.set(
        SimplificationOptions::SimplifyErrorClamped,
        config.simplify_error_clamped,
    );
    options.set(SimplificationOptions::SimplifyPermissive, config.simplify_permissive);
    options.set(SimplificationOptions::SimplifyRegularize, config.simplify_regularize);
    options.set(
        SimplificationOptions::SimplifyPreserveFolds,
        config.simplify_preserve_folds,
    );

    let positions = from_slice(vertices, Vertex::<0>::pos);
    let attributes = from_slice(vertices, Vertex::<ATTR_COUNT>::attrs);

    let size = simplify_with_attributes(
        lod,
        indices,
        &positions,
        &attributes,
        &mesh.attribute_weights,
        Some(locks),
        target_count,
        f32::MAX,
        options,
        Some(error),
    );
    lod.truncate(size);

    if lod.len() > target_count && config.simplify_fallback_permissive && !config.simplify_permissive {
        lod.resize(indices.len(), 0);
        let size = simplify_with_attributes(
            lod,
            indices,
            &positions,
            &attributes,
            &mesh.attribute_weights,
            Some(locks),
            target_count,
            f32::MAX,
            options | SimplificationOptions::SimplifyPermissive,
            Some(error),
        );
        lod.truncate(size);
    }

    // while it's possible to call simplify_sloppy directly, it doesn't support sparsity or absolute error, so we need to do some extra work
    if lod.len() > target_count && config.simplify_fallback_sloppy {
        *lod = simplify_fallback(vertices, indices, locks, target_count, error);
        *error *= config.simplify_error_factor_sloppy; // scale error up to account for appearance degradation
    }

    // replace degenerate outputs with the first triangle; this ensures we do not produce empty clusters that break DAG invariants
    if lod.is_empty() && !indices.is_empty() {
        lod.extend_from_slice(&indices[..3]);
    }

    // optionally limit error by edge length, aiming to remove subpixel triangles even if the attribute error is high
    if config.simplify_error_edge_limit > 0.0 {
        let mut max_edge_sq = 0f32;

        for abc in indices.chunks_exact(3) {
            let va = Vertex::<0>::pos(&vertices[abc[0] as usize]);
            let vb = Vertex::<0>::pos(&vertices[abc[1] as usize]);
            let vc = Vertex::<0>::pos(&vertices[abc[2] as usize]);

            // compute squared edge lengths
            let eab = (va[0] - vb[0]) * (va[0] - vb[0])
                + (va[1] - vb[1]) * (va[1] - vb[1])
                + (va[2] - vb[2]) * (va[2] - vb[2]);
            let eac = (va[0] - vc[0]) * (va[0] - vc[0])
                + (va[1] - vc[1]) * (va[1] - vc[1])
                + (va[2] - vc[2]) * (va[2] - vc[2]);
            let ebc = (vb[0] - vc[0]) * (vb[0] - vc[0])
                + (vb[1] - vc[1]) * (vb[1] - vc[1])
                + (vb[2] - vc[2]) * (vb[2] - vc[2]);

            let emax = eab.max(eac).max(ebc);
            let emin = eab.min(eac).min(ebc);

            // we prefer using min edge length to reduce the number of triangles <1px thick, but need some stopgap for thin and long triangles like wires
            max_edge_sq = max_edge_sq.max(emin.max(emax / 4.0));
        }

        // adjust the error to limit it for dense clusters based on edge lengths
        *error = error.min(max_edge_sq.sqrt() * config.simplify_error_edge_limit);
    }
}

fn output_group<V>(
    config: &ClodConfig,
    vertices: &[V],
    group: &[Cluster],
    cluster_indices: &[u32],
    simplified: ClodBounds,
    depth: usize,
    output_callback: &mut impl FnMut(ClodGroup, &[ClodCluster], &[V]) -> i32,
) -> i32
where
    V: Vertex,
{
    let group_clusters: Vec<_> = group
        .iter()
        .map(|cluster| {
            let indices = cluster.indices(cluster_indices);

            ClodCluster {
                refined: cluster.refined,
                bounds: if config.optimize_bounds && cluster.refined != -1 {
                    bounds_compute(vertices, indices, cluster.bounds.error)
                } else {
                    cluster.bounds
                },
                indices,
                vertex_count: cluster.vertices,
            }
        })
        .collect();

    output_callback(ClodGroup { depth, simplified }, &group_clusters, vertices)
}

fn edge_lookup(table: &[u64], key: u64) -> usize {
    let mask = table.len() - 1;
    let mut h = (key.wrapping_mul(0x9E3779B97F4A7C15) >> 32) as usize & mask;

    while table[h] != u64::MAX && table[h] != key {
        h = (h + 1) & mask;
    }

    h
}

fn boundary_area(
    vertices: &[impl Vertex],
    indices: &[u32],
    locks: &[SimplificationVertexFlags],
    remap: &[u32],
    table: &mut [u64],
) -> f32 {
    table.fill(u64::MAX);

    for abc in indices.as_chunks::<3>().0 {
        for e in 0..3 {
            let a = remap[abc[e] as usize];
            let b = remap[abc[(e + 1) % 3] as usize];
            let id = ((a as u64) << 32) | b as u64;

            table[edge_lookup(table, id)] = id;
        }
    }

    let mut area = 0.0;

    for abc in indices.as_chunks::<3>().0 {
        let mut border = false;

        for e in 0..3 {
            let a = remap[abc[e] as usize];
            let b = remap[abc[(e + 1) % 3] as usize];
            let id = ((b as u64) << 32) | a as u64;

            // we only track border triangles - at least one edge should be unlocked and open (the reverse edge does not exist)
            border |= !(locks[a as usize] & locks[b as usize]).contains(SimplificationVertexFlags::SimplifyVertexLock)
                && table[edge_lookup(table, id)] == u64::MAX;
        }

        if !border {
            continue;
        }

        let [va, vb, vc] = abc.map(|i| vertices[i as usize].pos());

        let ab = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
        let ac = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
        let nt = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];

        area += (nt[0] * nt[0] + nt[1] * nt[1] + nt[2] * nt[2]).sqrt() * 0.5;
    }

    area
}

#[allow(clippy::too_many_arguments)]
fn dilate_borders(
    vertices: &mut [impl VertexMut],
    merged: &[u32],
    simplified: &[u32],
    locks: &[SimplificationVertexFlags],
    remap: &[u32],
    bounds: &mut ClodBounds,
    dilate_offsets: &mut [[f32; 4]],
    edge_table: &mut Vec<u64>,
) {
    // hash table is sized to be able to track all edges
    let mut table_size = 16;
    while table_size < merged.len() + merged.len() / 2 {
        table_size *= 2;
    }

    edge_table.resize(table_size, 0);

    let old_area = boundary_area(vertices, merged, locks, remap, edge_table);
    if old_area == 0.0 {
        return;
    }

    // limit expansion to cases of moderate area shrinkage; it may be unsafe to dilate otherwise
    let new_area = boundary_area(vertices, simplified, locks, remap, edge_table);
    if new_area >= old_area || new_area < old_area / 4.0 {
        return;
    }

    let mut perimeter = 0.0;

    for abc in simplified.as_chunks::<3>().0 {
        for e in 0..3 {
            let a = remap[abc[e] as usize] as usize;
            let b = remap[abc[(e + 1) % 3] as usize] as usize;
            let id = ((b as u64) << 32) | a as u64;

            // the border check must match the one in boundary_area (we also rely on table being filled by boundary_area to avoid extra work)
            if (locks[a] & locks[b]).contains(SimplificationVertexFlags::SimplifyVertexLock)
                || edge_table[edge_lookup(edge_table, id)] != u64::MAX
            {
                continue;
            }

            let va = vertices[abc[e] as usize].pos();
            let vb = vertices[abc[(e + 1) % 3] as usize].pos();
            let vc = vertices[abc[(e + 2) % 3] as usize].pos();

            let ev = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
            let el = (ev[0] * ev[0] + ev[1] * ev[1] + ev[2] * ev[2]).sqrt();

            // compute edge normal by projecting C onto AB
            let cv = [va[0] - vc[0], va[1] - vc[1], va[2] - vc[2]];
            let cp = (cv[0] * ev[0] + cv[1] * ev[1] + cv[2] * ev[2]) / if el > 0.0 { el * el } else { 1.0 };
            let nv = [cv[0] - ev[0] * cp, cv[1] - ev[1] * cp, cv[2] - ev[2] * cp];
            let nl = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();

            // accumulate edge normals weighted by edge length; we will renormalize by perimeter before applying
            let ns = if nl > 0.0 { el / nl } else { 0.0 };

            for r in [a, b] {
                if !locks[r].contains(SimplificationVertexFlags::SimplifyVertexLock) {
                    let offset = &mut dilate_offsets[r];

                    offset[0] += nv[0] * ns;
                    offset[1] += nv[1] * ns;
                    offset[2] += nv[2] * ns;
                    offset[3] += el;
                }
            }

            perimeter += el;
        }
    }

    let distance = if perimeter > 0.0 {
        (old_area - new_area) / perimeter
    } else {
        0.0
    };

    for i in simplified {
        let r = remap[*i as usize] as usize;
        if locks[r].contains(SimplificationVertexFlags::SimplifyVertexLock) {
            continue;
        }

        let mut vr = vertices[r].pos();
        let n = &mut dilate_offsets[r];

        if n[3] > 0.0 {
            // we average the normals and then divide by length twice: once to normalize, and once to extend the offset into a miter
            let (nx, ny, nz) = (n[0] / n[3], n[1] / n[3], n[2] / n[3]);
            let nn = nx * nx + ny * ny + nz * nz;
            let ns = distance / if nn > 0.15 { nn } else { 0.15 };

            vr[0] += nx * ns;
            vr[1] += ny * ns;
            vr[2] += nz * ns;
            vertices[r].set_pos(vr);
            *n = [0.0; 4];

            // expand group bounds to accommodate the offset vertex
            let dx = vr[0] - bounds.center[0];
            let dy = vr[1] - bounds.center[1];
            let dz = vr[2] - bounds.center[2];
            bounds.radius = bounds.radius.max((dx * dx + dy * dy + dz * dz).sqrt());
        }

        // copy dilated positions back to all referencing wedges from the canonical copy updated above; no-op for vertices that weren't dilated
        vertices[*i as usize].set_pos(vr);
    }
}

fn merge_nodes(nodes: &[ClodNode], offset: usize, count: usize) -> ClodNode {
    ClodNode {
        bounds: bounds_merge(nodes[offset..offset + count].iter().map(|node| &node.bounds)),
        group: -1,
        child_offset: offset as u32,
        child_count: count as u32,
    }
}

// default configuration optimized for rasterization
pub fn clod_default_config(max_triangles: usize) -> ClodConfig {
    assert!((4..=256).contains(&max_triangles));

    ClodConfig {
        max_vertices: max_triangles,
        min_triangles: max_triangles / 3,
        max_triangles,

        partition_spatial: true,
        partition_size: 16,

        cluster_spatial: false,
        cluster_split_factor: 2.0,

        optimize_clusters: true,
        optimize_clusters_level: 1,

        simplify_ratio: 0.5,
        simplify_threshold: 0.85,
        simplify_error_merge_previous: 1.0,
        simplify_error_factor_sloppy: 2.0,
        simplify_error_clamped: true,
        simplify_permissive: true,
        simplify_fallback_permissive: false, // note: by default we run in permissive mode, but it's also possible to disable that and use it only as a fallback
        simplify_fallback_sloppy: true,

        ..Default::default()
    }
}

// default configuration optimized for raytracing
pub fn clod_default_config_rt(max_triangles: usize) -> ClodConfig {
    let mut config = clod_default_config(max_triangles);

    // for ray tracing, we may want smaller clusters when that improves BVH quality further; for maximum ray tracing performance this could be reduced even further
    config.min_triangles = max_triangles / 4;

    // by default, we use larger max_vertices for RT; the vertex count is not important for ray tracing performance, and this helps improve cluster utilization
    config.max_vertices = 256.min(max_triangles * 2);

    config.cluster_spatial = true;
    config.cluster_fill_weight = 0.5;

    config
}

// build cluster LOD hierarchy, calling output callback as new clusters and groups are generated
// output callback gets called for each group in sequence; returned value gets saved for clusters emitted from this group (ClodCluster::refined)
// the callback also gets the mesh vertices, which only differ from the input when using ClodConfig::simplify_dilate_borders
pub fn clod_build<V, const ATTR_COUNT: usize>(
    config: &ClodConfig,
    mesh: &ClodMesh<V, ATTR_COUNT>,
    mut output_callback: impl FnMut(ClodGroup, &[ClodCluster], &[V]) -> i32,
) where
    V: VertexMut + Vertex<ATTR_COUNT> + Clone,
{
    assert!((mesh.attribute_protect_mask as u64) < (1 << ATTR_COUNT));

    // note: vertices are only copied if their positions need to be updated
    let mut vertices = Cow::Borrowed(mesh.vertices);

    let mut locks = vec![SimplificationVertexFlags::empty(); vertices.len()];

    // for cluster connectivity, we need a position-only remap that maps vertices with the same position to the same index
    let mut remap = vec![0u32; vertices.len()];
    generate_position_remap(&mut remap, &vertices);

    // set up protect bits on UV seams for permissive mode
    if mesh.attribute_protect_mask != 0 {
        for i in 0..vertices.len() {
            let r = remap[i] as usize; // canonical vertex with the same position

            if r == i {
                continue;
            }

            let ia = Vertex::<ATTR_COUNT>::attrs(&vertices[i]);
            let ra = Vertex::<ATTR_COUNT>::attrs(&vertices[r]);

            for j in 0..ATTR_COUNT {
                if (mesh.attribute_protect_mask & (1 << j)) != 0 && ia[j] != ra[j] {
                    locks[i] |= SimplificationVertexFlags::SimplifyVertexProtect;
                }
            }
        }
    }

    let mut dilate_offsets = vec![
        [0.0; 4];
        if config.simplify_dilate_borders {
            vertices.len()
        } else {
            0
        }
    ];

    let mut dilate_table = Vec::new();

    // initial clusterization splits the original mesh
    let mut cluster_indices = Vec::new();
    let mut clusters = Vec::new();
    clusterize(&mut clusters, &mut cluster_indices, config, &vertices, mesh.indices, -1);

    // compute initial precise bounds; subsequent bounds will be using group-merged bounds
    for cluster in &mut clusters {
        cluster.bounds = bounds_compute(&vertices, cluster.indices(&cluster_indices), 0.0);
    }

    let mut pending = Vec::with_capacity(clusters.len());
    let mut pending_indices = Vec::with_capacity((cluster_indices.len() as f32 * config.simplify_threshold) as usize);

    let mut merged = Vec::with_capacity((config.partition_size + config.partition_size / 3) * config.max_triangles * 3);
    let mut simplified = Vec::new();

    let mut depth = 0;

    // merge and simplify clusters until we can't merge anymore
    while clusters.len() > 1 {
        let group_offsets = partition(&mut clusters, config, &vertices, &cluster_indices, &remap);

        pending.clear();
        pending_indices.clear();

        // mark boundaries between groups with a lock bit to avoid gaps in simplified result
        lock_boundary(
            &mut locks,
            &clusters,
            &group_offsets,
            &cluster_indices,
            &remap,
            mesh.vertex_lock,
        );

        // every group needs to be simplified now
        for offsets in group_offsets.windows(2) {
            let group = &clusters[offsets[0] as usize..offsets[1] as usize];

            merged.clear();
            for cluster in group {
                merged.extend_from_slice(cluster.indices(&cluster_indices));
            }

            let target_size = ((merged.len() / 3) as f32 * config.simplify_ratio) as usize * 3;

            // enforce bounds and error monotonicity
            // note: it is incorrect to use the precise bounds of the merged or simplified mesh, because this may violate monotonicity
            let mut bounds = bounds_merge(group.iter().map(|cluster| &cluster.bounds));

            let mut error = 0.0;
            simplify(
                &mut simplified,
                config,
                mesh,
                &vertices,
                &merged,
                &locks,
                target_size,
                &mut error,
            );
            if simplified.len() as f32 > merged.len() as f32 * config.simplify_threshold {
                bounds.error = f32::MAX; // terminal group, won't simplify further
                output_group(
                    config,
                    &vertices,
                    group,
                    &cluster_indices,
                    bounds,
                    depth,
                    &mut output_callback,
                );
                continue; // simplification is stuck; abandon the merge
            }

            // enforce error monotonicity (with an optional hierarchical factor to separate transitions more)
            bounds.error = (bounds.error * config.simplify_error_merge_previous).max(error)
                + error * config.simplify_error_merge_additive;

            // output the new group with all clusters; the resulting id will be recorded in new clusters as ClodCluster::refined
            let refined = output_group(
                config,
                &vertices,
                group,
                &cluster_indices,
                bounds,
                depth,
                &mut output_callback,
            );

            // now that we've output the group with the original clusters, we need to dilate simplified clusters if requested
            if config.simplify_dilate_borders {
                dilate_borders(
                    vertices.to_mut(),
                    &merged,
                    &simplified,
                    &locks,
                    &remap,
                    &mut bounds,
                    &mut dilate_offsets,
                    &mut dilate_table,
                );
            }

            // enqueue new clusters for further processing
            let cluster_offset = pending.len();
            clusterize(
                &mut pending,
                &mut pending_indices,
                config,
                &vertices,
                &simplified,
                refined,
            );

            // update cluster group bounds to the group-merged bounds; this ensures that we compute the group bounds for whatever group this cluster will be part of conservatively
            for cluster in &mut pending[cluster_offset..] {
                cluster.bounds = bounds;
            }
        }

        std::mem::swap(&mut clusters, &mut pending);
        std::mem::swap(&mut cluster_indices, &mut pending_indices);
        depth += 1;
    }

    if !clusters.is_empty() {
        assert_eq!(clusters.len(), 1);

        let mut bounds = clusters[0].bounds;
        bounds.error = f32::MAX; // terminal group, won't simplify further

        output_group(
            config,
            &vertices,
            &clusters,
            &cluster_indices,
            bounds,
            depth,
            &mut output_callback,
        );
    }
}

// extract meshlet-local indices from cluster indices produced by clod_build
// fills triangles and vertices such that vertices[triangles[i]] == indices[i]
// returns number of unique vertices (which will be equal to ClodCluster::vertex_count)
pub fn clod_local_indices(vertices: &mut [u32], triangles: &mut [u8], indices: &[u32]) -> usize {
    extract_meshlet_indices(vertices, triangles, indices)
}

// upper bound on the number of nodes clod_build_hierarchy can produce
// level_count is the number of levels in the group DAG (max(ClodGroup::depth) + 1)
pub fn clod_build_hierarchy_bound(group_count: usize, node_width: usize, level_count: usize) -> usize {
    // count nodes for each tree depth; we pad by level_count at each iteration to account for unknown level distribution in the forest
    let mut total = level_count;
    let mut frontier = group_count;

    while frontier > 1 {
        total += frontier + level_count;
        frontier = frontier.div_ceil(node_width);
    }

    total
}

// build a spatial hierarchy over the groups produced by clod_build for accelerating cluster visibility
// level_count is the number of levels in the group DAG (max(ClodGroup::depth) + 1)
// the result is a forest with one tree per DAG level:
// - nodes 0..level_count-1 are the roots of per-level trees, each covering groups with ClodGroup::depth == level
// - remaining nodes are the tree nodes; each internal node has up to node_width children, and each leaf node refers to a single group
pub fn clod_build_hierarchy(
    nodes: &mut [ClodNode],
    groups: &[ClodGroup],
    node_width: usize,
    level_count: usize,
) -> usize {
    // reserve space for per-level roots
    let mut offset = level_count;

    let mut row = Vec::with_capacity(groups.len());
    let mut order = vec![0u32; groups.len()];

    for level in 0..level_count {
        // start each tree hierarchy from the groups of that level as leaves
        row.clear();
        for (i, group) in groups.iter().enumerate() {
            if group.depth == level {
                row.push(ClodNode {
                    bounds: group.simplified,
                    group: i as i32,
                    ..Default::default()
                });
            }
        }

        // build the tree going up one level at a time, using spatial grouping of centers as a proxy for locality
        while row.len() > 1 {
            let count = row.len();
            spatial_cluster_points(&mut order[..count], &row, node_width);

            for (node, i) in nodes[offset..].iter_mut().zip(&order[..count]) {
                *node = row[*i as usize];
            }

            row.clear();
            for i in (0..count).step_by(node_width) {
                // spatial_cluster_points guarantees that each cluster except for last one is full
                let children = node_width.min(count - i);
                row.push(merge_nodes(nodes, offset + i, children));
            }

            offset += count;
        }

        // the root of the current level goes into the fixed section at the beginning
        assert_eq!(row.len(), 1);
        nodes[level] = row[0];
    }

    assert!(offset <= clod_build_hierarchy_bound(groups.len(), node_width, level_count));
    offset
}
