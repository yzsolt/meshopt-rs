// For reference, see the original Nanite paper:
// Brian Karis. Nanite: A Deep Dive. 2021

use std::f32::consts::PI;

use crate::DemoVertex;

use meshopt_rs::{
    cluster::{
        Meshlet, build_meshlets_bound, build_meshlets_flex, build_meshlets_spatial, compute_cluster_bounds,
        compute_sphere_bounds, optimize_meshlet,
    },
    index::generator::generate_position_remap,
    partition::partition_clusters,
    simplify::{
        SimplificationOptions, SimplificationVertexFlags, simplify_scale, simplify_sloppy, simplify_with_attributes,
    },
    vertex::Vertex,
};

#[derive(Default, Clone)]
struct LodBounds {
    center: [f32; 3],
    radius: f32,
    error: f32,
}

#[derive(Default, Clone)]
struct Cluster {
    indices: Vec<u32>,

    self_: LodBounds,
    parent: LodBounds,
}

const CLUSTER_SIZE: usize = 128;
const CLUSTER_VERTICES: usize = 192;
const GROUP_SIZE: usize = 16;

const USE_LOCKS: bool = true;
const USE_NORMALS: bool = true;
const USE_RETRY: bool = true;
const OPTIMIZE_MESHLETS: bool = true; // raster-specific

const CLUSTER_SPATIAL: bool = false;
const CLUSTER_SPLIT_FACTOR: f32 = 2.0;
const CLUSTER_FILL_WEIGHT: f32 = 0.75;

const SIMPLIFY_PERMISSIVE: bool = true;
const SIMPLIFY_FALLBACK_PERMISSIVE: bool = false;
const SIMPLIFY_FALLBACK_SLOPPY: bool = true;
const SIMPLIFY_SLOPPY_ERROR_FACTOR: f32 = 2.0;
const SIMPLIFY_RATIO: f32 = 0.5;
const SIMPLIFY_THRESHOLD: f32 = 0.85;

fn bounds(vertices: &[impl Vertex], indices: &[u32], error: f32) -> LodBounds {
    let bounds = compute_cluster_bounds(indices, vertices);

    LodBounds {
        center: bounds.center,
        radius: bounds.radius,
        error,
    }
}

fn bounds_merge(clusters: &[Cluster], group: &[i32]) -> LodBounds {
    let centers: Vec<_> = group.iter().map(|g| clusters[*g as usize].self_.center).collect();
    let radii: Vec<_> = group.iter().map(|g| clusters[*g as usize].self_.radius).collect();

    let merged = compute_sphere_bounds(&centers, Some(&radii));

    let mut result = LodBounds {
        center: merged.center,
        radius: merged.radius,
        error: 0.0,
    };

    // merged bounds error must be conservative wrt cluster errors
    for g in group.iter().map(|g| *g as usize) {
        result.error = result.error.max(clusters[g].self_.error);
    }

    result
}

// computes approximate (perspective) projection error of a cluster in screen space (0..1; multiply by screen height to get pixels)
// camera_proj is projection[1][1], or cot(fovy/2); camera_znear is *positive* near plane distance
// for DAG cut to be valid, boundsError must be monotonic: it must return a larger error for parent cluster
// for simplicity, we ignore perspective distortion and use rotationally invariant projection size estimation
fn bounds_error(
    bounds: &LodBounds,
    camera_x: f32,
    camera_y: f32,
    camera_z: f32,
    camera_proj: f32,
    camera_znear: f32,
) -> f32 {
    let dx = bounds.center[0] - camera_x;
    let dy = bounds.center[1] - camera_y;
    let dz = bounds.center[2] - camera_z;
    let d = (dx * dx + dy * dy + dz * dz).sqrt() - bounds.radius;

    bounds.error / (if d > camera_znear { d } else { camera_znear }) * (camera_proj * 0.5)
}

fn clusterize(vertices: &[impl Vertex], indices: &[u32]) -> Vec<Cluster> {
    const MAX_VERTICES: usize = CLUSTER_VERTICES;
    const MAX_TRIANGLES: usize = CLUSTER_SIZE;
    const MIN_TRIANGLES: usize = CLUSTER_SIZE / 3;

    let max_meshlets = build_meshlets_bound(indices.len(), MAX_VERTICES, MIN_TRIANGLES);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; indices.len()];
    let mut meshlet_triangles = vec![0u8; indices.len()];

    let count = if CLUSTER_SPATIAL {
        build_meshlets_spatial(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            indices,
            vertices,
            MAX_VERTICES,
            MIN_TRIANGLES,
            MAX_TRIANGLES,
            CLUSTER_FILL_WEIGHT,
        )
    } else {
        build_meshlets_flex(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            indices,
            vertices,
            MAX_VERTICES,
            MIN_TRIANGLES,
            MAX_TRIANGLES,
            0.0,
            CLUSTER_SPLIT_FACTOR,
        )
    };
    meshlets.truncate(count);

    let mut clusters = vec![Cluster::default(); meshlets.len()];

    for (meshlet, cluster) in meshlets.iter().zip(clusters.iter_mut()) {
        if OPTIMIZE_MESHLETS {
            optimize_meshlet(
                meshlet.vertices_mut(&mut meshlet_vertices),
                meshlet.triangles_mut(&mut meshlet_triangles),
            );
        }

        // note: for now we discard meshlet-local indices; they are valuable for shader code so in the future we should bring them back
        let index_count = meshlet.triangle_count as usize * 3;
        cluster.indices = (0..index_count)
            .map(|j| {
                meshlet_vertices
                    [(meshlet.vertex_offset + meshlet_triangles[meshlet.triangle_offset as usize + j] as u32) as usize]
            })
            .collect();

        cluster.parent.error = f32::MAX;
    }

    clusters
}

fn partition(clusters: &[Cluster], pending: &[i32], remap: &[u32], vertices: &[impl Vertex]) -> Vec<Vec<i32>> {
    if pending.len() <= GROUP_SIZE {
        return vec![pending.to_vec()];
    }

    let mut cluster_counts = vec![0u32; pending.len()];

    let mut total_index_count = 0;
    for p in pending {
        total_index_count += clusters[*p as usize].indices.len();
    }

    let mut cluster_indices = Vec::with_capacity(total_index_count);

    for (p, cluster_count) in pending.iter().zip(cluster_counts.iter_mut()) {
        let cluster = &clusters[*p as usize];

        *cluster_count = cluster.indices.len() as u32;

        for index in &cluster.indices {
            cluster_indices.push(remap[*index as usize]);
        }
    }

    let mut cluster_part = vec![0u32; pending.len()];
    let partition_count = partition_clusters(
        &mut cluster_part,
        &cluster_indices,
        &cluster_counts,
        Some(vertices),
        remap.len(),
        GROUP_SIZE,
    );

    let mut partitions = vec![Vec::with_capacity(GROUP_SIZE + GROUP_SIZE / 2); partition_count];

    for (p, part) in pending.iter().zip(&cluster_part) {
        partitions[*part as usize].push(*p);
    }

    partitions
}

fn lock_boundary(locks: &mut [SimplificationVertexFlags], groups: &[Vec<i32>], clusters: &[Cluster], remap: &[u32]) {
    // for each remapped vertex, keep track of index of the group it's in (or -2 if it's in multiple groups)
    let mut groupmap = vec![-1i32; locks.len()];

    for i in 0..groups.len() {
        for j in 0..groups[i].len() {
            let cluster = &clusters[groups[i][j] as usize];

            for k in 0..cluster.indices.len() {
                let v = cluster.indices[k];
                let r = remap[v as usize] as usize;

                let gr = &mut groupmap[r];
                if *gr == -1 || *gr == i as i32 {
                    *gr = i as i32;
                } else {
                    *gr = -2;
                }
            }
        }
    }

    for i in 0..locks.len() {
        let r = remap[i];

        let lock = if groupmap[r as usize] == -2 {
            SimplificationVertexFlags::SimplifyVertexLock
        } else {
            SimplificationVertexFlags::empty()
        };

        // keep protect bit if set
        locks[i] = lock | (locks[i] & SimplificationVertexFlags::SimplifyVertexProtect);
    }
}

#[derive(Clone, Default)]
struct SloppyVertex {
    p: [f32; 3],
    id: u32,
}

impl Vertex for SloppyVertex {
    fn pos(&self) -> [f32; 3] {
        self.p
    }
}

fn simplify_fallback(
    vertices: &[impl Vertex],
    indices: &[u32],
    locks: Option<&[SimplificationVertexFlags]>,
    target_count: usize,
    error: Option<&mut f32>,
) -> Vec<u32> {
    let mut subset = vec![SloppyVertex::default(); indices.len()];
    let mut subset_locks = vec![SimplificationVertexFlags::empty(); indices.len()];

    let mut lod = vec![0u32; indices.len()];

    // deindex the mesh subset to avoid calling simplify_sloppy on the entire vertex buffer (which is prohibitively expensive without sparsity)
    for (i, v) in indices.iter().enumerate() {
        subset[i].p = vertices[*v as usize].pos();
        subset[i].id = *v;

        if let Some(locks) = locks {
            subset_locks[i] = locks[*v as usize];
        }
        lod[i] = i as u32;
    }

    let subset_indices = lod.clone();
    let mut result_error = 0.0;
    let size = simplify_sloppy(
        &mut lod,
        &subset_indices,
        &subset,
        Some(&subset_locks),
        target_count,
        f32::MAX,
        Some(&mut result_error),
    );
    lod.truncate(size);

    // convert error to absolute and scale it up to account for extra visual quality degradation
    if let Some(error) = error {
        *error = result_error * (simplify_scale(&subset) * SIMPLIFY_SLOPPY_ERROR_FACTOR);
    }

    // restore original vertex indices
    for v in &mut lod {
        *v = subset[*v as usize].id;
    }

    lod
}

fn simplify2<V>(
    vertices: &[V],
    indices: &[u32],
    locks: Option<&[SimplificationVertexFlags]>,
    target_count: usize,
    mut error: Option<&mut f32>,
) -> Vec<u32>
where
    V: Vertex<0> + Vertex<3>,
{
    assert!(target_count <= indices.len());

    let mut lod = vec![0u32; indices.len()];

    let mut options = SimplificationOptions::SimplifySparse | SimplificationOptions::SimplifyErrorAbsolute;
    if locks.is_none() {
        options |= SimplificationOptions::SimplifyLockBorder;
    }
    if SIMPLIFY_PERMISSIVE {
        options |= SimplificationOptions::SimplifyPermissive;
    }

    let normal_weight = if USE_NORMALS { 0.5 } else { 0.0 };
    let normal_weights = [normal_weight; 3];

    let size = simplify_with_attributes::<_, 3>(
        &mut lod,
        indices,
        vertices,
        &normal_weights,
        locks,
        target_count,
        f32::MAX,
        options,
        error.as_deref_mut(),
    );
    lod.truncate(size);

    if lod.len() > target_count && !SIMPLIFY_PERMISSIVE && SIMPLIFY_FALLBACK_PERMISSIVE {
        lod.resize(indices.len(), 0);
        let size = simplify_with_attributes::<_, 3>(
            &mut lod,
            indices,
            vertices,
            &normal_weights,
            locks,
            target_count,
            f32::MAX,
            options | SimplificationOptions::SimplifyPermissive,
            error.as_deref_mut(),
        );
        lod.truncate(size);
    }

    // while it's possible to call simplify_sloppy directly, it doesn't support sparsity or absolute error, so we need to do some extra work
    if lod.len() > target_count && SIMPLIFY_FALLBACK_SLOPPY {
        lod = simplify_fallback(vertices, indices, locks, target_count, error);
    }

    lod
}

pub fn nanite(vertices: &[DemoVertex], indices: &[u32]) {
    let mut depth = 0;
    let mut locks = vec![SimplificationVertexFlags::empty(); vertices.len()];

    // for cluster connectivity, we need a position-only remap that maps vertices with the same position to the same index
    let mut remap = vec![0u32; vertices.len()];
    generate_position_remap(&mut remap, vertices);

    // set up protect bits on UV seams for permissive mode
    if USE_LOCKS {
        for i in 0..vertices.len() {
            let r = remap[i] as usize; // canonical vertex with the same position

            if r != i && vertices[r].t != vertices[i].t {
                locks[i] |= SimplificationVertexFlags::SimplifyVertexProtect;
            }
        }
    }

    // initial clusterization splits the original mesh
    let mut clusters = clusterize(vertices, indices);
    for cluster in &mut clusters {
        cluster.self_ = bounds(vertices, &cluster.indices, 0.0);
    }

    let mut pending: Vec<_> = (0..clusters.len() as i32).collect();

    // merge and simplify clusters until we can't merge anymore
    while pending.len() > 1 {
        let groups = partition(&clusters, &pending, &remap, vertices);

        if USE_LOCKS {
            lock_boundary(&mut locks, &groups, &clusters, &remap);
        }

        pending.clear();

        let mut retry = Vec::new();

        let mut triangles = 0;
        let mut stuck_triangles = 0;

        // every group needs to be simplified now
        for i in 0..groups.len() {
            let mut merged = Vec::with_capacity(CLUSTER_SIZE * groups[i].len());
            for j in 0..groups[i].len() {
                merged.extend_from_slice(clusters[groups[i][j] as usize].indices.as_slice());
            }

            // aim to reduce group size in half
            let target_size = ((merged.len() / 3) as f32 * SIMPLIFY_RATIO) as usize * 3;

            let mut error = 0.0;
            let simplified = simplify2(
                vertices,
                &merged,
                if USE_LOCKS { Some(&locks) } else { None },
                target_size,
                Some(&mut error),
            );
            if simplified.len() as f32 > merged.len() as f32 * SIMPLIFY_THRESHOLD {
                stuck_triangles += merged.len() / 3;
                for g in &groups[i] {
                    retry.push(*g);
                }
                continue; // simplification is stuck; abandon the merge
            }

            // enforce bounds and error monotonicity
            // note: it is incorrect to use the precise bounds of the merged or simplified mesh, because this may violate monotonicity
            let mut groupb = bounds_merge(&clusters, &groups[i]);
            groupb.error += error; // this may overestimate the error, but we are starting from the simplified mesh so this is a little more correct

            let split = clusterize(vertices, &simplified);

            // update parent bounds and error for all clusters in the group
            // note that all clusters in the group need to switch simultaneously so they have the same bounds
            for j in 0..groups[i].len() {
                assert_eq!(clusters[groups[i][j] as usize].parent.error, f32::MAX);
                clusters[groups[i][j] as usize].parent = groupb.clone();
            }

            for mut s in split {
                // update self bounds for all new clusters to be equal to the group bounds as well
                // this is required for DAG error monotonicity; each cluster should be able to independently arrive at the same binary decision "is my error good enough"
                s.self_ = groupb.clone();

                triangles += s.indices.len() / 3;

                clusters.push(s);
                pending.push(clusters.len() as i32 - 1);
            }
        }

        let saho = if CLUSTER_SPATIAL {
            sah_overhead(&clusters, &groups, vertices)
        } else {
            0.0
        };
        dump_metrics(depth, &clusters, &groups, &remap, &locks, &retry, saho);
        depth += 1;

        if USE_RETRY {
            if triangles < stuck_triangles / 3 {
                break;
            }

            pending.extend_from_slice(&retry);
        }
    }

    let mut lowest_triangles = 0;
    let mut lowest_clusters = 0;
    for c in &clusters {
        if c.parent.error == f32::MAX {
            lowest_triangles += c.indices.len() / 3;
            lowest_clusters += 1;
        }
    }

    println!("lod {depth}: (lowest) {lowest_clusters} clusters, {lowest_triangles} triangles");

    // for testing purposes, we can compute a DAG cut from a given viewpoint and dump it as an OBJ
    let mut maxx: f32 = 0.0;
    let mut maxy: f32 = 0.0;
    let mut maxz: f32 = 0.0;
    for v in vertices {
        let p = Vertex::<0>::pos(v);
        maxx = maxx.max(p[0] * 2.0);
        maxy = maxy.max(p[1] * 2.0);
        maxz = maxz.max(p[2] * 2.0);
    }

    let threshold = 2e-3; // 2 pixels at 1080p
    let fovy = 60.0f32;
    let znear = 1e-2;
    let proj = 1.0 / (fovy * PI / 180.0 * 0.5).tan();

    let mut cut = Vec::new();
    for c in &clusters {
        if bounds_error(&c.self_, maxx, maxy, maxz, proj, znear) <= threshold
            && bounds_error(&c.parent, maxx, maxy, maxz, proj, znear) > threshold
        {
            cut.extend_from_slice(&c.indices);
        }
    }

    println!("cut ({:.3}): {} triangles", threshold, cut.len() / 3);
}

// What follows is code that is helpful for collecting metrics, visualizing cuts, etc.
// This code is not used in the actual clustering implementation and can be ignored.

fn follow(parents: &mut [i32], mut index: i32) -> i32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }

    index
}

fn measure_components(parents: &mut [i32], indices: &[u32], remap: &[u32]) -> usize {
    assert_eq!(parents.len(), remap.len());

    for index in indices {
        let v = remap[*index as usize];
        parents[v as usize] = v as i32;
    }

    for i in 0..indices.len() {
        let v0 = remap[indices[i] as usize] as i32;
        let v1 = remap[indices[if i % 3 == 2 { i - 2 } else { i + 1 }] as usize] as i32;

        let v0 = follow(parents, v0);
        let v1 = follow(parents, v1);

        parents[v0 as usize] = v1;
    }

    for index in indices {
        let v = remap[*index as usize];
        parents[v as usize] = follow(parents, v as i32);
    }

    let mut roots = 0;
    for index in indices {
        let v = remap[*index as usize];
        roots += (parents[v as usize] == v as i32) as usize;
        parents[v as usize] = -1; // make sure we only count each root once
    }

    roots
}

fn measure_unique(used: &mut [i32], indices: &[u32], locks: Option<&[SimplificationVertexFlags]>) -> usize {
    for index in indices {
        used[*index as usize] = 1;
    }

    let mut vertices = 0;

    for index in indices {
        let v = *index as usize;
        vertices += (used[v] != 0 && locks.is_none_or(|locks| !locks[v].is_empty())) as usize;
        used[v] = 0;
    }

    vertices
}

fn dump_metrics(
    level: i32,
    queue: &[Cluster],
    groups: &[Vec<i32>],
    remap: &[u32],
    locks: &[SimplificationVertexFlags],
    retry: &[i32],
    saho: f32,
) {
    let mut parents = vec![0i32; remap.len()];

    let mut clusters = 0;
    let mut triangles = 0;
    let mut full_clusters = 0;
    let mut components = 0;
    let mut xformed = 0;
    let mut boundary = 0;
    let mut radius = 0f32;

    for group in groups {
        for g in group {
            let cluster = &queue[*g as usize];

            clusters += 1;
            triangles += cluster.indices.len() / 3;
            full_clusters += (cluster.indices.len() == CLUSTER_SIZE * 3) as usize;
            components += measure_components(&mut parents, &cluster.indices, remap);
            xformed += measure_unique(&mut parents, &cluster.indices, None);
            boundary += if USE_LOCKS {
                measure_unique(&mut parents, &cluster.indices, Some(locks))
            } else {
                0
            };
            radius += cluster.self_.radius;
        }
    }

    let mut stuck_clusters = 0;
    let mut stuck_triangles = 0;

    for r in retry {
        let cluster = &queue[*r as usize];

        stuck_clusters += 1;
        stuck_triangles += cluster.indices.len() / 3;
    }

    let avg_group = clusters as f64 / groups.len() as f64;
    let inv_clusters = 1.0 / clusters as f64;

    print!(
        "lod {}: {} clusters ({:.1}% full, {:.1} tri/cl, {:.1} vtx/cl, {:.2} connected, {:.1} boundary, {:.1} partition, {:.3} sah overhead, {:.6} radius), {} triangles",
        level,
        clusters,
        full_clusters as f64 * inv_clusters * 100.0,
        triangles as f64 * inv_clusters,
        xformed as f64 * inv_clusters,
        components as f64 * inv_clusters,
        boundary as f64 * inv_clusters,
        avg_group,
        saho,
        radius as f64 * inv_clusters,
        triangles
    );
    if stuck_clusters > 0 {
        print!("; stuck {stuck_clusters} clusters ({stuck_triangles} triangles)");
    }
    println!();
}

#[derive(Clone)]
struct BoundingBox {
    min: [f32; 3],
    max: [f32; 3],
}

const DUMMY_BOX: BoundingBox = BoundingBox {
    min: [f32::MAX; 3],
    max: [-f32::MAX; 3],
};

fn merge_box(box_: &mut BoundingBox, other: &BoundingBox) {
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
}

fn surface(box_: &BoundingBox) -> f32 {
    let sx = box_.max[0] - box_.min[0];
    let sy = box_.max[1] - box_.min[1];
    let sz = box_.max[2] - box_.min[2];
    sx * sy + sx * sz + sy * sz
}

fn sah_cost_inner(boxes: &[BoundingBox], order: &mut [u32], temp: &mut [u32]) -> f32 {
    let count = order.len();

    let mut total = boxes[order[0] as usize].clone();
    for index in &order[1..] {
        merge_box(&mut total, &boxes[*index as usize]);
    }

    let mut best_axis = None;
    let mut best_bin = 0;
    let mut best_cost = f32::MAX;

    const BINS: usize = 15;

    for axis in 0..3 {
        let extent = total.max[axis] - total.min[axis];
        if extent <= 0.0 {
            continue;
        }

        let mut bins = [DUMMY_BOX; BINS];
        let mut counts = [0usize; BINS];

        for index in order.iter() {
            let box_ = &boxes[*index as usize];
            let p = (box_.min[axis] + box_.max[axis]) * 0.5;
            let bin = ((p - total.min[axis]) / extent * (BINS - 1) as f32 + 0.5) as usize;
            assert!(bin < BINS);

            merge_box(&mut bins[bin], box_);
            counts[bin] += 1;
        }

        let mut laccum = DUMMY_BOX;
        let mut raccum = DUMMY_BOX;
        let mut lcount = 0;
        let mut rcount = 0;
        let mut costs = [0f32; BINS];

        for i in 0..BINS - 1 {
            merge_box(&mut laccum, &bins[i]);
            merge_box(&mut raccum, &bins[BINS - 1 - i]);

            lcount += counts[i];
            costs[i] += if lcount > 0 {
                surface(&laccum) * lcount as f32
            } else {
                0.0
            };
            rcount += counts[BINS - 1 - i];
            costs[BINS - 2 - i] += if rcount > 0 {
                surface(&raccum) * rcount as f32
            } else {
                0.0
            };
        }

        for (i, cost) in costs[..BINS - 1].iter().enumerate() {
            if *cost < best_cost {
                best_cost = *cost;
                best_bin = i;
                best_axis = Some(axis);
            }
        }
    }

    let Some(best_axis) = best_axis else {
        return surface(&total) * count as f32;
    };

    let best_extent = total.max[best_axis] - total.min[best_axis];

    let mut offset0 = 0;
    let mut offset1 = count;

    for index in order.iter() {
        let box_ = &boxes[*index as usize];
        let p = (box_.min[best_axis] + box_.max[best_axis]) * 0.5;
        let bin = ((p - total.min[best_axis]) / best_extent * (BINS - 1) as f32 + 0.5) as usize;
        assert!(bin < BINS);

        if bin <= best_bin {
            temp[offset0] = *index;
            offset0 += 1;
        } else {
            offset1 -= 1;
            temp[offset1] = *index;
        }
    }

    assert_eq!(offset0, offset1);

    if offset0 == 0 || offset0 == count {
        return surface(&total) * count as f32;
    }

    let (orderl, orderr) = order.split_at_mut(offset0);
    let (templ, tempr) = temp.split_at_mut(offset0);

    surface(&total) + sah_cost_inner(boxes, templ, orderl) + sah_cost_inner(boxes, tempr, orderr)
}

fn sah_cost(boxes: &[BoundingBox]) -> f32 {
    if boxes.is_empty() {
        return 0.0;
    }

    let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
    let mut temp = vec![0u32; boxes.len()];

    sah_cost_inner(boxes, &mut order, &mut temp)
}

fn sah_overhead(queue: &[Cluster], groups: &[Vec<i32>], vertices: &[impl Vertex]) -> f32 {
    let clusters = groups.iter().flatten().map(|g| &queue[*g as usize].indices);

    let mut all_tris = Vec::new();
    let mut cluster_tris = Vec::new();
    let mut cluster_boxes = Vec::new();

    let mut sahc = 0f32;

    for cluster in clusters {
        cluster_tris.clear();

        let mut cluster_box = DUMMY_BOX;

        for abc in cluster.chunks_exact(3) {
            let mut box_ = DUMMY_BOX;

            for index in abc {
                let p = vertices[*index as usize].pos();
                merge_box(&mut box_, &BoundingBox { min: p, max: p });
            }

            merge_box(&mut cluster_box, &box_);

            all_tris.push(box_.clone());
            cluster_tris.push(box_);
        }

        sahc += sah_cost(&cluster_tris);
        sahc -= surface(&cluster_box); // box will be accounted for in tlas

        cluster_boxes.push(cluster_box);
    }

    sahc += sah_cost(&cluster_boxes);

    let saht = sah_cost(&all_tris);

    sahc / saht
}
