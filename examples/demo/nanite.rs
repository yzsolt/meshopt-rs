//! This is a playground for experimenting with algorithms necessary for Nanite like hierarchical clustering
//! The code is not optimized, not robust, and not intended for production use.

// For reference, see the original Nanite paper:
// Brian Karis. Nanite: A Deep Dive. 2021

use std::env;
use std::f32::consts::PI;
use std::time::Instant;

use crate::DemoVertex;

use meshopt_rs::{
    Stream,
    cluster::{
        Meshlet, build_meshlets_bound, build_meshlets_flex, build_meshlets_spatial, compute_cluster_bounds,
        compute_sphere_bounds, optimize_meshlet,
    },
    index::generator::generate_vertex_remap_multi,
    partition::partition_clusters,
    simplify::{SimplificationOptions, SimplificationVertexFlags, simplify_sloppy, simplify_with_attributes},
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
const GROUP_SIZE: usize = 8;
const USE_LOCKS: bool = true;
const USE_NORMALS: bool = true;
const USE_RETRY: bool = true;
const USE_SPATIAL: bool = false;
const USE_PERMISSIVE_FALLBACK: bool = true;
const USE_SLOPPY_FALLBACK: bool = false;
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
    const MAX_VERTICES: usize = 192; // TODO: depends on CLUSTER_SIZE, also may want to dial down for mesh shaders
    const MAX_TRIANGLES: usize = CLUSTER_SIZE;
    const MIN_TRIANGLES: usize = (CLUSTER_SIZE / 3) & !3;
    const SPLIT_FACTOR: f32 = 2.0;
    const FILL_WEIGHT: f32 = 0.75;

    let max_meshlets = build_meshlets_bound(indices.len(), MAX_VERTICES, MIN_TRIANGLES);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; max_meshlets * MAX_VERTICES];
    let mut meshlet_triangles = vec![0u8; max_meshlets * MAX_TRIANGLES * 3];

    let count = if USE_SPATIAL {
        build_meshlets_spatial(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            indices,
            vertices,
            MAX_VERTICES,
            MIN_TRIANGLES,
            MAX_TRIANGLES,
            FILL_WEIGHT,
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
            SPLIT_FACTOR,
        )
    };
    meshlets.truncate(count);

    let mut clusters = vec![Cluster::default(); meshlets.len()];

    for (meshlet, cluster) in meshlets.iter().zip(clusters.iter_mut()) {
        optimize_meshlet(
            meshlet.vertices_mut(&mut meshlet_vertices),
            meshlet.triangles_mut(&mut meshlet_triangles),
        );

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

    let mut partitions = vec![Vec::with_capacity(GROUP_SIZE + 4); partition_count];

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
    if target_count > indices.len() {
        return indices.to_vec();
    }

    let mut lod = vec![0u32; indices.len()];

    let mut options = SimplificationOptions::SimplifySparse | SimplificationOptions::SimplifyErrorAbsolute;
    if locks.is_none() {
        options |= SimplificationOptions::SimplifyLockBorder;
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

    if lod.len() > target_count && USE_PERMISSIVE_FALLBACK {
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

    if lod.len() > target_count && USE_SLOPPY_FALLBACK {
        lod.resize(indices.len(), 0);
        let size = simplify_sloppy(&mut lod, indices, vertices, locks, target_count, f32::MAX, error);
        lod.truncate(size);
    }

    lod
}

pub fn nanite(vertices: &[DemoVertex], indices: &[u32]) {
    if env::var("CLRT").is_ok_and(|v| v.parse::<i32>().unwrap_or(0) != 0) {
        return clrt(vertices, indices);
    }

    let mut depth = 0;
    let mut locks = vec![SimplificationVertexFlags::empty(); vertices.len()];

    // for cluster connectivity, we need a position-only remap that maps vertices with the same position to the same index
    // it's more efficient to build it once; unfortunately, meshopt_generateVertexRemap doesn't support stride so we need to use *Multi version
    let mut remap = vec![0u32; vertices.len()];
    let position = Stream::from_slice_with_subset(vertices, 0..std::mem::size_of::<f32>() * 3);
    generate_vertex_remap_multi(&mut remap, Some(indices), &[position]);

    // set up protect bits on UV seams for permissive mode
    if USE_PERMISSIVE_FALLBACK {
        // ... ideally remap[i] should point to the first vertex with the same position, but that's not what we do atm :(
        let mut unremap = vec![0u32; vertices.len()];
        for i in 0..vertices.len() {
            unremap[remap[i] as usize] = i as u32;
        }

        for i in 0..vertices.len() {
            let r = unremap[remap[i] as usize] as usize; // canonical vertex with the same position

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

    println!(
        "ideal lod chain: {:.1} levels",
        ((indices.len() / 3) as f64 / CLUSTER_SIZE as f64).log2()
    );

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
            if groups[i].is_empty() {
                continue; // metis shortcut
            }

            let mut merged = Vec::new();
            for j in 0..groups[i].len() {
                merged.extend_from_slice(clusters[groups[i][j] as usize].indices.as_slice());
            }

            // aim to reduce group size in half
            let target_size = (merged.len() / 3) / 2 * 3;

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

            let mut split = clusterize(vertices, &simplified);

            // update parent bounds and error for all clusters in the group
            // note that all clusters in the group need to switch simultaneously so they have the same bounds
            for j in 0..groups[i].len() {
                assert_eq!(clusters[groups[i][j] as usize].parent.error, f32::MAX);
                clusters[groups[i][j] as usize].parent = groupb.clone();
            }

            for s in &mut split {
                s.self_ = groupb.clone();

                clusters.push(s.clone());
                pending.push(clusters.len() as i32 - 1);

                triangles += s.indices.len() / 3;
            }
        }

        dump_metrics(depth, &clusters, &groups, &remap, &locks, &retry);
        depth += 1;

        if USE_RETRY {
            if triangles < stuck_triangles / 3 {
                break;
            }

            pending.extend_from_slice(&retry);
        }
    }

    let mut lowest_triangles = 0;
    for c in &clusters {
        if c.parent.error == f32::MAX {
            lowest_triangles += c.indices.len() / 3;
        }
    }

    println!("lowest lod: {} triangles", lowest_triangles);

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
        "lod {}: {} clusters ({:.1}% full, {:.1} tri/cl, {:.1} vtx/cl, {:.2} connected, {:.1} boundary, {:.1} partition, {:.6} radius), {} triangles",
        level,
        clusters,
        full_clusters as f64 * inv_clusters * 100.0,
        triangles as f64 * inv_clusters,
        xformed as f64 * inv_clusters,
        components as f64 * inv_clusters,
        boundary as f64 * inv_clusters,
        avg_group,
        radius as f64 * inv_clusters,
        triangles
    );
    if stuck_clusters > 0 {
        print!("; stuck {stuck_clusters} clusters ({stuck_triangles} triangles)");
    }
    println!();
}

// What follows is code for metrics collection of RT impact of clustering on performance; for now this is not integrated with the rest of Nanite example
#[derive(Clone, Default)]
struct BoundingBox {
    min: [f32; 3],
    max: [f32; 3],
    pos: [f32; 3],
}

fn merge_box(box_: &mut BoundingBox, other: &BoundingBox) {
    for k in 0..3 {
        box_.min[k] = box_.min[k].min(other.min[k]);
        box_.max[k] = box_.max[k].max(other.max[k]);
    }
}

fn surface(box_: &BoundingBox) -> f32 {
    let sx = box_.max[0] - box_.min[0];
    let sy = box_.max[1] - box_.min[1];
    let sz = box_.max[2] - box_.min[2];
    sx * sy + sx * sz + sy * sz
}

fn sah_cost_inner(
    boxes: &[BoundingBox],
    axes: [&mut [u32]; 3],
    costs: &mut [f32],
    temp: &mut [u32],
    sides: &mut [u8],
) -> f32 {
    let count = axes[0].len();
    assert!(count > 0);

    if count == 1 {
        return surface(&boxes[axes[0][0] as usize]);
    }

    // for each axis, accumulated SAH cost in forward and backward directions
    let mut accum: [BoundingBox; 6] = std::array::from_fn(|i| {
        let index = if i % 2 == 0 { 0 } else { count - 1 };
        boxes[axes[i / 2][index] as usize].clone()
    });

    for i in 0..count {
        for k in 0..3 {
            merge_box(&mut accum[2 * k + 0], &boxes[axes[k][i] as usize]);
            merge_box(&mut accum[2 * k + 1], &boxes[axes[k][count - 1 - i] as usize]);
        }

        for k in 0..3 {
            costs[i + (2 * k + 0) * count] = surface(&accum[2 * k + 0]);
            costs[i + (2 * k + 1) * count] = surface(&accum[2 * k + 1]);
        }
    }

    // find best split that minimizes SAH
    let mut bestk = None;
    let mut bestsplit = 0;
    let mut bestcost = f32::MAX;

    for i in 0..count - 1 {
        for k in 0..3 {
            // costs[x] = inclusive cost of boxes[0..x]
            let costl = costs[i + (2 * k + 0) * count] * (i + 1) as f32;
            // costs[count-1-x] = inclusive cost of boxes[x..count-1]
            let costr = costs[(count - 1 - (i + 1)) + (2 * k + 1) * count] * (count - (i + 1)) as f32;
            let cost = costl + costr;

            if cost < bestcost {
                bestcost = cost;
                bestk = Some(k);
                bestsplit = i;
            }
        }
    }

    let bestk = bestk.unwrap();
    let total = costs[count - 1];

    // mark sides of split
    for i in 0..bestsplit + 1 {
        sides[axes[bestk][i] as usize] = 0;
    }

    for i in bestsplit + 1..count {
        sides[axes[bestk][i] as usize] = 1;
    }

    // partition all axes into two sides, maintaining order
    for k in 0..3 {
        if k == bestk {
            continue;
        }

        let temp = &mut temp[..count];
        temp.copy_from_slice(axes[k]);

        let mut ptr = [0, bestsplit + 1];

        for t in temp {
            let side = sides[*t as usize] as usize;
            axes[k][ptr[side]] = *t;
            ptr[side] += 1;
        }
    }

    let [orderx, ordery, orderz] = axes;
    let (orderxl, orderxr) = orderx.split_at_mut(bestsplit + 1);
    let (orderyl, orderyr) = ordery.split_at_mut(bestsplit + 1);
    let (orderzl, orderzr) = orderz.split_at_mut(bestsplit + 1);

    let sahl = sah_cost_inner(boxes, [orderxl, orderyl, orderzl], costs, temp, sides);
    let sahr = sah_cost_inner(boxes, [orderxr, orderyr, orderzr], costs, temp, sides);

    total + sahl + sahr
}

fn sah_cost(boxes: &[BoundingBox]) -> f32 {
    let count = boxes.len();

    let mut axes: [Vec<u32>; 3] = std::array::from_fn(|k| {
        let mut axis: Vec<u32> = (0..count as u32).collect();
        axis.sort_by(|lhs, rhs| {
            boxes[*lhs as usize].pos[k]
                .partial_cmp(&boxes[*rhs as usize].pos[k])
                .unwrap()
        });
        axis
    });

    let mut costs = vec![0f32; count * 6];
    let mut temp = vec![0u32; count];
    let mut sides = vec![0u8; count];

    sah_cost_inner(
        boxes,
        axes.each_mut().map(|a| a.as_mut_slice()),
        &mut costs,
        &mut temp,
        &mut sides,
    )
}

fn empty_box() -> BoundingBox {
    BoundingBox {
        min: [f32::MAX; 3],
        max: [-f32::MAX; 3],
        pos: [0.0; 3],
    }
}

fn expand_box(box_: &mut BoundingBox, p: [f32; 3]) {
    for k in 0..3 {
        box_.min[k] = box_.min[k].min(p[k]);
        box_.max[k] = box_.max[k].max(p[k]);
        box_.pos[k] += p[k];
    }
}

fn clrt(vertices: &[impl Vertex], indices: &[u32]) {
    let mut triangles = vec![BoundingBox::default(); indices.len() / 3];

    for (box_, abc) in triangles.iter_mut().zip(indices.chunks_exact(3)) {
        *box_ = empty_box();

        for index in abc {
            expand_box(box_, vertices[*index as usize].pos());
        }

        for k in 0..3 {
            box_.pos[k] /= 3.0;
        }
    }

    let mut all = triangles[0].clone();
    for triangle in &triangles[1..] {
        merge_box(&mut all, triangle);
    }

    let start = Instant::now();

    let sahr = surface(&all);
    let saht = sah_cost(&triangles);

    let middle = Instant::now();

    const USE_SPATIAL: bool = true;
    const MAX_VERTICES: usize = 64;
    const MIN_TRIANGLES: usize = 16;
    const MAX_TRIANGLES: usize = 64;
    const CONE_WEIGHT: f32 = -0.25;
    const SPLIT_FACTOR: f32 = 2.0;
    const FILL_WEIGHT: f32 = 0.5;

    let max_meshlets = build_meshlets_bound(indices.len(), MAX_VERTICES, MIN_TRIANGLES);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; max_meshlets * MAX_VERTICES];
    let mut meshlet_triangles = vec![0u8; max_meshlets * MAX_TRIANGLES * 3];

    let count = if USE_SPATIAL {
        build_meshlets_spatial(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            indices,
            vertices,
            MAX_VERTICES,
            MIN_TRIANGLES,
            MAX_TRIANGLES,
            FILL_WEIGHT,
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
            CONE_WEIGHT,
            SPLIT_FACTOR,
        )
    };
    meshlets.truncate(count);

    let end = Instant::now();

    let mut meshlet_boxes = vec![BoundingBox::default(); meshlets.len()];
    let mut cluster_tris = vec![BoundingBox::default(); MAX_TRIANGLES];

    let mut sahc = 0f32;
    let mut xformed = 0;

    for (meshlet, box_) in meshlets.iter().zip(meshlet_boxes.iter_mut()) {
        let local_vertices = meshlet.vertices(&meshlet_vertices);
        let local_triangles = meshlet.triangles(&meshlet_triangles);

        *box_ = empty_box();

        for index in local_vertices {
            expand_box(box_, vertices[*index as usize].pos());
        }

        for k in 0..3 {
            box_.pos[k] = (box_.max[k] + box_.min[k]) * 0.5;
        }

        for (tri, abc) in cluster_tris.iter_mut().zip(local_triangles.chunks_exact(3)) {
            *tri = empty_box();

            for v in abc {
                expand_box(tri, vertices[local_vertices[*v as usize] as usize].pos());
            }

            for k in 0..3 {
                tri.pos[k] /= 3.0;
            }
        }

        sahc += sah_cost(&cluster_tris[..meshlet.triangle_count as usize]);
        sahc -= surface(box_); // box will be accounted for in tlas

        xformed += meshlet.vertex_count as usize;
    }

    sahc += sah_cost(&meshlet_boxes);

    println!("BLAS SAH {:.6}", saht / sahr);
    println!("CLAS SAH {:.6}", sahc / sahr);
    println!(
        "{} clusters, {:.1} tri/cl, {:.1} vtx/cl, SAH overhead {:.6}",
        meshlet_boxes.len(),
        (indices.len() / 3) as f64 / meshlet_boxes.len() as f64,
        xformed as f64 / meshlet_boxes.len() as f64,
        sahc / saht
    );
    println!(
        "BVH build {:.1} ms, clusterize {:.1} ms",
        (middle - start).as_micros() as f64 / 1000.0,
        (end - middle).as_micros() as f64 / 1000.0
    );
}
