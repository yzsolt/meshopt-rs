//! This is a playground for experimenting with algorithms necessary for Nanite like hierarchical clustering
//! The code is not optimized, not robust, and not intended for production use.

// For reference, see the original Nanite paper:
// Brian Karis. Nanite: A Deep Dive. 2021

use std::f32::consts::PI;

use meshopt_rs::{
    Stream,
    cluster::{Meshlet, build_meshlets, build_meshlets_bound, compute_cluster_bounds, optimize_meshlet},
    index::generator::generate_vertex_remap_multi,
    partition::partition_clusters,
    simplify::{SimplificationOptions, simplify, simplify_with_attributes},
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
    let mut result = LodBounds::default();

    // we approximate merged bounds center as weighted average of cluster centers
    // (could also use bounds() center, but we can't use bounds() radius so might as well just merge manually)
    let mut weight = 0.0;
    for g in group.iter().map(|g| *g as usize) {
        result.center[0] += clusters[g].self_.center[0] * clusters[g].self_.radius;
        result.center[1] += clusters[g].self_.center[1] * clusters[g].self_.radius;
        result.center[2] += clusters[g].self_.center[2] * clusters[g].self_.radius;
        weight += clusters[g].self_.radius;
    }

    if weight > 0.0 {
        result.center[0] /= weight;
        result.center[1] /= weight;
        result.center[2] /= weight;
    }

    // merged bounds must strictly contain all cluster bounds
    result.radius = 0.0;
    for g in group.iter().map(|g| *g as usize) {
        let dx = clusters[g].self_.center[0] - result.center[0];
        let dy = clusters[g].self_.center[1] - result.center[1];
        let dz = clusters[g].self_.center[2] - result.center[2];
        result.radius = result
            .radius
            .max(clusters[g].self_.radius + (dx * dx + dy * dy + dz * dz).sqrt());
    }

    // merged bounds error must be conservative wrt cluster errors
    result.error = 0.0;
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

    let max_meshlets = build_meshlets_bound(indices.len(), MAX_VERTICES, MAX_TRIANGLES);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; max_meshlets * MAX_VERTICES];
    let mut meshlet_triangles = vec![0u8; max_meshlets * MAX_TRIANGLES * 3];

    let count = build_meshlets(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        indices,
        vertices,
        MAX_VERTICES,
        MAX_TRIANGLES,
        0.0,
    );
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

fn partition(clusters: &[Cluster], pending: &[i32], remap: &[u32]) -> Vec<Vec<i32>> {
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
        remap.len(),
        GROUP_SIZE,
    );

    let mut partitions = vec![Vec::with_capacity(GROUP_SIZE + 4); partition_count];

    for (p, part) in pending.iter().zip(&cluster_part) {
        partitions[*part as usize].push(*p);
    }

    partitions
}

fn lock_boundary(locks: &mut [bool], groups: &[Vec<i32>], clusters: &[Cluster], remap: &[u32]) {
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

    // note: we need to consistently lock all vertices with the same position to avoid holes
    for i in 0..locks.len() {
        let r = remap[i];

        locks[i] = (groupmap[r as usize] == -2) as bool;
    }
}

fn simplify2<V>(
    vertices: &[V],
    indices: &[u32],
    locks: Option<&[bool]>,
    target_count: usize,
    error: Option<&mut f32>,
) -> Vec<u32>
where
    V: Vertex<0> + Vertex<3>,
{
    if target_count > indices.len() {
        return indices.to_vec();
    }

    let mut lod = vec![0u32; indices.len()];
    let options = SimplificationOptions::SimplifySparse | SimplificationOptions::SimplifyErrorAbsolute;
    let normal_weights = [0.5f32, 0.5, 0.5];
    let size = if USE_NORMALS {
        simplify_with_attributes::<_, 3>(
            &mut lod,
            indices,
            vertices,
            &normal_weights,
            locks,
            target_count,
            f32::MAX,
            options,
            error,
        )
    } else if let Some(locks) = locks {
        simplify_with_attributes(
            &mut lod,
            indices,
            vertices,
            &[],
            Some(locks),
            target_count,
            f32::MAX,
            options,
            error,
        )
    } else {
        simplify(
            &mut lod,
            indices,
            vertices,
            target_count,
            f32::MAX,
            options | SimplificationOptions::SimplifyLockBorder,
            error,
        )
    };
    lod.truncate(size);

    lod
}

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

fn measure_unique(used: &mut [i32], indices: &[u32], locks: Option<&[bool]>) -> usize {
    for index in indices {
        used[*index as usize] = 1;
    }

    let mut vertices = 0;

    for index in indices {
        let v = *index as usize;
        vertices += (used[v] != 0 && locks.is_none_or(|locks| locks[v])) as usize;
        used[v] = 0;
    }

    vertices
}

pub fn nanite<V>(vertices: &[V], indices: &[u32])
where
    V: Vertex<0> + Vertex<3>,
{
    let mut depth = 0;
    let mut locks = vec![false; vertices.len()];
    let mut parents = vec![0i32; vertices.len()];

    // for cluster connectivity, we need a position-only remap that maps vertices with the same position to the same index
    // it's more efficient to build it once; unfortunately, meshopt_generateVertexRemap doesn't support stride so we need to use *Multi version
    let mut remap = vec![0u32; vertices.len()];
    let position = Stream::from_slice_with_subset(vertices, 0..std::mem::size_of::<f32>() * 3);
    generate_vertex_remap_multi(&mut remap, Some(indices), &[position]);

    // initial clusterization splits the original mesh
    let mut clusters = clusterize(vertices, indices);
    for cluster in &mut clusters {
        cluster.self_ = bounds(vertices, &cluster.indices, 0.0);
    }

    let mut components_initial = 0;
    let mut xformed_initial = 0;
    for cluster in &clusters {
        components_initial += measure_components(&mut parents, &cluster.indices, &remap);
        xformed_initial += measure_unique(&mut parents, &cluster.indices, None);
    }

    println!(
        "ideal lod chain: {:.1} levels",
        ((indices.len() / 3) as f64 / CLUSTER_SIZE as f64).log2()
    );

    println!(
        "lod 0: {} clusters ({:.1} tri/cl, {:.1} vtx/cl, {:.2} connected), {} triangles",
        clusters.len(),
        (indices.len() / 3) as f64 / clusters.len() as f64,
        xformed_initial as f64 / clusters.len() as f64,
        components_initial as f64 / clusters.len() as f64,
        indices.len() / 3
    );

    let mut pending: Vec<_> = (0..clusters.len() as i32).collect();

    // merge and simplify clusters until we can't merge anymore
    while pending.len() > 1 {
        let groups = partition(&clusters, &pending, &remap);
        let avg_group = pending.len() as f64 / groups.len() as f64;

        pending.clear();

        let mut retry = Vec::new();

        let mut triangles = 0;
        let mut stuck_triangles = 0;
        let mut single_clusters = 0;
        let mut stuck_clusters = 0;
        let mut full_clusters = 0;
        let mut components_lod = 0;
        let mut xformed_lod = 0;
        let mut boundary_lod = 0;

        if USE_LOCKS {
            lock_boundary(&mut locks, &groups, &clusters, &remap);
        }

        // every group needs to be simplified now
        for i in 0..groups.len() {
            if groups[i].is_empty() {
                continue; // metis shortcut
            }

            if groups[i].len() == 1 {
                #[cfg(feature = "trace")]
                println!(
                    "stuck cluster: singleton with {} triangles",
                    clusters[groups[i][0] as usize].indices.len() / 3
                );

                single_clusters += 1;
                stuck_clusters += 1;
                stuck_triangles += clusters[groups[i][0] as usize].indices.len() / 3;
                retry.push(groups[i][0]);
                continue;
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
            if simplified.len() as f32 > merged.len() as f32 * SIMPLIFY_THRESHOLD
                || simplified.len() / (CLUSTER_SIZE * 3) >= merged.len() / (CLUSTER_SIZE * 3)
            {
                #[cfg(feature = "trace")]
                println!(
                    "stuck cluster: simplified {} => {} over threshold",
                    merged.len() / 3,
                    simplified.len() / 3
                );

                stuck_clusters += 1;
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
                full_clusters += (s.indices.len() == CLUSTER_SIZE * 3) as usize;
                components_lod += measure_components(&mut parents, &s.indices, &remap);
                xformed_lod += measure_unique(&mut parents, &s.indices, None);
                boundary_lod += if USE_LOCKS {
                    measure_unique(&mut parents, &s.indices, Some(&locks))
                } else {
                    0
                };
            }
        }

        let inv_clusters = if pending.is_empty() {
            0.0
        } else {
            1.0 / pending.len() as f64
        };

        depth += 1;
        print!(
            "lod {}: {} clusters ({:.1}% full, {:.1} tri/cl, {:.1} vtx/cl, {:.2} connected, {:.1} boundary, {:.1} partition), {} triangles",
            depth,
            pending.len(),
            full_clusters as f64 * inv_clusters * 100.0,
            triangles as f64 * inv_clusters,
            xformed_lod as f64 * inv_clusters,
            components_lod as f64 * inv_clusters,
            boundary_lod as f64 * inv_clusters,
            avg_group,
            triangles
        );
        if stuck_clusters > 0 {
            print!("; stuck {stuck_clusters} clusters ({single_clusters} single, {stuck_triangles} triangles)");
        }
        println!();

        if USE_RETRY {
            if triangles < stuck_triangles / 3 {
                break;
            }

            pending.extend_from_slice(&retry);
        }
    }

    let mut total_triangles = 0;
    let mut lowest_triangles = 0;
    for c in &clusters {
        total_triangles += c.indices.len() / 3;
        if c.parent.error == f32::MAX {
            lowest_triangles += c.indices.len() / 3;
        }
    }

    println!("total: {total_triangles} triangles in {} clusters", clusters.len());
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
