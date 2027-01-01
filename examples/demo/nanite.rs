use std::env;
use std::f32::consts::PI;
use std::io::{BufWriter, Write, stderr};

use crate::DemoVertex;
use crate::clusterlod::{
    ClodBounds, ClodGroup, ClodMesh, ClodNode, clod_build, clod_build_hierarchy, clod_build_hierarchy_bound,
    clod_default_config, clod_default_config_rt,
};

use meshopt_rs::{index::generator::generate_position_remap, vertex::from_slice};

// computes approximate (perspective) projection error of a cluster in screen space (0..1; multiply by screen height to get pixels)
// camera_proj is projection[1][1], or cot(fovy/2); camera_znear is *positive* near plane distance
// for DAG cut to be valid, boundsError must be monotonic: it must return a larger error for parent cluster
// for simplicity, we ignore perspective distortion and use rotationally invariant projection size estimation
fn bounds_error(
    bounds: &ClodBounds,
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

#[derive(Default)]
struct Stats {
    groups: usize,
    clusters: usize,
    triangles: usize,
    vertices: usize,

    full_clusters: usize,
    singleton_groups: usize,

    stuck_clusters: usize,
    stuck_triangles: usize,

    radius: f64,

    indices: Vec<Vec<u32>>, // for detailed connectivity analysis
}

// simulate BVH based LOD cut and return triangle count
#[allow(clippy::too_many_arguments)]
fn count_triangles(
    nodes: &[ClodNode],
    index: u32,
    groups: &[ClodGroup],
    group_clusters: &[(u32, u32)],
    clusters: &[(i32, u32)],
    cx: f32,
    cy: f32,
    cz: f32,
    proj: f32,
    znear: f32,
    threshold: f32,
) -> usize {
    let node = &nodes[index as usize];

    // prune the subtree once it's too detailed
    if bounds_error(&node.bounds, cx, cy, cz, proj, znear) <= threshold {
        return 0;
    }

    let mut tris = 0;

    if node.group < 0 {
        // internal node: recurse into children
        for i in 0..node.child_count {
            tris += count_triangles(
                nodes,
                node.child_offset + i,
                groups,
                group_clusters,
                clusters,
                cx,
                cy,
                cz,
                proj,
                znear,
                threshold,
            );
        }
    } else {
        // leaf node: keep each cluster that is the least detailed one passing the threshold
        let (offset, count) = group_clusters[node.group as usize];
        for (refined, triangles) in &clusters[offset as usize..(offset + count) as usize] {
            if *refined < 0 || bounds_error(&groups[*refined as usize].simplified, cx, cy, cz, proj, znear) <= threshold
            {
                tris += *triangles as usize;
            }
        }
    }

    tris
}

pub fn nanite(vertices: &[DemoVertex], indices: &[u32]) {
    let dump = env::var("DUMP").ok();
    let clrt = env::var("CLRT").ok();

    let mut config = clod_default_config(/* max_triangles= */ 128);

    if let Some(clrt) = &clrt {
        config = clod_default_config_rt(config.max_triangles);
        config.cluster_fill_weight = clrt.parse().unwrap_or(0.0);
    }

    let positions = from_slice(vertices, |v| v.p);

    let mesh = ClodMesh {
        indices,
        positions: &positions,
        attributes: &from_slice(vertices, |v| [v.n[0], v.n[1], v.n[2], v.t[0], v.t[1]]),
        vertex_lock: None,
        attribute_weights: [0.5, 0.5, 0.5, 0.0, 0.0],
        attribute_protect_mask: (1 << 3) | (1 << 4), // protect UV seams, maps to DemoVertex::t
    };

    let mut stats: Vec<Stats> = Vec::new();
    let mut groups: Vec<ClodGroup> = Vec::new();

    let mut group_clusters = Vec::new(); // per group: (offset, count) into cluster_data
    let mut cluster_data = Vec::new(); // per cluster: (ClodCluster::refined, triangle count)

    let mut cut = Vec::new();
    let cut_level: i32 = dump.map_or(-2, |dump| dump.parse().unwrap_or(0));

    // for testing purposes, we can compute a DAG cut from a given viewpoint and dump it as an OBJ
    let mut maxx: f32 = 0.0;
    let mut maxy: f32 = 0.0;
    let mut maxz: f32 = 0.0;
    for v in vertices {
        maxx = maxx.max(v.p[0] * 2.0);
        maxy = maxy.max(v.p[1] * 2.0);
        maxz = maxz.max(v.p[2] * 2.0);
    }

    let threshold = 2e-3; // 2 pixels at 1080p
    let fovy = 60.0f32;
    let znear = 1e-2;
    let proj = 1.0 / (fovy * PI / 180.0 * 0.5).tan();

    clod_build(&config, &mesh, |group, clusters, _| {
        if stats.len() <= group.depth {
            stats.push(Stats::default());
        }

        let level = &mut stats[group.depth];
        let stuck = group.simplified.error == f32::MAX;

        level.groups += 1;
        level.singleton_groups += (clusters.len() == 1) as usize;
        level.clusters += clusters.len();
        if stuck {
            level.stuck_clusters += clusters.len();
        }

        group_clusters.push((cluster_data.len() as u32, clusters.len() as u32));

        for cluster in clusters {
            cluster_data.push((cluster.refined, (cluster.indices.len() / 3) as u32));

            level.triangles += cluster.indices.len() / 3;
            if stuck {
                level.stuck_triangles += cluster.indices.len() / 3;
            }
            level.vertices += cluster.vertex_count;

            level.full_clusters += (cluster.indices.len() == config.max_triangles * 3) as usize;
            level.radius += cluster.bounds.radius as f64;

            level.indices.push(cluster.indices.to_vec());

            // when requesting DAG cut at a given level, we need to render all terminal clusters at lower depth as well
            let depth = group.depth as i32;
            if cut_level >= 0 && (depth == cut_level || (depth < cut_level && stuck)) {
                cut.push(cluster.indices.to_vec());
            }

            // when requesting DAG cut from a viewpoint, we need to check if each cluster is the least detailed cluster that passes the error threshold
            if cut_level == -1
                && (cluster.refined < 0
                    || bounds_error(
                        &groups[cluster.refined as usize].simplified,
                        maxx,
                        maxy,
                        maxz,
                        proj,
                        znear,
                    ) <= threshold)
                && bounds_error(&group.simplified, maxx, maxy, maxz, proj, znear) > threshold
            {
                cut.push(cluster.indices.to_vec());
            }
        }

        level.indices.push(Vec::new()); // mark end of group for measure_boundary

        groups.push(group);
        groups.len() as i32 - 1
    });

    // for cluster connectivity analysis and boundary statistics, we need a position-only remap that maps vertices with the same position to the same index
    let mut remap = vec![0u32; vertices.len()];
    generate_position_remap(&mut remap, &positions);

    let mut used = vec![0i32; vertices.len()];

    let mut lowest_clusters = 0;
    let mut lowest_triangles = 0;

    for (i, level) in stats.iter().enumerate() {
        lowest_clusters += level.stuck_clusters;
        lowest_triangles += level.stuck_triangles;

        let mut connected = 0;
        for cluster in &level.indices {
            connected += measure_components(&mut used, cluster, &remap);
        }

        let boundary = measure_boundary(&mut used, &level.indices, &remap);
        let saho = if clrt.is_some() {
            sah_overhead(&level.indices, vertices)
        } else {
            0.0
        };

        let inv_clusters = 1.0 / level.clusters as f64;

        print!(
            "lod {}: {} clusters ({:.1}% full, {:.1} tri/cl, {:.1} vtx/cl, {:.2} connected, {:.1} boundary, {:.1} partition, {} singletons, {:.3} sah overhead, {:.6} radius), {} triangles",
            i,
            level.clusters,
            level.full_clusters as f64 * inv_clusters * 100.0,
            level.triangles as f64 * inv_clusters,
            level.vertices as f64 * inv_clusters,
            connected as f64 * inv_clusters,
            boundary as f64 * inv_clusters,
            level.clusters as f64 / level.groups as f64,
            level.singleton_groups,
            saho,
            level.radius * inv_clusters,
            level.triangles
        );
        if level.stuck_clusters > 0 && level.clusters > 1 {
            print!(
                "; stuck {} clusters ({} triangles)",
                level.stuck_clusters, level.stuck_triangles
            );
        }
        println!();
    }

    println!("lowest lod: {lowest_clusters} clusters, {lowest_triangles} triangles");

    // build a spatial hierarchy over the groups and use it to compute the cut size from a given viewpoint
    if let Some(last) = groups.last() {
        let node_width = 8;
        let levels = last.depth + 1; // groups are generated in order of increasing depth

        let mut nodes = vec![ClodNode::default(); clod_build_hierarchy_bound(groups.len(), node_width, levels)];
        let size = clod_build_hierarchy(&mut nodes, &groups, node_width, levels);
        nodes.truncate(size);

        // the hierarchy is a forest with one root per level
        let bvh_tris: usize = (0..levels as u32)
            .map(|i| {
                count_triangles(
                    &nodes,
                    i,
                    &groups,
                    &group_clusters,
                    &cluster_data,
                    maxx,
                    maxy,
                    maxz,
                    proj,
                    znear,
                    threshold,
                )
            })
            .sum();
        println!("bvh cut (error {threshold:.3}): {bvh_tris} triangles");
    }

    if cut_level >= -1 {
        let cut_tris: usize = cut.iter().map(|cluster| cluster.len() / 3).sum();

        if cut_level >= 0 {
            println!("cut (level {cut_level}): {cut_tris} triangles");
        } else {
            println!("cut (error {threshold:.3}): {cut_tris} triangles");
        }

        dump_obj(vertices, &cut).expect("failed to dump the cut");
    }
}

// writes clusters as OBJ objects to the standard error
fn dump_obj(vertices: &[DemoVertex], clusters: &[Vec<u32>]) -> std::io::Result<()> {
    let mut out = BufWriter::new(stderr().lock());

    for v in vertices {
        writeln!(out, "v {:.6} {:.6} {:.6}", v.p[0], v.p[1], v.p[2])?;
        writeln!(out, "vn {:.6} {:.6} {:.6}", v.n[0], v.n[1], v.n[2])?;
    }

    for cluster in clusters {
        writeln!(out, "o cluster")?;

        for abc in cluster.chunks_exact(3) {
            let [a, b, c] = [abc[0] + 1, abc[1] + 1, abc[2] + 1];

            writeln!(out, "f {a}//{a} {b}//{b} {c}//{c}")?;
        }
    }

    out.flush()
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

fn measure_boundary(used: &mut [i32], clusters: &[Vec<u32>], remap: &[u32]) -> usize {
    used.fill(-1);

    // mark vertices that are used by multiple groups with -2
    let mut group = 0;

    for cluster in clusters {
        group += cluster.is_empty() as i32;

        for v in cluster {
            let used = &mut used[remap[*v as usize] as usize];

            *used = if *used == -1 || *used == group { group } else { -2 };
        }
    }

    let mut result = 0;

    for cluster in clusters {
        // count vertices that are used by multiple groups and change marks to -1
        for v in cluster {
            let used = &mut used[remap[*v as usize] as usize];

            result += (*used == -2) as usize;
            *used = if *used == -2 { -1 } else { *used };
        }

        // change marks back from -1 to -2 for the next pass
        for v in cluster {
            let used = &mut used[remap[*v as usize] as usize];

            *used = if *used == -1 { -2 } else { *used };
        }
    }

    result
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

fn sah_overhead(clusters: &[Vec<u32>], vertices: &[DemoVertex]) -> f32 {
    let clusters = clusters.iter().filter(|c| !c.is_empty());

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
                let p = vertices[*index as usize].p;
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
