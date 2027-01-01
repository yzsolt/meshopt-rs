//! Cluster partitioning

// This work is based on:
// Takio Kurita. An efficient agglomerative clustering algorithm using a heap. 1991

use crate::INVALID_INDEX;
use crate::vertex::Vertex;

// To avoid excessive recursion for malformed inputs, we switch to bisection after some depth
const MERGE_DEPTH_CUTOFF: i32 = 40;

#[derive(Default)]
struct ClusterAdjacency {
    offsets: Vec<u32>,
    clusters: Vec<u32>,
    shared: Vec<u32>,
}

fn filter_cluster_indices(
    data: &mut [u32],
    offsets: &mut [u32],
    cluster_indices: &[u32],
    cluster_index_counts: &[u32],
    used: &mut [u8],
    vertex_count: usize,
) {
    let mut cluster_start = 0;
    let mut cluster_write = 0;

    for (i, cluster_index_count) in cluster_index_counts.iter().enumerate() {
        let cluster_index_count = *cluster_index_count as usize;

        offsets[i] = cluster_write as u32;

        // copy cluster indices, skipping duplicates
        for v in &cluster_indices[cluster_start..cluster_start + cluster_index_count] {
            assert!((*v as usize) < vertex_count);

            data[cluster_write] = *v;
            cluster_write += 1 - used[*v as usize] as usize;
            used[*v as usize] = 1;
        }

        // reset used flags for the next cluster
        for v in &data[offsets[i] as usize..cluster_write] {
            used[*v as usize] = 0;
        }

        cluster_start += cluster_index_count;
    }

    assert_eq!(cluster_start, cluster_indices.len());
    assert!(cluster_write <= cluster_indices.len());
    offsets[cluster_index_counts.len()] = cluster_write as u32;
}

fn compute_cluster_bounds<V>(indices: &[u32], vertices: &[V], out_center: &mut [f32; 3]) -> f32
where
    V: Vertex,
{
    let mut center = [0f32; 3];

    // approximate center of the cluster by averaging all vertex positions
    for v in indices {
        let p = vertices[*v as usize].pos();

        center[0] += p[0];
        center[1] += p[1];
        center[2] += p[2];
    }

    // note: technically clusters can't be empty per partition_clusters but we check for a division by zero in case that changes
    if !indices.is_empty() {
        center[0] /= indices.len() as f32;
        center[1] /= indices.len() as f32;
        center[2] /= indices.len() as f32;
    }

    // compute radius of the bounding sphere for each cluster
    let mut radiussq = 0f32;

    for v in indices {
        let p = vertices[*v as usize].pos();

        let d2 = (p[0] - center[0]) * (p[0] - center[0])
            + (p[1] - center[1]) * (p[1] - center[1])
            + (p[2] - center[2]) * (p[2] - center[2]);

        radiussq = if radiussq < d2 { d2 } else { radiussq };
    }

    *out_center = center;
    radiussq.sqrt()
}

fn build_cluster_adjacency(
    cluster_indices: &[u32],
    cluster_offsets: &[u32],
    cluster_count: usize,
    vertex_count: usize,
) -> ClusterAdjacency {
    let mut adjacency = ClusterAdjacency::default();

    // compute number of clusters referenced by each vertex
    let mut ref_offsets = vec![0u32; vertex_count + 1];

    for i in 0..cluster_count {
        for v in &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize] {
            ref_offsets[*v as usize] += 1;
        }
    }

    // compute (worst-case) number of adjacent clusters for each cluster
    let mut total_adjacency = 0;

    for i in 0..cluster_count {
        let mut count = 0;

        // worst case is every vertex has a disjoint cluster list
        for v in &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize] {
            count += ref_offsets[*v as usize] as usize - 1;
        }

        // ... but only every other cluster can be adjacent in the end
        total_adjacency += count.min(cluster_count - 1);
    }

    // we can now allocate adjacency buffers
    adjacency.offsets = vec![0; cluster_count + 1];
    adjacency.clusters = vec![0; total_adjacency];
    adjacency.shared = vec![0; total_adjacency];

    // convert ref counts to offsets
    let mut total_refs = 0;

    for offset in &mut ref_offsets[0..vertex_count] {
        let count = *offset;
        *offset = total_refs;
        total_refs += count;
    }

    let mut ref_data = vec![0u32; total_refs as usize];

    // fill cluster refs for each vertex
    for i in 0..cluster_count {
        for v in &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize] {
            let offset = &mut ref_offsets[*v as usize];

            ref_data[*offset as usize] = i as u32;
            *offset += 1;
        }
    }

    // after the previous pass, ref_offsets contain the end of the data for each vertex; shift it forward to get the start
    ref_offsets.copy_within(0..vertex_count, 1);
    ref_offsets[0] = 0;

    let mut slots = vec![INVALID_INDEX; cluster_count];

    // fill cluster adjacency for each cluster...
    adjacency.offsets[0] = 0;

    for i in 0..cluster_count {
        let cluster = &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize];

        let adj = &mut adjacency.clusters[adjacency.offsets[i] as usize..];
        let shd = &mut adjacency.shared[adjacency.offsets[i] as usize..];
        let mut count = 0;

        for v in cluster {
            let v = *v as usize;

            // merge the entire cluster list of each vertex into current list
            for k in ref_offsets[v]..ref_offsets[v + 1] {
                let c = ref_data[k as usize];
                assert!((c as usize) < cluster_count);

                if c == i as u32 {
                    continue;
                }

                // if the cluster is already in the list, increment the shared count
                // we do not need to clear slots across clusters due to adj[slot] confirmation check
                let slot = slots[c as usize] as usize;

                if slot < count && adj[slot] == c {
                    shd[slot] += 1;
                } else {
                    slots[c as usize] = count as u32;
                    adj[count] = c;
                    shd[count] = 1;
                    count += 1;
                }
            }
        }

        // mark the end of the adjacency list; the next cluster will start there as well
        adjacency.offsets[i + 1] = adjacency.offsets[i] + count as u32;
    }

    assert!(adjacency.offsets[cluster_count] as usize <= total_adjacency);

    adjacency
}

#[derive(Clone, Default)]
struct ClusterGroup {
    group: i32,
    next: i32,
    size: u32, // 0 unless root
    vertices: u32,

    center: [f32; 3],
    radius: f32,
}

#[derive(Clone, Copy, Default)]
struct GroupOrder {
    id: u32,
    order: i32,
}

fn heap_push(heap: &mut [GroupOrder], mut size: usize, item: GroupOrder) {
    // insert a new element at the end (breaks heap invariant)
    heap[size] = item;
    size += 1;

    // bubble up the new element to its correct position
    let mut i = size - 1;
    while i > 0 && heap[i].order < heap[(i - 1) / 2].order {
        let p = (i - 1) / 2;

        heap.swap(i, p);
        i = p;
    }
}

fn heap_pop(heap: &mut [GroupOrder], mut size: usize) -> GroupOrder {
    assert!(size > 0);
    let top = heap[0];

    // move the last element to the top (breaks heap invariant)
    size -= 1;
    heap[0] = heap[size];

    // bubble down the new top element to its correct position
    let mut i = 0;
    while i * 2 + 1 < size {
        // find the smallest child
        let mut j = i * 2 + 1;
        j += (j + 1 < size && heap[j + 1].order < heap[j].order) as usize;

        // if the parent is already smaller than both children, we're done
        if heap[j].order >= heap[i].order {
            break;
        }

        // otherwise, swap the parent and child and continue
        heap.swap(i, j);
        i = j;
    }

    top
}

fn merge_bounds(target: &mut ClusterGroup, source: &ClusterGroup) {
    let r1 = target.radius;
    let r2 = source.radius;
    let dx = source.center[0] - target.center[0];
    let dy = source.center[1] - target.center[1];
    let dz = source.center[2] - target.center[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();

    if d + r1 < r2 {
        target.center = source.center;
        target.radius = source.radius;
        return;
    }

    if d + r2 > r1 {
        let k = if d > 0.0 { (d + r2 - r1) / (2.0 * d) } else { 0.0 };

        target.center[0] += dx * k;
        target.center[1] += dy * k;
        target.center[2] += dz * k;
        target.radius = (d + r2 + r1) / 2.0;
    }
}

fn bounds_score(target: &ClusterGroup, source: &ClusterGroup) -> f32 {
    let r1 = target.radius;
    let r2 = source.radius;
    let dx = source.center[0] - target.center[0];
    let dy = source.center[1] - target.center[1];
    let dz = source.center[2] - target.center[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();

    let mr = if d + r1 < r2 {
        r2
    } else if d + r2 < r1 {
        r1
    } else {
        (d + r2 + r1) / 2.0
    };

    if mr > 0.0 { r1 / mr } else { 0.0 }
}

fn pick_group_to_merge(
    groups: &[ClusterGroup],
    id: i32,
    adjacency: &ClusterAdjacency,
    max_partition_size: usize,
    use_bounds: bool,
    shared_acc: &mut [u32],
) -> Option<(i32, u32)> {
    assert!(groups[id as usize].size > 0);

    let group_rsqrt = 1.0 / (groups[id as usize].vertices as i32 as f32).sqrt();

    let mut best_group = None;
    let mut best_score = 0.0;

    // compute shared count based on underlying clusters for every adjacent group
    // note: we assume shared_acc only contains zeros on input
    let mut ci = id;
    while ci >= 0 {
        for adj in adjacency.offsets[ci as usize]..adjacency.offsets[ci as usize + 1] {
            let other = groups[adjacency.clusters[adj as usize] as usize].group;
            if other >= 0 {
                shared_acc[other as usize] += adjacency.shared[adj as usize];
            }
        }

        ci = groups[ci as usize].next;
    }

    // score each adjacent group and pick the best one; resets shared_acc in the process
    let mut ci = id;
    while ci >= 0 {
        for adj in adjacency.offsets[ci as usize]..adjacency.offsets[ci as usize + 1] {
            let other = groups[adjacency.clusters[adj as usize] as usize].group;
            if other < 0 || shared_acc[other as usize] == 0 {
                continue;
            }

            // note: we reset shared_acc here to make sure the next invocation sees zero inputs; it's important that this is done before any early outs
            let shared = shared_acc[other as usize];
            shared_acc[other as usize] = 0;

            assert!(groups[other as usize].size > 0);
            if (groups[id as usize].size + groups[other as usize].size) as usize > max_partition_size {
                continue;
            }

            let other_rsqrt = 1.0 / (groups[other as usize].vertices as i32 as f32).sqrt();

            // normalize shared count by the expected boundary of each group (+ keeps scoring symmetric)
            let mut score = shared as i32 as f32 * (group_rsqrt + other_rsqrt);

            // incorporate spatial score to favor merging nearby groups
            if use_bounds {
                score *= 1.0 + 0.4 * bounds_score(&groups[id as usize], &groups[other as usize]);
            }

            if score > best_score {
                best_group = Some((other, shared));
                best_score = score;
            }
        }

        ci = groups[ci as usize].next;
    }

    best_group
}

fn merge_leaf(groups: &mut [ClusterGroup], order: &[u32], target_partition_size: usize, max_partition_size: usize) {
    for id in order {
        let id = *id as usize;
        if groups[id].size == 0 || groups[id].size as usize >= target_partition_size {
            continue;
        }

        let mut best_score = -1.0;
        let mut best_group = None;

        for other in order {
            let other = *other as usize;
            if id == other || groups[other].size == 0 {
                continue;
            }

            if (groups[id].size + groups[other].size) as usize > max_partition_size {
                continue;
            }

            // favor merging nearby groups
            let score = bounds_score(&groups[id], &groups[other]);

            if score > best_score {
                best_score = score;
                best_group = Some(other);
            }
        }

        // merge id *into* best_group; that way, we may merge more groups into the same best_group, maximizing the chance of reaching target
        if let Some(best_group) = best_group {
            // combine groups by linking them together
            let mut tail = best_group;
            while groups[tail].next >= 0 {
                tail = groups[tail].next as usize;
            }

            groups[tail].next = id as i32;

            // update group sizes; note, we omit vertices update for simplicity as it's not used for spatial merge
            groups[best_group].size += groups[id].size;
            groups[id].size = 0;

            // merge bounding spheres
            let source = groups[id].clone();
            merge_bounds(&mut groups[best_group], &source);
            groups[id].radius = 0.0;
        }
    }
}

fn merge_partition(order: &mut [u32], groups: &[ClusterGroup], axis: usize, pivot: f32) -> usize {
    let mut m = 0;

    // invariant: elements in range [0, m) are < pivot, elements in range [m, i) are >= pivot
    for i in 0..order.len() {
        let v = groups[order[i] as usize].center[axis];

        // swap(m, i) unconditionally
        order.swap(m, i);

        // when v >= pivot, we swap i with m without advancing it, preserving invariants
        m += (v < pivot) as usize;
    }

    m
}

fn merge_spatial(
    groups: &mut [ClusterGroup],
    order: &mut [u32],
    target_partition_size: usize,
    max_partition_size: usize,
    leaf_size: usize,
    depth: i32,
) {
    let count = order.len();

    let mut total = 0;
    for id in order.iter() {
        total += groups[*id as usize].size as usize;
    }

    if total <= max_partition_size || count <= leaf_size {
        return merge_leaf(groups, order, target_partition_size, max_partition_size);
    }

    let mut mean = [0f32; 3];
    let mut vars = [0f32; 3];
    let mut runc = 1.0;
    let mut runs = 1.0;

    // gather statistics on the points in the subtree using Welford's algorithm
    for id in order.iter() {
        let point = &groups[*id as usize].center;

        for k in 0..3 {
            let delta = point[k] - mean[k];
            mean[k] += delta * runs;
            vars[k] += delta * (point[k] - mean[k]);
        }

        runc += 1.0;
        runs = 1.0 / runc;
    }

    // split axis is one where the variance is largest
    let axis = if vars[0] >= vars[1] && vars[0] >= vars[2] {
        0
    } else if vars[1] >= vars[2] {
        1
    } else {
        2
    };

    let split = mean[axis];
    let mut middle = merge_partition(order, groups, axis, split);

    // enforce balance for degenerate partitions
    // this also ensures recursion depth is bounded on pathological inputs
    if middle <= leaf_size / 2 || count - middle <= leaf_size / 2 || depth >= MERGE_DEPTH_CUTOFF {
        middle = count / 2;
    }

    let (left, right) = order.split_at_mut(middle);

    // recursion depth is logarithmic and bounded due to max depth check above
    merge_spatial(
        groups,
        left,
        target_partition_size,
        max_partition_size,
        leaf_size,
        depth + 1,
    );
    merge_spatial(
        groups,
        right,
        target_partition_size,
        max_partition_size,
        leaf_size,
        depth + 1,
    );
}

/// Partitions clusters into groups of similar size, prioritizing grouping clusters that share vertices or are close to each other.
/// When vertices are not provided, only clusters that share vertices will be grouped together, which may result in small partitions for some inputs.
///
/// Returns the total number of partitions. `destination[i]` will contain the partition id for cluster `i`.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the resulting partition data (`cluster_index_counts.len()` elements)
/// * `cluster_indices`: should have the vertex indices referenced by each cluster, stored sequentially
/// * `cluster_index_counts`: should have the number of indices in each cluster; sum of all counts must be equal to `cluster_indices.len()`
/// * `vertices`: can be `None`; when it's not `None`, their positions are used to group clusters that are close to each other
/// * `target_partition_size`: target size for each partition, in clusters; the resulting partitions may be smaller or larger (up to target + target/3)
pub fn partition_clusters<V>(
    destination: &mut [u32],
    cluster_indices: &[u32],
    cluster_index_counts: &[u32],
    vertices: Option<&[V]>,
    vertex_count: usize,
    target_partition_size: usize,
) -> usize
where
    V: Vertex,
{
    assert!(target_partition_size > 0);

    let max_partition_size = target_partition_size + target_partition_size / 3;

    let cluster_count = cluster_index_counts.len();

    let mut used = vec![0u8; vertex_count];

    let mut cluster_newindices = vec![0u32; cluster_indices.len()];
    let mut cluster_offsets = vec![0u32; cluster_count + 1];

    // make new cluster index list that filters out duplicate indices
    filter_cluster_indices(
        &mut cluster_newindices,
        &mut cluster_offsets,
        cluster_indices,
        cluster_index_counts,
        &mut used,
        vertex_count,
    );
    let cluster_indices = &cluster_newindices[..];

    // build cluster adjacency along with edge weights (shared vertex count)
    let adjacency = build_cluster_adjacency(cluster_indices, &cluster_offsets, cluster_count, vertex_count);

    let mut groups = vec![ClusterGroup::default(); cluster_count];

    let mut order = vec![GroupOrder::default(); cluster_count];
    let mut pending = 0;

    let mut shared_acc = vec![0u32; cluster_count];

    // create a singleton group for each cluster and order them by priority
    for i in 0..cluster_count {
        groups[i].group = i as i32;
        groups[i].next = -1;
        groups[i].size = 1;
        groups[i].vertices = cluster_offsets[i + 1] - cluster_offsets[i];
        assert!(groups[i].vertices > 0);

        // compute bounding sphere for each cluster if positions are provided
        if let Some(vertices) = vertices {
            groups[i].radius = compute_cluster_bounds(
                &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize],
                vertices,
                &mut groups[i].center,
            );
        }

        let item = GroupOrder {
            id: i as u32,
            order: groups[i].vertices as i32,
        };

        heap_push(&mut order, pending, item);
        pending += 1;
    }

    // iteratively merge the smallest group with the best group
    while pending > 0 {
        let mut top = heap_pop(&mut order, pending);
        pending -= 1;

        let id = top.id as usize;

        // this group was merged into another group earlier
        if groups[id].size == 0 {
            continue;
        }

        // disassociate clusters from the group to prevent them from being merged again; we will re-associate them if the group is reinserted
        let mut i = id as i32;
        while i >= 0 {
            assert_eq!(groups[i as usize].group, id as i32);
            groups[i as usize].group = -1;

            i = groups[i as usize].next;
        }

        // the group is large enough, emit as is
        if groups[id].size as usize >= target_partition_size {
            continue;
        }

        let best_group = pick_group_to_merge(
            &groups,
            id as i32,
            &adjacency,
            max_partition_size,
            /* use_bounds= */ vertices.is_some(),
            &mut shared_acc,
        );

        // we can't grow the group any more, emit as is
        let Some((best_group, best_shared)) = best_group else {
            continue;
        };

        // combine groups by linking them together
        let mut tail = id;
        while groups[tail].next >= 0 {
            tail = groups[tail].next as usize;
        }

        groups[tail].next = best_group;

        // update group sizes; note, the vertex update is a O(1) approximation which avoids recomputing the true size
        let best_group = best_group as usize;

        groups[id].size += groups[best_group].size;
        groups[id].vertices += groups[best_group].vertices;
        groups[id].vertices = if groups[id].vertices > best_shared {
            groups[id].vertices - best_shared
        } else {
            1
        };

        groups[best_group].size = 0;
        groups[best_group].vertices = 0;

        // merge bounding spheres if bounds are available
        if vertices.is_some() {
            let source = groups[best_group].clone();
            merge_bounds(&mut groups[id], &source);
            groups[best_group].radius = 0.0;
        }

        // re-associate all clusters back to the merged group
        let mut i = id as i32;
        while i >= 0 {
            groups[i as usize].group = id as i32;

            i = groups[i as usize].next;
        }

        top.order = groups[id].vertices as i32;
        heap_push(&mut order, pending, top);
        pending += 1;
    }

    // if vertex positions are provided, we do a final pass to see if we can merge small groups based on spatial locality alone
    if vertices.is_some() {
        let mut merge_order: Vec<u32> = (0..cluster_count as u32)
            .filter(|i| groups[*i as usize].size > 0)
            .collect();

        merge_spatial(
            &mut groups,
            &mut merge_order,
            target_partition_size,
            max_partition_size,
            /* leaf_size= */ 8,
            0,
        );
    }

    // output each remaining group
    let mut next_group = 0;

    for i in 0..cluster_count {
        if groups[i].size == 0 {
            continue;
        }

        let mut j = i as i32;
        while j >= 0 {
            destination[j as usize] = next_group as u32;

            j = groups[j as usize].next;
        }

        next_group += 1;
    }

    assert!(next_group <= cluster_count);
    next_group
}

#[cfg(test)]
mod test {
    use super::*;

    const NO_VERTICES: Option<&[[f32; 3]]> = None;

    #[test]
    fn test_partition_basic() {
        // 0   1   2
        //     3
        // 4 5 6 7 8
        //     9
        // 10 11  12
        #[rustfmt::skip]
        let ci = [
            0, 1, 3, 4, 5, 6,
            1, 2, 3, 6, 7, 8,
            4, 5, 6, 9, 10, 11,
            6, 7, 8, 9, 11, 12,
        ];

        let cc = [6; 4];
        let mut part = [0; 4];

        assert_eq!(partition_clusters(&mut part, &ci, &cc, NO_VERTICES, 13, 1), 4);
        assert_eq!(part, [0, 1, 2, 3]);

        assert_eq!(partition_clusters(&mut part, &ci, &cc, NO_VERTICES, 13, 2), 2);
        assert_eq!(part, [0, 0, 1, 1]);

        assert_eq!(partition_clusters(&mut part, &ci, &cc, NO_VERTICES, 13, 4), 1);
        assert_eq!(part, [0, 0, 0, 0]);
    }

    #[test]
    fn test_partition_spatial() {
        #[rustfmt::skip]
        let ci = [
            0, 1, 2,
            0, 3, 4,
            0, 5, 6,
        ];

        let vb = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ];

        let cc = [3; 3];
        let mut part = [0; 3];

        assert_eq!(partition_clusters(&mut part, &ci, &cc, NO_VERTICES, 7, 2), 2);
        assert_eq!(part, [0, 0, 1]);

        assert_eq!(partition_clusters(&mut part, &ci, &cc, Some(&vb), 7, 2), 2);
        assert_eq!(part, [0, 1, 0]);
    }

    #[test]
    fn test_partition_spatial_merge() {
        #[rustfmt::skip]
        let ci = [
            0, 1, 2,
            3, 4, 5,
            6, 7, 8,
        ];

        let vb = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [10.0, 2.0, 0.0],
        ];

        let cc = [3; 3];
        let mut part = [0; 3];

        assert_eq!(partition_clusters(&mut part, &ci, &cc, NO_VERTICES, 9, 2), 3);
        assert_eq!(part, [0, 1, 2]);

        assert_eq!(partition_clusters(&mut part, &ci, &cc, Some(&vb), 9, 2), 2);
        assert_eq!(part, [0, 0, 1]);
    }

    #[test]
    fn test_partition_overlapping() {
        // all clusters share all vertices, so the vertex estimate of merged groups has to be clamped
        let ci = [0, 1, 2].repeat(8);
        let cc = [3; 8];
        let mut part = [!0; 8];

        assert_eq!(partition_clusters(&mut part, &ci, &cc, NO_VERTICES, 3, 8), 1);
        assert_eq!(part, [0; 8]);
    }

    #[test]
    fn test_partition_empty() {
        assert_eq!(partition_clusters(&mut [], &[], &[], NO_VERTICES, 0, 8), 0);
    }
}
