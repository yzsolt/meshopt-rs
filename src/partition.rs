//! **Experimental** cluster partitioning

#[derive(Default)]
struct ClusterAdjacency {
    offsets: Vec<u32>,
    clusters: Vec<u32>,
    shared: Vec<u32>,
}

fn build_cluster_adjacency(
    cluster_indices: &[u32],
    cluster_offsets: &[u32],
    cluster_count: usize,
    used: &mut [u8],
    vertex_count: usize,
) -> ClusterAdjacency {
    let mut adjacency = ClusterAdjacency::default();

    // compute number of clusters referenced by each vertex
    let mut ref_offsets = vec![0u32; vertex_count + 1];

    for i in 0..cluster_count {
        let cluster = &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize];

        for v in cluster {
            let v = *v as usize;
            assert!(v < vertex_count);

            ref_offsets[v] += 1 - used[v] as u32;
            used[v] = 1;
        }

        for v in cluster {
            used[*v as usize] = 0;
        }
    }

    // compute (worst-case) number of adjacent clusters for each cluster
    let mut total_adjacency = 0;

    for i in 0..cluster_count {
        let cluster = &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize];

        let mut count = 0;
        for v in cluster {
            let v = *v as usize;

            // worst case is every vertex has a disjoint cluster list
            count += if used[v] != 0 { 0 } else { ref_offsets[v] as usize - 1 };
            used[v] = 1;
        }

        // ... but only every other cluster can be adjacent in the end
        total_adjacency += count.min(cluster_count - 1);

        for v in cluster {
            used[*v as usize] = 0;
        }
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
        let cluster = &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize];

        for v in cluster {
            let v = *v as usize;

            if used[v] != 0 {
                continue;
            }

            ref_data[ref_offsets[v] as usize] = i as u32;
            ref_offsets[v] += 1;
            used[v] = 1;
        }

        for v in cluster {
            used[*v as usize] = 0;
        }
    }

    // after the previous pass, ref_offsets contain the end of the data for each vertex; shift it forward to get the start
    ref_offsets.copy_within(0..vertex_count, 1);
    ref_offsets[0] = 0;

    // fill cluster adjacency for each cluster...
    adjacency.offsets[0] = 0;

    for i in 0..cluster_count {
        let cluster = &cluster_indices[cluster_offsets[i] as usize..cluster_offsets[i + 1] as usize];

        let adj = &mut adjacency.clusters[adjacency.offsets[i] as usize..];
        let shd = &mut adjacency.shared[adjacency.offsets[i] as usize..];
        let mut count = 0;

        for v in cluster {
            let v = *v as usize;

            if used[v] != 0 {
                continue;
            }

            // merge the entire cluster list of each vertex into current list
            for k in ref_offsets[v]..ref_offsets[v + 1] {
                let c = ref_data[k as usize];
                assert!((c as usize) < cluster_count);

                if c == i as u32 {
                    continue;
                }

                // if the cluster is already in the list, increment the shared count
                let mut found = false;
                for l in 0..count {
                    if adj[l] == c {
                        found = true;
                        shd[l] += 1;
                        break;
                    }
                }

                // .. or append a new cluster
                if !found {
                    adj[count] = c;
                    shd[count] = 1;
                    count += 1;
                }
            }

            used[v] = 1;
        }

        for v in cluster {
            used[*v as usize] = 0;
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

fn count_total(
    groups: &[ClusterGroup],
    id: i32,
    cluster_indices: &[u32],
    cluster_offsets: &[u32],
    used: &mut [u8],
) -> u32 {
    let mut total = 0;

    let mut i = id;
    while i >= 0 {
        for j in cluster_offsets[i as usize]..cluster_offsets[i as usize + 1] {
            let v = cluster_indices[j as usize] as usize;
            total += 1 - used[v] as u32;
            used[v] = 1;
        }

        i = groups[i as usize].next;
    }

    let mut i = id;
    while i >= 0 {
        for j in cluster_offsets[i as usize]..cluster_offsets[i as usize + 1] {
            used[cluster_indices[j as usize] as usize] = 0;
        }

        i = groups[i as usize].next;
    }

    total
}

fn count_shared(groups: &[ClusterGroup], group1: i32, group2: i32, adjacency: &ClusterAdjacency) -> u32 {
    let mut total = 0;

    let mut i1 = group1;
    while i1 >= 0 {
        let mut i2 = group2;
        while i2 >= 0 {
            for adj in adjacency.offsets[i1 as usize]..adjacency.offsets[i1 as usize + 1] {
                if adjacency.clusters[adj as usize] == i2 as u32 {
                    total += adjacency.shared[adj as usize];
                    break;
                }
            }

            i2 = groups[i2 as usize].next;
        }

        i1 = groups[i1 as usize].next;
    }

    total
}

fn pick_group_to_merge(
    groups: &[ClusterGroup],
    id: i32,
    adjacency: &ClusterAdjacency,
    max_partition_size: usize,
) -> Option<i32> {
    assert!(groups[id as usize].size > 0);

    let group_rsqrt = 1.0 / (groups[id as usize].vertices as i32 as f32).sqrt();

    let mut best_group = None;
    let mut best_score = 0.0;

    let mut ci = id;
    while ci >= 0 {
        for adj in adjacency.offsets[ci as usize]..adjacency.offsets[ci as usize + 1] {
            let other = groups[adjacency.clusters[adj as usize] as usize].group;
            if other < 0 {
                continue;
            }

            assert!(groups[other as usize].size > 0);
            if (groups[id as usize].size + groups[other as usize].size) as usize > max_partition_size {
                continue;
            }

            let shared = count_shared(groups, id, other, adjacency);
            let other_rsqrt = 1.0 / (groups[other as usize].vertices as i32 as f32).sqrt();

            // normalize shared count by the expected boundary of each group (+ keeps scoring symmetric)
            let score = shared as i32 as f32 * (group_rsqrt + other_rsqrt);

            if score > best_score {
                best_group = Some(other);
                best_score = score;
            }
        }

        ci = groups[ci as usize].next;
    }

    best_group
}

/// Partitions clusters into groups of similar size, prioritizing grouping clusters that share vertices.
///
/// Returns the total number of partitions. `destination[i]` will contain the partition id for cluster `i`.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the resulting partition data (`cluster_index_counts.len()` elements)
/// * `cluster_indices`: should have the vertex indices referenced by each cluster, stored sequentially
/// * `cluster_index_counts`: should have the number of indices in each cluster; sum of all counts must be equal to `cluster_indices.len()`
/// * `target_partition_size`: target size for each partition, in clusters; the resulting partitions may be smaller or larger
pub fn partition_clusters(
    destination: &mut [u32],
    cluster_indices: &[u32],
    cluster_index_counts: &[u32],
    vertex_count: usize,
    target_partition_size: usize,
) -> usize {
    assert!(target_partition_size > 0);

    let max_partition_size = target_partition_size + target_partition_size * 3 / 8;

    let cluster_count = cluster_index_counts.len();

    let mut used = vec![0u8; vertex_count];

    // build cluster index offsets as a prefix sum
    let mut cluster_offsets = vec![0u32; cluster_count + 1];
    let mut cluster_nextoffset = 0;

    for i in 0..cluster_count {
        assert!(cluster_index_counts[i] > 0);

        cluster_offsets[i] = cluster_nextoffset;
        cluster_nextoffset += cluster_index_counts[i];
    }

    assert_eq!(cluster_nextoffset as usize, cluster_indices.len());
    cluster_offsets[cluster_count] = cluster_indices.len() as u32;

    // build cluster adjacency along with edge weights (shared vertex count)
    let adjacency = build_cluster_adjacency(
        cluster_indices,
        &cluster_offsets,
        cluster_count,
        &mut used,
        vertex_count,
    );

    let mut groups = vec![ClusterGroup::default(); cluster_count];

    let mut order = vec![GroupOrder::default(); cluster_count];
    let mut pending = 0;

    // create a singleton group for each cluster and order them by priority
    for i in 0..cluster_count {
        groups[i].group = i as i32;
        groups[i].next = -1;
        groups[i].size = 1;
        groups[i].vertices = count_total(&groups, i as i32, cluster_indices, &cluster_offsets, &mut used);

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

        let best_group = pick_group_to_merge(&groups, id as i32, &adjacency, max_partition_size);

        // we can't grow the group any more, emit as is
        let Some(best_group) = best_group else {
            continue;
        };

        // compute shared vertices to adjust the total vertices estimate after merging
        let shared = count_shared(&groups, id as i32, best_group, &adjacency);

        // combine groups by linking them together
        assert!(groups[best_group as usize].size > 0);

        let mut i = id;
        while groups[i].next >= 0 {
            i = groups[i].next as usize;
        }
        groups[i].next = best_group;

        // update group sizes; note, the vertex update is an approximation which avoids recomputing the true size via count_total
        let best_group = best_group as usize;

        groups[id].size += groups[best_group].size;
        groups[id].vertices += groups[best_group].vertices;
        groups[id].vertices = if groups[id].vertices > shared {
            groups[id].vertices - shared
        } else {
            1
        };

        groups[best_group].size = 0;
        groups[best_group].vertices = 0;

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

        assert_eq!(partition_clusters(&mut part, &ci, &cc, 13, 1), 4);
        assert_eq!(part, [0, 1, 2, 3]);

        assert_eq!(partition_clusters(&mut part, &ci, &cc, 13, 2), 2);
        assert_eq!(part, [0, 0, 1, 1]);

        assert_eq!(partition_clusters(&mut part, &ci, &cc, 13, 4), 1);
        assert_eq!(part, [0, 0, 0, 0]);
    }

    #[test]
    fn test_partition_overlapping() {
        // all clusters share all vertices, so the vertex estimate of merged groups has to be clamped
        let ci = [0, 1, 2].repeat(8);
        let cc = [3; 8];
        let mut part = [!0; 8];

        assert_eq!(partition_clusters(&mut part, &ci, &cc, 3, 8), 1);
        assert_eq!(part, [0; 8]);
    }

    #[test]
    fn test_partition_empty() {
        assert_eq!(partition_clusters(&mut [], &[], &[], 0, 8), 0);
    }
}
