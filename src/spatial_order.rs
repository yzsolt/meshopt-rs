//! Spatial sorting

use crate::Vector3;
use crate::vertex::{VertexAttribSource, calc_pos_extents, from_slice};

// "Insert" two 0 bits after each of the 20 low bits of x
#[inline(always)]
#[rustfmt::skip]
fn part_1_by_2(mut x: u64) -> u64 {
    x &= 0x000fffff;                          // x = ---- ---- ---- ---- ---- ---- ---- ---- ---- ---- ---- jihg fedc ba98 7654 3210
    x = (x ^ (x << 32)) & 0x000f00000000ffff; // x = ---- ---- ---- jihg ---- ---- ---- ---- ---- ---- ---- ---- fedc ba98 7654 3210
    x = (x ^ (x << 16)) & 0x000f0000ff0000ff; // x = ---- ---- ---- jihg ---- ---- ---- ---- fedc ba98 ---- ---- ---- ---- 7654 3210
    x = (x ^ (x << 8)) & 0x000f00f00f00f00f;  // x = ---- ---- ---- jihg ---- ---- fedc ---- ---- ba98 ---- ---- 7654 ---- ---- 3210
    x = (x ^ (x << 4)) & 0x00c30c30c30c30c3;  // x = ---- ---- ji-- --hg ---- fe-- --dc ---- ba-- --98 ---- 76-- --54 ---- 32-- --10
    x = (x ^ (x << 2)) & 0x0249249249249249;  // x = ---- --j- -i-- h--g --f- -e-- d--c --b- -a-- 9--8 --7- -6-- 5--4 --3- -2-- 1--0
    x
}

fn compute_order<P>(result: &mut [u64], positions: &P, morton: bool)
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let vertex_count = positions.vertex_count();

    let (minv, extent) = calc_pos_extents((0..vertex_count).map(|i| positions.at(i)));

    // rescale each axis to 16 bits to get 48-bit Morton codes
    let scale = if extent == 0.0 { 0.0 } else { 65535.0 / extent };

    // generate Morton order based on the position inside a unit cube
    for i in 0..vertex_count {
        let v = positions.at(i);

        let x = ((v[0] - minv[0]) * scale + 0.5) as i32;
        let y = ((v[1] - minv[1]) * scale + 0.5) as i32;
        let z = ((v[2] - minv[2]) * scale + 0.5) as i32;

        result[i] = if morton {
            part_1_by_2(x as u64) | (part_1_by_2(y as u64) << 1) | (part_1_by_2(z as u64) << 2)
        } else {
            ((x as u64) << 0) | ((y as u64) << 20) | ((z as u64) << 40)
        };
    }
}

fn radix_sort_10(destination: &mut [u32], source: &[u32], keys: &[u16]) {
    let mut hist = [0u32; 1024];

    // compute histogram (assume keys are 10-bit)
    for key in keys {
        hist[*key as usize] += 1;
    }

    let mut sum = 0;

    // replace histogram data with prefix histogram sums in-place
    for h in &mut hist {
        let sav = *h;
        *h = sum;
        sum += sav;
    }

    assert_eq!(sum as usize, keys.len());

    // reorder values
    for s in source {
        let h = &mut hist[keys[*s as usize] as usize];

        destination[*h as usize] = *s;
        *h += 1;
    }
}

fn compute_histogram(hist: &mut [[u32; 2]; 256], data: &[u16]) {
    // compute 2 8-bit histograms in parallel
    for id in data {
        let id = *id as usize;

        hist[(id >> 0) & 255][0] += 1;
        hist[(id >> 8) & 255][1] += 1;
    }

    let mut sum = [0; 2];

    // replace histogram data with prefix histogram sums in-place
    for h in hist {
        let sav = *h;

        h.copy_from_slice(&sum);

        sum[0] += sav[0];
        sum[1] += sav[1];
    }

    assert!(sum.iter().all(|s| *s as usize == data.len()));
}

fn radix_pass(destination: &mut [u32], source: &[u32], keys: &[u16], hist: &mut [[u32; 2]; 256], pass: usize) {
    let bitoff = pass * 8;

    for s in source {
        let id = (keys[*s as usize] >> bitoff) & 255;

        let h = &mut hist[id as usize][pass];
        destination[*h as usize] = *s;
        *h += 1;
    }
}

fn partition_points(target: &mut [u32], order: &[u32], sides: &[u8], split: usize) {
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

fn split_points(
    destination: &mut [u32],
    axes: [&mut [u32]; 3],
    keys: &[u64],
    temp: &mut [u32],
    sides: &mut [u8],
    cluster_size: usize,
) {
    let count = axes[0].len();

    if count <= cluster_size {
        destination[..count].copy_from_slice(axes[0]);
        return;
    }

    let mut bestk = None;
    let mut bestdim = 0;

    for k in 0..3 {
        const MASK: u32 = (1 << 20) - 1;
        let dim = ((keys[axes[k][count - 1] as usize] >> (k * 20)) as u32 & MASK)
            - ((keys[axes[k][0] as usize] >> (k * 20)) as u32 & MASK);

        if dim >= bestdim {
            bestk = Some(k);
            bestdim = dim;
        }
    }

    let bestk = bestk.unwrap();

    // split roughly in half, with the left split always being aligned to cluster size
    let split = (count / 2).div_ceil(cluster_size) * cluster_size;
    assert!(split > 0 && split < count);

    // mark sides of split for partitioning
    for index in &axes[bestk][..split] {
        sides[*index as usize] = 0;
    }

    for index in &axes[bestk][split..] {
        sides[*index as usize] = 1;
    }

    // partition all axes into two sides, maintaining order
    for k in 0..3 {
        if k == bestk {
            continue;
        }

        let temp = &mut temp[..count];
        temp.copy_from_slice(axes[k]);
        partition_points(axes[k], temp, sides, split);
    }

    let [orderx, ordery, orderz] = axes;
    let (orderxl, orderxr) = orderx.split_at_mut(split);
    let (orderyl, orderyr) = ordery.split_at_mut(split);
    let (orderzl, orderzr) = orderz.split_at_mut(split);
    let (destinationl, destinationr) = destination.split_at_mut(split);

    // recursion depth is logarithmic and bounded as we always split in approximately half
    split_points(
        destinationl,
        [orderxl, orderyl, orderzl],
        keys,
        temp,
        sides,
        cluster_size,
    );
    split_points(
        destinationr,
        [orderxr, orderyr, orderzr],
        keys,
        temp,
        sides,
        cluster_size,
    );
}

/// Generates a remap table that can be used to reorder points for spatial locality.
///
/// Resulting remap table maps old vertices to new vertices and can be used in [remap_vertex_buffer](crate::index::generator::remap_vertex_buffer).
///
/// # Arguments
///
/// * `destination`: must contain enough space for the resulting remap table (`positions.vertex_count()` elements)
pub fn spatial_sort_remap<P>(destination: &mut [u32], positions: &P)
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let vertex_count = positions.vertex_count();

    let mut keys = vec![0; vertex_count];
    compute_order(&mut keys, positions, /* morton= */ true);

    let mut scratch = vec![0u32; vertex_count];
    let mut keyk = vec![0u16; vertex_count];

    for (i, d) in destination[0..vertex_count].iter_mut().enumerate() {
        *d = i as u32;
    }

    // 5-pass radix sort computes the resulting order into scratch
    for k in 0..5 {
        // copy 10-bit key segments into keyk to reduce cache pressure during radix pass
        for (kk, key) in keyk.iter_mut().zip(&keys) {
            *kk = ((key >> (k * 10)) & 1023) as u16;
        }

        if k % 2 == 0 {
            radix_sort_10(&mut scratch, &destination[0..vertex_count], &keyk);
        } else {
            radix_sort_10(destination, &scratch, &keyk);
        }
    }

    // since our remap table is mapping old=>new, we need to reverse it
    for (i, s) in scratch.iter().enumerate() {
        destination[*s as usize] = i as u32;
    }
}

/// Reorders triangles for spatial locality, and generates a new index buffer.
///
/// The resulting index buffer can be used with other functions like [optimize_vertex_cache](crate::vertex::cache::optimize_vertex_cache).
///
/// # Arguments
///
/// * `destination`: must contain enough space for the resulting index buffer (`indices.len()` elements)
pub fn spatial_sort_triangles<P>(destination: &mut [u32], indices: &[u32], positions: &P)
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    assert!(indices.len().is_multiple_of(3));

    let vertex_count = positions.vertex_count();

    let face_count = indices.len() / 3;

    let mut centroids = vec![Vector3::default(); face_count];

    for i in 0..face_count {
        let a = indices[i * 3 + 0] as usize;
        let b = indices[i * 3 + 1] as usize;
        let c = indices[i * 3 + 2] as usize;

        assert!(a < vertex_count && b < vertex_count && c < vertex_count);

        let va = positions.at(a);
        let vb = positions.at(b);
        let vc = positions.at(c);

        centroids[i].x = (va[0] + vb[0] + vc[0]) / 3.0;
        centroids[i].y = (va[1] + vb[1] + vc[1]) / 3.0;
        centroids[i].z = (va[2] + vb[2] + vc[2]) / 3.0;
    }

    let mut remap = vec![0; face_count];

    spatial_sort_remap(&mut remap, &from_slice(&centroids, Vector3::pos));

    for i in 0..face_count {
        let abc = &indices[i * 3..i * 3 + 3];
        let r = remap[i] as usize;

        destination[r * 3..r * 3 + 3].copy_from_slice(abc);
    }
}

/// Reorders points into clusters optimized for spatial locality, and generates a new index buffer.
///
/// Ensures the output can be split into `cluster_size` chunks where each chunk has good positional locality. Only the last chunk will be smaller than `cluster_size`.
///
/// # Arguments
///
/// * `destination`: must contain enough space for the resulting index buffer (`positions.vertex_count()` elements)
pub fn spatial_cluster_points<P>(destination: &mut [u32], positions: &P, cluster_size: usize)
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    assert!(cluster_size > 0);

    let vertex_count = positions.vertex_count();

    let mut keys = vec![0; vertex_count];
    compute_order(&mut keys, positions, /* morton= */ false);

    let mut scratch = vec![0u32; vertex_count];
    let mut keyk = vec![0u16; vertex_count];

    let mut order: [Vec<u32>; 3] = std::array::from_fn(|k| {
        // copy 16-bit key segments into keyk to reduce cache pressure during radix pass
        for (kk, key) in keyk.iter_mut().zip(&keys) {
            *kk = (key >> (k * 20)) as u16;
        }

        let mut hist = [[0u32; 2]; 256];
        compute_histogram(&mut hist, &keyk);

        let mut order: Vec<u32> = (0..vertex_count as u32).collect();

        radix_pass(&mut scratch, &order, &keyk, &mut hist, 0);
        radix_pass(&mut order, &scratch, &keyk, &mut hist, 1);

        order
    });

    let mut sides = vec![0u8; vertex_count];

    split_points(
        destination,
        order.each_mut().map(|o| o.as_mut_slice()),
        &keys,
        &mut scratch,
        &mut sides,
        cluster_size,
    );
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_spatial_cluster_points() {
        // two groups of points far apart, interleaved
        let vb: Vec<_> = (0..10).map(|i| [(i % 2) as f32 * 100.0 + i as f32, 0.0, 0.0]).collect();

        let mut index = [0u32; 10];
        spatial_cluster_points(&mut index, &vb, 5);
        assert_eq!(index, [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]);

        // only the last cluster can be smaller, and every point has to be used exactly once
        spatial_cluster_points(&mut index, &vb, 4);
        assert_eq!(index, [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]);

        spatial_cluster_points::<[[f32; 3]; 0]>(&mut [], &[], 4);
    }
}
