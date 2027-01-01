//! Generates opacity micromaps

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::hash::BuildNoopHasher;

// opacity micromaps use a "bird" traversal order which recursively subdivides the triangles:
// https://docs.vulkan.org/spec/latest/_images/micromap-subd.svg
// note that triangles 0 and 2 have the same winding as the source triangle, however triangles 1 (flipped)
// and 3 (upright) have flipped winding; this is obvious from the level 2 subdivision in the diagram above
fn get_level_size(level: u8, states: u32) -> usize {
    // 1-bit 2-state or 2-bit 4-state per micro triangle, rounded up to whole bytes
    ((1usize << (level * 2)) * (states as usize >> 1) + 7) >> 3
}

struct Texture<'a> {
    data: &'a [u8],
    stride: usize,
    pitch: usize,
    width: u32,
    height: u32,
    widthf: f32,  // width * 256.0
    heightf: f32, // height * 256.0
}

fn sample_texture(texture: &Texture, u: f32, v: f32) -> f32 {
    // wrap texture coordinates; floor is expensive so only call it if we're outside of [0, 1] range (+eps)
    let u = if (u - 0.5).abs() > 0.5 { u - u.floor() } else { u };
    let v = if (v - 0.5).abs() > 0.5 { v - v.floor() } else { v };

    // convert from [0, 1] to 16.8 fixed point coordinates (rounded to nearest subpixel) with texel centers on integer grid
    let uf = (u * texture.widthf - 127.5) as i32;
    let vf = (v * texture.heightf - 127.5) as i32;

    // clamp to avoid extrapolation past left/top edge since we don't wrap across the edge
    let uf = uf.max(0);
    let vf = vf.max(0);

    // x/y are texel coordinates, rx/ry are subpixel offsets
    let x = uf >> 8;
    let y = vf >> 8;
    let rx = uf & 255;
    let ry = vf & 255;

    // safeguard: this should not happen but if it ever does, ensure the accesses are inbounds
    if x as u32 >= texture.width || y as u32 >= texture.height {
        return 0.0;
    }

    // clamp the offsets instead of wrapping for simplicity and performance
    let offset = y as usize * texture.pitch + x as usize * texture.stride;
    let offsetx = if x as u32 + 1 < texture.width {
        texture.stride
    } else {
        0
    };
    let offsety = if y as u32 + 1 < texture.height {
        texture.pitch
    } else {
        0
    };

    let a00 = texture.data[offset] as i32;
    let a10 = texture.data[offset + offsetx] as i32;
    let a01 = texture.data[offset + offsety] as i32;
    let a11 = texture.data[offset + offsetx + offsety] as i32;

    // bilinear interpolation in integer space: result is 8.16 fixed point
    let ax0 = a00 * 256 + (a10 - a00) * rx;
    let ax1 = a01 * 256 + (a11 - a01) * rx;
    let axy = ax0 * 256 + (ax1 - ax0) * ry;

    axy as f32 * (1.0 / (255.0 * 65536.0))
}

fn hash_update4(mut h: u32, key: impl Iterator<Item = u32>) -> u32 {
    // MurmurHash2
    const M: u32 = 0x5bd1e995;
    const R: i32 = 24;

    for mut k in key {
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);

        h = h.wrapping_mul(M);
        h ^= k;
    }

    h
}

#[derive(PartialEq, Eq)]
struct TriangleOMM {
    uvs: [i32; 6],
    level: u8,
}

impl Hash for TriangleOMM {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u32(hash_update4(self.level as u32, self.uvs.iter().map(|v| *v as u32)));
    }
}

#[derive(PartialEq, Eq)]
struct OMM<'a> {
    data: &'a [u8],
    level: u8,
}

impl Hash for OMM<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let key = self.data;
        let size = key.len();

        let mut h = self.level as u32;

        // MurmurHash2 for large keys, simple fold for small; note that size is a power of two
        if size < 4 {
            h ^= key[0] as u32 | ((key[size - 1] as u32) << 8);
        } else {
            h = hash_update4(h, key.as_chunks().0.iter().map(|k4| u32::from_ne_bytes(*k4)));
        }

        // MurmurHash2 finalizer
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1e995);
        h ^= h >> 15;

        state.write_u32(h);
    }
}

fn quantize_subpixel(v: f32, size: u32) -> i32 {
    (v * (size * 4) as f32 + if v >= 0.0 { 0.5 } else { -0.5 }) as i32
}

fn rasterize_edge(u0: f32, v0: f32, u1: f32, v1: f32, edgeres: i32, texture: &Texture) -> i32 {
    let edgestep = 1.0 / (edgeres + 1) as f32;

    let ud = (u1 - u0) * edgestep;
    let vd = (v1 - v0) * edgestep;
    let mut u = u0;
    let mut v = v0;

    let mut mask = 0;
    let mut count = 0;

    for i in 0..edgeres {
        u += ud;
        v += vd;

        let a = sample_texture(texture, u, v);
        mask |= ((a >= 0.5) as i32) << i;
        count += (a >= 0.5) as i32;
    }

    mask | (count << 16)
}

fn rasterize_opacity0<const STATES: u32>(
    result: &mut [u8],
    index: usize,
    [a0, a1, a2, ac]: [f32; 4],
    [e0, e1, e2]: [i32; 3],
    edgeres: i32,
) {
    // basic coverage estimator from center and corner values; trained to minimize error
    let mut coverage = (a0 + a1 + a2) * 0.12 + ac * 0.64;

    if edgeres != 0 {
        let edgescale = 1.0 / edgeres as f32;

        // if we have edge samples, we can get a better coverage estimate by including them; trained to minimize error
        coverage = ac * 0.22 + ((e0 >> 16) + (e1 >> 16) + (e2 >> 16)) as f32 * edgescale * 0.23 + (a0 + a1 + a2) * 0.03;
    }

    if STATES == 2 {
        result[index / 8] |= ((coverage >= 0.5) as u8) << (index % 8);
        return;
    }

    let transp = a0 < 0.5 && a1 < 0.5 && a2 < 0.5 && ac < 0.5;
    let opaque = a0 > 0.5 && a1 > 0.5 && a2 > 0.5 && ac > 0.5;

    // treat state as known if thresholding of corners & centers against wider bounds is consistent
    // for unknown states, we currently use the same formula as the 2-state opacity for better consistency with forced 2-state
    let unknown = 2 + (coverage >= 0.5) as u8;
    let mut state = if transp || opaque { opaque as u8 } else { unknown };

    if edgeres != 0 && (transp || opaque) {
        // if we have edge samples, ensure they are consistent too, falling back to unknown if not
        let exp = if opaque { (1 << edgeres) - 1 } else { 0 };
        let eok = (e0 & 0xffff) == exp && (e1 & 0xffff) == exp && (e2 & 0xffff) == exp;

        state = if eok { state } else { unknown };
    }

    result[index / 4] |= state << ((index % 4) * 2);
}

fn sample_midpoint(a: &[f32; 3], b: &[f32; 3], texture: &Texture) -> [f32; 3] {
    let u = (a[0] + b[0]) / 2.0;
    let v = (a[1] + b[1]) / 2.0;

    [u, v, sample_texture(texture, u, v)]
}

fn sample_center(c0: &[f32; 3], c1: &[f32; 3], c2: &[f32; 3], texture: &Texture) -> f32 {
    let uc = (c0[0] + c1[0] + c2[0]) * (1.0 / 3.0);
    let vc = (c0[1] + c1[1] + c2[1]) * (1.0 / 3.0);

    sample_texture(texture, uc, vc)
}

fn rasterize_opacity1<const STATES: u32>(
    result: &mut [u8],
    index: usize,
    edgeres: i32,
    c0: &[f32; 3],
    c1: &[f32; 3],
    c2: &[f32; 3],
    texture: &Texture,
) {
    // compute each edge midpoint & sample
    let c01 = sample_midpoint(c0, c1, texture);
    let c12 = sample_midpoint(c1, c2, texture);
    let c20 = sample_midpoint(c2, c0, texture);

    // corner tables for each edge, and corner + edge tables for each triangle
    // edges are numbered counter clockwise, 6 outer first, 3 inner last; triangle vertex and edge references are in triangle winding order
    const EDGES: [[usize; 2]; 9] = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 0],
        [5, 1],
        [1, 3],
        [3, 5],
    ];
    const TRIANGLES: [[usize; 6]; 4] = [
        [0, 1, 5, 0, 6, 5],
        [5, 3, 1, 8, 7, 6],
        [1, 2, 3, 1, 2, 7],
        [3, 5, 4, 8, 4, 3],
    ];

    let points = [c0, &c01, c1, &c12, c2, &c20];

    let mut em = [0; 9];

    // sample additional points on the edges to improve state estimation
    if edgeres > 0 {
        for (e, edge) in em.iter_mut().zip(&EDGES) {
            let [p0, p1] = edge.map(|i| points[i]);

            *e = rasterize_edge(p0[0], p0[1], p1[0], p1[1], edgeres, texture);
        }
    }

    for (i, tri) in TRIANGLES.iter().enumerate() {
        let p0 = points[tri[0]];
        let p1 = points[tri[1]];
        let p2 = points[tri[2]];

        // compute triangle center & sample
        let ac = sample_center(p0, p1, p2, texture);

        // rasterize opacity state based on alpha values in corners and center (and optionally edges)
        rasterize_opacity0::<STATES>(
            result,
            index * 4 + i,
            [p0[2], p1[2], p2[2], ac],
            [em[tri[3]], em[tri[4]], em[tri[5]]],
            edgeres,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_opacity_rec<const STATES: u32>(
    result: &mut [u8],
    index: usize,
    level: u8,
    edgeres: i32,
    c0: &[f32; 3],
    c1: &[f32; 3],
    c2: &[f32; 3],
    texture: &Texture,
) {
    if level == 0 {
        // compute triangle center & sample
        let ac = sample_center(c0, c1, c2, texture);

        let mut e = [0; 3];

        if edgeres > 0 {
            // sample additional points on the edges to improve state estimation
            e[0] = rasterize_edge(c0[0], c0[1], c1[0], c1[1], edgeres, texture);
            e[1] = rasterize_edge(c1[0], c1[1], c2[0], c2[1], edgeres, texture);
            e[2] = rasterize_edge(c2[0], c2[1], c0[0], c0[1], edgeres, texture);
        }

        // rasterize opacity state based on alpha values in corners and center (and optionally edges)
        return rasterize_opacity0::<STATES>(result, index, [c0[2], c1[2], c2[2], ac], e, edgeres);
    }

    // fast path: equivalent to recursive rasterization, but reuses edge data to reduce sample count
    if level == 1 && edgeres > 0 {
        return rasterize_opacity1::<STATES>(result, index, edgeres, c0, c1, c2, texture);
    }

    // compute each edge midpoint & sample
    let c01 = sample_midpoint(c0, c1, texture);
    let c12 = sample_midpoint(c1, c2, texture);
    let c20 = sample_midpoint(c2, c0, texture);

    // recursively rasterize each triangle
    // note: triangles 1 and 3 have flipped winding, and 1 is flipped upside down
    rasterize_opacity_rec::<STATES>(result, index * 4 + 0, level - 1, edgeres, c0, &c01, &c20, texture);
    rasterize_opacity_rec::<STATES>(result, index * 4 + 1, level - 1, edgeres, &c20, &c12, &c01, texture);
    rasterize_opacity_rec::<STATES>(result, index * 4 + 2, level - 1, edgeres, &c01, c1, &c12, texture);
    rasterize_opacity_rec::<STATES>(result, index * 4 + 3, level - 1, edgeres, &c12, &c20, c2, texture);
}

fn get_special_index(data: &[u8], level: u8, states: u32) -> i32 {
    let first = data[0] & if states == 2 { 1 } else { 3 };
    let special = -(1 + first as i32);

    // at level 0, every micromap can be converted to a special index
    if level == 0 {
        return special;
    }

    // at level 1 with 2 states, the byte is partially filled so we need a separate check
    if level == 1 && states == 2 {
        return if (data[0] & 15) == (first.wrapping_neg() & 15) {
            special
        } else {
            0
        };
    }

    // otherwise we need to check that all bytes are consistent with the first value and we can do this byte-wise
    let expected = first * if states == 2 { 0xff } else { 0x55 };

    if data.iter().any(|v| *v != expected) {
        return 0;
    }

    special
}

fn is_texture_size_valid(width: u32, height: u32) -> bool {
    (1..=16384).contains(&width) && (1..=16384).contains(&height)
}

/// Experimental: Computes a subdivision level for each input triangle, as well as deduplicating the triangles that reference the same UVs to reduce rasterization requests of opacity micromaps (OMMs).
///
/// Returns the number of OMM entries.
///
/// # Arguments
///
/// * `levels` and `sources`: must contain enough space for the worst case output (`indices.len() / 3` elements, one per resulting OMM entry)
/// * `levels`: `levels[i]` will contain the subdivision level for entry `i`, with the total number of entries returned by the function; each entry should be rasterized from triangle index `sources[i]`
/// * `omm_indices`: must contain enough space for the resulting OMM indices (`indices.len() / 3` elements, one per triangle)
/// * `vertex_uvs`: texture coordinates of each vertex
/// * `max_level`: specifies the maximum subdivision level (0..=12)
/// * `target_edge`: can be 0; when > 0, triangle subdivision is adaptive and targets `target_edge`^2 texel area
#[allow(clippy::too_many_arguments)]
pub fn opacity_map_measure(
    levels: &mut [u8],
    sources: &mut [u32],
    omm_indices: &mut [i32],
    indices: &[u32],
    vertex_uvs: &[[f32; 2]],
    texture_width: u32,
    texture_height: u32,
    max_level: u8,
    target_edge: f32,
) -> usize {
    assert!(indices.len().is_multiple_of(3));
    assert!(is_texture_size_valid(texture_width, texture_height));
    assert!(max_level <= 12);
    assert!(target_edge >= 0.0);

    let texture_area = texture_width as f32 * texture_height as f32;

    // hash map used to deduplicate triangle rasterization requests based on UV
    let mut table = HashMap::with_capacity_and_hasher(indices.len() / 3, BuildNoopHasher::default());

    let mut result = 0;

    for (i, abc) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [[u0, v0], [u1, v1], [u2, v2]] = abc.map(|v| vertex_uvs[v as usize]);

        let mut level = max_level;

        if target_edge > 0.0 {
            // compute ratio of edge length (in texels) to target and determine subdivision level
            let uvarea = ((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)).abs() * 0.5 * texture_area;
            let ratio = uvarea.sqrt() / target_edge;
            let levelf = if ratio > 1.0 { ratio } else { 1.0 }.log2();

            // round to nearest and clamp
            level = ((levelf + 0.5) as u8).min(max_level);
        }

        // deduplicate rasterization requests based on UV
        let su0 = quantize_subpixel(u0, texture_width);
        let sv0 = quantize_subpixel(v0, texture_height);
        let su1 = quantize_subpixel(u1, texture_width);
        let sv1 = quantize_subpixel(v1, texture_height);
        let su2 = quantize_subpixel(u2, texture_width);
        let sv2 = quantize_subpixel(v2, texture_height);

        let tri = TriangleOMM {
            uvs: [su0, sv0, su1, sv1, su2, sv2],
            level,
        };

        let entry = *table.entry(tri).or_insert_with(|| {
            levels[result] = level;
            sources[result] = i as u32;
            result += 1;
            result - 1
        });

        omm_indices[i] = entry as i32;
    }

    result
}

/// Experimental: Returns the size of the opacity data of a single micromap in bytes.
pub fn opacity_map_entry_size(level: u8, states: u32) -> usize {
    assert!(level <= 12);
    assert!(states == 2 || states == 4);

    get_level_size(level, states)
}

/// Experimental: Rasterizes opacity state for a single triangle entry by sampling the alpha texture, using bilinear filtering and 0.5 alpha cutoff.
///
/// # Arguments
///
/// * `result`: should contain enough space for the output opacity data (which can be computed using [opacity_map_entry_size])
/// * `level`: specifies the subdivision level (0..=12)
/// * `states`: should be 2 for 2-state format (opaque/transparent) and 4 for 4-state format (opaque/transparent/unknown)
/// * `uvs`: texture coordinates for each triangle corner; note that micromap data is sensitive to the corner order
/// * `texture_data`: should start at the alpha channel of the first pixel, encoded as UNORM8
/// * `texture_stride`: specifies the distance in bytes between consecutive pixels, e.g. 4 for RGBA input
/// * `texture_pitch`: specifies the distance in bytes between consecutive rows, e.g. `4 * texture_width` for tightly packed RGBA input
#[allow(clippy::too_many_arguments)]
pub fn opacity_map_rasterize(
    result: &mut [u8],
    level: u8,
    states: u32,
    uvs: &[[f32; 2]; 3],
    texture_data: &[u8],
    texture_stride: usize,
    texture_pitch: usize,
    texture_width: u32,
    texture_height: u32,
) {
    assert!(level <= 12);
    assert!(states == 2 || states == 4);
    assert!(is_texture_size_valid(texture_width, texture_height));
    assert!((1..=4).contains(&texture_stride));
    assert!(texture_pitch >= texture_stride * texture_width as usize);
    assert!(
        texture_data.len()
            > (texture_height as usize - 1) * texture_pitch + (texture_width as usize - 1) * texture_stride
    );

    let result = &mut result[..get_level_size(level, states)];
    result.fill(0);

    let texture = Texture {
        data: texture_data,
        stride: texture_stride,
        pitch: texture_pitch,
        width: texture_width,
        height: texture_height,
        widthf: texture_width as f32 * 256.0,
        heightf: texture_height as f32 * 256.0,
    };

    // determine number of edge samples for conservative state estimation
    let [uv0, uv1, uv2] = uvs;

    let texture_area = texture_width as f32 * texture_height as f32;
    let uvarea =
        ((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1])).abs() * 0.5 * texture_area;
    let uvedge = uvarea.sqrt() / (1 << level) as f32;

    // target ~2px distance between edge samples (assuming equilateral microtriangles)
    let edgeres = ((uvedge * 0.75) as i32).clamp(0, 7);

    // rasterize all micro triangles recursively, passing corner data down to reduce redundant sampling
    let [c0, c1, c2] = uvs.map(|[u, v]| [u, v, sample_texture(&texture, u, v)]);

    if states == 2 {
        rasterize_opacity_rec::<2>(result, 0, level, edgeres, &c0, &c1, &c2, &texture);
    } else {
        rasterize_opacity_rec::<4>(result, 0, level, edgeres, &c0, &c1, &c2, &texture);
    }
}

/// Experimental: Compacts and deduplicates opacity data, merging identical micromap entries and replacing micromap states with special indices (-4..=-1) when possible.
///
/// Returns the number of OMM entries after compaction; `data` should be trimmed using the last offset/size.
///
/// # Arguments
///
/// * `data`: should contain opacity data for all input/output entries
/// * `levels`: should contain subdivision levels for all input/output entries
/// * `offsets`: should contain offset into `data` for each entry
/// * `levels[i]` and `offsets[i]` will be updated with post-compaction level/offset for entry `i`, with the total number of entries returned by the function
/// * `omm_indices`: should contain indices into the original OMM data, and will be updated with a new index or a special index (-4..=-1) when possible
/// * `states`: should be 2 for 2-state format (opaque/transparent) and 4 for 4-state format (opaque/transparent/unknown)
pub fn opacity_map_compact(
    data: &mut [u8],
    levels: &mut [u8],
    offsets: &mut [u32],
    omm_indices: &mut [i32],
    states: u32,
) -> usize {
    assert!(states == 2 || states == 4);
    assert_eq!(levels.len(), offsets.len());

    let omm_count = levels.len();

    let data_old = data.to_vec();

    let mut table = HashMap::with_capacity_and_hasher(omm_count, BuildNoopHasher::default());

    let mut remap = vec![0i32; omm_count];

    let mut next = 0;
    let mut offset = 0;

    for i in 0..omm_count {
        let level = levels[i];
        assert!(level <= 12);

        let size = get_level_size(level, states);
        let old = &data_old[offsets[i] as usize..][..size];

        // try to convert to a special index if all micro-triangle states are the same
        let special = get_special_index(old, level, states);
        if special < 0 {
            remap[i] = special;
            continue;
        }

        let entry = *table.entry(OMM { data: old, level }).or_insert_with(|| {
            data[offset..offset + size].copy_from_slice(old);
            offsets[next] = offset as u32;
            levels[next] = level;

            next += 1;
            offset += size;
            next - 1
        });

        remap[i] = entry as i32;
    }

    // remap triangle indices to new indices or special indices
    for index in omm_indices {
        // note: special indices are preserved
        if *index >= 0 {
            *index = remap[*index as usize];
        }
    }

    next
}

#[cfg(test)]
mod test {
    use super::*;

    use crate::quantize::quantize_unorm;

    #[test]
    fn test_opacity_map() {
        #[rustfmt::skip]
        const INDICES: [u32; 6 * 3] = [
            // 4 corner triangles
            0, 4, 7,
            1, 5, 4,
            2, 6, 5,
            3, 7, 6,

            // 2 center triangles (2x larger)
            4, 6, 5, // note: this triangle is flipped from its correct orientation to produce the same OMM to test compaction
            4, 6, 7,
        ];

        const TRIANGLE_COUNT: usize = INDICES.len() / 3;

        const UVS: [[f32; 2]; 8] = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.0],
            [1.0, 0.5],
            [0.5, 1.0],
            [0.0, 0.5],
        ];

        const TEXTURE_SIZE: usize = 32;
        let mut texture = [0u8; TEXTURE_SIZE * TEXTURE_SIZE];

        let center = TEXTURE_SIZE as f32 * 0.5;
        let radius = 10.0;

        for y in 0..TEXTURE_SIZE {
            for x in 0..TEXTURE_SIZE {
                let dx = x as f32 + 0.5 - center;
                let dy = y as f32 + 0.5 - center;
                let dc = radius - (dx * dx + dy * dy).sqrt();

                texture[y * TEXTURE_SIZE + x] = quantize_unorm(dc + 0.5, 8) as u8;
            }
        }

        // subdivision parameters
        const TARGET_EDGE: f32 = 2.5;
        const MAX_LEVEL: u8 = 4;

        // state histogram for testing
        let mut histogram = [[0; 4]; 2];

        for (k, histogram) in histogram.iter_mut().enumerate() {
            let states = 2 << k;

            let mut levels = [0; TRIANGLE_COUNT];
            let mut sources = [0; TRIANGLE_COUNT];
            let mut omm_indices = [0; TRIANGLE_COUNT];

            // compute level and source triangle per OMM; note that this can also deduplicate OMMs based on UVs but in our case the UVs are unique
            let omm_count = opacity_map_measure(
                &mut levels,
                &mut sources,
                &mut omm_indices,
                &INDICES,
                &UVS,
                TEXTURE_SIZE as u32,
                TEXTURE_SIZE as u32,
                MAX_LEVEL,
                TARGET_EDGE,
            );
            assert!(omm_count <= TRIANGLE_COUNT);

            // validate expected levels/special indices based on underlying test data; depends on implementation specifics, might change
            assert_eq!(levels, [2, 2, 2, 2, 3, 3]);

            // layout OMM data
            let mut offsets = vec![0u32; omm_count];
            let mut data_size = 0;

            for (offset, level) in offsets.iter_mut().zip(levels) {
                *offset = data_size as u32;
                data_size += opacity_map_entry_size(level, states);
            }

            let mut data = vec![0u8; data_size];

            for i in 0..omm_count {
                let tri = sources[i] as usize;
                assert!(tri < TRIANGLE_COUNT);

                let uvs = [0, 1, 2].map(|j| UVS[INDICES[tri * 3 + j] as usize]);

                let data = &mut data[offsets[i] as usize..];

                opacity_map_rasterize(
                    data,
                    levels[i],
                    states,
                    &uvs,
                    &texture,
                    1,
                    TEXTURE_SIZE,
                    TEXTURE_SIZE as u32,
                    TEXTURE_SIZE as u32,
                );

                let micro_triangle_count = 1usize << (levels[i] * 2);

                for j in 0..micro_triangle_count {
                    let byte = data[j >> if states == 2 { 3 } else { 2 }];
                    let state =
                        (byte >> if states == 2 { j & 7 } else { (j & 3) * 2 }) as usize & (states as usize - 1);
                    histogram[state] += 1;
                }
            }

            // compact OMMs; note, this can be done per mesh but for optimal reuse this should be done for all meshes in model/scene at once
            let compact_count = opacity_map_compact(
                &mut data,
                &mut levels[..omm_count],
                &mut offsets,
                &mut omm_indices,
                states,
            );
            assert!(compact_count <= omm_count);
            data.truncate(match compact_count {
                0 => 0,
                n => offsets[n - 1] as usize + opacity_map_entry_size(levels[n - 1], states),
            });

            // after compaction, some OMM indices may be replaced with a special index (-4..-1)
            assert!(omm_indices.iter().all(|i| *i < compact_count as i32));

            // validate expected levels/special indices based on underlying test data; depends on implementation specifics, might change
            assert_eq!(compact_count, 1);
            assert_eq!(levels[0], 3); // note: OMM data got compacted so we only have 3-level OMMs left
            assert_eq!(omm_indices, [-1, -1, -1, -1, 0, 0]); // we force the two center triangles to use opposite orientations to make sure their data matches
        }

        // validate expected histogram based on underlying test data; depends on rasterization specifics, might change
        assert_eq!(histogram[0][0], histogram[1][0] + histogram[1][2]);
        assert_eq!(histogram[0][1], histogram[1][1] + histogram[1][3]);

        let opaque = histogram[0][1] as f32 / histogram[0].iter().sum::<i32>() as f32;
        let known = (histogram[1][0] + histogram[1][1]) as f32 / histogram[1].iter().sum::<i32>() as f32;

        assert!((opaque - 0.36).abs() < 1e-2);
        assert!((known - 0.76).abs() < 1e-2);
    }

    #[test]
    fn test_opacity_map_rasterize_0() {
        const TEXTURE_SIZE: usize = 32;
        let mut texture = [0u8; TEXTURE_SIZE * TEXTURE_SIZE];

        let center = TEXTURE_SIZE as f32 * 0.5;
        let radius = 10.0;

        for y in 0..TEXTURE_SIZE {
            for x in 0..TEXTURE_SIZE {
                let dx = x as f32 + 0.5 - center;
                let dy = y as f32 + 0.5 - center;
                let dc = radius - (dx * dx + dy * dy).sqrt();

                texture[y * TEXTURE_SIZE + x] = quantize_unorm(dc + 0.5, 8) as u8;
            }
        }

        const UV0: [f32; 2] = [0.0, 0.0];
        const UV1: [f32; 2] = [1.0, 0.0];
        const UV2: [f32; 2] = [0.0, 1.0];
        const UV3: [f32; 2] = [0.5, 0.0];
        const UV4: [f32; 2] = [0.0, 0.5];
        const UV5: [f32; 2] = [0.5, 0.5];

        let rasterize = |uvs: [[f32; 2]; 3]| {
            let mut result = [0u8; 1];
            opacity_map_rasterize(
                &mut result,
                0,
                4,
                &uvs,
                &texture,
                1,
                TEXTURE_SIZE,
                TEXTURE_SIZE as u32,
                TEXTURE_SIZE as u32,
            );
            result[0]
        };

        assert_eq!(rasterize([UV0, UV1, UV2]), 2); // unknown-transparent
        assert_eq!(rasterize([UV0, UV3, UV4]), 0); // transparent
        assert_eq!(rasterize([UV5, UV3, UV4]), 3); // unknown-opaque
    }

    fn opacity_map_special_index(level: u8, states: u32, value: u8) -> i32 {
        let mut data = vec![value; opacity_map_entry_size(level, states)];
        let mut levels = [level];
        let mut offsets = [0];
        let mut omm_indices = [0];

        let compact_count = opacity_map_compact(&mut data, &mut levels, &mut offsets, &mut omm_indices, states);
        assert_eq!(compact_count, 0);

        omm_indices[0]
    }

    #[test]
    fn test_opacity_map_special() {
        for level in 0..=2 {
            assert_eq!(opacity_map_special_index(level, 2, 0x00), -1);
            assert_eq!(opacity_map_special_index(level, 2, 0xff), -2);

            assert_eq!(opacity_map_special_index(level, 4, 0x00), -1);
            assert_eq!(opacity_map_special_index(level, 4, 0x55), -2);
            assert_eq!(opacity_map_special_index(level, 4, 0xaa), -3);
            assert_eq!(opacity_map_special_index(level, 4, 0xff), -4);
        }
    }
}
