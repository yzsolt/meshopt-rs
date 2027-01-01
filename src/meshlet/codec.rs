//! Encodes and decodes meshlet data

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
mod simd;

use super::DecodeError;

type EdgeFifo8 = [[u32; 2]; 8];

const DEFAULT_EDGE_FIFO8: EdgeFifo8 = [[u32::MAX; 2]; 8];

fn rotate_triangle(a: u32, b: u32, c: u32) -> usize {
    if a > b && a > c {
        1
    } else if b > c {
        2
    } else {
        0
    }
}

fn get_edge_fifo8(fifo: &EdgeFifo8, a: u32, b: u32, c: u32, offset: usize) -> i32 {
    for i in 0..8 {
        let index = offset.wrapping_sub(1 + i) & 7;

        let [e0, e1] = fifo[index];

        let i = i as i32;

        if e0 == a && e1 == b {
            return (i << 2) | 0;
        }
        if e0 == b && e1 == c {
            return (i << 2) | 1;
        }
        if e0 == c && e1 == a {
            return (i << 2) | 2;
        }
    }

    -1
}

fn push_edge_fifo8(fifo: &mut EdgeFifo8, a: u32, b: u32, offset: &mut usize) {
    fifo[*offset] = [a, b];
    *offset = (*offset + 1) & 7;
}

fn encode_triangles(codes: &mut [u8], extra: &mut [u8], triangles: &[u8]) -> usize {
    let mut edgefifo = DEFAULT_EDGE_FIFO8;

    let mut edgefifooffset = 0;

    let mut next = 0;

    // 4-bit triangle codes give us 16 options that we use as follows:
    // 3*2 edge reuse (2 edges * 3 last triangles) * 2 next/explicit = 12 options
    // 4 remaining options = next bits; 000, 001, 011, 111.
    // triangles are rotated to make next bits line up.
    codes.fill(0);

    const ROTATIONS: [usize; 5] = [0, 1, 2, 0, 1];

    let mut offset = 0;

    let mut push_extra = |v: u32| {
        extra[offset] = v as u8;
        offset += 1;
    };

    for (i, tri) in triangles.as_chunks::<3>().0.iter().enumerate() {
        let tri = tri.map(u32::from);

        let fer = get_edge_fifo8(&edgefifo, tri[0], tri[1], tri[2], edgefifooffset);

        if fer >= 0 && (fer >> 2) < 6 {
            // note: get_edge_fifo8 implicitly rotates triangles by matching a/b to existing edge
            let order = &ROTATIONS[(fer & 3) as usize..];

            let a = tri[order[0]];
            let b = tri[order[1]];
            let c = tri[order[2]];

            let fec = c != next;
            next += !fec as u32;

            let code = (fer >> 2) as u8 * 2 + fec as u8;

            codes[i / 2] |= code << ((i & 1) * 4);

            if fec {
                push_extra(c);
            }

            push_edge_fifo8(&mut edgefifo, c, b, &mut edgefifooffset);
            push_edge_fifo8(&mut edgefifo, a, c, &mut edgefifooffset);
        } else {
            // rotate triangles to minimize the need for extra vertices
            let rotation = rotate_triangle(tri[0], tri[1], tri[2]);
            let order = &ROTATIONS[rotation..];

            let a = tri[order[0]];
            let b = tri[order[1]];
            let c = tri[order[2]];

            // fe must be continuous: once a vertex is encoded with next, further vertices must also be encoded with next
            let fea = !(a == next && b == next + 1 && c == next + 2);
            next += !fea as u32;
            let feb = !(b == next && c == next + 1);
            next += !feb as u32;
            let fec = c != next;
            next += !fec as u32;

            assert!(fea || !feb);
            assert!(feb || !fec);

            let code = 12 + (fea as u8 + feb as u8 + fec as u8);

            codes[i / 2] |= code << ((i & 1) * 4);

            if fea {
                push_extra(a);
            }
            if feb {
                push_extra(b);
            }
            if fec {
                push_extra(c);
            }

            push_edge_fifo8(&mut edgefifo, c, b, &mut edgefifooffset);
            push_edge_fifo8(&mut edgefifo, a, c, &mut edgefifooffset);
        }
    }

    offset
}

fn encode_vertices(ctrl: &mut [u8], data: &mut [u8], vertices: &[u32]) -> usize {
    // grouped varint, 2 bit per value to indicate 0/1/2/3 byte deltas, with per-group 4-byte fallback
    ctrl.fill(0);

    let mut offset = 0;

    let mut last: u32 = u32::MAX;

    for (group, ctrl) in vertices.chunks(4).zip(ctrl) {
        let mut gv = [0u32; 4];

        for (v, vertex) in gv.iter_mut().zip(group) {
            let d = vertex.wrapping_sub(last).wrapping_sub(1);

            *v = (d << 1) ^ ((d as i32) >> 31) as u32;
            last = *vertex;
        }

        // if any value needs 4 bytes, or if *all* values need 3 bytes, we use 4 bytes for all values
        // this allows us to encode most 3-byte deltas with 3 bytes which saves space overall
        let use4 = (gv[0] | gv[1] | gv[2] | gv[3]) > 0xffffff || gv.iter().all(|v| *v > 0xffff);

        for (k, v) in gv.into_iter().enumerate() {
            // 0/1/2/3 bytes per value, or all 4 values use 4 bytes
            let code = match v {
                _ if use4 => 3,
                0 => 0,
                1..256 => 1,
                256..65536 => 2,
                _ => 3,
            };
            let length = if use4 { 4 } else { code };

            data[offset..offset + length].copy_from_slice(&v.to_le_bytes()[..length]);
            offset += length;

            // split low and high bits into two nibbles for better packing
            *ctrl |= (((code & 1) << k) | ((code >> 1) << (k + 4))) as u8;
        }
    }

    offset
}

/// Vertex reference type supported by [decode_meshlet].
pub trait MeshletVertex: Copy {
    /// Converts a 32-bit vertex reference; the upper bits are discarded if the type is smaller.
    fn from_index(index: u32) -> Self;
}

impl MeshletVertex for u32 {
    fn from_index(index: u32) -> Self {
        index
    }
}

impl MeshletVertex for u16 {
    fn from_index(index: u32) -> Self {
        index as u16
    }
}

/// Triangle type supported by [decode_meshlet].
pub trait MeshletTriangle: Copy {
    /// Converts a triangle packed as `a | (b << 8) | (c << 16)`.
    fn from_packed(triangle: u32) -> Self;

    /// Returns the triangles as consecutive indices if that's how they are stored, which allows writing several of them at once.
    #[inline]
    fn as_indices_mut(_triangles: &mut [Self]) -> Option<&mut [u8]> {
        None
    }
}

impl MeshletTriangle for u32 {
    fn from_packed(triangle: u32) -> Self {
        triangle
    }
}

impl MeshletTriangle for [u8; 3] {
    fn from_packed(triangle: u32) -> Self {
        [
            triangle as u8,
            (triangle >> 8) as u8,
            (triangle >> 16) as u8,
        ]
    }

    #[inline]
    fn as_indices_mut(triangles: &mut [Self]) -> Option<&mut [u8]> {
        Some(triangles.as_flattened_mut())
    }
}

/// Decodes `triangles` using `buffer[extra..]`, returns the offset of the first byte that wasn't read.
fn decode_triangles<T: MeshletTriangle>(
    triangles: &mut [T],
    codes: &[u8],
    buffer: &[u8],
    mut extra: usize,
    bound: usize,
) -> Result<usize, DecodeError> {
    let mut next: u32 = 0;
    let mut fifo = [0u32; 3]; // two edge fifo entries in one uint: 0xcbac

    // branchlessly read next or extra vertex and advance offsets
    let mut read_next = |extra: &mut usize, ec: bool| {
        let e = buffer[*extra] as u32;
        let v = if ec { e } else { next };
        *extra += ec as usize;
        next += !ec as u32;
        v
    };

    for (i, triangle) in triangles.iter_mut().enumerate() {
        if extra > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        let code = ((codes[i / 2] >> ((i & 1) * 4)) & 0xF) as usize;

        let tri = if code < 12 {
            // reuse
            let mut edge = fifo[code / 4];
            edge >>= (code << 3) & 16; // shift by 16 if bit 1 is set (odd edge for each triangle)

            // 0-1 extra vertices
            let c = read_next(&mut extra, code & 1 != 0);

            // repack triangle into edge format (0xcbac)
            ((edge & 0xff) << 16) | (edge & 0xff00) | c | (c << 24)
        } else {
            // restart
            let fea = code > 12;
            let feb = code > 13;
            let fec = code > 14;

            // 0-3 extra vertices
            let a = read_next(&mut extra, fea);
            let b = read_next(&mut extra, feb);
            let c = read_next(&mut extra, fec);

            // repack triangle into edge format (0xcbac)
            c | (a << 8) | (b << 16) | (c << 24)
        };

        // output triangle is stored without extra edge vertex (0xcbac => 0xcba)
        *triangle = T::from_packed(tri >> 8);

        fifo[2] = fifo[1];
        fifo[1] = fifo[0];
        fifo[0] = tri;
    }

    Ok(extra)
}

/// Decodes `vertices` using `buffer[data..]`, returns the offset of the first byte that wasn't read.
fn decode_vertices<V: MeshletVertex>(
    vertices: &mut [V],
    ctrl: &[u8],
    buffer: &[u8],
    mut data: usize,
    bound: usize,
) -> Result<usize, DecodeError> {
    let mut last: u32 = u32::MAX;

    for (group, code4) in vertices.chunks_mut(4).zip(ctrl) {
        if data > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        for k in 0..4 {
            let code = ((code4 >> k) & 1) | ((code4 >> (k + 3)) & 2);
            let length = if *code4 == 0xff { 4 } else { code as usize };

            // branchlessly read up to 4 bytes
            let mask = if length == 4 { !0 } else { (1 << (8 * length)) - 1 };
            let v = u32::from_le_bytes(buffer[data..data + 4].try_into().unwrap()) & mask;

            // unzigzag + 1
            let d = (v >> 1) ^ (v & 1).wrapping_neg();
            let r = last.wrapping_add(d).wrapping_add(1);

            if let Some(vertex) = group.get_mut(k) {
                *vertex = V::from_index(r);
            }

            data += length;
            last = r;
        }
    }

    Ok(data)
}

fn decode_meshlet_scalar<V: MeshletVertex, T: MeshletTriangle>(
    vertices: &mut [V],
    triangles: &mut [T],
    codes: &[u8],
    ctrl: &[u8],
    buffer: &[u8],
    bound: usize,
) -> Result<(), DecodeError> {
    let data = decode_vertices(vertices, ctrl, buffer, 0, bound)?;
    let data = decode_triangles(triangles, codes, buffer, data, bound)?;

    if data == bound {
        Ok(())
    } else {
        Err(DecodeError::ExtraBytes)
    }
}

/// Returns worst case size requirement for [encode_meshlet].
pub fn encode_meshlet_bound(max_vertices: usize, max_triangles: usize) -> usize {
    let codes_size = max_triangles.div_ceil(2);
    let extra_size = max_triangles * 3;

    let ctrl_size = max_vertices.div_ceil(4);
    let data_size = max_vertices.div_ceil(4) * 16; // worst case: 16 bytes per vertex group

    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    codes_size + extra_size + ctrl_size + data_size + gap_size
}

/// Encodes meshlet data into an array of bytes that is generally smaller and compresses better compared to original.
///
/// Returns encoded data size on success, `None` on error; the only error condition is if buffer doesn't have enough space.
/// This function encodes a single meshlet; when encoding multiple meshlets, additional headers may be necessary to store vertex/triangle count and encoded size.
/// For maximum efficiency the meshlet being encoded should be optimized using [optimize_meshlet_level](crate::meshlet::utils::optimize_meshlet_level) with level 1+ (3 recommended); additionally, vertex reference data should be optimized for locality (fetch).
///
/// # Arguments
///
/// * `buffer`: must contain enough space for the encoded meshlet (use [encode_meshlet_bound] to compute worst case size)
/// * `vertices`: may be empty, in which case only triangle data is encoded; must contain at most 256 elements
/// * `triangles`: must contain at most 256 triangles (3 elements each)
pub fn encode_meshlet(buffer: &mut [u8], vertices: &[u32], triangles: &[u8]) -> Option<usize> {
    assert!(triangles.len().is_multiple_of(3));

    let vertex_count = vertices.len();
    let triangle_count = triangles.len() / 3;

    assert!(triangle_count <= 256 && vertex_count <= 256);

    // 4 bits per triangle + up to three bytes of extra data
    let mut codes = [0u8; 256 / 2];
    let mut extra = [0u8; 256 * 3];
    let codes_size = triangle_count.div_ceil(2);
    let extra_size = encode_triangles(&mut codes[..codes_size], &mut extra, triangles);

    // 2 bits per vertex + up to 4 bytes of actual data
    let mut ctrl = [0u8; 256 / 4];
    let mut data = [0u8; 256 * 4];
    let ctrl_size = vertex_count.div_ceil(4);
    let data_size = encode_vertices(&mut ctrl[..ctrl_size], &mut data, vertices);

    // we need to ensure that up to 16 bytes after extra+data are available for SIMD decoding
    // to minimize overhead, we place fixed-size codes+control at the end of the buffer
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    let result = codes_size + extra_size + ctrl_size + data_size + gap_size;

    if result > buffer.len() {
        return None;
    }

    // variable-size data first
    let (dst, buffer) = buffer.split_at_mut(data_size);
    dst.copy_from_slice(&data[..data_size]);
    let (dst, buffer) = buffer.split_at_mut(extra_size);
    dst.copy_from_slice(&extra[..extra_size]);

    // gap (for accelerated decoding) separates variable-size and fixed-size data
    let (dst, buffer) = buffer.split_at_mut(gap_size);
    dst.fill(0);

    // fixed-size data last; it can be located from buffer end during decoding
    let (dst, buffer) = buffer.split_at_mut(ctrl_size);
    dst.copy_from_slice(&ctrl[..ctrl_size]);
    buffer[..codes_size].copy_from_slice(&codes[..codes_size]);

    Some(result)
}

/// Decodes meshlet data from an array of bytes generated by [encode_meshlet].
///
/// Returns `Ok` if decoding was successful, and an error otherwise.
/// The decoder is safe to use for untrusted input, but it may produce garbage data.
///
/// The lengths of `vertices` and `triangles` must match the vertex and triangle counts used during encoding exactly.
///
/// # Arguments
///
/// * `vertices`: must contain the exact space for the resulting vertex data, either 16-bit (`u16`) or 32-bit (`u32`) vertex references; may be empty if the meshlet contains just triangle data
/// * `triangles`: must contain the exact space for the resulting triangle data, either 8-bit triangle indices (`[u8; 3]`) or 32-bit packed triangles (`u32`, stored as `a | (b << 8) | (c << 16)`)
/// * `buffer`: its length must be equal to the encoded size returned by [encode_meshlet]
pub fn decode_meshlet<V, T>(vertices: &mut [V], triangles: &mut [T], buffer: &[u8]) -> Result<(), DecodeError>
where
    V: MeshletVertex,
    T: MeshletTriangle,
{
    assert!(triangles.len() <= 256 && vertices.len() <= 256);

    // layout must match encoding
    let codes_size = triangles.len().div_ceil(2);
    let ctrl_size = vertices.len().div_ceil(4);
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    if buffer.len() < codes_size + ctrl_size + gap_size {
        return Err(DecodeError::UnexpectedEof);
    }

    let end = buffer.len();
    let codes = end - codes_size;
    let ctrl = codes - ctrl_size;

    // gap ensures we have at least 16 bytes available after bound; this allows decoders to over-read safely
    let bound = ctrl - gap_size;
    assert!(bound + 16 <= buffer.len());

    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
    ))]
    if simd::is_supported() {
        // SAFETY: the CPU supports the instructions used by the decoder
        return unsafe {
            simd::decode_meshlet_simd(
                vertices,
                triangles,
                &buffer[codes..],
                &buffer[ctrl..codes],
                buffer,
                bound,
            )
        };
    }

    decode_meshlet_scalar(
        vertices,
        triangles,
        &buffer[codes..],
        &buffer[ctrl..codes],
        buffer,
        bound,
    )
}

/// Decodes meshlet data from an array of bytes generated by [encode_meshlet], equivalent to [decode_meshlet] with 32-bit vertex references and triangles.
pub fn decode_meshlet_raw(vertices: &mut [u32], triangles: &mut [u32], buffer: &[u8]) -> Result<(), DecodeError> {
    decode_meshlet(vertices, triangles, buffer)
}

#[cfg(test)]
mod test {
    use super::*;

    use std::fmt::Debug;

    const VERTICES: [u32; 7] = [5, 12, 140, 0, 12389, 123456789, 7];

    #[rustfmt::skip]
    const TRIANGLES: [u8; 5 * 3] = [
        0, 1, 2,
        2, 1, 3,
        3, 5, 4,
        2, 0, 6,
        6, 6, 6,
    ];

    #[test]
    fn test_encode_meshlet_bound() {
        let bound = encode_meshlet_bound(7, 5);

        let mut enc = [0u8; 256];
        let size = encode_meshlet(&mut enc, &VERTICES, &TRIANGLES).unwrap();
        assert!(size > 0 && size <= bound);

        assert!(encode_meshlet(&mut enc[..size - 1], &VERTICES, &TRIANGLES).is_none());
    }

    fn validate_decode_meshlet<V, T>(data: &[u8], vertices: &[u32], triangles: &[u8])
    where
        V: MeshletVertex + Default + Debug + PartialEq,
        T: MeshletTriangle + Default + Debug + PartialEq,
    {
        let mut rv = vec![V::default(); vertices.len()];
        let mut rt = vec![T::default(); triangles.len() / 3];

        assert!(decode_meshlet(&mut rv, &mut rt, data).is_ok());

        for (r, v) in rv.iter().zip(vertices) {
            assert_eq!(*r, V::from_index(*v));
        }

        for (tri, abc) in rt.iter().zip(triangles.as_chunks::<3>().0) {
            let [a, b, c] = *abc;

            let abc = T::from_packed(u32::from_le_bytes([a, b, c, 0]));
            let bca = T::from_packed(u32::from_le_bytes([b, c, a, 0]));
            let cba = T::from_packed(u32::from_le_bytes([c, a, b, 0]));

            assert!(*tri == abc || *tri == bca || *tri == cba);
        }
    }

    #[test]
    fn test_decode_meshlet_safety() {
        let mut buffer = [0u8; 256];
        let size = encode_meshlet(&mut buffer, &VERTICES, &TRIANGLES).unwrap();
        let enc = &buffer[..size];

        validate_decode_meshlet::<u32, u32>(enc, &VERTICES, &TRIANGLES);
        validate_decode_meshlet::<u32, [u8; 3]>(enc, &VERTICES, &TRIANGLES);
        validate_decode_meshlet::<u16, u32>(enc, &VERTICES, &TRIANGLES);
        validate_decode_meshlet::<u16, [u8; 3]>(enc, &VERTICES, &TRIANGLES);

        // any truncated input should not be decodable; we check both prefix and suffix truncation
        let mut rv = [0u32; 7];
        let mut rt = [0u32; 5];

        for i in 1..size {
            assert!(decode_meshlet(&mut rv, &mut rt, &enc[..i]).is_err());
            assert!(decode_meshlet(&mut rv, &mut rt, &enc[i..]).is_err());
        }

        // we need to test truncated inputs for short representations too
        let mut rvs = [0u16; 7];
        let mut rts = [[0u8; 3]; 5];

        for i in 1..size {
            assert!(decode_meshlet(&mut rvs, &mut rts, &enc[..i]).is_err());
            assert!(decode_meshlet(&mut rvs, &mut rts, &enc[i..]).is_err());
        }

        let mut rvr = [0u32; 7];
        let mut rtr = [0u32; 5];

        for i in 1..size {
            assert!(decode_meshlet_raw(&mut rvr, &mut rtr, &enc[..i]).is_err());
            assert!(decode_meshlet_raw(&mut rvr, &mut rtr, &enc[i..]).is_err());
        }

        // otherwise, decode_meshlet and decode_meshlet_raw should agree
        assert!(decode_meshlet(&mut rv, &mut rt, enc).is_ok());
        assert!(decode_meshlet_raw(&mut rvr, &mut rtr, enc).is_ok());

        assert_eq!(rv, rvr);
        assert_eq!(rt, rtr);
    }

    #[test]
    fn test_decode_meshlet_basic() {
        const TRIANGLES: [[u8; 3]; 5] = [[0, 1, 2], [2, 1, 3], [4, 3, 5], [2, 0, 6], [6, 6, 6]];

        #[rustfmt::skip]
        const ENCODED: [u8; 46] = [
            0x0a, 0x0c, 0xfe, 0x19, 0x01, 0xc8, 0x60, 0x00, 0x00, 0x5e, 0x39, 0xb7, 0x0e, 0x1d, 0x9a, 0xb7,
            0x0e, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x05, 0x02, 0x00, 0x06, 0x06, 0x06, 0x06, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x87, 0xff, 0x2c, 0xff, 0x0f,
        ];

        let mut rv = [0u32; 7];
        let mut rt = [[0u8; 3]; 5];

        assert!(decode_meshlet(&mut rv, &mut rt, &ENCODED).is_ok());
        assert_eq!(rv, VERTICES);
        assert_eq!(rt, TRIANGLES);
    }

    #[test]
    fn test_decode_meshlet_typical() {
        #[rustfmt::skip]
        const TRIANGLES: [u8; 44 * 3] = [
            0, 1, 2, 0, 2, 3, 3, 2, 4, 3, 4, 5, 0, 3, 6, 6, 3, 5, 0, 6, 7, 7, 6, 8,
            8, 6, 5, 7, 8, 9, 8, 5, 10, 10, 5, 4, 10, 4, 11, 11, 4, 12, 11, 12, 13, 10, 11, 14,
            10, 14, 8, 14, 11, 15, 15, 11, 13, 15, 13, 16, 15, 16, 14, 16, 13, 17, 14, 16, 18, 14, 18, 8,
            18, 16, 19, 19, 16, 20, 20, 16, 17, 20, 17, 21, 20, 21, 22, 20, 22, 19, 22, 21, 23, 19, 22, 24,
            19, 24, 25, 19, 25, 18, 18, 25, 26, 18, 26, 8, 8, 26, 9, 22, 23, 27, 22, 27, 24, 27, 23, 28,
            27, 28, 29, 27, 29, 24, 29, 28, 30, 24, 29, 31,
        ];

        #[rustfmt::skip]
        const VERTICES: [u32; 32] = [
            10, 11, 9, 12, 8, 13, 14, 15, 16, 17, 18, 19, 0, 20, 21, 22,
            23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
        ];

        #[rustfmt::skip]
        const ENCODED: [u8; 53] = [
            0x14, 0x05, 0x04, 0x09, 0x08, 0x27, 0x26, 0x05, 0x05, 0x04, 0x08, 0x0d, 0x0e, 0x08, 0x11, 0x13,
            0x12, 0x08, 0x09, 0x16, 0x17, 0x18, 0x18, 0x0d, 0x03, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x0c,
            0x02, 0x38, 0x24, 0x43, 0x34, 0x20, 0x80, 0x61, 0x03, 0x61, 0x16, 0x26, 0x03, 0x10, 0x66, 0x10,
            0x12, 0xe3, 0x61, 0x10, 0x66,
        ];

        let mut rv = [0u32; 32];
        let mut rt = [[0u8; 3]; 44];

        assert!(decode_meshlet(&mut rv, &mut rt, &ENCODED).is_ok());
        assert_eq!(rv, VERTICES);
        assert_eq!(rt.as_flattened(), TRIANGLES);
    }

    fn compare_decode_meshlet_scalar<V, T>(data: &[u8], vertex_count: usize, triangle_count: usize)
    where
        V: MeshletVertex + Default + Debug + PartialEq,
        T: MeshletTriangle + Default + Debug + PartialEq,
    {
        let mut rv = vec![V::default(); vertex_count];
        let mut rt = vec![T::default(); triangle_count];

        assert!(decode_meshlet(&mut rv, &mut rt, data).is_ok());

        let mut sv = vec![V::default(); vertex_count];
        let mut st = vec![T::default(); triangle_count];

        let codes = data.len() - triangle_count.div_ceil(2);
        let ctrl = codes - vertex_count.div_ceil(4);
        let gap = 16usize.saturating_sub(data.len() - ctrl);

        let result = decode_meshlet_scalar(&mut sv, &mut st, &data[codes..], &data[ctrl..codes], data, ctrl - gap);
        assert!(result.is_ok());

        assert_eq!(rv, sv);
        assert_eq!(rt, st);
    }

    #[test]
    fn test_decode_meshlet_random() {
        let mut state = 1u32;
        let mut random = |max: u32| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) % max
        };

        let mut buffer = vec![0u8; encode_meshlet_bound(256, 256)];

        for i in 0..200 {
            // covers every tail size, and the limits
            let vertex_count = if i == 0 { 256 } else { random(40) as usize };
            let triangle_count = if i == 0 { 256 } else { random(40) as usize };

            // deltas need a different number of bytes for each group
            let mut last = 0u32;
            let mut vertices = vec![0u32; vertex_count];
            for group in vertices.chunks_mut(4) {
                let bits = random(33);
                for v in group {
                    let d = ((random(1 << 16) << 16) | random(1 << 16)) as u64 & ((1 << bits) - 1);
                    last = last.wrapping_add(d as u32).wrapping_add(random(2));
                    *v = last;
                }
            }

            // mix of edge reuse, new vertices and arbitrary indices
            let mut triangles = Vec::with_capacity(triangle_count * 3);
            let mut next = 0u8;
            for t in 0..triangle_count {
                let mut vertex = |random: &mut dyn FnMut(u32) -> u32| {
                    if random(3) == 0 {
                        random(256) as u8
                    } else {
                        next = next.wrapping_add(1);
                        next.wrapping_sub(1)
                    }
                };

                if t > 0 && random(4) != 0 {
                    let back = 1 + random(3.min(t as u32)) as usize;
                    let edge = [[2, 1], [0, 2], [1, 0]][random(3) as usize];
                    let source = (t - back) * 3;
                    let (a, b) = (triangles[source + edge[0]], triangles[source + edge[1]]);
                    triangles.extend([a, b, vertex(&mut random)]);
                } else {
                    let tri = [
                        vertex(&mut random),
                        vertex(&mut random),
                        vertex(&mut random),
                    ];
                    triangles.extend(tri);
                }
            }

            let size = encode_meshlet(&mut buffer, &vertices, &triangles).unwrap();
            let enc = &buffer[..size];

            validate_decode_meshlet::<u32, u32>(enc, &vertices, &triangles);

            compare_decode_meshlet_scalar::<u32, u32>(enc, vertex_count, triangle_count);
            compare_decode_meshlet_scalar::<u32, [u8; 3]>(enc, vertex_count, triangle_count);
            compare_decode_meshlet_scalar::<u16, u32>(enc, vertex_count, triangle_count);
            compare_decode_meshlet_scalar::<u16, [u8; 3]>(enc, vertex_count, triangle_count);

            // corrupted data may decode to garbage or fail, but must not panic
            for _ in 0..10 {
                let mut corrupted = enc.to_vec();
                for _ in 0..3 {
                    corrupted[random(size as u32) as usize] = random(256) as u8;
                }
                corrupted.truncate(size - random(3) as usize);

                let _ = decode_meshlet(
                    &mut vec![0u32; vertex_count],
                    &mut vec![[0u8; 3]; triangle_count],
                    &corrupted,
                );
            }
        }
    }
}
