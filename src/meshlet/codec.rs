//! Encodes and decodes meshlet data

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

    const MASKS: [u32; 5] = [0, 0xff, 0xffff, 0xffffff, 0xffffffff];

    for (group, code4) in vertices.chunks_mut(4).zip(ctrl) {
        if data > bound {
            return Err(DecodeError::UnexpectedEof);
        }

        for k in 0..4 {
            let code = ((code4 >> k) & 1) | ((code4 >> (k + 3)) & 2);
            let length = if *code4 == 0xff { 4 } else { code as usize };

            // branchlessly read up to 4 bytes
            let v = u32::from_le_bytes(buffer[data..data + 4].try_into().unwrap()) & MASKS[length];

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

/// Returns worst case size requirement for [encode_meshlet].
pub fn encode_meshlet_bound(max_vertices: usize, max_triangles: usize) -> usize {
    let codes_size = max_triangles.div_ceil(2);
    let extra_size = max_triangles * 3;

    let ctrl_size = max_vertices.div_ceil(4);
    let data_size = max_vertices.div_ceil(4) * 16; // worst case: 16 bytes per vertex group

    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    codes_size + extra_size + ctrl_size + data_size + gap_size
}

/// Experimental: Meshlet encoder (work in progress; data format and APIs are subject to change)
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

/// Experimental: Meshlet decoder (work in progress; data format and APIs are subject to change)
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

    let data = decode_vertices(vertices, &buffer[ctrl..], buffer, 0, bound)?;
    let data = decode_triangles(triangles, &buffer[codes..], buffer, data, bound)?;

    if data == bound {
        Ok(())
    } else {
        Err(DecodeError::ExtraBytes)
    }
}

/// Experimental: Meshlet decoder (work in progress; data format and APIs are subject to change)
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
        7, 7, 7,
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
}
