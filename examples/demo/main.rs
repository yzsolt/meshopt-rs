#![allow(clippy::identity_op)]

mod clusterlod;
mod nanite;

use meshopt_rs::cluster::*;
use meshopt_rs::index::buffer::*;
use meshopt_rs::index::generator::*;
use meshopt_rs::index::sequence::*;
use meshopt_rs::index::*;
use meshopt_rs::meshlet::codec::*;
use meshopt_rs::meshlet::utils::*;
use meshopt_rs::overdraw::*;
use meshopt_rs::partition::*;
use meshopt_rs::quantize::*;
#[cfg(feature = "experimental")]
use meshopt_rs::remesh::*;
use meshopt_rs::simplify::*;
use meshopt_rs::spatial_order::*;
use meshopt_rs::stripify::*;
use meshopt_rs::tangent_space::*;
use meshopt_rs::vertex::buffer::*;
use meshopt_rs::vertex::cache::*;
use meshopt_rs::vertex::fetch::*;
use meshopt_rs::vertex::*;
use meshopt_rs::{INVALID_INDEX, Stream};

use std::cell::Cell;
use std::env;
use std::f64::consts::PI;
use std::fmt::Debug;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
struct DemoVertex {
    p: [f32; 3],
    n: [f32; 3],
    t: [f32; 2],
}

impl Vertex<3> for DemoVertex {
    fn pos(&self) -> [f32; 3] {
        self.p
    }

    fn attrs(&self) -> [f32; 3] {
        self.n
    }
}

// includes all attributes, for the clustered LOD demo
impl Vertex<5> for DemoVertex {
    fn pos(&self) -> [f32; 3] {
        self.p
    }

    fn attrs(&self) -> [f32; 5] {
        [self.n[0], self.n[1], self.n[2], self.t[0], self.t[1]]
    }
}

impl Vertex<0> for DemoVertex {
    fn pos(&self) -> [f32; 3] {
        self.p
    }
}

impl clusterlod::VertexMut for DemoVertex {
    fn set_pos(&mut self, pos: [f32; 3]) {
        self.p = pos;
    }
}

#[derive(Clone, Default)]
struct Mesh {
    vertices: Vec<DemoVertex>,
    indices: Vec<u32>,
}

impl Mesh {
    pub fn load<P>(path: P) -> Result<Mesh, tobj::LoadError>
    where
        P: AsRef<Path> + Clone + Debug,
    {
        let start = Instant::now();

        let (models, _materials) = tobj::load_obj(
            path.clone(),
            &tobj::LoadOptions {
                triangulate: true,
                // faces with two vertices can't be triangulated
                ignore_points: true,
                ignore_lines: true,
                ..Default::default()
            },
        )?;

        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for model in models.iter() {
            let mesh = &model.mesh;
            assert!(mesh.positions.len().is_multiple_of(3));

            vertices.reserve(mesh.indices.len());
            indices.extend_from_slice(&mesh.indices);

            for i in 0..mesh.indices.len() {
                let mut vertex = DemoVertex::default();

                let pi = mesh.indices[i] as usize;
                let ni = mesh.normal_indices[i] as usize;
                let ti = mesh.texcoord_indices[i] as usize;

                vertex.p.copy_from_slice(&mesh.positions[3 * pi..3 * (pi + 1)]);

                if !mesh.normals.is_empty() {
                    vertex.n.copy_from_slice(&mesh.normals[3 * ni..3 * (ni + 1)]);
                }

                if !mesh.texcoords.is_empty() {
                    vertex.t.copy_from_slice(&mesh.texcoords[2 * ti..2 * (ti + 1)]);
                }

                vertices.push(vertex);
            }
        }

        let read = start.elapsed();
        let start = Instant::now();

        let total_indices = indices.len();
        let mut result = Mesh::default();

        // empty mesh
        if total_indices == 0 {
            println!("Mesh {:?} is empty, skipping", path);
            return Ok(result);
        }

        let mut remap = vec![0; total_indices];

        let total_vertices = generate_vertex_remap(&mut remap, None, &Stream::from_slice(&vertices));

        result.indices = remap;

        result.vertices.resize(total_vertices, DemoVertex::default());
        remap_vertex_buffer(&mut result.vertices, &vertices, &result.indices);

        let indexed = start.elapsed();

        println!(
            "# {:?}: {} vertices, {} triangles; read in {:.2} msec; indexed in {:.2} msec",
            path,
            result.vertices.len(),
            total_indices / 3,
            read.as_micros() as f64 / 1000.0,
            indexed.as_micros() as f64 / 1000.0,
        );

        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[repr(C)]
struct PackedVertex {
    p: [u16; 4], // padded to 4b boundary
    n: [i8; 4],
    t: [u16; 2],
}

fn pack_mesh(pv: &mut [PackedVertex], vertices: &[DemoVertex]) {
    for i in 0..vertices.len() {
        let vi = vertices[i];
        let pvi = &mut pv[i];

        pvi.p[0] = quantize_half(vi.p[0]);
        pvi.p[1] = quantize_half(vi.p[1]);
        pvi.p[2] = quantize_half(vi.p[2]);
        pvi.p[3] = 0;

        pvi.n[0] = quantize_snorm(vi.n[0], 8) as i8;
        pvi.n[1] = quantize_snorm(vi.n[1], 8) as i8;
        pvi.n[2] = quantize_snorm(vi.n[2], 8) as i8;
        pvi.n[3] = 0;

        pvi.t[0] = quantize_half(vi.t[0]);
        pvi.t[1] = quantize_half(vi.t[1]);
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[repr(C)]
struct PackedVertexOct {
    p: [u16; 3],
    n: [i8; 2], // octahedron encoded normal, aliases .pw
    t: [u16; 2],
}

fn pack_mesh_oct(pv: &mut [PackedVertexOct], vertices: &[DemoVertex]) {
    for i in 0..vertices.len() {
        let vi = vertices[i];
        let pvi = &mut pv[i];

        pvi.p[0] = quantize_half(vi.p[0]);
        pvi.p[1] = quantize_half(vi.p[1]);
        pvi.p[2] = quantize_half(vi.p[2]);

        let nsum = vi.n[0].abs() + vi.n[1].abs() + vi.n[2].abs();
        let nx = vi.n[0] / nsum;
        let ny = vi.n[1] / nsum;
        let nz = vi.n[2];

        let nu = if nz >= 0.0 {
            nx
        } else {
            (1.0 - ny.abs()) * if nx >= 0.0 { 1.0 } else { -1.0 }
        };
        let nv = if nz >= 0.0 {
            ny
        } else {
            (1.0 - nx.abs()) * if ny >= 0.0 { 1.0 } else { -1.0 }
        };

        pvi.n[0] = quantize_snorm(nu, 8) as i8;
        pvi.n[1] = quantize_snorm(nv, 8) as i8;

        pvi.t[0] = quantize_half(vi.t[0]);
        pvi.t[1] = quantize_half(vi.t[1]);
    }
}

fn optimize(mesh: &Mesh, fifo: bool) {
    let mut copy = mesh.clone();
    // note: we assume that the mesh is already optimally indexed (via `Mesh::load`); if that is not the case, you'd need to reindex first

    let start = Instant::now();

    // vertex cache optimization should go first as it provides starting order for overdraw
    // note: fifo optimization is not recommended as a default, since it produces worse results, but it's faster to run so it can be useful for procedural meshes
    if fifo {
        optimize_vertex_cache_fifo(
            &mut copy.indices,
            &mesh.indices,
            copy.vertices.len(),
            /* cache_size= */ 16,
        );
    } else {
        optimize_vertex_cache(&mut copy.indices, &mesh.indices, copy.vertices.len());
    }

    // reorder indices for overdraw, balancing overdraw and vertex cache efficiency
    const THRESHOLD: f32 = 1.01; // allow up to 1% worse ACMR to get more reordering opportunities for overdraw
    let indices_copy = copy.indices.clone();
    optimize_overdraw(&mut copy.indices, &indices_copy, &copy.vertices, THRESHOLD);

    // vertex fetch optimization should go last as it depends on the final index order
    optimize_vertex_fetch(&mut copy.vertices, &mut copy.indices, &mesh.vertices);

    let duration = start.elapsed();

    let vcs = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 16, 0, 0);
    let vfs = analyze_vertex_fetch(&copy.indices, copy.vertices.len(), std::mem::size_of::<DemoVertex>());
    let os = analyze_overdraw(&copy.indices, &copy.vertices);

    let vcs_nv = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 32, 32, 32);
    let vcs_amd = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 14, 64, 128);
    let vcs_intel = analyze_vertex_cache(&copy.indices, copy.vertices.len(), 128, 0, 0);

    println!(
        "Optimize{}: ACMR {:.6} ATVR {:.6} (NV {:.6} AMD {:.6} Intel {:.6}) overfetch {:.6} overdraw {:.6} in {:.2} msec",
        if fifo { "F" } else { " " },
        vcs.acmr,
        vcs.atvr,
        vcs_nv.atvr,
        vcs_amd.atvr,
        vcs_intel.atvr,
        vfs.overfetch,
        os.overdraw,
        duration.as_micros() as f64 / 1000.0
    );
}

fn compress_data<T>(data: &[T]) -> usize {
    use miniz_oxide::deflate::CompressionLevel;
    use miniz_oxide::deflate::core::*;

    let flags = create_comp_flags_from_zip_params(
        CompressionLevel::DefaultLevel as i32,
        15,
        CompressionStrategy::Default as i32,
    );
    let mut compressor = CompressorOxide::new(flags);

    let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };

    // Taken from miniz.c as miniz_oxide has no equivalent function
    let bound = (128 + (src.len() * 110) / 100).max(128 + src.len() + ((src.len() / (31 * 1024)) + 1) * 5);

    let mut dst = vec![0; bound];

    let (state, _cursor_src, cursor_dst) = compress(&mut compressor, src, &mut dst, TDEFLFlush::Finish);

    assert_eq!(state, TDEFLStatus::Done);

    cursor_dst
}

fn encode_index(indices: &[u32], vertex_count: usize, desc: char) {
    // allocate result outside of the timing loop to exclude memset() from decode timing
    let mut result = vec![0; indices.len()];

    let start = Instant::now();

    let mut buffer = vec![0; encode_index_buffer_bound(indices.len(), vertex_count)];
    let size = encode_index_buffer(&mut buffer, indices, IndexEncodingVersion::default()).unwrap();
    buffer.resize(size, 0);

    let encode = start.elapsed();
    let start = Instant::now();

    let res = decode_index_buffer(&mut result, &buffer);
    assert!(res.is_ok());

    let decode = start.elapsed();

    let csize = compress_data(&buffer);

    for (i, triangle) in indices.chunks_exact(3).enumerate() {
        let mut r = [0; 3];
        r.copy_from_slice(&result[i * 3..i * 3 + 3]);

        let mut r1 = r;
        r1.rotate_left(1);

        let mut r2 = r;
        r2.rotate_left(2);

        assert!(triangle == r || triangle == r1 || triangle == r2);
    }

    println!(
        "IdxCodec{}: {:.1} bits/triangle (post-deflate {:.1} bits/triangle); encode {:.2} msec ({:.3} GB/s), decode {:.2} msec ({:.2} GB/s)",
        desc,
        (buffer.len() * 8) as f64 / (indices.len() / 3) as f64,
        (csize * 8) as f64 / (indices.len() / 3) as f64,
        encode.as_micros() as f64 / 1000.0,
        ((result.len() * 4) as f64 / 1e9) / encode.as_secs_f64(),
        decode.as_micros() as f64 / 1000.0,
        ((result.len() * 4) as f64 / 1e9) / decode.as_secs_f64(),
    );
}

fn encode_index_mesh(mesh: &Mesh, desc: char) {
    encode_index(&mesh.indices, mesh.vertices.len(), desc);
}

fn encode_index_sequence1(data: &[u32], vertex_count: usize, desc: char) {
    // allocate result outside of the timing loop to exclude memset() from decode timing
    let mut result = vec![0; data.len()];

    let start = Instant::now();

    let mut buffer = vec![0; encode_index_sequence_bound(data.len(), vertex_count)];
    let size = encode_index_sequence(&mut buffer, data, IndexEncodingVersion::default());
    buffer.resize(size, 0);

    let encode = start.elapsed();
    let start = Instant::now();

    let res = decode_index_sequence(&mut result, &buffer);
    assert!(res.is_ok());

    let decode = start.elapsed();

    let csize = compress_data(&buffer);

    assert_eq!(data, result);

    println!(
        "IdxCodec{}: {:.1} bits/index (post-deflate {:.1} bits/index); encode {:.2} msec ({:.3} GB/s), decode {:.2} msec ({:.2} GB/s)",
        desc,
        (buffer.len() * 8) as f64 / data.len() as f64,
        (csize * 8) as f64 / data.len() as f64,
        encode.as_micros() as f64 / 1000.0,
        ((result.len() * 4) as f64 / 1e9) / encode.as_secs_f64(),
        decode.as_micros() as f64 / 1000.0,
        ((result.len() * 4) as f64 / 1e9) / decode.as_secs_f64(),
    );
}

fn validate_decode_meshlet<V, T>(data: &[u8], vertices: &[u32], triangles: &[u8], unpack: impl Fn(&T) -> u32)
where
    V: MeshletVertex + Default + Debug + PartialEq,
    T: MeshletTriangle + Default,
{
    let mut rv = [V::default(); 256];
    let mut rt = [T::default(); 256];
    let rv = &mut rv[..vertices.len()];
    let rt = &mut rt[..triangles.len() / 3];

    let rc = decode_meshlet(rv, rt, data);
    assert!(rc.is_ok());

    for (r, v) in rv.iter().zip(vertices) {
        assert_eq!(*r, V::from_index(*v));
    }

    for (tri, abc) in rt.iter().zip(triangles.as_chunks::<3>().0) {
        let [a, b, c] = *abc;

        let tri = unpack(tri);

        let abc = u32::from_le_bytes([a, b, c, 0]);
        let bca = u32::from_le_bytes([b, c, a, 0]);
        let cba = u32::from_le_bytes([c, a, b, 0]);

        assert!(tri == abc || tri == bca || tri == cba);
    }
}

fn encode_meshlets(mesh: &Mesh, max_vertices: usize, max_triangles: usize, reorder: bool, level: u32) {
    let max_meshlets = build_meshlets_bound(mesh.indices.len(), max_vertices, max_triangles);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];

    let size = build_meshlets(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        &mesh.indices,
        &from_slice(&mesh.vertices, |v| v.p),
        max_vertices,
        max_triangles,
        0.0,
    );
    meshlets.truncate(size);

    if let Some(last) = meshlets.last() {
        // this is an example of how to trim the vertex/triangle arrays when copying data out to GPU storage
        meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
        meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);
    }

    let mut cbuf = vec![0; encode_meshlet_bound(max_vertices, max_triangles)];

    // optimize each meshlet for locality; this is important for performance, and critical for good compression
    for meshlet in &meshlets {
        optimize_meshlet_level(
            meshlet.vertices_mut(&mut meshlet_vertices),
            meshlet.triangles_mut(&mut meshlet_triangles),
            level,
        );
    }

    // optimize the order of vertex references within each meshlet and globally; this is valuable for access locality and critical for compression of vertex references
    // note that this reorders the vertex buffer too, so if a traditional index buffer is required it would need to be reconstructed from the meshlet data for optimal locality
    let mut vertices = mesh.vertices.clone();
    if reorder {
        optimize_vertex_fetch(&mut vertices, &mut meshlet_vertices, &mesh.vertices);
    }

    let mut mbst = 0;

    let mut packed: Vec<u8> = Vec::new();

    for meshlet in &meshlets {
        let vertices = meshlet.vertices(&meshlet_vertices);
        let triangles = meshlet.triangles(&meshlet_triangles);

        let mbs = encode_meshlet(&mut cbuf, vertices, triangles).unwrap();

        // 24-bit header: 7 bit (vertex_count-1), 7 bit (triangle_count-1), 10 bit size
        // fits up to 128v/128t meshlet with 1024 bytes of encoded data; encode_meshlet_bound(128, 128) < 1000
        assert!(meshlet.vertex_count - 1 < 128 && meshlet.triangle_count - 1 < 128 && mbs < 1024);
        let header = ((meshlet.vertex_count - 1) & 0x7f)
            | (((meshlet.triangle_count - 1) & 0x7f) << 7)
            | ((mbs as u32 & 0x3ff) << 14);
        packed.extend(&header.to_le_bytes()[..3]);
        packed.extend(&cbuf[..mbs]);

        let data = &cbuf[..mbs];
        let unpack = |t: &[u8; 3]| u32::from_le_bytes([t[0], t[1], t[2], 0]);

        validate_decode_meshlet::<u32, u32>(data, vertices, triangles, |t| *t);
        validate_decode_meshlet::<u32, [u8; 3]>(data, vertices, triangles, unpack);
        validate_decode_meshlet::<u16, u32>(data, vertices, triangles, |t| *t);
        validate_decode_meshlet::<u16, [u8; 3]>(data, vertices, triangles, unpack);

        mbst += mbs;
    }

    let mbc = compress_data(&packed);

    let triangle_count = (mesh.indices.len() / 3) as f64;

    println!(
        "MeshletCodec ({}/{}): {} meshlets, {} bytes/meshlet; {} bytes, {:.1} bits/triangle",
        max_vertices,
        max_triangles,
        meshlets.len(),
        mbst / meshlets.len(),
        mbst,
        (mbst * 8) as f64 / triangle_count,
    );
    println!(
        "MeshletCodec ({}/{}, packed): {} bytes/meshlet, {:.1} bits/triangle; post-deflate: {} bytes/meshlet, {:.1} bits/triangle)",
        max_vertices,
        max_triangles,
        packed.len() / meshlets.len(),
        (packed.len() * 8) as f64 / triangle_count,
        mbc / meshlets.len(),
        (mbc * 8) as f64 / triangle_count,
    );

    let mut mbtime = f64::MAX;

    for _ in 0..10 {
        let mut rv = [0u32; 256];
        let mut rt = [0u32; 256];

        let start = Instant::now();

        let mut p = &packed[..];
        for _ in 0..meshlets.len() {
            let header = u32::from_le_bytes([p[0], p[1], p[2], 0]);
            let vertex_count = (header & 0x7f) as usize + 1;
            let triangle_count = ((header >> 7) & 0x7f) as usize + 1;
            let size = ((header >> 14) & 0x3ff) as usize;
            let _ = decode_meshlet_raw(&mut rv[..vertex_count], &mut rt[..triangle_count], &p[3..3 + size]);
            p = &p[3 + size..];
        }

        mbtime = mbtime.min(start.elapsed().as_secs_f64());
    }

    println!(
        "MeshletCodec ({}/{}, packed): decode time {:.3} msec, {:.3}B tri/sec, {:.1} ns/meshlet",
        max_vertices,
        max_triangles,
        mbtime * 1000.0,
        triangle_count / 1e9 / mbtime,
        mbtime * 1e9 / meshlets.len() as f64,
    );
}

fn write_bits(data: &mut Vec<u8>, acc: &mut u32, acc_bits: &mut u32, value: u32, bits: u32) {
    assert!(value < (1 << bits));
    assert!(*acc_bits + bits <= 32);

    *acc |= value << *acc_bits;
    *acc_bits += bits;

    while *acc_bits >= 8 {
        data.push((*acc & 0xff) as u8);
        *acc >>= 8;
        *acc_bits -= 8;
    }
}

fn encode_meshlets_dxr(mesh: &Mesh, max_triangles: usize, min_exp: i32, level: u32) {
    // split mesh into clusters, optimized for RT
    let min_triangles = max_triangles / 4;
    let max_vertices = 256;
    let fill_weight = 0.25;
    let max_meshlets = build_meshlets_bound(mesh.indices.len(), max_vertices, min_triangles);

    let mut shadow_indices = vec![0u32; mesh.indices.len()];
    let position_stream = Stream::from_slice_with_subset(&mesh.vertices, 0..std::mem::size_of::<f32>() * 3);
    generate_shadow_index_buffer(&mut shadow_indices, &mesh.indices, &position_stream);

    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];

    let size = build_meshlets_spatial(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        &shadow_indices,
        &from_slice(&mesh.vertices, |v| v.p),
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );
    meshlets.truncate(size);

    if let Some(last) = meshlets.last() {
        // this is an example of how to trim the vertex/triangle arrays when copying data out to GPU storage
        meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
        meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);
    }

    // optimize each meshlet for locality; this is critical for good compression
    for meshlet in &meshlets {
        optimize_meshlet_level(
            meshlet.vertices_mut(&mut meshlet_vertices),
            meshlet.triangles_mut(&mut meshlet_triangles),
            level,
        );
    }

    // compute shared exponent per mesh:
    // - must be at most min_exp which should be set to maximum required precision (e.g. -10 for 1mm accuracy given metric units)
    // - must accommodate each cluster to fit into Compressed1 DXR encoding (16-bit offsets from 24-bit anchors)
    // note, for DGF parity min_exp should be set based on mesh AABB; we do not do this as we do not consider this rigorous.
    let mut exponent = min_exp;

    for meshlet in &meshlets {
        let mut minv = [f32::MAX; 3];
        let mut maxv = [-f32::MAX; 3];

        for v in meshlet.vertices(&meshlet_vertices) {
            let p = &mesh.vertices[*v as usize].p;

            for k in 0..3 {
                minv[k] = minv[k].min(p[k]);
                maxv[k] = maxv[k].max(p[k]);
            }
        }

        let cexp = compute_position_exponent(&minv, &maxv, min_exp, /* max_bits= */ 16);
        exponent = exponent.max(cexp);
    }

    let mut packed = Vec::new();
    let mut stats_headers = 0;
    let mut stats_positions = 0;
    let mut stats_topology = 0;

    for meshlet in &meshlets {
        // for each cluster, use meshopt codec for meshlet topology; will need to decode using decode_meshlet at runtime
        let mut topology = [0u8; 1024];
        assert!(encode_meshlet_bound(0, max_triangles) <= topology.len());

        let tops = encode_meshlet(&mut topology, &[], meshlet.triangles(&meshlet_triangles)).unwrap();
        assert!(tops > 0);

        // for each cluster, positions are encoded using 24-bit anchor and up-to-16-bit offset per axis
        let scale = 2f32.powi(exponent);

        let vertices = meshlet.vertices(&meshlet_vertices);

        let mut positions = [[0i32; 3]; 256];
        let positions = &mut positions[..vertices.len()];
        let mut anchor = [i32::MAX; 3];

        for (position, v) in positions.iter_mut().zip(vertices) {
            let p = &mesh.vertices[*v as usize].p;

            for k in 0..3 {
                position[k] = (p[k] / scale).round() as i32;
                anchor[k] = anchor[k].min(position[k]);
            }
        }

        // compute optimal per-cluster per-axis bit count
        let mut bits = [1u32; 3];

        for position in positions.iter() {
            for k in 0..3 {
                let v = position[k] - anchor[k];
                assert!((0..(1 << 16)).contains(&v));

                while v >= (1 << bits[k]) {
                    bits[k] += 1;
                }
            }
        }

        // prepare cluster header: 1 word with cluster sizes, and 3 words for DXR-compatible cluster position header
        // see https://microsoft.github.io/DirectX-Specs/d3d/Raytracing2.html#compressed1-position-encoding
        let header = [
            (meshlet.vertex_count - 1) | ((meshlet.triangle_count - 1) << 8) | ((tops as u32) << 16),
            ((anchor[0] as u32) << 8) | (exponent + 127) as u32,
            ((anchor[1] as u32) << 8) | ((bits[1] - 1) << 4) | (bits[0] - 1),
            ((anchor[2] as u32) << 8) | (bits[2] - 1),
        ];

        // write cluster header, cluster positions, and cluster topology
        // note: we write the data in a way that is easiest to consume for the decoding; however, for best post-deflate compression consider reordering it
        // (by grouping headers, positions, and topology into three separate streams)
        // maximum post-deflate compression can be achieved by interleaving the cluster position bits per axis (all X => all Y => all Z), but that requires extra decoding work
        // this layout can be decoded using `decode_meshlet` + `copy_from_slice` when the consumer is DXR2-compatible.
        for word in header {
            packed.extend_from_slice(&word.to_le_bytes());
        }

        let mut acc = 0;
        let mut acc_bits = 0;

        for position in positions.iter() {
            for k in 0..3 {
                write_bits(
                    &mut packed,
                    &mut acc,
                    &mut acc_bits,
                    (position[k] - anchor[k]) as u32,
                    bits[k],
                );
            }
        }

        if acc_bits != 0 {
            packed.push((acc & 0xff) as u8);
        }

        packed.extend_from_slice(&topology[..tops]);

        stats_headers += 4 * 4;
        stats_positions += (vertices.len() * bits.iter().sum::<u32>() as usize).div_ceil(8);
        stats_topology += tops;
    }

    let mbc = compress_data(&packed);
    let tris = (mesh.indices.len() / 3) as f64;

    println!(
        "MeshletCodecDXR ({}@{}): {} meshlets, {} bytes; {:.1} bytes/triangle ({:.1} headers, {:.1} positions, {:.1} topology); post-deflate: {:.1} bytes/triangle",
        max_triangles,
        exponent,
        meshlets.len(),
        packed.len(),
        packed.len() as f64 / tris,
        stats_headers as f64 / tris,
        stats_positions as f64 / tris,
        stats_topology as f64 / tris,
        mbc as f64 / tris,
    );

    let mut mbtime = f64::INFINITY;
    let mut mbsize = 0;

    for i in 0..10 {
        let mut clp = [0u8; 12 + 256 * 6]; // up to 48 bits per vertex
        let mut clt = [[0u8; 3]; 256];

        let start = Instant::now();
        let mut p = &packed[..];
        for _ in 0..meshlets.len() {
            // decode cluster header
            let vertex_count = p[0] as usize + 1;
            let triangle_count = p[1] as usize + 1;
            let topology_size = p[2] as usize | ((p[3] as usize) << 8);

            // decode DXR header to establish position size
            let position_bitsx = (p[8] & 15) as usize + 1;
            let position_bitsy = ((p[8] >> 4) & 15) as usize + 1;
            let position_bitsz = (p[12] & 15) as usize + 1;
            let position_size = (vertex_count * (position_bitsx + position_bitsy + position_bitsz)).div_ceil(8);

            // copy DXR Compressed1 portion as is
            clp[..12 + position_size].copy_from_slice(&p[4..16 + position_size]);
            std::hint::black_box(&mut clp); // ensure the copy is not elided for benchmarking purposes

            // decode topology as 3 bytes per triangle
            let topology = &p[16 + position_size..16 + position_size + topology_size];
            let rc = decode_meshlet::<u32, _>(&mut [], &mut clt[..triangle_count], topology);
            assert!(rc.is_ok());

            p = &p[16 + position_size + topology_size..];
            // stats for decode throughput
            if i == 0 {
                mbsize += position_size + triangle_count * 3;
            }
        }

        mbtime = mbtime.min(start.elapsed().as_secs_f64());
    }

    println!(
        "MeshletCodecDXR ({}): decode time {:.3} msec, {:.3}B tri/sec, {:.3} GB/sec",
        max_triangles,
        mbtime * 1000.0,
        tris / 1e9 / mbtime,
        mbsize as f64 / mbtime * 1e-9,
    );
}

fn pack_vertex(mesh: &Mesh) {
    let mut pv = vec![PackedVertex::default(); mesh.vertices.len()];
    pack_mesh(&mut pv, &mesh.vertices);

    let csize = compress_data(&pv);

    println!(
        "VtxPack  : {:.1} bits/vertex (post-deflate {:.1} bits/vertex)",
        (pv.len() * std::mem::size_of::<PackedVertex>() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64,
    );
}

fn encode_vertex(mesh: &Mesh, version: VertexEncodingVersion, pvn: char, level: u32) {
    let mut pv = vec![PackedVertex::default(); mesh.vertices.len()];
    pack_mesh(&mut pv, &mesh.vertices);

    encode_vertex_internal(&pv, version, pvn, level);
}

fn encode_vertex_oct(mesh: &Mesh, version: VertexEncodingVersion, pvn: char, level: u32) {
    let mut pv = vec![PackedVertexOct::default(); mesh.vertices.len()];
    pack_mesh_oct(&mut pv, &mesh.vertices);

    encode_vertex_internal(&pv, version, pvn, level);
}

fn encode_vertex_internal<PV>(pv: &[PV], version: VertexEncodingVersion, pvn: char, level: u32)
where
    PV: Clone + Debug + Default + PartialEq,
{
    // allocate result outside of the timing loop to exclude memset() from decode timing
    let mut result = vec![PV::default(); pv.len()];

    let start = Instant::now();

    let mut vbuf = vec![0; encode_vertex_buffer_bound(pv.len(), std::mem::size_of::<PV>())];
    let vb_size = encode_vertex_buffer_level(&mut vbuf, pv, version, level).unwrap();
    vbuf.resize(vb_size, 0);

    let encode = start.elapsed();
    let start = Instant::now();

    decode_vertex_buffer(&mut result, &vbuf).unwrap();

    let decode = start.elapsed();

    assert_eq!(pv, result);

    let csize = compress_data(&vbuf);

    println!(
        "VtxCodec{:1}: {:.1} bits/vertex (post-deflate {:.1} bits/vertex); encode {:.2} msec ({:.3} GB/s), decode {:.2} msec ({:.2} GB/s)",
        pvn,
        (vbuf.len() * 8) as f64 / pv.len() as f64,
        (csize * 8) as f64 / pv.len() as f64,
        encode.as_micros() as f64 / 1000.0,
        ((result.len() * std::mem::size_of::<PV>()) as f64 / 1e9) / encode.as_secs_f64(),
        decode.as_micros() as f64 / 1000.0,
        ((result.len() * std::mem::size_of::<PV>()) as f64 / 1e9) / decode.as_secs_f64(),
    );
}

fn simplify_mesh(mesh: &Mesh, threshold: f32, options: SimplificationOptions) {
    let mut lod = Mesh::default();

    let start = Instant::now();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let target_error = 0.01;
    let mut result_error = 0.0;

    lod.indices.resize(mesh.indices.len(), 0); // note: simplify needs space for index_count elements in the destination array, not `target_index_count`
    let size = simplify(
        &mut lod.indices,
        &mesh.indices,
        &from_slice(&mesh.vertices, |v| v.p),
        target_index_count,
        target_error,
        options,
        Some(&mut result_error),
    );
    lod.indices.resize(size, 0);

    let size = lod.indices.len().min(mesh.vertices.len());
    lod.vertices.resize(size, DemoVertex::default()); // note: this is just to reduce the cost of resize()
    let size = optimize_vertex_fetch(&mut lod.vertices, &mut lod.indices, &mesh.vertices);
    lod.vertices.resize(size, DemoVertex::default());

    let duration = start.elapsed();

    println!(
        "{:9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "Simplify",
        mesh.indices.len() / 3,
        lod.indices.len() / 3,
        result_error * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn simplify_attr(mesh: &Mesh, threshold: f32, options: SimplificationOptions) {
    let mut lod = Mesh::default();

    let start = Instant::now();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let target_error = 1e-2;
    let mut result_error = 0.0;

    const NRM_WEIGHT: f32 = 0.5;
    const ATTR_WEIGHTS: [f32; 3] = [NRM_WEIGHT, NRM_WEIGHT, NRM_WEIGHT];

    lod.indices.resize(mesh.indices.len(), 0); // note: simplify needs space for index_count elements in the destination array, not target_index_count
    let size = simplify_with_attributes(
        &mut lod.indices,
        &mesh.indices,
        &from_slice(&mesh.vertices, |v| v.p),
        &from_slice(&mesh.vertices, |v| v.n),
        &ATTR_WEIGHTS,
        None,
        target_index_count,
        target_error,
        options,
        Some(&mut result_error),
    );
    lod.indices.truncate(size);

    let size = lod.indices.len().min(mesh.vertices.len());
    lod.vertices.resize(size, DemoVertex::default()); // note: this is just to reduce the cost of resize()
    let size = optimize_vertex_fetch(&mut lod.vertices, &mut lod.indices, &mesh.vertices);
    lod.vertices.truncate(size);

    let duration = start.elapsed();

    println!(
        "{:9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "SimplifyAttr",
        mesh.indices.len() / 3,
        lod.indices.len() / 3,
        result_error * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn simplify_update(mesh: &Mesh, threshold: f32, options: SimplificationOptions) {
    let start = Instant::now();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let target_error = 1e-2;
    let mut result_error = 0.0;

    const NRM_WEIGHT: f32 = 0.5;
    const ATTR_WEIGHTS: [f32; 3] = [NRM_WEIGHT, NRM_WEIGHT, NRM_WEIGHT];

    let mut lod = mesh.clone(); // start from the original mesh

    // note: cells allow updating positions and normals of the same vertices
    let cells = Cell::from_mut(&mut lod.vertices[..]).as_slice_of_cells();

    let size = simplify_with_update(
        &mut lod.indices,
        &mut from_cells(cells, |v| v.p, |v, p| v.p = p),
        &mut from_cells(cells, |v| v.n, |v, n| v.n = n),
        &ATTR_WEIGHTS,
        None,
        target_index_count,
        target_error,
        options,
        Some(&mut result_error),
    );
    lod.indices.truncate(size);

    let lod_vertices = lod.vertices.clone();
    let size = optimize_vertex_fetch(&mut lod.vertices, &mut lod.indices, &lod_vertices);
    lod.vertices.truncate(size);

    for v in &mut lod.vertices {
        // update normals
        let nl = (v.n[0] * v.n[0] + v.n[1] * v.n[1] + v.n[2] * v.n[2]).sqrt();

        if nl > 0.0 {
            v.n[0] /= nl;
            v.n[1] /= nl;
            v.n[2] /= nl;
        }
    }

    let duration = start.elapsed();

    println!(
        "{:9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "SimplifyUpdt",
        mesh.indices.len() / 3,
        lod.indices.len() / 3,
        result_error * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn simplify_mesh_sloppy(mesh: &Mesh, threshold: f32) {
    let mut lod = Mesh::default();

    let start = Instant::now();

    let target_index_count = (mesh.indices.len() as f32 * threshold) as usize;
    let target_error = 1e-1;
    let mut result_error = 0.0;

    lod.indices.resize(mesh.indices.len(), Default::default()); // note: simplify needs space for `index_count` elements in the destination array, not `target_index_count`
    let size = simplify_sloppy(
        &mut lod.indices,
        &mesh.indices,
        &from_slice(&mesh.vertices, |v| v.p),
        None,
        target_index_count,
        target_error,
        Some(&mut result_error),
    );
    lod.indices.resize(size, Default::default());

    lod.vertices.resize(
        if lod.indices.len() < mesh.vertices.len() {
            lod.indices.len()
        } else {
            mesh.vertices.len()
        },
        Default::default(),
    ); // note: this is just to reduce the cost of `resize()`
    let size = optimize_vertex_fetch(&mut lod.vertices, &mut lod.indices, &mesh.vertices);
    lod.vertices.resize(size, Default::default());

    let duration = start.elapsed();

    println!(
        "{:9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec",
        "SimplifyS",
        mesh.indices.len() / 3,
        lod.indices.len() / 3,
        result_error * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn simplify_mesh_points(mesh: &Mesh, threshold: f32) {
    let start = Instant::now();

    let target_vertex_count = (mesh.vertices.len() as f32 * threshold) as usize;
    if target_vertex_count == 0 {
        return;
    }

    let mut indices = vec![0; target_vertex_count];
    let size = simplify_points(
        &mut indices,
        &from_slice(&mesh.vertices, |v| v.p),
        None,
        target_vertex_count,
        0.0,
    );
    indices.resize(size, Default::default());

    let duration = start.elapsed();

    println!(
        "{:9}: {} points => {} points in {:.2} msec",
        "SimplifyP",
        mesh.vertices.len(),
        indices.len(),
        duration.as_micros() as f64 / 1000.0
    );
}

fn simplify_mesh_complete(mesh: &Mesh) {
    const LOD_COUNT: usize = 5;

    let start = Instant::now();

    // generate 4 LOD levels (1-4), with each subsequent LOD using 70% triangles
    // note that each LOD uses the same (shared) vertex buffer
    let mut lods = vec![Vec::default(); LOD_COUNT];

    lods[0] = mesh.indices.clone();

    for i in 1..LOD_COUNT {
        let (source, lod) = {
            let (s, l) = lods.split_at_mut(i);
            (s.last_mut().unwrap(), l.first_mut().unwrap())
        };

        let threshold = 0.7f32.powf(i as f32);
        let mut target_index_count = (mesh.indices.len() as f32 * threshold) as usize / 3 * 3;
        let target_error = 0.01;

        // we can simplify all the way from base level or from the last result
        // simplifying from the base level sometimes produces better results, but simplifying from last level is faster

        if source.len() < target_index_count {
            target_index_count = source.len();
        }

        lod.resize(source.len(), Default::default());
        let size = simplify(
            lod,
            source,
            &from_slice(&mesh.vertices, |v| v.p),
            target_index_count,
            target_error,
            SimplificationOptions::empty(),
            None,
        );
        lod.resize(size, Default::default());
    }

    let simplified = start.elapsed();
    let start = Instant::now();

    // optimize each individual LOD for vertex cache & overdraw
    for lod in lods.iter_mut() {
        let indices_copy = lod.clone();
        optimize_vertex_cache(lod, &indices_copy, mesh.vertices.len());
        let indices_copy = lod.clone();
        optimize_overdraw(lod, &indices_copy, &mesh.vertices, 1.0);
    }

    // concatenate all LODs into one IB
    // note: the order of concatenation is important - since we optimize the entire IB for vertex fetch,
    // putting coarse LODs first makes sure that the vertex range referenced by them is as small as possible
    // some GPUs process the entire range referenced by the index buffer region so doing this optimizes the vertex transform
    // cost for coarse LODs
    // this order also produces much better vertex fetch cache coherency for coarse LODs (since they're essentially optimized first)
    // somewhat surprisingly, the vertex fetch cache coherency for fine LODs doesn't seem to suffer that much.
    let mut lod_index_offsets = [0; LOD_COUNT];
    let mut lod_index_counts = [0; LOD_COUNT];
    let mut total_index_count = 0;

    for i in (0..lods.len()).rev() {
        lod_index_offsets[i] = total_index_count;
        lod_index_counts[i] = lods[i].len();

        total_index_count += lods[i].len();
    }

    let mut indices = vec![0; total_index_count];

    for i in 0..lods.len() {
        let offset = lod_index_offsets[i];
        indices[offset..offset + lods[i].len()].copy_from_slice(&lods[i]);
    }

    let mut vertices = mesh.vertices.clone();

    // vertex fetch optimization should go last as it depends on the final index order
    // note that the order of LODs above affects vertex fetch results
    optimize_vertex_fetch(&mut vertices, &mut indices, &mesh.vertices);

    let optimized = start.elapsed();

    println!(
        "{:9}: {} triangles => {} LOD levels down to {} triangles in {:.2} msec, optimized in {:.2} msec",
        "SimplifyC",
        lod_index_counts[0] / 3,
        LOD_COUNT,
        lod_index_counts[LOD_COUNT - 1] / 3,
        simplified.as_micros() as f64 / 1000.0,
        optimized.as_micros() as f64 / 1000.0,
    );

    // for using LOD data at runtime, in addition to vertices and indices you have to save lod_index_offsets/lod_index_counts.

    {
        let offset0 = lod_index_offsets[0];
        let vcs_0 = analyze_vertex_cache(
            &indices[offset0..offset0 + lod_index_counts[0]],
            vertices.len(),
            16,
            0,
            0,
        );
        let vfs_0 = analyze_vertex_fetch(
            &indices[offset0..offset0 + lod_index_counts[0]],
            vertices.len(),
            std::mem::size_of::<DemoVertex>(),
        );
        let offsetn = lod_index_offsets[LOD_COUNT - 1];
        let vcs_n = analyze_vertex_cache(
            &indices[offsetn..offsetn + lod_index_counts[LOD_COUNT - 1]],
            vertices.len(),
            16,
            0,
            0,
        );
        let vfs_n = analyze_vertex_fetch(
            &indices[offsetn..offsetn + lod_index_counts[LOD_COUNT - 1]],
            vertices.len(),
            std::mem::size_of::<DemoVertex>(),
        );

        let mut pv = vec![PackedVertexOct::default(); vertices.len()];
        pack_mesh_oct(&mut pv, &vertices);

        let mut vbuf = vec![0; encode_vertex_buffer_bound(vertices.len(), std::mem::size_of::<PackedVertexOct>())];
        let vb_size = encode_vertex_buffer(&mut vbuf, &pv, VertexEncodingVersion::default()).unwrap();
        vbuf.resize(vb_size, 0);

        let mut ibuf = vec![0; encode_index_buffer_bound(indices.len(), vertices.len())];
        let ib_size = encode_index_buffer(&mut ibuf, &indices, IndexEncodingVersion::default()).unwrap();
        ibuf.resize(ib_size, 0);

        println!(
            "{:9}  ACMR {:.6}...{:.6} Overfetch {:.6}..{:.6} Codec VB {:.1} bits/vertex IB {:.1} bits/triangle",
            "",
            vcs_0.acmr,
            vcs_n.acmr,
            vfs_0.overfetch,
            vfs_n.overfetch,
            vbuf.len() as f64 / vertices.len() as f64 * 8.0,
            ibuf.len() as f64 / (indices.len() / 3) as f64 * 8.0
        );
    }
}

fn simplify_mesh_clusters(mesh: &Mesh, threshold: f32) {
    const MAX_VERTICES: usize = 64;
    const MAX_TRIANGLES: usize = 64;
    const TARGET_GROUP_SIZE: usize = 8;

    let start = Instant::now();

    // build clusters (meshlets) out of the mesh
    let max_meshlets = build_meshlets_bound(mesh.indices.len(), MAX_VERTICES, MAX_TRIANGLES);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];

    let size = build_meshlets(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        &mesh.indices,
        &from_slice(&mesh.vertices, |v| v.p),
        MAX_VERTICES,
        MAX_TRIANGLES,
        0.0,
    );
    meshlets.truncate(size);

    let middle = Instant::now();

    // generate position remap; we'll use that to partition clusters using position-only adjacency
    let mut remap = vec![0u32; mesh.vertices.len()];
    generate_position_remap(&mut remap, &mesh.vertices);

    // partition clusters in groups; each group will be simplified separately and the boundaries between groups will be preserved
    let mut cluster_indices = Vec::with_capacity(mesh.indices.len());
    let mut cluster_sizes = vec![0u32; meshlets.len()];

    for (m, cluster_size) in meshlets.iter().zip(cluster_sizes.iter_mut()) {
        for j in 0..m.triangle_count * 3 {
            let v = meshlet_vertices
                [m.vertex_offset as usize + meshlet_triangles[(m.triangle_offset + j) as usize] as usize];

            // use the first vertex with equivalent position so that cluster adjacency ignores attribute seams
            cluster_indices.push(remap[v as usize]);
        }

        *cluster_size = m.triangle_count * 3;
    }

    let mut partition = vec![0u32; meshlets.len()];
    let partition_count = partition_clusters(
        &mut partition,
        &cluster_indices,
        &cluster_sizes,
        Some(&mesh.vertices),
        mesh.vertices.len(),
        TARGET_GROUP_SIZE,
    );

    // convert partitions to linked lists to make it easier to iterate over (vectors of vectors would work too)
    let mut partnext = vec![-1i32; meshlets.len()];
    let mut partlast = vec![-1i32; partition_count];

    for i in 0..meshlets.len() {
        let part = partition[i] as usize;

        if partlast[part] >= 0 {
            partnext[partlast[part] as usize] = i as i32;
        }

        partlast[part] = i as i32;
        partnext[i] = -1;
    }

    let parttime = Instant::now();

    let scale = simplify_scale(&from_slice(&mesh.vertices, |v| v.p));

    let mut lod = Vec::with_capacity(mesh.indices.len());

    let mut error: f32 = 0.0;

    for i in 0..meshlets.len() {
        if partlast[partition[i] as usize] < 0 {
            continue; // part of a group that was already processed
        }

        // mark group as processed
        partlast[partition[i] as usize] = -1;

        let group_offset = lod.len();

        let mut j = i as i32;
        while j >= 0 {
            let m = &meshlets[j as usize];

            for k in 0..m.triangle_count * 3 {
                lod.push(
                    meshlet_vertices
                        [m.vertex_offset as usize + meshlet_triangles[(m.triangle_offset + k) as usize] as usize],
                );
            }

            j = partnext[j as usize];
        }

        let group_triangles = (lod.len() - group_offset) / 3;

        // simplify the group, preserving the border vertices
        // note: this technically also locks the exterior border; a full mesh analysis (see clusterlod.rs / lock_boundary) would work better for some meshes
        let options = SimplificationOptions::SimplifyLockBorder
            | SimplificationOptions::SimplifySparse
            | SimplificationOptions::SimplifyErrorAbsolute;

        let mut dest = vec![0u32; group_triangles * 3];

        let group_target_error = 1e-2 * scale;
        let group_target = (group_triangles as f32 * threshold) as usize * 3;
        let mut group_error = 0.0;

        let group_size = simplify(
            &mut dest,
            &lod[group_offset..],
            &from_slice(&mesh.vertices, |v| v.p),
            group_target,
            group_target_error,
            options,
            Some(&mut group_error),
        );

        lod[group_offset..group_offset + group_size].copy_from_slice(&dest[0..group_size]);

        error = error.max(group_error);

        // simplified group is available in lod[group_offset..group_offset + group_size]
        lod.truncate(group_offset + group_size);
    }

    let end = Instant::now();

    println!(
        "{:9}: {} triangles => {} triangles ({:.2}% deviation) in {:.2} msec, clusterized in {:.2} msec, partitioned in {:.2} msec ({} clusters in {} groups, {:.1} avg)",
        "SimplifyG",
        mesh.indices.len() / 3,
        lod.len() / 3,
        error / scale * 100.0,
        (end - parttime).as_micros() as f64 / 1000.0,
        (middle - start).as_micros() as f64 / 1000.0,
        (parttime - middle).as_micros() as f64 / 1000.0,
        meshlets.len(),
        partition_count,
        meshlets.len() as f64 / partition_count as f64
    );
}

fn stripify_mesh(mesh: &Mesh, use_restart: bool, desc: char) {
    let restart_index = if use_restart { INVALID_INDEX } else { 0 };

    // note: input mesh is assumed to be optimized for vertex cache and vertex fetch
    let start = Instant::now();
    let mut strip = vec![0; stripify_bound(mesh.indices.len())];
    let size = stripify(&mut strip, &mesh.indices, mesh.vertices.len(), restart_index);
    strip.resize(size, 0);
    let duration = start.elapsed();

    let restarts = strip.iter().filter(|s| use_restart && **s == restart_index).count();

    let mut copy = mesh.clone();
    let size = unstripify(&mut copy.indices, &strip, restart_index);
    copy.indices.resize(size, 0);
    assert!(copy.indices.len() <= unstripify_bound(strip.len()));

    let vcs = analyze_vertex_cache(&copy.indices, mesh.vertices.len(), 16, 0, 0);
    let vcs_nv = analyze_vertex_cache(&copy.indices, mesh.vertices.len(), 32, 32, 32);
    let vcs_amd = analyze_vertex_cache(&copy.indices, mesh.vertices.len(), 14, 64, 128);
    let vcs_intel = analyze_vertex_cache(&copy.indices, mesh.vertices.len(), 128, 0, 0);

    println!(
        "Stripify{}: ACMR {:.6} ATVR {:.6} (NV {:.6} AMD {:.6} Intel {:.6}); {:.1} run avg, {} strip indices ({:.1}%) in {:.2} msec",
        desc,
        vcs.acmr,
        vcs.atvr,
        vcs_nv.atvr,
        vcs_amd.atvr,
        vcs_intel.atvr,
        if use_restart {
            (strip.len() - restarts) as f64 / (restarts + 1) as f64
        } else {
            0.0
        },
        strip.len(),
        strip.len() as f64 / mesh.indices.len() as f64 * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn shadow(mesh: &Mesh) {
    // note: input mesh is assumed to be optimized for vertex cache and vertex fetch

    let start = Instant::now();
    // this index buffer can be used for position-only rendering using the same vertex data that the original index buffer uses
    let mut shadow_indices = vec![0; mesh.indices.len()];
    let position_stream = Stream::from_slice_with_subset(&mesh.vertices, 0..std::mem::size_of::<f32>() * 3);
    generate_shadow_index_buffer(&mut shadow_indices, &mesh.indices, &position_stream);
    let duration = start.elapsed();

    // while you can't optimize the vertex data after shadow IB was constructed, you can and should optimize the shadow IB for vertex cache
    // this is valuable even if the original indices array was optimized for vertex cache!
    let input = shadow_indices.clone();
    optimize_vertex_cache(&mut shadow_indices, &input, mesh.vertices.len());

    let vcs = analyze_vertex_cache(&mesh.indices, mesh.vertices.len(), 16, 0, 0);
    let vcss = analyze_vertex_cache(&shadow_indices, mesh.vertices.len(), 16, 0, 0);

    let mut shadow_flags = vec![0; mesh.vertices.len()];
    let mut shadow_vertices = 0;

    for index in shadow_indices {
        shadow_vertices += 1 - shadow_flags[index as usize];
        shadow_flags[index as usize] = 1;
    }

    println!(
        "ShadowIB : ACMR {:.6} ({:.2}x improvement); {} shadow vertices ({:.2}x improvement) in {:.2} msec",
        vcss.acmr,
        vcs.vertices_transformed as f64 / vcss.vertices_transformed as f64,
        shadow_vertices,
        mesh.vertices.len() as f64 / shadow_vertices as f64,
        duration.as_micros() as f64 / 1000.0,
    );
}

fn follow(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }

    index
}

fn meshlets(mesh: &Mesh, scan: bool, uniform: bool, flex: bool, spatial: bool) {
    // NVidia recommends 64/126; we also test uniform configuration with 64/64 which is better for earlier AMD GPUs
    const MAX_VERTICES: usize = 64;

    let max_triangles = if uniform { 64 } else { 126 };
    let min_triangles = if spatial {
        16
    } else if uniform {
        24
    } else {
        32
    }; // only used in flex/spatial modes

    // note: should be set to 0 unless cone culling is used at runtime!
    const CONE_WEIGHT: f32 = 0.25;
    let split_factor = if flex { 2.0 } else { 0.0 };

    // note: input mesh is assumed to be optimized for vertex cache and vertex fetch
    let start = Instant::now();
    let max_meshlets = build_meshlets_bound(mesh.indices.len(), MAX_VERTICES, min_triangles);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; mesh.indices.len()];
    let mut meshlet_triangles = vec![0u8; mesh.indices.len()];

    let size = if scan {
        build_meshlets_scan(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            &mesh.indices,
            mesh.vertices.len(),
            MAX_VERTICES,
            max_triangles,
        )
    } else if flex {
        build_meshlets_flex(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            &mesh.indices,
            &from_slice(&mesh.vertices, |v| v.p),
            MAX_VERTICES,
            min_triangles,
            max_triangles,
            CONE_WEIGHT,
            split_factor,
        )
    } else if spatial {
        build_meshlets_spatial(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            &mesh.indices,
            &from_slice(&mesh.vertices, |v| v.p),
            MAX_VERTICES,
            min_triangles,
            max_triangles,
            0.0,
        )
    } else {
        // note: equivalent to the call of build_meshlets_flex() with split_factor = 0 and min_triangles = max_triangles
        build_meshlets(
            &mut meshlets,
            &mut meshlet_vertices,
            &mut meshlet_triangles,
            &mesh.indices,
            &from_slice(&mesh.vertices, |v| v.p),
            MAX_VERTICES,
            max_triangles,
            CONE_WEIGHT,
        )
    };

    meshlets.truncate(size);

    for meshlet in &meshlets {
        optimize_meshlet(
            meshlet.vertices_mut(&mut meshlet_vertices),
            meshlet.triangles_mut(&mut meshlet_triangles),
        );
    }

    if !meshlets.is_empty() {
        let last = meshlets.last().unwrap();

        // this is an example of how to trim the vertex/triangle arrays when copying data out to GPU storage
        meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
        meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);
    }

    let duration = start.elapsed();

    let mut vertices = 0;
    let mut triangles = 0;
    let mut boundaries = 0;
    let mut connected = 0;
    let mut not_full = 0;

    let mut boundary = vec![0u32; mesh.vertices.len()];

    for m in &meshlets {
        for j in 0..m.vertex_count {
            boundary[meshlet_vertices[(m.vertex_offset + j) as usize] as usize] += 1;
        }
    }

    for m in &meshlets {
        vertices += m.vertex_count as usize;
        triangles += m.triangle_count as usize;
        not_full += if uniform {
            (m.triangle_count as usize) < max_triangles
        } else {
            (m.vertex_count as usize) < MAX_VERTICES
        } as usize;

        for j in 0..m.vertex_count {
            if boundary[meshlet_vertices[(m.vertex_offset + j) as usize] as usize] > 1 {
                boundaries += 1;
            }
        }

        // union-find vertices to check if the meshlet is connected
        let mut parents = [0u32; 256];
        for j in 0..m.vertex_count {
            parents[j as usize] = j;
        }

        for j in 0..m.triangle_count * 3 {
            let mut v0 = meshlet_triangles[(m.triangle_offset + j) as usize] as u32;
            let mut v1 = meshlet_triangles
                [(m.triangle_offset as i32 + j as i32 + if j % 3 == 2 { -2 } else { 1 }) as usize]
                as u32;

            v0 = follow(&mut parents, v0);
            v1 = follow(&mut parents, v1);

            parents[v0 as usize] = v1;
        }

        let mut roots = 0;
        for j in 0..m.vertex_count {
            roots += (follow(&mut parents, j) == j) as usize;
        }

        assert_ne!(roots, 0);
        connected += roots;
    }

    println!(
        "Meshlets{}: {} meshlets (avg vertices {:.1}, avg triangles {:.1}, avg boundary {:.1}, avg connected {:.2}, not full {}) in {:.2} msec",
        if scan {
            'S'
        } else if flex {
            'F'
        } else if spatial {
            'X'
        } else if uniform {
            'U'
        } else {
            ' '
        },
        meshlets.len(),
        vertices as f64 / meshlets.len() as f64,
        triangles as f64 / meshlets.len() as f64,
        boundaries as f64 / meshlets.len() as f64,
        connected as f64 / meshlets.len() as f64,
        not_full,
        duration.as_micros() as f64 / 1000.0
    );

    let camera = [100.0, 100.0, 100.0];

    let mut rejected = 0;
    let mut accepted = 0;

    let mut radii_cones = vec![(0f64, 0f64); meshlets.len()];

    let start = Instant::now();
    for (m, (radius, cone)) in meshlets.iter().zip(radii_cones.iter_mut()) {
        let bounds = compute_meshlet_bounds(
            m.vertices(&meshlet_vertices),
            m.triangles(&meshlet_triangles),
            &from_slice(&mesh.vertices, |v| v.p),
        );

        *radius = bounds.radius as f64;
        *cone = 90.0 - bounds.cone_cutoff.acos() as f64 * (180.0 / PI);

        // trivial accept: we can't ever backface cull this meshlet
        accepted += (bounds.cone_cutoff >= 1.0) as usize;

        // alternative formulation for perspective projection that doesn't use apex (and uses cluster bounding sphere instead):
        // dot(normalize(center - camera_position), cone_axis) > cone_cutoff + radius / length(center - camera_position)
        let cview = [
            bounds.center[0] - camera[0],
            bounds.center[1] - camera[1],
            bounds.center[2] - camera[2],
        ];
        let cviewlength = (cview[0] * cview[0] + cview[1] * cview[1] + cview[2] * cview[2]).sqrt();

        rejected += (cview[0] * bounds.cone_axis[0] + cview[1] * bounds.cone_axis[1] + cview[2] * bounds.cone_axis[2]
            >= bounds.cone_cutoff * cviewlength + bounds.radius) as usize;
    }
    let duration = start.elapsed();

    let radius_mean: f64 = radii_cones.iter().map(|rc| rc.0).sum::<f64>() / radii_cones.len() as f64;
    let cone_mean: f64 = radii_cones.iter().map(|rc| rc.1).sum::<f64>() / radii_cones.len() as f64;
    let radius_variance: f64 = radii_cones
        .iter()
        .map(|rc| (rc.0 - radius_mean) * (rc.0 - radius_mean))
        .sum::<f64>()
        / (radii_cones.len() - 1) as f64;
    let radius_stddev = radius_variance.sqrt();
    let meshlets_std: usize = radii_cones
        .iter()
        .map(|rc| (rc.0 < radius_mean + radius_stddev) as usize)
        .sum();

    println!(
        "Bounds   : radius mean {:.6} stddev {:.6}; {:.1}% meshlets under 1σ; cone angle {:.1}°; cone reject {:.1}% trivial accept {:.1}% in {:.2} msec",
        radius_mean,
        radius_stddev,
        meshlets_std as f64 / meshlets.len() as f64 * 100.0,
        cone_mean,
        rejected as f64 / meshlets.len() as f64 * 100.0,
        accepted as f64 / meshlets.len() as f64 * 100.0,
        duration.as_micros() as f64 / 1000.0,
    );
}

fn spatial_sort_mesh(mesh: &Mesh) {
    let mut pv = vec![PackedVertexOct::default(); mesh.vertices.len()];
    pack_mesh_oct(&mut pv, &mesh.vertices);

    let start = Instant::now();

    let mut remap = vec![0; mesh.vertices.len()];
    spatial_sort_remap(&mut remap, &mesh.vertices);

    let duration = start.elapsed();

    let pv_copy = pv.clone();
    remap_vertex_buffer(&mut pv, &pv_copy, &remap);

    let mut vbuf = vec![0; encode_vertex_buffer_bound(mesh.vertices.len(), std::mem::size_of::<PackedVertexOct>())];
    let vb_size = encode_vertex_buffer(&mut vbuf, &pv, VertexEncodingVersion::default()).unwrap();
    vbuf.resize(vb_size, 0);

    let csize = compress_data(&vbuf);

    println!(
        "Spatial  : {:.1} bits/vertex (post-deflate {:.1} bits/vertex); sort {:.2} msec",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64,
        duration.as_micros() as f64 / 1000.0,
    );
}

fn spatial_sort_mesh_triangles(mesh: &Mesh) {
    let mut copy = mesh.clone();

    let start = Instant::now();

    spatial_sort_triangles(&mut copy.indices, &mesh.indices, &copy.vertices);

    let duration = start.elapsed();

    let indices_copy = copy.indices.clone();
    optimize_vertex_cache(&mut copy.indices, &indices_copy, copy.vertices.len());
    let vertices_copy = copy.vertices.clone();
    optimize_vertex_fetch(&mut copy.vertices, &mut copy.indices, &vertices_copy);

    let mut pv = vec![PackedVertexOct::default(); mesh.vertices.len()];
    pack_mesh_oct(&mut pv, &copy.vertices);

    let mut vbuf = vec![0; encode_vertex_buffer_bound(mesh.vertices.len(), std::mem::size_of::<PackedVertexOct>())];
    let vb_size = encode_vertex_buffer(&mut vbuf, &pv, VertexEncodingVersion::default()).unwrap();
    vbuf.resize(vb_size, 0);

    let mut ibuf = vec![0; encode_index_buffer_bound(mesh.indices.len(), mesh.vertices.len())];
    let ib_size = encode_index_buffer(&mut ibuf, &copy.indices, IndexEncodingVersion::default()).unwrap();
    ibuf.resize(ib_size, 0);

    let csizev = compress_data(&vbuf);
    let csizei = compress_data(&ibuf);

    println!(
        "SpatialT : {:.1} bits/vertex (post-deflate {:.1} bits/vertex); {:.1} bits/triangle (post-deflate {:.1} bits/triangle); sort {:.2} msec",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csizev * 8) as f64 / mesh.vertices.len() as f64,
        (ibuf.len() * 8) as f64 / (mesh.indices.len() / 3) as f64,
        (csizei * 8) as f64 / (mesh.indices.len() / 3) as f64,
        duration.as_micros() as f64 / 1000.0,
    );
}

fn process_deinterleaved<P>(path: P) -> Result<(), tobj::LoadError>
where
    P: AsRef<Path> + Clone + Debug,
{
    // Most algorithms in the library work out of the box with deinterleaved geometry, but some require slightly special treatment;
    // this code runs a simplified version of complete opt. pipeline using deinterleaved geo. There's no compression performed but you
    // can trivially run it by quantizing all elements and running `encode_vertex_buffer` once for each vertex stream.
    let (models, _materials) = tobj::load_obj(
        path.clone(),
        &tobj::LoadOptions {
            triangulate: true,
            // faces with two vertices can't be triangulated
            ignore_points: true,
            ignore_lines: true,
            ..Default::default()
        },
    )?;

    let total_indices = models.iter().map(|m| m.mesh.indices.len()).sum();

    let mut unindexed_pos = vec![[0.0; 3]; total_indices];
    let mut unindexed_nrm = vec![[0.0; 3]; total_indices];
    let mut unindexed_uv = vec![[0.0; 2]; total_indices];

    let mut dst = 0;

    for model in models.iter() {
        let mesh = &model.mesh;
        assert!(mesh.positions.len().is_multiple_of(3));

        for i in 0..mesh.indices.len() {
            let pi = mesh.indices[i] as usize;
            unindexed_pos[dst].copy_from_slice(&mesh.positions[3 * pi..3 * (pi + 1)]);

            if !mesh.normals.is_empty() {
                let ni = mesh.normal_indices[i] as usize;
                unindexed_nrm[dst].copy_from_slice(&mesh.normals[3 * ni..3 * (ni + 1)]);
            }

            if !mesh.texcoords.is_empty() {
                let ti = mesh.texcoord_indices[i] as usize;
                unindexed_uv[dst].copy_from_slice(&mesh.texcoords[2 * ti..2 * (ti + 1)]);
            }

            dst += 1;
        }
    }

    let start = Instant::now();

    let streams = [
        Stream::from_slice(&unindexed_pos),
        Stream::from_slice(&unindexed_nrm),
        Stream::from_slice(&unindexed_uv),
    ];

    let mut remap = vec![0; total_indices];

    let total_vertices = generate_vertex_remap_multi(&mut remap, None, &streams);

    let mut indices = remap.clone();

    let mut pos = vec![[0.0; 3]; total_vertices];
    remap_vertex_buffer(&mut pos, &unindexed_pos, &remap);

    let mut nrm = vec![[0.0; 3]; total_vertices];
    remap_vertex_buffer(&mut nrm, &unindexed_nrm, &remap);

    let mut uv = vec![[0.0; 2]; total_vertices];
    remap_vertex_buffer(&mut uv, &unindexed_uv, &remap);

    let reindex = start.elapsed();
    let start = Instant::now();

    optimize_vertex_cache(&mut indices, &remap, total_vertices);

    optimize_vertex_fetch_remap(&mut remap, &indices);
    let pos_copy = pos.clone();
    remap_vertex_buffer(&mut pos, &pos_copy, &remap);
    let nrm_copy = nrm.clone();
    remap_vertex_buffer(&mut nrm, &nrm_copy, &remap);
    let uv_copy = uv.clone();
    remap_vertex_buffer(&mut uv, &uv_copy, &remap);

    let optimize = start.elapsed();
    let start = Instant::now();

    // note: since shadow index buffer is computed based on regular vertex/index buffer, the stream points at the indexed data - not `unindexed_pos`
    let shadow_stream = Stream::from_slice(&pos);

    let mut shadow_indices = vec![0; total_indices];
    generate_shadow_index_buffer_multi(&mut shadow_indices, &indices, &[shadow_stream]);

    let shadow_indices_copy = shadow_indices.clone();
    optimize_vertex_cache(&mut shadow_indices, &shadow_indices_copy, total_vertices);

    let shadow = start.elapsed();

    println!(
        "Deintrlvd: {} vertices, reindexed in {:.2} msec, optimized in {:.2} msec, generated & optimized shadow indices in {:.2} msec",
        total_vertices,
        reindex.as_micros() as f64 / 1000.0,
        optimize.as_micros() as f64 / 1000.0,
        shadow.as_micros() as f64 / 1000.0
    );

    Ok(())
}

fn filter_triangles(mesh: &Mesh) {
    let start = Instant::now();

    let mut newindices = vec![0u32; mesh.indices.len()];
    let position_stream = Stream::from_slice_with_subset(&mesh.vertices, 0..std::mem::size_of::<f32>() * 3);
    let size = filter_index_buffer(&mut newindices, &mesh.indices, &position_stream);
    newindices.truncate(size);

    let duration = start.elapsed();

    println!(
        "FilterIB : {} triangles -> {} ({:.2}% redundant) in {:.2} msec",
        mesh.indices.len() / 3,
        newindices.len() / 3,
        ((mesh.indices.len() - newindices.len()) / 3) as f64 / (mesh.indices.len() / 3) as f64 * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn tessellation_adjacency(mesh: &Mesh) {
    let start = Instant::now();

    // 12 indices per input triangle
    let mut tessib = vec![0u32; mesh.indices.len() * 4];
    generate_tessellation_index_buffer(&mut tessib, &mesh.indices, &Stream::from_slice(&mesh.vertices));

    let tess = start.elapsed();

    let start = Instant::now();

    // 6 indices per input triangle
    let mut adjib = vec![0u32; mesh.indices.len() * 4];
    generate_adjacency_index_buffer(&mut adjib, &mesh.indices, &Stream::from_slice(&mesh.vertices));

    let adj = start.elapsed();

    println!(
        "Tesselltn: {} patches in {:.2} msec",
        mesh.indices.len() / 3,
        tess.as_micros() as f64 / 1000.0
    );
    println!(
        "Adjacency: {} patches in {:.2} msec",
        mesh.indices.len() / 3,
        adj.as_micros() as f64 / 1000.0
    );
}

fn provoking(mesh: &Mesh) {
    let start = Instant::now();

    // worst case number of vertices: vertex count + triangle count
    let mut pib = vec![0u32; mesh.indices.len()];
    let mut reorder = vec![0u32; mesh.vertices.len() + mesh.indices.len() / 3];

    let pcount = generate_provoking_index_buffer(&mut pib, &mut reorder, &mesh.indices, mesh.vertices.len());
    reorder.truncate(pcount);

    let duration = start.elapsed();

    // validate invariant: pib[i] == i/3 for provoking vertices
    for i in (0..mesh.indices.len()).step_by(3) {
        assert_eq!(pib[i] as usize, i / 3);
    }

    // validate invariant: reorder[pib[x]] == ib[x] modulo triangle rotation
    // note: this is technically not promised by the interface (it may reorder triangles!), it just happens to hold right now
    for i in (0..mesh.indices.len()).step_by(3) {
        let a = mesh.indices[i + 0];
        let b = mesh.indices[i + 1];
        let c = mesh.indices[i + 2];
        let ra = reorder[pib[i + 0] as usize];
        let rb = reorder[pib[i + 1] as usize];
        let rc = reorder[pib[i + 2] as usize];

        assert!((a == ra && b == rb && c == rc) || (a == rb && b == rc && c == ra) || (a == rc && b == ra && c == rb));
    }

    // best case number of vertices: max(vertex count, triangle count), assuming non-redundant indexing (all vertices are used)
    // note: this is a lower bound, and it's not theoretically possible on some meshes;
    // for example, a union of a flat shaded cube (12t 24v) and a smooth shaded icosahedron (20t 12v) will have 36 vertices and 32 triangles
    // however, the best case for that union is 44 vertices (24 cube vertices + 20 icosahedron vertices due to provoking invariant)
    let bestv = if mesh.vertices.len() > mesh.indices.len() / 3 {
        mesh.vertices.len()
    } else {
        mesh.indices.len() / 3
    };

    println!(
        "Provoking: {} triangles / {} vertices (+{:.1}% extra) in {:.2} msec",
        mesh.indices.len() / 3,
        pcount,
        pcount as f64 / bestv as f64 * 100.0 - 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

fn spatial_cluster_mesh_points(mesh: &Mesh, cluster_size: usize) {
    let start = Instant::now();

    let mut index = vec![0u32; mesh.vertices.len()];
    spatial_cluster_points(&mut index, &mesh.vertices, cluster_size);

    let duration = start.elapsed();

    let mut pv = vec![PackedVertexOct::default(); mesh.vertices.len()];
    pack_mesh_oct(&mut pv, &mesh.vertices);

    let pvo: Vec<_> = index.iter().map(|i| pv[*i as usize]).collect();

    let mut vbuf = vec![0; encode_vertex_buffer_bound(mesh.vertices.len(), std::mem::size_of::<PackedVertexOct>())];
    let vb_size = encode_vertex_buffer(&mut vbuf, &pvo, VertexEncodingVersion::default()).unwrap();
    vbuf.resize(vb_size, 0);

    let csize = compress_data(&vbuf);

    println!(
        "SpatialCP: {:.1} bits/vertex (post-deflate {:.1} bits/vertex); sort {:.2} msec",
        (vbuf.len() * 8) as f64 / mesh.vertices.len() as f64,
        (csize * 8) as f64 / mesh.vertices.len() as f64,
        duration.as_micros() as f64 / 1000.0
    );
}

fn reindex_compare(vertices: &[DemoVertex], lhs: usize, rhs: usize) -> bool {
    let lv = &vertices[lhs];
    let rv = &vertices[rhs];

    let ln = lv.n[0] * lv.n[0] + lv.n[1] * lv.n[1] + lv.n[2] * lv.n[2];
    let rn = rv.n[0] * rv.n[0] + rv.n[1] * rv.n[1] + rv.n[2] * rv.n[2];

    // 1/1024px UV tolerance, 3 degree normal tolerance
    (lv.t[0] - rv.t[0]).abs() < 1e-3
        && (lv.t[1] - rv.t[1]).abs() < 1e-3
        && (lv.n[0] * rv.n[0] + lv.n[1] * rv.n[1] + lv.n[2] * rv.n[2] >= 0.9986 * (ln * rn).sqrt())
}

fn reindex_fuzzy(mesh: &Mesh) {
    let mut pv = vec![PackedVertex::default(); mesh.vertices.len()];
    pack_mesh(&mut pv, &mesh.vertices);

    let mut remap = vec![0u32; mesh.vertices.len()];

    let start = Instant::now();

    let up = generate_vertex_remap(&mut remap, Some(&mesh.indices), &Stream::from_slice(&pv));

    let middle = Instant::now();

    let uf = generate_vertex_remap_custom(&mut remap, Some(&mesh.indices), &mesh.vertices, |lhs, rhs| {
        reindex_compare(&mesh.vertices, lhs, rhs)
    });

    let end = Instant::now();

    println!(
        "ReindexQ : {} vertices => {} unique vertices in {:.2} msec",
        mesh.vertices.len(),
        up,
        (middle - start).as_micros() as f64 / 1000.0
    );
    println!(
        "ReindexF : {} vertices => {} unique vertices in {:.2} msec",
        mesh.vertices.len(),
        uf,
        (end - middle).as_micros() as f64 / 1000.0
    );
}

fn coverage(mesh: &Mesh) {
    let start = Instant::now();

    let cs = analyze_coverage(&mesh.indices, &mesh.vertices);

    let duration = start.elapsed();

    println!(
        "Coverage : X {:.1}% Y {:.1}% Z {:.1}% in {:.2} msec",
        cs.coverage[0] * 100.0,
        cs.coverage[1] * 100.0,
        cs.coverage[2] * 100.0,
        duration.as_micros() as f64 / 1000.0
    );
}

#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct VertexTangent {
    p: [f32; 3],
    n: [f32; 3],
    t: [f32; 2],
    tangent: [f32; 4],
}

fn tangents(mesh: &Mesh) {
    let start = Instant::now();

    // note: tangent generation produces a tangent vector and orientation (+-1) per *corner* (3 per triangle), even for indexed inputs
    // you *could* then copy the tangents to the existing vertices, but that will not work correctly in case the input has UV mirroring
    // a simple way to handle this is to work on unindexed data (`indices` is `None`), generate tangents, and re-index
    // we show a more involved way that splits vertices with divergent tangents on the fly.
    let mut tangents = vec![[0.0f32; 4]; mesh.indices.len()];

    generate_tangents(
        &mut tangents,
        Some(&mesh.indices),
        &from_slice(&mesh.vertices, |v| v.p),
        &from_slice(&mesh.vertices, |v| v.n),
        &from_slice(&mesh.vertices, |v| v.t),
        TangentOptions::empty(),
    );

    let mut newvertices = vec![VertexTangent::default(); mesh.vertices.len()];
    let mut newindices = mesh.indices.clone();

    // copy positions/normals/UVs (DemoVertex has no tangent field, so we use VertexTangent)
    for (vt, v) in newvertices.iter_mut().zip(&mesh.vertices) {
        vt.p = v.p;
        vt.n = v.n;
        vt.t = v.t;
    }

    // seed each vertex with one of its corner tangents; the loop below fixes any mismatches
    for (t, index) in tangents.iter().zip(&mesh.indices) {
        newvertices[*index as usize].tangent = *t;
    }

    let mut splits = vec![INVALID_INDEX; mesh.vertices.len()];

    for (t, index) in tangents.iter().zip(&mut newindices) {
        let source = *index as usize;
        let mut v = *index;

        // walk the chain of split copies looking for a vertex whose tangent matches
        while v != INVALID_INDEX && newvertices[v as usize].tangent != *t {
            v = splits[v as usize];
        }

        // no match in chain: append a new split copy with the target tangent and chain it
        if v == INVALID_INDEX {
            v = newvertices.len() as u32;
            newvertices.push(VertexTangent {
                tangent: *t,
                ..newvertices[source]
            });
            splits.push(splits[source]);
            splits[source] = v;
        }

        *index = v;
    }

    let duration = start.elapsed();

    println!(
        "Tangents : {} corners, {} splits in {:.2} msec",
        mesh.indices.len(),
        newvertices.len() - mesh.vertices.len(),
        duration.as_micros() as f64 / 1000.0
    );
}

#[cfg(feature = "experimental")]
fn normals(mesh: &Mesh, smoothing: f32) {
    // note: normal generation produces a normal vector per *corner* (3 per triangle), even for indexed inputs
    // you could split the existing vertices on the fly (see tangents()), here we demonstrate an alternative approach with full reindexing
    let mut normals = vec![[0.0f32; 3]; mesh.indices.len()];

    let start = Instant::now();

    let crease = 1.0; // 1 rad ~= 60 deg
    generate_normals(
        &mut normals,
        Some(&mesh.indices),
        &from_slice(&mesh.vertices, |v| v.p),
        crease,
        smoothing,
    );

    let middle = Instant::now();

    let unindexed: Vec<DemoVertex> = mesh
        .indices
        .iter()
        .zip(&normals)
        .map(|(index, normal)| DemoVertex {
            n: *normal,
            ..mesh.vertices[*index as usize]
        })
        .collect();

    let mut remap = vec![0; mesh.indices.len()];
    let vertex_count = generate_vertex_remap(&mut remap, None, &Stream::from_slice(&unindexed));

    let mut newindices: Vec<u32> = (0..mesh.indices.len() as u32).collect();
    remap_index_buffer(&mut newindices, &remap);

    let mut newvertices = vec![DemoVertex::default(); vertex_count];
    remap_vertex_buffer(&mut newvertices, &unindexed, &remap);

    let end = Instant::now();

    println!(
        "Normals {}: {} corners, {} vertices in {:.2} msec; reindexed in {:.2} msec",
        smoothing.ceil() as i32,
        mesh.indices.len(),
        vertex_count,
        (middle - start).as_micros() as f64 / 1000.0,
        (end - middle).as_micros() as f64 / 1000.0
    );
}

#[cfg(feature = "experimental")]
fn remesh_mesh(mesh: &Mesh, resolution: usize, options: RemeshOptions) {
    let start = Instant::now();
    let capacity = remesh::<DemoVertex>(None, &mesh.indices, &mesh.vertices, resolution, options);
    let middle = Instant::now();
    let mut triangles = vec![[0.0; 3]; capacity * 3];
    let count = remesh(Some(&mut triangles), &mesh.indices, &mesh.vertices, resolution, options);
    let end = Instant::now();

    assert!(count <= capacity);

    println!(
        "Remesh{:3}: {} triangles => {} triangles in {:.2} msec (count {:.2} msec, compute {:.2} msec)",
        resolution,
        mesh.indices.len() / 3,
        count,
        (end - start).as_micros() as f64 / 1000.0,
        (middle - start).as_micros() as f64 / 1000.0,
        (end - middle).as_micros() as f64 / 1000.0
    );
}

fn process(mesh: &Mesh) {
    optimize(mesh, false);
    optimize(mesh, /* fifo= */ true);

    let mut copy = mesh.clone();
    optimize_vertex_cache(&mut copy.indices, &mesh.indices, copy.vertices.len());
    let copy_vertices = copy.vertices.clone();
    optimize_vertex_fetch(&mut copy.vertices, &mut copy.indices, &copy_vertices);

    let mut copystrip = mesh.clone();
    optimize_vertex_cache_strip(&mut copystrip.indices, &mesh.indices, copystrip.vertices.len());
    let copystrip_vertices = copystrip.vertices.clone();
    optimize_vertex_fetch(&mut copystrip.vertices, &mut copystrip.indices, &copystrip_vertices);

    stripify_mesh(&copy, false, ' ');
    stripify_mesh(&copy, /* use_restart= */ true, 'R');
    stripify_mesh(&copystrip, /* use_restart= */ true, 'S');

    meshlets(&copy, /* scan= */ true, false, false, false);
    meshlets(&copy, /* scan= */ false, false, false, false);
    meshlets(&copy, /* scan= */ false, /* uniform= */ true, false, false);
    meshlets(
        &copy, /* scan= */ false, /* uniform= */ false, /* flex= */ true, false,
    );
    meshlets(
        &copy, /* scan= */ false, /* uniform= */ true, /* flex= */ false, /* spatial= */ true,
    );

    shadow(&copy);
    filter_triangles(&copy);
    tessellation_adjacency(&copy);
    provoking(&copy);

    encode_index_mesh(&copy, ' ');
    encode_index_mesh(&copystrip, 'S');

    let mut strip = vec![0; stripify_bound(copystrip.indices.len())];
    let size = stripify(&mut strip, &copystrip.indices, copystrip.vertices.len(), 0);
    strip.resize(size, 0);

    encode_index_sequence1(&strip, copystrip.vertices.len(), 'D');

    pack_vertex(&copy);
    encode_vertex(&copy, VertexEncodingVersion::default(), ' ', 2);
    encode_vertex_oct(&copy, VertexEncodingVersion::default(), 'O', 2);

    encode_meshlets(mesh, 64, 96, /* reorder= */ true, /* level= */ 3);
    encode_meshlets_dxr(mesh, 128, /* min_exp= */ -14, /* level= */ 3);

    simplify_mesh(mesh, 0.2, SimplificationOptions::empty());
    simplify_mesh(mesh, 0.1, SimplificationOptions::SimplifyPrune);

    simplify_attr(mesh, 0.2, SimplificationOptions::empty());
    simplify_attr(mesh, 0.1, SimplificationOptions::SimplifyPermissive);
    simplify_update(mesh, 0.2, SimplificationOptions::empty());
    simplify_update(mesh, 0.1, SimplificationOptions::SimplifyPermissive);
    simplify_mesh_sloppy(mesh, 0.2);
    simplify_mesh_complete(mesh);
    simplify_mesh_points(mesh, 0.2);
    simplify_mesh_clusters(mesh, 0.2);

    spatial_sort_mesh(mesh);

    spatial_sort_mesh_triangles(mesh);

    spatial_cluster_mesh_points(mesh, 64);

    reindex_fuzzy(mesh);
    coverage(mesh);

    tangents(mesh);

    #[cfg(feature = "experimental")]
    {
        normals(mesh, 1.5);

        remesh_mesh(mesh, 128, RemeshOptions::empty());
        remesh_mesh(mesh, 128, RemeshOptions::RemeshSolve);
    }
}

#[cfg(feature = "experimental")]
fn process_dev(mesh: &Mesh) {
    remesh_mesh(mesh, 160, RemeshOptions::RemeshSolve);
}

#[cfg(not(feature = "experimental"))]
fn process_dev(_mesh: &Mesh) {
    println!("Remeshing needs the `experimental` feature");
}

fn process_nanite(mesh: &Mesh) {
    nanite::nanite(&mesh.vertices, &mesh.indices);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let dev_mode = args.first().map(|a| a == "-d").unwrap_or(false);
    let nanite = args.first().map(|a| a == "-n").unwrap_or(false);

    for arg in args.iter().skip(if dev_mode || nanite { 1 } else { 0 }) {
        let mesh = Mesh::load(arg.clone())?;

        if mesh.vertices.is_empty() {
            continue;
        }

        if dev_mode {
            process_dev(&mesh);
        } else if nanite {
            process_nanite(&mesh);
        } else {
            process(&mesh);
            process_deinterleaved(arg)?;
        }
    }

    Ok(())
}
