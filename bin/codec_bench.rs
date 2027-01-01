#![allow(clippy::identity_op)]

use meshopt_rs::cluster::{Meshlet, build_meshlets, build_meshlets_bound};
use meshopt_rs::index::IndexEncodingVersion;
use meshopt_rs::index::buffer::{decode_index_buffer, encode_index_buffer, encode_index_buffer_bound};
use meshopt_rs::meshlet::codec::{decode_meshlet, encode_meshlet, encode_meshlet_bound};
use meshopt_rs::meshlet::utils::optimize_meshlet_level;
use meshopt_rs::vertex::VertexEncodingVersion;
use meshopt_rs::vertex::buffer::{decode_vertex_buffer, encode_vertex_buffer, encode_vertex_buffer_bound};
use meshopt_rs::vertex::cache::optimize_vertex_cache;
use meshopt_rs::vertex::fetch::optimize_vertex_fetch;
use meshopt_rs::vertex::filter::{
    decode_filter_color_8, decode_filter_color_16, decode_filter_exp, decode_filter_oct_8, decode_filter_oct_16,
    decode_filter_quat,
};
use std::time::Instant;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BenchVertex {
    data: [u16; 16],
}

fn murmur3(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;

    h
}

const GB: f64 = 1e9;

fn bench_codecs(vertices: &[BenchVertex], indices: &[u32], bestvd: &mut f64, bestid: &mut f64, verbose: bool) {
    let mut vb = vec![BenchVertex::default(); vertices.len()];
    let mut ib = vec![0u32; indices.len()];

    let mut vc = vec![0u8; encode_vertex_buffer_bound(vertices.len(), std::mem::size_of::<BenchVertex>())];
    let mut ic = vec![0u8; encode_index_buffer_bound(indices.len(), vertices.len())];

    if verbose {
        println!(
            "source: vertex data {} bytes, index data {} bytes",
            std::mem::size_of_val(vertices),
            std::mem::size_of_val(indices)
        );
    }

    optimize_vertex_cache(&mut ib, indices, vertices.len());

    optimize_vertex_fetch(&mut vb, &mut ib, vertices);

    let vc_size = encode_vertex_buffer(&mut vc, &vb, VertexEncodingVersion::default()).unwrap();
    vc.truncate(vc_size);

    let ic_size = encode_index_buffer(&mut ic, &ib, IndexEncodingVersion::default()).unwrap();
    ic.truncate(ic_size);

    if verbose {
        println!("encode: vertex data {} bytes, index data {} bytes", vc.len(), ic.len());
    }

    for _ in 0..50 {
        let t0 = Instant::now();

        let rv = decode_vertex_buffer(&mut vb, &vc);
        assert!(rv.is_ok());

        let t1 = Instant::now();

        let ri = decode_index_buffer(&mut ib, &ic);
        assert!(ri.is_ok());

        let t2 = Instant::now();

        let vertex_time = (t1 - t0).as_secs_f64();
        let index_time = (t2 - t1).as_secs_f64();

        let vertex_throughput = std::mem::size_of_val(vertices) as f64 / GB / vertex_time;
        let index_throughput = std::mem::size_of_val(indices) as f64 / GB / index_time;

        if verbose {
            println!(
                "decode: vertex {:.2} ms ({:.2} GB/sec), index {:.2} ms ({:.2} GB/sec)",
                vertex_time * 1_000.0,
                vertex_throughput,
                index_time * 1_000.0,
                index_throughput
            );
        }

        *bestvd = bestvd.max(vertex_throughput);
        *bestid = bestid.max(index_throughput);
    }
}

#[derive(Default)]
struct FilterScores {
    oct8: f64,
    oct12: f64,
    quat12: f64,
    col8: f64,
    col12: f64,
    exp: f64,
}

fn bench_filters(count: usize, best: &mut FilterScores, verbose: bool) {
    // note: the filters are branchless so we just run them on runs of zeroes
    let count4 = (count + 3) & !3;
    let mut d4 = vec![[0u8; 4]; count4];
    let mut d8 = vec![[0u16; 4]; count4];
    let mut d32 = vec![0u32; count4 * 2];

    let d4_size = std::mem::size_of_val(d4.as_slice());
    let d8_size = std::mem::size_of_val(d8.as_slice());

    if verbose {
        println!(
            "filters: oct8 data {} bytes, oct12/quat12 data {} bytes",
            d4_size, d8_size
        );
    }

    for _ in 0..50 {
        let t0 = Instant::now();

        decode_filter_oct_8(d4.iter_mut());

        let t1 = Instant::now();

        decode_filter_oct_16(d8.iter_mut());

        let t2 = Instant::now();

        decode_filter_quat(d8.iter_mut());

        let t3 = Instant::now();

        decode_filter_color_8(d4.iter_mut());

        let t4 = Instant::now();

        decode_filter_color_16(d8.iter_mut());

        let t5 = Instant::now();

        decode_filter_exp(d32.iter_mut());

        let t6 = Instant::now();

        let oct8_time = (t1 - t0).as_secs_f64();
        let oct12_time = (t2 - t1).as_secs_f64();
        let quat12_time = (t3 - t2).as_secs_f64();
        let col8_time = (t4 - t3).as_secs_f64();
        let col12_time = (t5 - t4).as_secs_f64();
        let exp_time = (t6 - t5).as_secs_f64();

        let oct8_throughput = d4_size as f64 / GB / oct8_time;
        let oct12_throughput = d8_size as f64 / GB / oct12_time;
        let quat12_throughput = d8_size as f64 / GB / quat12_time;
        let col8_throughput = d4_size as f64 / GB / col8_time;
        let col12_throughput = d8_size as f64 / GB / col12_time;
        let exp_throughput = d8_size as f64 / GB / exp_time;

        if verbose {
            println!(
                "filter: oct8 {:.2} ms ({:.2} GB/sec), oct12 {:.2} ms ({:.2} GB/sec), quat12 {:.2} ms ({:.2} GB/sec), col8 {:.2} ms ({:.2} GB/sec), col12 {:.2} ms ({:.2} GB/sec), exp {:.2} ms ({:.2} GB/sec)",
                oct8_time * 1_000.0,
                oct8_throughput,
                oct12_time * 1_000.0,
                oct12_throughput,
                quat12_time * 1_000.0,
                quat12_throughput,
                col8_time * 1_000.0,
                col8_throughput,
                col12_time * 1_000.0,
                col12_throughput,
                exp_time * 1_000.0,
                exp_throughput,
            );
        }

        best.oct8 = best.oct8.max(oct8_throughput);
        best.oct12 = best.oct12.max(oct12_throughput);
        best.quat12 = best.quat12.max(quat12_throughput);
        best.col8 = best.col8.max(col8_throughput);
        best.col12 = best.col12.max(col12_throughput);
        best.exp = best.exp.max(exp_throughput);
    }
}

fn bench_meshlets(positions: &[[f32; 3]], indices: &[u32], encoderefs: bool, bestml: &mut f64, verbose: bool) {
    const MAX_VERTICES: usize = 64;
    const MAX_TRIANGLES: usize = 96;

    let max_meshlets = build_meshlets_bound(indices.len(), MAX_VERTICES, MAX_TRIANGLES);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; indices.len()];
    let mut meshlet_triangles = vec![0u8; indices.len()];

    let meshlet_count = build_meshlets(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        indices,
        positions,
        MAX_VERTICES,
        MAX_TRIANGLES,
        0.0,
    );
    meshlets.truncate(meshlet_count);

    let last = meshlets.last().unwrap();

    meshlet_vertices.truncate((last.vertex_offset + last.vertex_count) as usize);
    meshlet_triangles.truncate((last.triangle_offset + last.triangle_count * 3) as usize);

    let mut cbuf = vec![0u8; encode_meshlet_bound(MAX_VERTICES, MAX_TRIANGLES)];

    // optimize each meshlet for locality before encoding
    for meshlet in &meshlets {
        optimize_meshlet_level(
            &mut meshlet_vertices[meshlet.vertex_offset as usize..][..meshlet.vertex_count as usize],
            &mut meshlet_triangles[meshlet.triangle_offset as usize..][..meshlet.triangle_count as usize * 3],
            3,
        );
    }

    // optimize meshlet_vertices for locality (requires vertex reorder)
    let mut positionscopy = vec![[0.0; 3]; positions.len()];
    optimize_vertex_fetch(&mut positionscopy, &mut meshlet_vertices, positions);

    let mut packed = Vec::new();

    let mut totals = 0;

    for meshlet in &meshlets {
        let vertices = if encoderefs {
            meshlet.vertices(&meshlet_vertices)
        } else {
            &[]
        };
        let triangles = &meshlet_triangles[meshlet.triangle_offset as usize..][..meshlet.triangle_count as usize * 3];

        let mbs = encode_meshlet(&mut cbuf, vertices, triangles).unwrap();

        packed.push(vertices.len() as u8);
        packed.push(meshlet.triangle_count as u8);
        packed.extend_from_slice(&(mbs as u16).to_le_bytes());
        packed.extend_from_slice(&cbuf[..mbs]);

        totals += triangles.len() + std::mem::size_of_val(vertices);
    }

    if verbose {
        println!(
            "meshlets ({}/{}): {} meshlets, packed {} bytes ({:.1} bits/triangle)",
            MAX_VERTICES,
            MAX_TRIANGLES,
            meshlets.len(),
            packed.len(),
            (packed.len() * 8) as f64 / (indices.len() / 3) as f64
        );
    }

    let mut rv = [0u32; 256];
    let mut rt = [[0u8; 3]; 256];

    for _ in 0..50 {
        let t0 = Instant::now();

        let mut p = packed.as_slice();

        for _ in 0..meshlets.len() {
            let mbs = u16::from_le_bytes([p[2], p[3]]) as usize;
            let rc = decode_meshlet(&mut rv[..p[0] as usize], &mut rt[..p[1] as usize], &p[4..4 + mbs]);
            assert!(rc.is_ok());
            p = &p[4 + mbs..];
        }

        assert!(p.is_empty());

        let t1 = Instant::now();

        let time = (t1 - t0).as_secs_f64();
        let throughput = totals as f64 / GB / time;

        if verbose {
            println!("meshlet decode: {:.2} ms ({:.2} GB/sec)", time * 1_000.0, throughput);
        }

        *bestml = bestml.max(throughput);
    }
}

fn main() {
    const N: u32 = 1000;

    let verbose = std::env::args().any(|a| a == "-v");
    let do_loop = std::env::args().any(|a| a == "-l");

    let mut vertices = Vec::with_capacity(((N + 1) * (N + 1)) as usize);
    let mut positions = Vec::with_capacity(((N + 1) * (N + 1)) as usize);

    for x in 0..=N {
        for y in 0..=N {
            let mut v = BenchVertex::default();

            for k in 0..16 {
                let h = murmur3((x * (N + 1) + y) * 16 + k);

                // use random k-bit sequence for each word to test all encoding types
                // note: this doesn't stress the sentinel logic too much but it's all branchless so it's probably fine?
                v.data[k as usize] = (h & ((1 << (k + 1)) - 1)) as u16;
            }

            positions.push([x as f32, y as f32, 0.0]);

            vertices.push(v);
        }
    }

    let mut indices = Vec::with_capacity((N * N * 6) as usize);

    for x in 0..N {
        for y in 0..N {
            indices.push((x + 0) * (N + 1) + (y + 0));
            indices.push((x + 1) * (N + 1) + (y + 0));
            indices.push((x + 0) * (N + 1) + (y + 1));

            indices.push((x + 0) * (N + 1) + (y + 1));
            indices.push((x + 1) * (N + 1) + (y + 0));
            indices.push((x + 1) * (N + 1) + (y + 1));
        }
    }

    println!("Codec:\tvtx\tidx\tmlet\tmletΔ\toct8\toct12\tquat12\tcol8\tcol12\texp");

    for _ in 0..if do_loop { 100 } else { 1 } {
        let mut bestvd = 0.0;
        let mut bestid = 0.0;
        bench_codecs(&vertices, &indices, &mut bestvd, &mut bestid, verbose);

        let mut bestml = 0.0;
        let mut bestmt = 0.0;
        bench_meshlets(&positions, &indices, true, &mut bestml, verbose);
        bench_meshlets(&positions, &indices, false, &mut bestmt, verbose);

        let mut best = FilterScores::default();
        bench_filters(8 * (N * N) as usize, &mut best, verbose);

        println!(
            "GB/s :\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
            bestvd, bestid, bestml, bestmt, best.oct8, best.oct12, best.quat12, best.col8, best.col12, best.exp
        );
    }
}
