# meshopt-rs

[![Crates.io](https://img.shields.io/crates/v/meshopt-rs.svg?label=meshopt-rs)](https://crates.io/crates/meshopt-rs)
[![Docs.rs](https://docs.rs/meshopt-rs/badge.svg)](https://docs.rs/meshopt-rs)
[![Build Status](https://github.com/yzsolt/meshopt-rs/workflows/continuous-integration/badge.svg)](https://github.com/yzsolt/meshopt-rs/actions)

Pure Rust implementation of the [meshoptimizer](https://github.com/zeux/meshoptimizer) library.

If you want to use the original C++ implementation from Rust, check out the [meshopt](https://crates.io/crates/meshopt) crate.

## Features

All core `meshoptimizer` v1.3 features are supported, except:
- [WASM support](https://github.com/yzsolt/meshopt-rs/issues/2)
- `gltfpack`: support is not planned currently

Experimental features (hidden behind `MESHOPTIMIZER_EXPERIMENTAL` in the original implementation) can be enabled with the `experimental` Cargo feature. These are currently the voxel remesher (`remesh`) and the normal generator (`tangent_space::generate_normals`). Experimental flags, like `SimplifyPreserveFolds`, are always available and marked in their documentation.

## Performance

Most algorithms are on par with the original implementation or up to 25% slower, and a few are even faster. Some, like tangent generation and cluster partitioning, are 25-35% slower. The largest known gaps are in generating vertex remap tables from several attributes (up to 75% slower) and in the experimental voxel remesher (5-55% slower, depending on the mesh). Ideally all algorithms should reach at least 90-95% of the original implementation's performance.

These numbers were measured on an Apple Silicon CPU, with SIMD enabled in both implementations.

On x86-64 only the decoders were compared (Intel Core i7-12800H, original compiled with Clang): index and meshlet decoding and the vertex filters are on par with the original (within 5%), while vertex buffer decoding is 10-15% slower. SIMD makes vertex buffer, meshlet and filter decoding 3-6x faster than the scalar versions, except for the exponential filter, which has no separate SIMD version as the compiler vectorizes it well.

You can compare the output of the `demo` example and the `codec_bench` binary with their counterparts in the original repository.

Vertex buffer decoding, vertex filters and meshlet decoding use SIMD where available: NEON, SSE and WASM SIMD (except for meshlets), but not AVX-512.

## Contributing

`meshopt-rs` is licensed under MIT, just like `meshoptimizer`. Contributions are welcome!

Since this is a parallel implementation of an existing and actively developed library, the original implementation is followed as closely as possible: similar naming, documentation and code structure; to help porting new features and bug fixes in the future.
