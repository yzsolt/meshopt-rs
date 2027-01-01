# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`meshopt-rs` is a pure Rust port of the C++ [meshoptimizer](https://github.com/zeux/meshoptimizer) library (not bindings; those are the separate `meshopt` crate). Upstream v1.3 is covered except WASM support, and later versions are ported in incremental steps.

**Follow the original implementation as closely as possible**: similar naming, code structure, comments and doc comments, so that upstream changes stay easy to port. Don't restructure an algorithm just to make it more idiomatic. The port proceeds manually, commit by commit in upstream order (a merged upstream PR can be one step), preserving the original logic and naming. Porting commits use the same `area: Message` subject style (`vertexcodec:`, `simplifier:`, `demo:`).

## Commands

```sh
cargo test --all-features                          # what CI runs
cargo test --all-features --lib vertex::buffer     # tests of one module
cargo test --all-features --lib test_decode_vertex_v0   # single test (name substring)

# CI prechecks; clippy runs both with and without `experimental`
cargo fmt --all -- --check
cargo clippy --features "" --examples --tests
cargo clippy --features "experimental" --examples --tests

# CI also tests on WASM (needs the target and wasmtime; runner is set in .cargo/config.toml)
cargo test --all-features --target wasm32-wasip1

cargo run --release --all-features --example demo -- mesh.obj      # full pipeline with statistics
cargo run --release --all-features --example demo -- -d mesh.obj   # `process_dev`: upstream changes it to exercise the feature being worked on
cargo run --release --all-features --example demo -- -n mesh.obj   # Nanite-style cluster LOD (examples/demo/nanite.rs)
cargo run --release --bin codec_bench                              # codec throughput, -v for verbose
tools/compare_demo.sh ../meshoptimizer <commit>                     # demo output vs. the C++ demo, see below
cargo bench                                                        # criterion, see input note below
```

No meshes are checked in. The demo takes OBJ paths as arguments; `cargo bench` panics until `input_name` in `with_input()` (`benches/with_input.rs`), empty by default, is set to an OBJ path.

## Validating a port

After porting an upstream commit, compare the demo output with the C++ one built from the same commit: `tools/compare_demo.sh <meshoptimizer repo> <commit> [mesh.obj...]`. It runs all three demo modes (default mesh: upstream's `demo/pirate.obj`), masks timings and post-deflate sizes, and diffs the rest: counts, sizes, ACMR, deviations etc. should match exactly.

- Port upstream's demo changes too, including `processDev`, otherwise the new feature isn't covered or the outputs can't match.
- Codec sizes matching doesn't prove that the encoded bytes match. For codec changes also compare the encoded bytes with the C++ encoder's, including incompressible data.

## Cargo features

- `experimental` mirrors upstream's `MESHOPTIMIZER_EXPERIMENTAL`. New experimental functions should be gated together with their tests and demo code, so code has to build with and without it. Experimental flags (e.g. `SimplifyPreserveFolds`) aren't gated, only marked with "Experimental:" in their doc comments, as upstream does.
- `trace` prints simplifier diagnostics.

## Architecture

Upstream's C++ files map to modules here, with functions losing the `meshopt_` prefix and camelCase:

| Upstream | Here |
| --- | --- |
| `indexgenerator`, `indexcodec` | `index::generator`, `index::buffer` + `index::sequence` |
| `vertexcodec`, `vertexfilter` | `vertex::buffer`, `vertex::filter` |
| `vcacheoptimizer` + `indexanalyzer` | `vertex::cache` |
| `vfetchoptimizer` + `indexanalyzer` | `vertex::fetch` |
| `overdrawoptimizer` + `rasterizer` | `overdraw` |
| `meshletcodec`, `meshletutils` | `meshlet::codec`, `meshlet::utils` (functions that used to be in `clusterizer` are re-exported from `cluster`) |
| `opacitymap` | `opacity_map` |
| `tangentspace` | `tangent_space` |
| `remesher` | `remesh` |
| `clusterizer`, `partition`, `simplifier`, `spatialorder`, `stripifier`, `quantization` | `cluster`, `partition`, `simplify`, `spatial_order`, `stripify`, `quantize` |

Upstream's raw pointer + stride parameters are replaced by one abstraction wherever vertex attributes are read as values:

- `VertexAttribSource<T>` (`src/vertex/source.rs`): random access to one attribute, with `vertex_count()` and `at()`. Implemented for slices, arrays and `Vec`s of `T`; `from_slice` picks a field of interleaved vertices, `from_fn` covers everything else. Each attribute (positions, normals, ...) is a separate parameter, as upstream. Name what is read (`from_slice(&triangles, Cone::pos)`) instead of relying on conversions.
- `VertexAttribSourceMut<T>`: adds `set()`. `from_cells` allows several sources to update different fields of the same vertices.

Required sources are generic (`positions: &P`), optional ones are `Option<&dyn VertexAttribSource<_>>`, so that `None` doesn't need a type annotation.

Functions that compare vertices bitwise (`generate_vertex_remap`, `generate_shadow_index_buffer`, `filter_index_buffer`) take a source of `VertexKey`s (`src/vertex/key.rs`): numbers, arrays and tuples of them, or `&[u8]` for runtime layouts. Upstream's `Multi` variants aren't needed, as a tuple key can combine several attributes, even from separate buffers (`from_fn(n, |i| (positions[i], uvs[i]))`).

Conventions shared by the public API:

- Callers allocate outputs. Functions write into a `destination` slice and return the used length; worst case sizes come from the matching `*_bound` function.
- Encoders return `Option` (buffer too small). Decoders return `Result<_, DecodeError>` and must be safe on untrusted input; `index`, `meshlet` and `vertex` have separate `DecodeError` types.
- API misuse is caught with `assert!`, as upstream does.

The codec binary formats must stay compatible with upstream. The tests check encoders and decoders against fixed byte arrays, so a mismatch there means the port is wrong, not the test data. The version is stored in the low nibble of the header byte; `VertexEncodingVersion::V1` is the default as in upstream, which needs v0.23+ to decode.

SIMD code is in a `simd` submodule of the scalar version (`src/vertex/buffer/simd.rs`, `src/vertex/filter/simd.rs`, `src/meshlet/codec/simd.rs`), with the shared part in the module itself and the instruction set specific functions in `simd/{neon,sse,wasm}.rs`, which have the same interface. It's selected at compile time, except for the SSE versions of the vertex decoder (SSSE3 + POPCNT) and the meshlet decoder (SSE4.1), which are detected at runtime. The meshlet decoder has no WASM version, as upstream. Upstream's AVX-512 path isn't ported, and neither is the SIMD exponential filter, as the compiler vectorizes the scalar one well. The tests compare the scalar and the SIMD results; filters can differ by 1, as their rounding isn't the same. On a machine without x86 support the SSE code can be tested with Miri (`RUSTFLAGS="-C target-feature=+sse4.1,+popcnt" cargo +nightly miri test --target x86_64-unknown-linux-gnu`), but it's slow, so filter the tests.

Upstream hash tables are replaced in two ways (`src/hash.rs`). Key types do the actual hashing in their `Hash` impl and must call `write_u32` for the `Noop` hashers, which pass a `u32` through unchanged:

- `hash_lookup` is a port of upstream's `hashLookup`, for tables that only store indices. It's faster for most vertex lookups.
- `HashMap`s using `BuildNoopHasher` everywhere else, where the flat table isn't faster or values have to be stored too.
