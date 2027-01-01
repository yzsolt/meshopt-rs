#!/bin/bash
# Compares the output of the demo with the one of the original C++ implementation.
#
# Usage: tools/compare_demo.sh <meshoptimizer repo> <commit> [mesh.obj...]
#
# The C++ demo is built from <commit>, without touching the working tree of the repo. Without meshes, `demo/pirate.obj`
# of the original repo is used. Exits with 1 if there are any differences.
#
# These are masked, as they are expected to differ:
# - timings and throughputs
# - post-deflate sizes, since the demos use different deflate implementations

set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '4p' "$0" | cut -c3- >&2
    exit 2
fi

repo=$1
commit=$(git -C "$repo" rev-parse --verify "$2^{commit}")
shift 2

root=$(cd "$(dirname "$0")/.." && pwd)
work="${CARGO_TARGET_DIR:-$root/target}/compare_demo/$commit"
mkdir -p "$work"
work=$(cd "$work" && pwd)
cpp="$work/build/cpp_demo"

if [ ! -x "$cpp" ]; then
    git -C "$repo" archive "$commit" src demo extern tools | tar -x -C "$work"

    # Rust never contracts floating point operations to FMA, but C++ compilers might do by default
    # SIMD isn't ported, and it can round differently than the scalar code
    cat > "$work/compare.mk" <<'MAKE'
OBJECTS=$(patsubst %,build/%.o,$(wildcard src/*.cpp demo/*.c demo/*.cpp) tools/objloader.cpp)

build/cpp_demo: $(OBJECTS)
	$(CXX) $^ -o $@

build/%.cpp.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) -O2 -std=gnu++11 -ffp-contract=off -DMESHOPTIMIZER_NO_SIMD -w -c $< -o $@

build/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(CC) -O2 -w -c $< -o $@
MAKE

    make -s -j4 -C "$work" -f compare.mk
fi

# No `trace`, as its output isn't part of the demo's
cargo build --quiet --release --features experimental --example demo --manifest-path "$root/Cargo.toml"
rust="${CARGO_TARGET_DIR:-$root/target}/release/examples/demo"

normalize() {
    sed -E \
        -e 's/^# .*: ([0-9]+ vertices)/# \1/' \
        -e 's/[0-9.]+ msec/_ msec/g' \
        -e 's/([0-9.]+|inf) GB\/s/_ GB\/s/g' \
        -e 's/post-deflate [0-9.]+/post-deflate _/g' \
        -e 's/post-deflate: [0-9]+ bytes\/meshlet, [0-9.]+/post-deflate: _ bytes\/meshlet, _/' \
        -e 's/post-deflate: [0-9.]+ bytes\/triangle/post-deflate: _ bytes\/triangle/' \
        -e 's/([0-9.]+|inf)B tri\/sec/_B tri\/sec/' \
        -e 's/B tri\/sec, [0-9.]+ ns/B tri\/sec, _ ns/' \
        "$1"
}

if [ $# -eq 0 ]; then
    set -- "$work/demo/pirate.obj"
fi

status=0

for mesh in "$@"; do
    for mode in "" -d -n; do
        name="$(basename "$mesh")${mode:+ ($mode)}"

        # a crash is a difference too, compare what was printed until that point
        "$cpp" $mode "$mesh" > "$work/cpp.txt" || { echo "$name: C++ demo failed"; status=1; }
        "$rust" $mode "$mesh" > "$work/rust.txt" || { echo "$name: Rust demo failed"; status=1; }

        normalize "$work/cpp.txt" > "$work/cpp.normalized.txt"
        normalize "$work/rust.txt" > "$work/rust.normalized.txt"

        if diff -U0 --label C++ --label Rust "$work/cpp.normalized.txt" "$work/rust.normalized.txt"; then
            echo "$name: $(wc -l < "$work/cpp.txt" | tr -d ' ') lines match"
        else
            echo "$name: output differs"
            status=1
        fi
    done
done

exit $status
