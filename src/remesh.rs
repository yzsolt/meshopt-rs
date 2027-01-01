//! **Experimental** voxel remesher

// This work is based on:
// William Lorensen, Harvey Cline. Marching Cubes: A High Resolution 3D Surface Construction Algorithm. 1987
// Michael Garland and Paul S. Heckbert. Surface simplification using quadric error metrics. 1997

use crate::INVALID_INDEX;
use crate::vertex::VertexAttribSource;

use bitflags::bitflags;

use std::sync::LazyLock;

// triangles are encoded as three vertex codes in three nibbles
// vertex codes match the bit order XYZ (e.g. 3 maps to X=1 Y=1 Z=0)
struct Case {
    code: u8,
    altmode: u8,
    triangles: &'static [u16], // up to 4 triangles
    alternate: &'static [u16], // alternate triangulation, restricted to have <= triangles vs primary
}

// the base cases establish a canonical triangulation; unlike classical Marching Cubes, we connect cube *corners* instead of edges
// each case may have an alternate triangulation, used based on deciders; crucially, open boundary edges must stay consistent as decider varies per cell
#[rustfmt::skip]
const BASE_CASES: &[Case] = &[
    Case { code: 0x00, altmode: 0, triangles: &[], alternate: &[] },
    Case { code: 0x01, altmode: 0, triangles: &[], alternate: &[] },
    Case { code: 0x03, altmode: 0, triangles: &[], alternate: &[] },
    Case { code: 0x06, altmode: 0, triangles: &[], alternate: &[] },
    Case { code: 0x07, altmode: 0, triangles: &[0x120], alternate: &[] },
    Case { code: 0x0f, altmode: 2, triangles: &[0x130, 0x032], alternate: &[0x321, 0x120] },
    Case { code: 0x16, altmode: 1, triangles: &[0x124, 0x142], alternate: &[] },
    Case { code: 0x17, altmode: 0, triangles: &[0x124], alternate: &[] },
    Case { code: 0x18, altmode: 0, triangles: &[], alternate: &[] },
    Case { code: 0x19, altmode: 1, triangles: &[0x043, 0x403], alternate: &[] },
    Case { code: 0x1b, altmode: 1, triangles: &[0x134, 0x430], alternate: &[0x410, 0x013] },
    Case { code: 0x1d, altmode: 1, triangles: &[0x243, 0x340], alternate: &[0x320, 0x024] },
    Case { code: 0x1e, altmode: 1, triangles: &[0x142, 0x432, 0x341], alternate: &[0x132] },
    Case { code: 0x1f, altmode: 2, triangles: &[0x412, 0x213], alternate: &[0x134, 0x432] },
    Case { code: 0x3c, altmode: 1, triangles: &[0x345, 0x324, 0x543, 0x423], alternate: &[] },
    Case { code: 0x3d, altmode: 1, triangles: &[0x253, 0x524, 0x350], alternate: &[0x240, 0x504, 0x320] },
    Case { code: 0x3f, altmode: 2, triangles: &[0x325, 0x524], alternate: &[0x243, 0x345] },
    Case { code: 0x69, altmode: 1, triangles: &[0x035, 0x560, 0x306, 0x536], alternate: &[] },
    Case { code: 0x6b, altmode: 1, triangles: &[0x063, 0x605, 0x365], alternate: &[0x305] },
    Case { code: 0x6f, altmode: 1, triangles: &[0x365, 0x560], alternate: &[0x530, 0x036] },
    Case { code: 0x7e, altmode: 0, triangles: &[0x142, 0x536], alternate: &[] },
    Case { code: 0x7f, altmode: 0, triangles: &[0x365], alternate: &[] },
    Case { code: 0xf0, altmode: 2, triangles: &[0x547, 0x746], alternate: &[0x465, 0x567] },
    Case { code: 0xff, altmode: 0, triangles: &[], alternate: &[] },
];

struct RemeshTables {
    triangles: [[[u16; 5]; 2]; 256], // up to 4 triangles and a null terminator
    count: [u8; 256],
    alt: [u8; 256],
}

// for each cube case, a triangulation is derived from the base cases via 90 degree rotations
static REMESH_TABLES: LazyLock<RemeshTables> = LazyLock::new(build_remesh_tables);

fn build_remesh_tables() -> RemeshTables {
    // corner remap for 90 degree rotations around X and Y
    const ROTATIONS: [[u16; 8]; 2] = [[2, 3, 6, 7, 0, 1, 4, 5], [4, 0, 6, 2, 5, 1, 7, 3]];

    let mut tables = RemeshTables {
        triangles: [[[0; 5]; 2]; 256],
        count: [0; 256],
        alt: [0; 256],
    };

    let mut filled = [0u8; 256];

    // copy base cases as is; we will generate the rest via rotations
    for c in BASE_CASES {
        let code = c.code as usize;
        let alternate = if c.altmode != 0 { c.alternate } else { c.triangles };

        tables.triangles[code][0][..c.triangles.len()].copy_from_slice(c.triangles);
        tables.triangles[code][1][..alternate.len()].copy_from_slice(alternate);
        tables.alt[code] = c.altmode;
        filled[code] = 1;
    }

    // propagate base cases iteratively to fill all cube cases via rotations
    // note: the worst case is 5 passes but in practice we only need 3 to fill all cases
    for _ in 0..3 {
        for code in 0..256 {
            if filled[code] != 1 {
                continue;
            }

            for rotation in &ROTATIONS {
                let mut rotated = 0;
                for i in 0..8 {
                    rotated |= ((code >> i) & 1) << rotation[i];
                }

                if filled[rotated] != 0 {
                    continue;
                }

                for k in 0..2 {
                    for i in 0..5 {
                        let tri = tables.triangles[code][k][i];
                        if tri == 0 {
                            break;
                        }

                        tables.triangles[rotated][k][i] = (rotation[((tri >> 8) & 0xf) as usize] << 8)
                            | (rotation[((tri >> 4) & 0xf) as usize] << 4)
                            | rotation[(tri & 0xf) as usize];
                    }
                }

                tables.alt[rotated] = tables.alt[code];
                filled[rotated] = 1; // mark as pending
            }

            filled[code] = 2; // mark as processed
        }
    }

    // finalize auxiliary tables
    for code in 0..256 {
        assert!(filled[code] != 0);

        let [primary, alternate] = &tables.triangles[code];
        let count = primary.iter().take_while(|tri| **tri != 0).count();

        tables.count[code] = count as u8;

        // counting pass does not use alternate triangulations, so they need to stay at or below primary triangle count
        assert!(alternate[count] == 0);

        // quadric decider expects a canonical quad encoding (0xabc 0xcbd)
        if tables.alt[code] == 2 {
            assert!(
                count == 2 && (primary[0] & 0xf0) == (primary[1] & 0xf0) && (primary[0] & 0xf) == (primary[1] >> 8)
            );
        }
    }

    tables
}

#[derive(Clone, Copy, Default)]
struct Voxel {
    coord: u32,
    octants: u8,

    px: f32,
    py: f32,
    pz: f32,
    w: f32,

    // a00*x^2 + a11*y^2 + a22*z^2 + 2*a10*xy + 2*a20*xz + 2*a21*yz + 2*b0*x + 2*b1*y + 2*b2*z + c
    a00: f32,
    a11: f32,
    a22: f32,
    a10: f32,
    a20: f32,
    a21: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    c: f32,
}

impl Voxel {
    fn accumulate(&mut self, px: f32, py: f32, pz: f32, w: f32) {
        self.px += px * w;
        self.py += py * w;
        self.pz += pz * w;
        self.w += w;
    }

    fn accumulate_q(&mut self, a: f32, b: f32, c: f32, d: f32, w: f32) {
        let aw = a * w;
        let bw = b * w;
        let cw = c * w;
        let dw = d * w;

        self.a00 += a * aw;
        self.a11 += b * bw;
        self.a22 += c * cw;
        self.a10 += a * bw;
        self.a20 += a * cw;
        self.a21 += b * cw;
        self.b0 += a * dw;
        self.b1 += b * dw;
        self.b2 += c * dw;
        self.c += d * dw;
    }

    fn error(&self, x: f32, y: f32, z: f32) -> f32 {
        let rx = (self.b0 + self.a10 * y) * 2.0 + self.a00 * x;
        let ry = (self.b1 + self.a21 * z) * 2.0 + self.a11 * y;
        let rz = (self.b2 + self.a20 * x) * 2.0 + self.a22 * z;

        (self.c + rx * x + ry * y + rz * z).abs()
    }

    fn solve(&self, lambda: f32) -> Option<[f32; 3]> {
        // solve A*p = -b where A is the quadric matrix and b is the linear term
        let rw = lambda * self.w;
        let a00 = rw + self.a00;
        let a11 = rw + self.a11;
        let a22 = rw + self.a22;
        let a10 = self.a10;
        let a20 = self.a20;
        let a21 = self.a21;
        let x0 = lambda * self.px - self.b0;
        let x1 = lambda * self.py - self.b1;
        let x2 = lambda * self.pz - self.b2;

        let eps = 1e-6 * self.w;

        // LDL decomposition: A = LDL^T
        let d0 = a00;
        let l10 = a10 / d0;
        let l20 = a20 / d0;

        let d1 = a11 - a10 * l10;
        let dl21 = a21 - a20 * l10;
        let l21 = dl21 / d1;

        let d2 = a22 - a20 * l20 - dl21 * l21;

        // solve L*y = x
        let y0 = x0;
        let y1 = x1 - l10 * y0;
        let y2 = x2 - l20 * y0 - l21 * y1;

        // solve D*z = y
        let z0 = y0 / d0;
        let z1 = y1 / d1;
        let z2 = y2 / d2;

        // substitute L^T*p = z
        let rz = z2;
        let ry = z1 - l21 * rz;
        let rx = z0 - l10 * ry - l20 * rz;

        if d0.abs() > eps && d1.abs() > eps && d2.abs() > eps {
            Some([rx, ry, rz])
        } else {
            None
        }
    }
}

fn measure_grid<P>(positions: &P, resolution: usize) -> (f32, [f32; 3])
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    let mut minv = [f32::MAX; 3];
    let mut maxv = [-f32::MAX; 3];

    for i in 0..positions.vertex_count() {
        let v = positions.at(i);

        for j in 0..3 {
            let vj = v[j];

            minv[j] = if minv[j] > vj { vj } else { minv[j] };
            maxv[j] = if maxv[j] < vj { vj } else { maxv[j] };
        }
    }

    let mut extent = 0.0;

    extent = if (maxv[0] - minv[0]) < extent {
        extent
    } else {
        maxv[0] - minv[0]
    };
    extent = if (maxv[1] - minv[1]) < extent {
        extent
    } else {
        maxv[1] - minv[1]
    };
    extent = if (maxv[2] - minv[2]) < extent {
        extent
    } else {
        maxv[2] - minv[2]
    };

    // small subvoxel padding keeps vertices inside the last valid voxel to avoid clamping correctness issues
    extent *= (resolution as f32 + 1e-2) / resolution as f32;

    // rescale extents to [0..resolution - 2], because the first and last voxels are used as empty padding
    let scale = if extent == 0.0 {
        0.0
    } else {
        (resolution - 2) as f32 / extent
    };

    // center mesh in the grid; this improves voxelization for symmetric inputs
    let offset = std::array::from_fn(|j| minv[j] - (extent - (maxv[j] - minv[j])) * 0.5);

    (scale, offset)
}

/// Accumulates positions into `voxels` (and their row offsets) if specified, tags occupied voxels in `grid` otherwise
#[allow(clippy::too_many_arguments)]
fn voxelize<P>(
    grid: &mut [u8],
    mut voxels: Option<(&[u32], &mut [Voxel])>,
    indices: &[u32],
    positions: &P,
    resolution: usize,
    scale: f32,
    offset: [f32; 3],
    options: RemeshOptions,
) where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    for abc in indices.as_chunks::<3>().0 {
        let va = positions.at(abc[0] as usize);
        let vb = positions.at(abc[1] as usize);
        let vc = positions.at(abc[2] as usize);

        let (ex, ey, ez) = (vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]);
        let (fx, fy, fz) = (vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]);
        let (gx, gy, gz) = (vc[0] - vb[0], vc[1] - vb[1], vc[2] - vb[2]);

        // use maximum edge length to establish sampling rate
        let el2 = ex * ex + ey * ey + ez * ez;
        let fl2 = fx * fx + fy * fy + fz * fz;
        let gl2 = gx * gx + gy * gy + gz * gz;

        let mut max_edge = if el2 > fl2 { el2 } else { fl2 };
        max_edge = if max_edge > gl2 { max_edge } else { gl2 };
        max_edge = max_edge.sqrt();

        // we target 2 samples per voxel edge which should be enough to hit all voxels at any rotation
        let samples = ((max_edge * scale * 2.0) as i32).clamp(1, resolution as i32 * 2);

        // normal is used to compute area for weighting as well as for the quadric
        let (mut nx, mut ny, mut nz) = (ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx);
        let area = (nx * nx + ny * ny + nz * nz).sqrt();

        // skip degenerate triangles; they don't contribute to voxelization and may result in NaN when computing voxel centroid
        if area == 0.0 {
            continue;
        }

        let ns = 1.0 / area;
        nx *= ns;
        ny *= ns;
        nz *= ns;

        let (sx, sy, sz) = (va[0] - offset[0], va[1] - offset[1], va[2] - offset[2]);
        let mut sr = 1.0;
        let weight = area / ((samples + 1) * (samples + 2)) as f32;

        // this division is on a critical path, and for dense input meshes the branch is almost never taken so it's worth skipping it
        if samples > 1 {
            sr = 1.0 / samples as f32;
        }

        // note: inclusive ranges are noticeably slower here
        for u in 0..samples + 1 {
            for v in 0..samples - u + 1 {
                let su = u as f32 * sr;
                let sv = v as f32 * sr;
                let px = sx + su * ex + sv * fx;
                let py = sy + su * ey + sv * fy;
                let pz = sz + su * ez + sv * fz;

                // compute coordinates with an extra bit to use in octant mask
                let hx = (px * (scale * 2.0)) as i32;
                let hy = (py * (scale * 2.0)) as i32;
                let hz = (pz * (scale * 2.0)) as i32;
                let (x, y, z) = (hx >> 1, hy >> 1, hz >> 1);

                // safety: rounding errors and non-finite inputs may produce out of bounds coordinates, so we clamp them
                let cutoff = resolution - 3;
                let x = (x as u32 as usize).min(cutoff);
                let y = (y as u32 as usize).min(cutoff);
                let z = (z as u32 as usize).min(cutoff);

                let row = (y + 1) + resolution * (z + 1);
                let idx = (x + 1) + resolution * row;

                if let Some((rowmap, voxels)) = &mut voxels {
                    debug_assert!(grid[idx] != 0 && grid[idx] != 0xff);
                    let vox = &mut voxels[rowmap[row] as usize + (grid[idx] - 1) as usize];

                    vox.coord = ((x as u32) << 20) | ((y as u32) << 10) | z as u32;
                    vox.octants |= 1 << ((hx & 1) | ((hy & 1) << 1) | ((hz & 1) << 2));

                    vox.accumulate(px, py, pz, weight);

                    if options.contains(RemeshOptions::RemeshSolve) {
                        let distance = nx * px + ny * py + nz * pz;
                        vox.accumulate_q(nx, ny, nz, -distance, weight);
                    }
                } else {
                    grid[idx] = 1;
                }
            }
        }
    }
}

fn rowpack(grid: &mut [u8], rowmap: &mut [u32], resolution: usize) -> usize {
    let mut result = 0;

    for (data, rowmap_entry) in grid.chunks_exact_mut(resolution).zip(rowmap) {
        if data.iter().all(|v| *v == 0) {
            // mark empty rows with a sentinel to accelerate further processing
            *rowmap_entry = INVALID_INDEX;
            continue;
        }

        let mut count = 0;

        for v in data {
            debug_assert!(*v <= 1); // voxelize only produces 0/1 values

            count += *v;
            *v = if *v != 0 { count } else { 0 };
        }

        assert!(count < 255); // we store offsets in a single byte, with 0 reserved for empty voxels and 0xff reserved for interior voxels

        *rowmap_entry = result as u32;
        result += count as usize;
    }

    result
}

fn solidify_queue(row: usize, worklist: &mut [u32], queued: &mut [bool], pending: &mut usize) {
    if queued[row] {
        return;
    }

    queued[row] = true;
    worklist[*pending] = row as u32;
    *pending += 1;
}

fn solidify(grid: &mut [u8], rowmap: &[u32], worklist: &mut [u32], queued: &mut [bool], resolution: usize) {
    let mut pending = 0;

    // mark the interior empty voxels as 'inside'; we will propagate 'empty' state from the boundary
    for z in 1..resolution - 1 {
        for y in 1..resolution - 1 {
            // rows without occupied voxels shortcircuit the interior propagation and are kept as 'empty'
            if rowmap[y + resolution * z] == INVALID_INDEX {
                continue;
            }

            let data = &mut grid[resolution * (y + resolution * z)..][..resolution];

            for v in &mut data[1..resolution - 1] {
                *v = if *v == 0 { 0xff } else { *v };
            }
        }
    }

    // queue all rows for processing; note that boundary rows are always empty but we need them to propagate into neighboring rows
    for z in 0..resolution {
        for y in 0..resolution {
            solidify_queue(y + resolution * z, worklist, queued, &mut pending);
        }
    }

    while pending != 0 {
        pending -= 1;
        let row = worklist[pending] as usize;
        assert!(queued[row]);
        queued[row] = false;

        let data = &mut grid[resolution * row..][..resolution];

        // propagate outside state to the interior within row; rows without occupied voxels have no 'inside' voxels
        if rowmap[row] != INVALID_INDEX {
            for x in 1..resolution - 1 {
                data[x] = if data[x] == 0xff && data[x - 1] == 0 {
                    0
                } else {
                    data[x]
                };
            }

            for x in (1..=resolution - 2).rev() {
                data[x] = if data[x] == 0xff && data[x + 1] == 0 {
                    0
                } else {
                    data[x]
                };
            }
        }

        // propagate outside state to the interior into neighboring rows
        let y = row % resolution;
        let z = row / resolution;

        for (yd, zd) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let yn = y.wrapping_add_signed(yd);
            let zn = z.wrapping_add_signed(zd);

            if yn < 1 || yn >= resolution - 1 || zn < 1 || zn >= resolution - 1 {
                continue;
            }

            let rown = yn + resolution * zn;

            // neighboring rows without occupied voxels have no 'inside' voxels and can be skipped
            if rowmap[rown] == INVALID_INDEX {
                continue;
            }

            let (data, datan) = row_pair(grid, row, rown, resolution);
            let mut changed = 0;

            for (d, dn) in data[1..resolution - 1].iter().zip(&mut datan[1..resolution - 1]) {
                let rep = if (*d == 0) & (*dn == 0xff) { 0 } else { *dn };
                changed |= rep ^ *dn;
                *dn = rep;
            }

            if changed != 0 {
                solidify_queue(rown, worklist, queued, &mut pending);
            }
        }
    }
}

/// Returns two different rows of the grid, the second one is mutable
fn row_pair(grid: &mut [u8], row: usize, rown: usize, resolution: usize) -> (&[u8], &mut [u8]) {
    if row < rown {
        let (lo, hi) = grid.split_at_mut(resolution * rown);
        (&lo[resolution * row..][..resolution], &mut hi[..resolution])
    } else {
        let (lo, hi) = grid.split_at_mut(resolution * row);
        (&hi[..resolution], &mut lo[resolution * rown..][..resolution])
    }
}

fn solve(voxels: &mut [Voxel], scale: f32, options: RemeshOptions) {
    // regularization factor is a tradeoff between solve stability/uniformity and adherence to the original surface
    let factor = 3e-2;

    // cutoff is a squared distance in model space; sqrt(3)/scale is the voxel diagonal
    let cutoff = 3.0 / (scale * scale);
    let rscale = 1.0 / scale;

    let mut _solved = 0;

    for vox in voxels.iter_mut() {
        let (mut px, mut py, mut pz) = (vox.px / vox.w, vox.py / vox.w, vox.pz / vox.w);

        // voxel corner, used for clamping
        let cx = ((vox.coord >> 20) & 1023) as f32 * rscale;
        let cy = ((vox.coord >> 10) & 1023) as f32 * rscale;
        let cz = ((vox.coord >> 0) & 1023) as f32 * rscale;

        if options.contains(RemeshOptions::RemeshSolve) {
            // compute minimizing point; this includes regularization to stabilize the solve
            if let Some([sx, sy, sz]) = vox.solve(factor) {
                let d = (sx - px) * (sx - px) + (sy - py) * (sy - py) + (sz - pz) * (sz - pz);

                // reject solutions that move the vertex too far from voxel centroid; this is a safety net in case regularization is insufficient
                if d < cutoff {
                    // use a clamped solution to reduce intersections
                    px = if sx > cx { sx } else { cx };
                    px = if px < cx + rscale { px } else { cx + rscale };
                    py = if sy > cy { sy } else { cy };
                    py = if py < cy + rscale { py } else { cy + rscale };
                    pz = if sz > cz { sz } else { cz };
                    pz = if pz < cz + rscale { pz } else { cz + rscale };

                    _solved += 1;
                }
            }
        }

        vox.px = px;
        vox.py = py;
        vox.pz = pz;
    }

    #[cfg(feature = "trace")]
    if options.contains(RemeshOptions::RemeshSolve) {
        println!("remesher: solved {}/{} voxels", _solved, voxels.len());
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vertex(
    x: usize,
    y: usize,
    z: usize,
    corner: usize,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
    offset: [f32; 3],
) -> [f32; 3] {
    let (ox, oy, oz) = (corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);

    let row = (y + oy) + resolution * (z + oz);
    let idx = (x + ox) + resolution * row;

    debug_assert!(grid[idx] != 0 && grid[idx] != 0xff);
    let vox = &voxels[rowmap[row] as usize + (grid[idx] - 1) as usize];

    [vox.px + offset[0], vox.py + offset[1], vox.pz + offset[2]]
}

#[allow(clippy::too_many_arguments)]
fn octant_decider(
    x: usize,
    y: usize,
    z: usize,
    cube: usize,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
) -> bool {
    for c in 0..8 {
        if (cube & (1 << c)) != 0 {
            let (ox, oy, oz) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);

            let row = (y + oy) + resolution * (z + oz);
            let idx = (x + ox) + resolution * row;

            debug_assert!(grid[idx] != 0);

            // note: unlike vertex emission, which never consults interior occupied corners, here we need to skip corners without an occupied voxel
            if grid[idx] == 0xff {
                continue;
            }

            let vox = &voxels[rowmap[row] as usize + (grid[idx] - 1) as usize];

            // test octant contained within the cell (opposite of the corner index)
            if (vox.octants & (1 << (7 - c))) != 0 {
                return false;
            }
        }
    }

    // select alternate configuration if *all* octants are empty
    true
}

#[allow(clippy::too_many_arguments)]
fn quadric_decider(
    x: usize,
    y: usize,
    z: usize,
    tris: &[u16; 5],
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
    rscale: f32,
) -> bool {
    // quads are encoded implicitly as 0xabc 0xcbd
    let quad = ((tris[0] as usize) << 4) | (tris[1] as usize & 0xf);

    let [va, vb, vc, vd]: [&Voxel; 4] = std::array::from_fn(|i| {
        let c = (quad >> (12 - i * 4)) & 0xf;
        let row = (y + ((c >> 1) & 1)) + resolution * (z + ((c >> 2) & 1));
        let idx = (x + (c & 1)) + resolution * row;

        debug_assert!(grid[idx] != 0 && grid[idx] != 0xff);
        &voxels[rowmap[row] as usize + (grid[idx] - 1) as usize]
    });

    // accumulate the quadrics of all four corners; we sum (a+d)+(b+c) to get the same results on both sides of thin sheets
    let add = |f: fn(&Voxel) -> f32| (f(va) + f(vd)) + (f(vb) + f(vc));

    let sum = Voxel {
        a00: add(|v| v.a00),
        a11: add(|v| v.a11),
        a22: add(|v| v.a22),
        a10: add(|v| v.a10),
        a20: add(|v| v.a20),
        a21: add(|v| v.a21),
        b0: add(|v| v.b0),
        b1: add(|v| v.b1),
        b2: add(|v| v.b2),
        c: add(|v| v.c),
        w: add(|v| v.w),
        ..Default::default()
    };

    // evaluate error for midpoints of primary (bc) and alternate (ad) diagonal
    let error0 = sum.error((vb.px + vc.px) * 0.5, (vb.py + vc.py) * 0.5, (vb.pz + vc.pz) * 0.5);
    let error1 = sum.error((va.px + vd.px) * 0.5, (va.py + vd.py) * 0.5, (va.pz + vd.pz) * 0.5);

    // select alternate configuration if it is clearly better and if the primary error is not too small, to avoid excessive flips
    error0 > sum.w * (0.1 * 0.1 * rscale * rscale) && error1 < error0 * (0.85 * 0.85)
}

#[allow(clippy::too_many_arguments)]
fn polygonize(
    mut destination: Option<&mut [[f32; 3]]>,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
    scale: f32,
    offset: [f32; 3],
    options: RemeshOptions,
) -> usize {
    let mut result = 0;
    let slice = resolution * resolution;
    let rscale = 1.0 / scale;

    let tables = &*REMESH_TABLES;

    for z in 0..resolution - 1 {
        for y in 0..resolution - 1 {
            let row = y + resolution * z;

            // skip processing if all four rows are entirely empty as that guarantees empty output (even three out of four would be enough but that's more expensive to check)
            if (rowmap[row] & rowmap[row + 1] & rowmap[row + resolution] & rowmap[row + resolution + 1])
                == INVALID_INDEX
            {
                continue;
            }

            let data = &grid[resolution * row..];

            // we track each slice as a 8-bit code (matching cube indexing) as we iterate through the row to avoid extra lookups
            let code = |x: usize| {
                (data[x] != 0) as usize
                    | ((data[x + resolution] != 0) as usize) << 2
                    | ((data[x + slice] != 0) as usize) << 4
                    | ((data[x + slice + resolution] != 0) as usize) << 6
            };

            let mut last = code(0);

            for x in 0..resolution - 1 {
                let next = code(x + 1);

                // next slice bits are in position for the next iteration so we need to shift them to retrieve current cube code
                let cube = last | (next << 1);
                last = next;

                if cube == 0 || cube == 0xff {
                    continue;
                }

                let Some(destination) = &mut destination else {
                    // fast path: we can statically determine the upper bound on triangles the loop below will output based on cube configuration
                    result += tables.count[cube] as usize;
                    continue;
                };

                let [primary, alternate] = &tables.triangles[cube];

                // deciders are only evaluated for cells with an alternate configuration to reduce overhead
                let alt = if tables.alt[cube] == 1 {
                    octant_decider(x, y, z, cube, grid, rowmap, voxels, resolution)
                } else if tables.alt[cube] == 2 && options.contains(RemeshOptions::RemeshSolve) {
                    quadric_decider(x, y, z, primary, grid, rowmap, voxels, resolution, rscale)
                } else {
                    false
                };

                let tris = if alt { alternate } else { primary };

                for tri in tris.iter().take_while(|tri| **tri != 0) {
                    // note: we only emit the triangle if we have space for it, but we count it regardless for consistent capacity estimation
                    if let Some(target) = destination.get_mut(result * 3..result * 3 + 3) {
                        for (target, shift) in target.iter_mut().zip([8, 4, 0]) {
                            let corner = ((tri >> shift) & 0xf) as usize;

                            *target = emit_vertex(x, y, z, corner, grid, rowmap, voxels, resolution, offset);
                        }
                    }

                    result += 1;
                }
            }
        }
    }

    result
}

bitflags! {
    /// Experimental: Remeshing flags
    #[derive(Clone, Copy)]
    pub struct RemeshOptions: u32 {
        /// Produce a two-sided shell that wraps around surfaces of the original mesh, instead of a solid mesh.
        const RemeshShell = 1 << 0;

        /// Compute optimal output positions that approximate the original surface as closely as possible.
        const RemeshSolve = 1 << 1;
    }
}

/// Experimental: Voxel remesher
///
/// Generates a new mesh that approximates or refines the original mesh, attempting to preserve mesh appearance at a given voxel resolution.
/// The original topology is not preserved; features that are closer than the voxel size may be merged, and small gaps in the original mesh may be closed.
///
/// Returns the number of triangles in the new mesh, with `destination` containing a vertex position for each triangle corner.
/// When `destination` is `None` or insufficiently large, the returned value is an upper bound on the number of triangles.
///
/// # Arguments
///
/// * `destination`: can be `None`; when it's not `None`, it must contain enough space for the resulting triangle buffer (number of triangles * 3 elements)
/// * `resolution`: the dimension of the internal voxel grid and should be in the range `4..=256`
pub fn remesh<P>(
    destination: Option<&mut [[f32; 3]]>,
    indices: &[u32],
    positions: &P,
    resolution: usize,
    options: RemeshOptions,
) -> usize
where
    P: VertexAttribSource<[f32; 3]> + ?Sized,
{
    assert!(indices.len().is_multiple_of(3));
    assert!((4..=256).contains(&resolution));

    // measure voxel grid to compute position => voxel mapping
    let (scale, offset) = measure_grid(positions, resolution);

    // rasterize triangles into the voxel grid: in the first pass, this simply tags occupied voxels
    let mut grid = vec![0u8; resolution * resolution * resolution];

    voxelize(&mut grid, None, indices, positions, resolution, scale, offset, options);

    // compute row offsets for occupied voxels; also stores INVALID_INDEX for empty rows to accelerate further processing
    let mut rowmap = vec![0u32; resolution * resolution];
    let voxel_count = rowpack(&mut grid, &mut rowmap, resolution);

    #[cfg(feature = "trace")]
    println!("remesher: {} voxels occupied", voxel_count);

    // allocate additional voxel data for each occupied voxel; this can be filled in the second pass to compute positions
    // note that we only do this if we need to compute output triangles; counting runs skip it for performance
    let mut voxels = Vec::new();

    if destination.is_some() {
        voxels = vec![Voxel::default(); voxel_count];
    }

    // fill in empty voxels that are not reachable from the grid boundary; the inside empty voxels are marked with 0xff
    // note that these voxels do *not* have the associated Voxel data as they were never voxelized
    if !options.contains(RemeshOptions::RemeshShell) {
        let mut worklist = vec![0u32; resolution * resolution];
        let mut queued = vec![false; resolution * resolution];

        solidify(&mut grid, &rowmap, &mut worklist, &mut queued, resolution);

        #[cfg(feature = "trace")]
        {
            let inside_count = grid.iter().filter(|v| **v == 0xff).count();
            let occupied_count = grid.iter().filter(|v| **v != 0 && **v != 0xff).count();

            println!(
                "remesher: {} voxels occupied, {} voxels inside",
                occupied_count, inside_count
            );
        }
    }

    if destination.is_some() {
        // accumulate voxel positions: in the second pass, this computes enough data in each voxel to calculate positions
        voxelize(
            &mut grid,
            Some((&rowmap, &mut voxels)),
            indices,
            positions,
            resolution,
            scale,
            offset,
            options,
        );

        // compute final voxel positions; each voxel has a single resulting position that will be emitted during polygonization
        solve(&mut voxels, scale, options);
    }

    #[cfg(feature = "trace")]
    let capacity = destination.as_ref().map_or(0, |destination| destination.len() / 3);

    // output triangles from the voxel grid; if destination is `None`, this still counts the number of triangles that would be generated
    let result = polygonize(destination, &grid, &rowmap, &voxels, resolution, scale, offset, options);

    #[cfg(feature = "trace")]
    println!("remesher: {} triangles ({} capacity)", result, capacity);

    result
}

#[cfg(test)]
mod test {
    use super::*;

    const CUBE_VERTICES: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];

    #[rustfmt::skip]
    const CUBE_INDICES: [u32; 36] = [
        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6,
        0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7,
        0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5,
    ];

    // 6x signed volume of a closed mesh
    fn volume(triangles: &[[f32; 3]]) -> f32 {
        triangles
            .as_chunks::<3>()
            .0
            .iter()
            .map(|[a, b, c]| {
                a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum()
    }

    #[test]
    fn test_remesh_cube() {
        for options in [RemeshOptions::empty(), RemeshOptions::RemeshSolve] {
            let capacity = remesh(None, &CUBE_INDICES, &CUBE_VERTICES, 16, options);
            assert!(capacity > 0);

            let mut triangles = vec![[0.0; 3]; capacity * 3];
            let count = remesh(Some(&mut triangles), &CUBE_INDICES, &CUBE_VERTICES, 16, options);
            assert!(count > 0 && count <= capacity);

            // the result preserves the winding and the approximate volume of the input
            let volume = volume(&triangles[..count * 3]) / volume(&CUBE_INDICES.map(|i| CUBE_VERTICES[i as usize]));
            assert!(volume > 0.8 && volume < 1.1);
        }
    }

    #[test]
    fn test_remesh_insufficient_space() {
        let options = RemeshOptions::empty();

        let mut triangles = vec![[0.0; 3]; remesh(None, &CUBE_INDICES, &CUBE_VERTICES, 8, options) * 3];
        let count = remesh(Some(&mut triangles), &CUBE_INDICES, &CUBE_VERTICES, 8, options);

        // the output is truncated, but the returned value isn't
        let mut partial = vec![[0.0; 3]; 10 * 3];
        assert_eq!(
            remesh(Some(&mut partial), &CUBE_INDICES, &CUBE_VERTICES, 8, options),
            count
        );
        assert_eq!(partial[..], triangles[..10 * 3]);
    }

    #[test]
    fn test_remesh_degenerate() {
        let options = RemeshOptions::RemeshSolve;

        assert_eq!(remesh::<[[f32; 3]; 0]>(None, &[], &[], 4, options), 0);
        assert_eq!(remesh(None, &[0, 0, 0], &[[1.0, 2.0, 3.0]], 4, options), 0);

        // non-finite positions are handled safely
        let vertices = [
            [f32::NAN, 0.0, 0.0],
            [f32::INFINITY, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut triangles = vec![[0.0; 3]; remesh(None, &[0, 1, 2], &vertices, 4, options) * 3];
        remesh(Some(&mut triangles), &[0, 1, 2], &vertices, 4, options);
    }
}
