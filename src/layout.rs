//! Searchlight spheres of a voxel grid, read from its affine.
//!
//! `mask` is C-order over `dims` and node `v` is the `v`-th in-mask voxel, as
//! in [`Domain::from_mask`]. `affine` is the first three rows of the 4 × 4
//! voxel-to-world matrix, row-major: the world point of voxel `(i, j, k)` is
//! `p = A [i, j, k, 1]'`.
//!
//! **Centres.** The in-mask voxels whose grid indices are all multiples of
//! `stride` (aligned to grid index 0); with `stride = 1`, every voxel. Centre
//! `c` is the `c`-th of them in C-order, which is node `c` of the mask
//! subsampled `[::stride, ::stride, ::stride]`.
//!
//! **Sphere.** The in-mask voxels whose centre lies within `radius_mm` of the
//! centre voxel's, the distance in world units through the 3 × 3 part `A₃` of
//! the affine: offset `o` is in the sphere when `‖A₃ o‖ ≤ radius_mm`, with a
//! relative slack of `1e-12` so a voxel exactly on the boundary is in (6 mm
//! at 2 mm voxels: the 123 offsets of `i² + j² + k² ≤ 9`).
//!
//! **Blocks.** Voxel `(i, j, k)` belongs to the block of the centre at
//! `(⌊i/s⌋·s, ⌊j/s⌋·s, ⌊k/s⌋·s)`, `s = stride`, when that voxel is in the
//! mask, and to no block otherwise.
//!
//! The module's tests check these rules on small grids worked out by hand.

use alloc::vec::Vec;

use crate::domain::{Conn, Domain};
use crate::error::NeuroError;

/// Relative slack on the sphere radius, so that voxel centres exactly
/// `radius_mm` away, which rounding can put a few ulps outside, are in.
const RADIUS_SLACK: f64 = 1e-12;

/// Centres, spheres and blocks of a masked voxel grid, built from the grid's
/// affine by [`Layout::from_affine`]. The rules are in the module doc.
#[derive(Debug, Clone)]
pub struct Layout {
    n_nodes: usize,
    /// Store node id of each centre, ascending.
    centres: Vec<u32>,
    /// CSR over the centres: sphere `c` is `members[start[c]..start[c + 1]]`.
    start: Vec<usize>,
    members: Vec<u32>,
    centre_domain: Domain,
    /// Per node, the index of its block's centre, `-1` for no block.
    voxel_centre: Vec<i64>,
    radius_mm: f64,
    stride: usize,
}

impl Layout {
    /// Centres, spheres and blocks of the in-mask voxels of a grid.
    ///
    /// `mask`: one `bool` per voxel, C-order over `dims`, as in
    /// [`Domain::from_mask`]. `dims`: grid shape `[nx, ny, nz]`. `affine`: the
    /// first three rows of the 4 × 4 voxel-to-world matrix, row-major (world
    /// units, mm in NIfTI). `radius_mm`: sphere radius, finite and `> 0`.
    /// `stride`: centres every `stride` voxels per axis, `≥ 1`.
    ///
    /// Errors: [`NeuroError::TooManyNodes`] for a grid of more than
    /// `u32::MAX` voxels; [`NeuroError::MismatchedLengths`] when `mask.len()`
    /// is not the `dims` product; [`NeuroError::InvalidParams`] when
    /// `radius_mm` is not finite and `> 0`, `stride == 0`, or the affine has a
    /// non-finite entry or a singular 3 × 3 part.
    ///
    /// ```
    /// use neurostats::Layout;
    /// // 5 × 5 × 5 grid of 2 mm voxels; a 2 mm sphere is a centre and its 6
    /// // face neighbours.
    /// let aff = [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
    /// let lay = Layout::from_affine(&[true; 125], [5, 5, 5], &aff, 2.0, 2).unwrap();
    /// assert_eq!(lay.centres().len(), 27);
    /// assert_eq!(lay.sphere(13), &[37, 57, 61, 62, 63, 67, 87]); // centre (2, 2, 2)
    /// ```
    pub fn from_affine(
        mask: &[bool],
        dims: [usize; 3],
        affine: &[f64; 12],
        radius_mm: f64,
        stride: usize,
    ) -> Result<Self, NeuroError> {
        let [nx, ny, nz] = dims;
        let n_vox = match nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) {
            Some(v) if u32::try_from(v).is_ok() => v,
            _ => return Err(NeuroError::TooManyNodes),
        };
        if mask.len() != n_vox {
            return Err(NeuroError::MismatchedLengths {
                expected: n_vox,
                got: mask.len(),
            });
        }
        if !(radius_mm.is_finite() && radius_mm > 0.0)
            || stride == 0
            || affine.iter().any(|x| !x.is_finite())
        {
            return Err(NeuroError::InvalidParams);
        }
        let m = |r: usize, c: usize| affine[r * 4 + c];
        let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
            - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
            + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
        if !(det.is_finite() && det != 0.0) {
            return Err(NeuroError::InvalidParams);
        }

        // Sphere offsets. `‖A₃ o‖ ≥ σ₃ ‖o‖ ≥ σ₃ |o_a|` for the smallest
        // singular value σ₃, so every offset of the sphere has
        // `|o_a| ≤ r / σ₃`. With F the Frobenius norm, σ₁σ₂ ≤ (σ₁² + σ₂²) / 2
        // ≤ F² / 2, so σ₃ = |det| / (σ₁σ₂) ≥ 2 |det| / F²: a loose bound,
        // safe for any affine, and the scan below tests every offset exactly.
        let frob2: f64 = (0..3)
            .flat_map(|r| (0..3).map(move |c| (r, c)))
            .map(|(r, c)| m(r, c) * m(r, c))
            .sum();
        let sigma_min = 2.0 * libm::fabs(det) / frob2;
        let r = radius_mm * (1.0 + RADIUS_SLACK);
        // An offset as long as an axis never lands in the grid, so the scan
        // stops there whatever the radius.
        let reach = (libm::ceil(r / sigma_min) as i64).min(nx.max(ny).max(nz) as i64 - 1);
        let mut offsets: Vec<[i64; 3]> = Vec::new();
        for i in -reach..=reach {
            for j in -reach..=reach {
                for k in -reach..=reach {
                    let o = [i as f64, j as f64, k as f64];
                    let ss: f64 = (0..3)
                        .map(|a| {
                            let w = m(a, 0) * o[0] + m(a, 1) * o[1] + m(a, 2) * o[2];
                            w * w
                        })
                        .sum();
                    if libm::sqrt(ss) <= r {
                        offsets.push([i, j, k]);
                    }
                }
            }
        }

        let mut node_of = alloc::vec![u32::MAX; n_vox];
        let mut n_nodes = 0u32;
        for (lin, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            node_of[lin] = n_nodes;
            n_nodes += 1;
        }
        let lin = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
        let sub = [
            nx.div_ceil(stride),
            ny.div_ceil(stride),
            nz.div_ceil(stride),
        ];
        let mut sub_mask = alloc::vec![false; sub[0] * sub[1] * sub[2]];
        let mut centre_of_sub = alloc::vec![u32::MAX; sub_mask.len()];
        let mut centres: Vec<u32> = Vec::new();
        let mut start = alloc::vec![0usize];
        let mut members: Vec<u32> = Vec::new();
        for i in (0..nx).step_by(stride) {
            for j in (0..ny).step_by(stride) {
                for k in (0..nz).step_by(stride) {
                    let node = node_of[lin(i, j, k)];
                    if node == u32::MAX {
                        continue;
                    }
                    let s = (i / stride * sub[1] + j / stride) * sub[2] + k / stride;
                    sub_mask[s] = true;
                    centre_of_sub[s] = centres.len() as u32;
                    centres.push(node);
                    // Offsets in lexicographic order reach voxels in C-order,
                    // so each sphere's node ids come out ascending.
                    for o in &offsets {
                        let q = [i as i64 + o[0], j as i64 + o[1], k as i64 + o[2]];
                        if q.iter().zip(dims).any(|(&x, d)| x < 0 || x as usize >= d) {
                            continue;
                        }
                        let v = node_of[lin(q[0] as usize, q[1] as usize, q[2] as usize)];
                        if v != u32::MAX {
                            members.push(v);
                        }
                    }
                    start.push(members.len());
                }
            }
        }
        let centre_domain = Domain::from_mask(&sub_mask, sub, Conn::Face)?;
        let mut voxel_centre = Vec::with_capacity(n_nodes as usize);
        for (l, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            let (i, j, k) = (l / (ny * nz), (l / nz) % ny, l % nz);
            let s = (i / stride * sub[1] + j / stride) * sub[2] + k / stride;
            let c = centre_of_sub[s];
            voxel_centre.push(if c == u32::MAX { -1 } else { i64::from(c) });
        }
        Ok(Self {
            n_nodes: n_nodes as usize,
            centres,
            start,
            members,
            centre_domain,
            voxel_centre,
            radius_mm,
            stride,
        })
    }

    /// Number of in-mask voxels `V`.
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Store node id of each centre, ascending (C-order).
    pub fn centres(&self) -> &[u32] {
        &self.centres
    }

    /// Store node ids of centre `c`'s sphere, ascending; the centre itself
    /// included.
    ///
    /// Panics if `c ≥ centres().len()`.
    pub fn sphere(&self, c: usize) -> &[u32] {
        &self.members[self.start[c]..self.start[c + 1]]
    }

    /// The graph over the centres: [`Domain::from_mask`] of the mask
    /// subsampled `[::stride]` per axis, face connectivity; node `c` is
    /// centre `c`.
    pub fn centre_domain(&self) -> &Domain {
        &self.centre_domain
    }

    /// Per store node, the index of its block's centre (see the module doc),
    /// `-1` when its block's centre voxel is not in the mask.
    pub fn voxel_centre(&self) -> &[i64] {
        &self.voxel_centre
    }

    /// The sphere radius, in world units.
    pub fn radius_mm(&self) -> f64 {
        self.radius_mm
    }

    /// Centres every `stride` voxels per axis.
    pub fn stride(&self) -> usize {
        self.stride
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iso(s: f64) -> [f64; 12] {
        [s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0]
    }

    fn full(dims: [usize; 3]) -> Vec<bool> {
        alloc::vec![true; dims[0] * dims[1] * dims[2]]
    }

    #[test]
    fn sphere_has_123_voxels_at_2mm_radius_6() {
        let dims = [15, 15, 15];
        let lay = Layout::from_affine(&full(dims), dims, &iso(2.0), 6.0, 1).unwrap();
        let c = (7 * 15 + 7) * 15 + 7;
        assert_eq!(lay.centres()[c], c as u32);
        let s = lay.sphere(c);
        assert_eq!(s.len(), 123);
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        // A corner centre keeps only the octant inside the grid.
        let octant = (0..4)
            .flat_map(|i| (0..4).flat_map(move |j| (0..4).map(move |k| i * i + j * j + k * k)))
            .filter(|&d| d <= 9)
            .count();
        assert_eq!(lay.sphere(0).len(), octant);
    }

    #[test]
    fn centres_are_the_stride_grid() {
        let dims = [10, 10, 10];
        let lay = Layout::from_affine(&full(dims), dims, &iso(2.0), 4.0, 2).unwrap();
        assert_eq!(lay.centres().len(), 125);
        assert_eq!(lay.centre_domain().n_nodes(), 125);
        assert_eq!(lay.centres()[1], 2); // (0, 0, 2)
        assert_eq!(lay.centres()[5], 20); // (0, 2, 0)
        let lay = Layout::from_affine(&full(dims), dims, &iso(2.0), 4.0, 1).unwrap();
        assert_eq!(lay.centres().len(), 1000);
        // Odd extent: 0, 3, 6 along each axis of 7.
        let dims = [7, 7, 7];
        let lay = Layout::from_affine(&full(dims), dims, &iso(2.0), 4.0, 3).unwrap();
        assert_eq!(lay.centres().len(), 27);
    }

    #[test]
    fn sphere_follows_voxel_size() {
        let dims = [11, 11, 11];
        let a = [3.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0];
        let lay = Layout::from_affine(&full(dims), dims, &a, 6.0, 1).unwrap();
        let mut want = 0;
        for i in -5i32..=5 {
            for j in -5i32..=5 {
                for k in -5i32..=5 {
                    if (3 * i).pow(2) + (3 * j).pow(2) + (4 * k).pow(2) <= 36 {
                        want += 1;
                    }
                }
            }
        }
        assert_eq!(want, 13 + 2 * 9); // k = 0: i² + j² ≤ 4; k = ±1: i² + j² ≤ 2
        let c = (5 * 11 + 5) * 11 + 5;
        assert_eq!(lay.sphere(c).len(), want);
        // A sheared affine: the sphere is in world mm, not in index space.
        let sh = [2.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let lay = Layout::from_affine(&full(dims), dims, &sh, 2.0, 1).unwrap();
        let s: Vec<i64> = lay
            .sphere(c)
            .iter()
            .map(|&v| i64::from(v) - c as i64)
            .collect();
        // Offsets with ‖(2i + j, 2j, 2k)‖ ≤ 2, tested one by one.
        let mut direct = Vec::new();
        for i in -5i64..=5 {
            for j in -5i64..=5 {
                for k in -5i64..=5 {
                    let w = [(2 * i + j) as f64, (2 * j) as f64, (2 * k) as f64];
                    if libm::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) <= 2.0 {
                        direct.push((i * 11 + j) * 11 + k);
                    }
                }
            }
        }
        assert_eq!(s, direct);
    }

    #[test]
    fn voxel_centre_maps_blocks() {
        let dims = [4, 4, 4];
        let mut mask = full(dims);
        mask[(2 * 4 + 2) * 4 + 2] = false;
        let lay = Layout::from_affine(&mask, dims, &iso(2.0), 2.0, 2).unwrap();
        assert_eq!(lay.centres().len(), 7);
        let node = |i: usize, j: usize, k: usize| {
            let l = (i * 4 + j) * 4 + k;
            mask[..l].iter().filter(|m| **m).count()
        };
        let vc = lay.voxel_centre();
        for i in 2..4 {
            for j in 2..4 {
                for k in 2..4 {
                    if (i, j, k) != (2, 2, 2) {
                        assert_eq!(vc[node(i, j, k)], -1, "({i}, {j}, {k})");
                    }
                }
            }
        }
        assert_eq!(vc[node(1, 1, 1)], 0);
        assert_eq!(vc[node(3, 1, 0)], 4); // centre (2, 0, 0)
        assert_eq!(lay.centres()[4] as usize, node(2, 0, 0));
    }

    #[test]
    fn refuses_bad_geometry() {
        let dims = [4, 4, 4];
        let mask = full(dims);
        let bad = Err(NeuroError::InvalidParams);
        for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let got = Layout::from_affine(&mask, dims, &iso(2.0), r, 2).map(|_| ());
            assert_eq!(got, bad, "radius {r}");
        }
        let got = Layout::from_affine(&mask, dims, &iso(2.0), 6.0, 0).map(|_| ());
        assert_eq!(got, bad);
        let mut zero_col = iso(2.0);
        zero_col[5] = 0.0;
        let mut nan = iso(2.0);
        nan[3] = f64::NAN;
        for a in [zero_col, nan] {
            assert_eq!(
                Layout::from_affine(&mask, dims, &a, 6.0, 2).map(|_| ()),
                bad
            );
        }
        assert_eq!(
            Layout::from_affine(&mask[..63], dims, &iso(2.0), 6.0, 2).map(|_| ()),
            Err(NeuroError::MismatchedLengths {
                expected: 64,
                got: 63
            })
        );
    }
}
