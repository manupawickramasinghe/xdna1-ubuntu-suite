//! Tiled bf16 matmul on the XDNA NPU through a small set of fixed-shape XRT
//! kernels (mlir-aie whole_array, bf16 x bf16 -> f32).
//!
//! Every NPU call has ~120-130 us of fixed cost, so for each matmul the kernel
//! with the lowest estimated total time (calls x measured us/call) is chosen,
//! which mostly means "fewest, fullest tiles". Weights are packed for the
//! chosen kernel the first time a layer runs. Tiny matmuls (e.g. the final FC
//! with M = 1) run on the CPU, where they are faster.

use anyhow::{bail, Result};
use rayon::prelude::*;

/// Round-to-nearest-even f32 -> bf16.
#[inline]
pub fn bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

#[inline]
pub fn from_bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn round_bf16(x: f32) -> f32 {
    from_bf16(bf16(x))
}


/// Weights of one matmul, prepared for one execution path.
pub enum PackedB {
    /// b_ids[kb][nb] = device buffer holding that TK x TN bf16 tile of kernel `kernel`
    #[cfg_attr(not(feature = "xrt"), allow(dead_code))]
    Npu { k: usize, n: usize, kernel: usize, b_ids: Vec<Vec<i32>> },
    /// full K x N matrix (optionally bf16-rounded) for the CPU path
    Cpu { k: usize, n: usize, b: Vec<f32> },
}

impl PackedB {
    pub fn n(&self) -> usize {
        match self {
            PackedB::Npu { n, .. } | PackedB::Cpu { n, .. } => *n,
        }
    }
}

pub trait Matmul: Send {
    /// Prepare B[k,n] (row-major f32) for matmuls with `m` rows of A.
    fn pack(&self, b: &[f32], m: usize, k: usize, n: usize) -> Result<PackedB>;
    /// C[m,n] = A[m,k] (row-major f32) x B.
    fn matmul(&mut self, a: &[f32], m: usize, b: &PackedB) -> Result<Vec<f32>>;
    /// Whether matmul_bf16 is supported (lets im2col emit bf16 directly).
    fn wants_bf16(&self, _b: &PackedB) -> bool {
        false
    }
    /// C[m,n] = A[m,k] (row-major bf16 bits) x B.
    fn matmul_bf16(&mut self, _a: &[u16], _m: usize, _b: &PackedB) -> Result<Vec<f32>> {
        bail!("bf16 input not supported")
    }
    fn stats(&self) -> (u64, f64) {
        (0, 0.0)
    }
}

pub fn cpu_matmul(a: &[f32], k: usize, n: usize, b: &[f32], round: bool) -> Vec<f32> {
    let m = a.len() / k;
    let a: Vec<f32> = if round { a.iter().map(|&v| round_bf16(v)).collect() } else { a.to_vec() };
    let mut c = vec![0f32; m * n];
    if m >= 16 {
        c.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            for kk in 0..k {
                let av = a[i * k + kk];
                if av != 0.0 {
                    for (r, bv) in row.iter_mut().zip(&b[kk * n..(kk + 1) * n]) {
                        *r += av * bv;
                    }
                }
            }
        });
    } else {
        // few rows (e.g. the final FC, m = 1): parallelise over output columns
        const NB: usize = 32;
        for i in 0..m {
            let row = &mut c[i * n..(i + 1) * n];
            row.par_chunks_mut(NB).enumerate().for_each(|(jb, out)| {
                let j0 = jb * NB;
                let w = out.len();
                for kk in 0..k {
                    let av = a[i * k + kk];
                    if av != 0.0 {
                        for (r, bv) in out.iter_mut().zip(&b[kk * n + j0..kk * n + j0 + w]) {
                            *r += av * bv;
                        }
                    }
                }
            });
        }
    }
    c
}

/// CPU reference. `bf16_inputs` reproduces the NPU's numerics (bf16-rounded A
/// and B, f32 accumulation); otherwise exact f32.
pub struct CpuMatmul {
    pub bf16_inputs: bool,
}

impl Matmul for CpuMatmul {
    fn pack(&self, b: &[f32], _m: usize, k: usize, n: usize) -> Result<PackedB> {
        let b = if self.bf16_inputs { b.iter().map(|&v| round_bf16(v)).collect() } else { b.to_vec() };
        Ok(PackedB::Cpu { k, n, b })
    }
    fn matmul(&mut self, a: &[f32], m: usize, b: &PackedB) -> Result<Vec<f32>> {
        let PackedB::Cpu { k, n, b } = b else { bail!("CPU matmul got NPU-packed weights") };
        Ok(cpu_matmul(&a[..m * k], *k, *n, b, self.bf16_inputs))
    }
}

#[cfg(feature = "xrt")]
mod xrt;
#[cfg(feature = "xrt")]
pub use xrt::NpuMatmul;

/// Stand-in when built without the `xrt` feature (e.g. CI, which has no XRT
/// libraries): the CPU paths and tests work, opening the NPU fails.
#[cfg(not(feature = "xrt"))]
#[allow(dead_code)] // never constructed: open_dir always fails
pub struct NpuMatmul {
    pub t_wait: f64,
    pub t_fill: f64,
    pub t_acc: f64,
}

#[cfg(not(feature = "xrt"))]
const NO_XRT: &str = "npu-face was built without the `xrt` feature; rebuild with default features to use the NPU";

#[cfg(not(feature = "xrt"))]
impl NpuMatmul {
    pub fn open_dir(_dir: &str) -> Result<Self> {
        bail!(NO_XRT)
    }
    pub fn describe(&self) -> String {
        String::new()
    }
}

#[cfg(not(feature = "xrt"))]
impl Matmul for NpuMatmul {
    fn pack(&self, _b: &[f32], _m: usize, _k: usize, _n: usize) -> Result<PackedB> {
        bail!(NO_XRT)
    }
    fn matmul(&mut self, _a: &[f32], _m: usize, _b: &PackedB) -> Result<Vec<f32>> {
        bail!(NO_XRT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(from_bf16(bf16(-2.5)), -2.5);
        assert_eq!(bf16(f32::NAN), 0x7fc0);
        // exactly halfway between two bf16 values: ties go to the even mantissa
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        // just above halfway rounds up
        assert_eq!(bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
    }

    #[test]
    fn cpu_matmul_row_and_column_paths_agree_with_naive() {
        let (k, n) = (5, 40); // n > 32 exercises the column-blocked path's partial last block
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
        for m in [1, 3, 16, 20] {
            // m < 16 parallelises over columns, m >= 16 over rows
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 3) % 7) as f32 - 3.0).collect();
            let c = cpu_matmul(&a, k, n, &b, false);
            for i in 0..m {
                for j in 0..n {
                    let want: f32 = (0..k).map(|kk| a[i * k + kk] * b[kk * n + j]).sum();
                    assert_eq!(c[i * n + j], want, "m={m} ({i},{j})");
                }
            }
        }
    }
}
