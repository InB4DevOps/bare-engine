//! FAST verification tiles of up to 64 rows that read the weights once.
//! Kernels: `muse_glimmer_step.cuh`.
use super::{FastProjection, MuseGlimmerKernels, Projection};
use crate::ffi::{CUtensorMap, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_NONE};
use crate::qwen35_kernels::tensor_map;
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

/// Rows in the widest verification tile.
pub const WIDE_STEP_ROWS: u32 = 64;
/// Rows of one Tensor Core tile. Up to here the `step_*` kernels are used.
const TILE: u32 = 16;

/// Two stages of `mg_step::Stage`: activations and 128 weight rows, each with its scales.
const fn mlp_smem(tiles: u32) -> u32 {
    2 * (tiles * TILE + 128) * (128 + 16)
}
/// `mg_step::Activations`: two stages of 256 BF16 inputs.
const fn fused_smem(tiles: u32) -> u32 {
    2 * tiles * TILE * 512
}
/// Warps that multiply 32 channels each. Wide tiles leave room for one block per SM, so blocks
/// of 192 channels keep the layer projections within one wave on the 48 SMs.
const FUSED_WORKERS: u32 = 6;

/// The MLP kernels are indexed by the number of 16-row tiles from two, `fused` from one.
pub(super) struct Kernels {
    gate_up: [*mut c_void; 3],
    down: [*mut c_void; 3],
    fused: [*mut c_void; 4],
}

impl Kernels {
    pub(super) fn load(module: &CudaModule) -> Result<Self, CudaError> {
        fn load<const N: usize>(
            module: &CudaModule,
            name: &str,
            smem: fn(u32) -> u32,
        ) -> Result<[*mut c_void; N], CudaError> {
            let mut funcs = [std::ptr::null_mut(); N];
            for (tiles, dst) in (5 - N as u32..).zip(&mut funcs) {
                let f = module.function(&format!("{name}_t{tiles}"))?.raw();
                crate::kernels::set_max_dyn_smem(
                    f,
                    smem(tiles) as usize,
                    "Muse Glimmer wide step",
                )?;
                *dst = f;
            }
            Ok(funcs)
        }
        Ok(Self {
            gate_up: load(module, "step_gate_up", mlp_smem)?,
            down: load(module, "step_down", mlp_smem)?,
            fused: load(module, "step_fused", fused_smem)?,
        })
    }
}

fn shape(ok: bool, op: &'static str, message: impl FnOnce() -> String) -> Result<(), CudaError> {
    if ok {
        return Ok(());
    }
    Err(CudaError {
        code: -1,
        name: "SHAPE".into(),
        message: message(),
        op,
    })
}

fn check_mlp(k: u32, n: u32, channels: u32, rows: u32) -> Result<(), CudaError> {
    let ok = (1..=WIDE_STEP_ROWS).contains(&rows)
        && k > 0
        && k.is_multiple_of(256)
        && n > 0
        && n.is_multiple_of(channels)
        && k.max(n) <= i32::MAX as u32 / WIDE_STEP_ROWS;
    shape(ok, "muse_glimmer_wide_step_mlp", || {
        format!("invalid verification MLP tile (rows={rows}, k={k}, n={n})")
    })
}

/// Returns the number of output channels.
fn check_fused(m: &Projection, k: i32, rows: u32) -> Result<i32, CudaError> {
    let n = super::segment_outputs(m, k, WIDE_STEP_ROWS as i32).unwrap_or(0);
    let ok = (1..=WIDE_STEP_ROWS).contains(&rows) && k % 256 == 0 && n > 0;
    shape(ok, "muse_glimmer_wide_step_fused", || {
        format!("invalid verification projection tile (rows={rows}, k={k}, {m:?})")
    })?;
    Ok(n)
}

impl MuseGlimmerKernels {
    /// `fast_mlp` for a verification tile of up to [`WIDE_STEP_ROWS`] rows. A row has the same
    /// bits at every width.
    pub fn wide_step_mlp(
        &self,
        s: &CudaStream,
        x: u64,
        matrix: FastProjection,
        up: Option<FastProjection>,
        k: u32,
        n: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        let channels = if up.is_some() { 64 } else { 128 };
        check_mlp(k, n, channels, rows)?;
        if rows <= TILE {
            return self.fast_mlp(s, x, matrix, up, k, n, rows);
        }
        let tiles = rows.div_ceil(TILE);
        let (k64, n64, r64) = (u64::from(k), u64::from(n), u64::from(rows));
        let values =
            |p, rows, tile| tensor_map(p, k64 / 2, rows, [128, tile], CU_TENSOR_MAP_SWIZZLE_128B);
        let scales =
            |p, rows, tile| tensor_map(p, k64 / 16, rows, [16, tile], CU_TENSOR_MAP_SWIZZLE_NONE);
        let mut maps = [const { CUtensorMap([0; 16]) }; 6];
        maps[0] = values(x, r64, tiles * TILE)?;
        maps[1] = scales(x + r64 * k64 / 2, r64, tiles * TILE)?;
        maps[2] = values(matrix.weights, n64, channels)?;
        maps[3] = scales(matrix.scales, n64, channels)?;
        let (g, out) = (matrix.global, matrix.out);
        let (mut ug, mut kernels) = (0u64, &self.wide_verify.down);
        if let Some(up) = up {
            maps[4] = values(up.weights, n64, channels)?;
            maps[5] = scales(up.scales, n64, channels)?;
            ug = up.global;
            kernels = &self.wide_verify.gate_up;
        }
        let f = kernels[tiles as usize - 2];
        launch!(smem mlp_smem(tiles); f, s, n / channels, 1, 160, maps, g, ug, out, k, n, rows)
    }

    /// `fused` on Tensor Cores for a verification tile of up to [`WIDE_STEP_ROWS`] rows. FAST
    /// only: the sums differ from `fused`, but a row has the same bits at every width.
    pub fn wide_step_fused(
        &self,
        s: &CudaStream,
        x: u64,
        m: impl Into<Projection>,
        k: i32,
        rows: u32,
    ) -> Result<(), CudaError> {
        let m = m.into();
        let n = check_fused(&m, k, rows)?;
        let tiles = rows.div_ceil(TILE);
        let map = tensor_map(
            x,
            k as u64 * 2,
            u64::from(rows),
            [128, tiles * TILE],
            CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let f = self.wide_verify.fused[tiles as usize - 1];
        launch!(smem fused_smem(tiles); f, s, (n as u32).div_ceil(FUSED_WORKERS * 32), 1,
            (FUSED_WORKERS + 1) * 32, map, m, k, rows, n)
    }
}

#[test]
fn wide_steps_reject_invalid_shapes_before_launch() {
    use super::Segments;
    assert_eq!([2, 3, 4].map(mlp_smem), [46080, 50688, 55296]);
    for (k, n, channels, rows) in [
        (6656, 19968, 64, 0),
        (6656, 19968, 64, 65),
        (6656 + 16, 19968, 64, 32),
        (0, 19968, 64, 32),
        (6656, 19968 + 8, 64, 32),
        (19968, 6656 + 64, 128, 32),
        (1 << 26, 128, 128, 17),
    ] {
        assert!(check_mlp(k, n, channels, rows).is_err(), "{k} {n} {rows}");
    }
    assert!(check_mlp(6656, 19968, 64, 64).is_ok() && check_mlp(19968, 6656, 128, 17).is_ok());
    let head = Segments {
        w: 0,
        sc: 0,
        out: [0; 4],
        g: [1.; 4],
        end: [131072, 0, 0, 0],
        split: 129024,
        gap: 70976,
    };
    assert_eq!(check_fused(&head.into(), 6656, 64).unwrap(), 131072);
    let striped = |m, group| check_fused(&Projection::new(m, group), 6656, 64);
    assert_eq!(striped(head, super::GROUP).unwrap(), 131072);
    assert!(striped(head, 32).is_err());
    assert!(striped(Segments { gap: 70972, ..head }, super::GROUP).is_err());
    let odd = Segments {
        end: [131076, 0, 0, 0],
        ..head
    };
    let empty = Segments {
        end: [0; 4],
        ..head
    };
    let far = Segments {
        gap: i32::MAX,
        ..head
    };
    for (m, k, rows) in [
        (head, 6656, 0),
        (head, 6656, 65),
        (head, 6656 + 16, 32),
        (head, 0, 32),
        (head, 1 << 25, 32),
        (odd, 6656, 32),
        (empty, 6656, 32),
        (far, 6656, 32),
    ] {
        assert!(check_fused(&m.into(), k, rows).is_err(), "{m:?} {k} {rows}");
    }
}
