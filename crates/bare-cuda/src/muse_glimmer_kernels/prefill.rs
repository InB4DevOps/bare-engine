//! Wide prefill tiles, grouped attention and the NVFP4 KV format.
//! Kernels: `muse_glimmer_{prefill,fast,step,flash}.cuh`.
use crate::ffi::{CUtensorMap, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_NONE};
use crate::qwen35_kernels::tensor_map;
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

// Dynamic shared memory, matching the stage structs in the kernels.
const WIDE_PROJ_SMEM: u32 = 3 * 16384 + 2 * 16384 + 3 * 16 * 288;
const WIDE_MMA_SMEM: u32 = 4 * 4 * (128 * 16 + 64 * 4 + 64 * 16 + 32 * 4);
const FAST_MLP_SMEM: u32 = 2 * (2 * 128 * 128 + 2 * 128 * 16);
const STEP_MLP_SMEM: u32 = 2 * ((16 + 128) * 128 + (16 + 128) * 16);
const FAST_PROJ_SMEM: u32 = 2 * (128 * 128 + 64 * 128);
const GQA_SMEM: u32 = 8 * 16 * 130 * 4;
/// Bytes of one split-K partial: 128 sums, the maximum and the denominator.
const PARTIAL: usize = 130 * 4;
const STREAMS: u32 = 8;

/// Exact wide kernels run on whole 32-row blocks.
pub(super) fn is_wide(rows: u32) -> bool {
    rows >= 32 && rows.is_multiple_of(32)
}

/// Layout of one KV plane. `Nvfp4` holds E2M1 nibbles, then one E4M3 scale per
/// 16 channels, with the fixed unit global scale the checkpoint was trained on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    #[default]
    Bf16,
    Nvfp4,
}
impl KvFormat {
    /// `(offset, bytes)` of the per-token pieces of `slot` in a plane.
    pub fn slot_parts(self, slot: usize, capacity: usize) -> [(usize, usize); 2] {
        match self {
            Self::Bf16 => [(slot * 512, 512), (0, 0)],
            Self::Nvfp4 => [(slot * 128, 128), (capacity * 128 + slot * 16, 16)],
        }
    }
    /// Bytes of one K or V plane with `capacity` tokens and two 128-wide heads.
    pub fn plane_bytes(self, capacity: usize) -> usize {
        capacity * if self == Self::Bf16 { 512 } else { 128 + 16 }
    }
}

/// Arguments shared by the grouped attention kernels. Layout matches `AttArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    pub q: u64,
    pub keys: u64,
    pub values: u64,
    pub gate: u64,
    pub out: u64,
    /// Split-K scratch, see `MuseGlimmerKernels::partial_bytes`.
    pub partials: u64,
    /// A device `Step` whose rows may be siblings, or zero for causal rows at `pos`.
    pub step: u64,
    pub pos: i32,
    pub capacity: i32,
    /// Zero for causal attention over the whole history.
    pub window: i32,
}

/// One NVFP4 matrix with its output. Layout matches `mg_fast::Matrix`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FastProjection {
    pub weights: u64,
    pub scales: u64,
    pub global: u64,
    pub out: u64,
}

pub(super) struct Kernels {
    pack_wide: *mut c_void,
    pack_mma32: *mut c_void,
    wide_proj: *mut c_void,
    wide_mma: *mut c_void,
    pack_nvfp4: *mut c_void,
    fast_gate_up: *mut c_void,
    fast_down: *mut c_void,
    fast_proj: *mut c_void,
    step_gate_up: *mut c_void,
    step_down: *mut c_void,
    step_fused: *mut c_void,
    pack_kv: *mut c_void,
    att_merge: *mut c_void,
    // Indexed by KvFormat.
    gqa_prefill: [*mut c_void; 2],
    gqa_split: [*mut c_void; 2],
    gqa_tree: [*mut c_void; 2],
    gqa_split16: [*mut c_void; 2],
    flash_tree_merge: *mut c_void,
    flash_tree4: [*mut c_void; 2],
    flash_tree: [*mut c_void; 2],
    flash_prefill: [*mut c_void; 2],
}

impl Kernels {
    pub(super) fn load(module: &CudaModule) -> Result<Self, CudaError> {
        let get = |name: &str| module.function(name).map(|f| f.raw());
        let shared = |name: &str, bytes: u32| -> Result<_, CudaError> {
            let f = get(name)?;
            crate::kernels::set_max_dyn_smem(f, bytes as usize, "Muse Glimmer staged tile")?;
            Ok(f)
        };
        Ok(Self {
            pack_wide: get("pack_wide")?,
            pack_mma32: get("pack_mma32")?,
            wide_proj: shared("wide_proj", WIDE_PROJ_SMEM)?,
            wide_mma: shared("wide_mma", WIDE_MMA_SMEM)?,
            pack_nvfp4: get("pack_nvfp4")?,
            fast_gate_up: shared("fast_gate_up", FAST_MLP_SMEM)?,
            fast_down: shared("fast_down", FAST_MLP_SMEM)?,
            fast_proj: shared("fast_proj", FAST_PROJ_SMEM)?,
            step_gate_up: shared("step_gate_up", STEP_MLP_SMEM)?,
            step_down: shared("step_down", STEP_MLP_SMEM)?,
            step_fused: get("step_fused")?,
            pack_kv: get("pack_kv")?,
            att_merge: get("att_merge")?,
            gqa_prefill: [
                shared("gqa_prefill_bf16", GQA_SMEM)?,
                shared("gqa_prefill_nvfp4", GQA_SMEM)?,
            ],
            gqa_split: [get("gqa_split_bf16")?, get("gqa_split_nvfp4")?],
            gqa_tree: [get("gqa_tree_bf16")?, get("gqa_tree_nvfp4")?],
            gqa_split16: [get("gqa_split16_bf16")?, get("gqa_split16_nvfp4")?],
            flash_tree_merge: get("flash_tree_merge")?,
            flash_tree4: [get("flash_tree4_bf16")?, get("flash_tree4_nvfp4")?],
            flash_tree: [get("flash_tree_bf16")?, get("flash_tree_nvfp4")?],
            flash_prefill: [get("flash_prefill_bf16")?, get("flash_prefill_nvfp4")?],
        })
    }

    pub(super) fn pack_int(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        n: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        launch!(self.pack_mma32, s, n / 256, 1, 256, x, out, n, global, k)
    }

    pub(super) fn project(
        &self,
        s: &CudaStream,
        x: u64,
        w: u64,
        sc: u64,
        g: u64,
        k: i32,
        n: i32,
        y: u64,
        rows: u32,
        packed: bool,
    ) -> Result<(), CudaError> {
        if packed {
            return launch!(smem WIDE_MMA_SMEM; self.wide_mma, s, rows.div_ceil(64), n as u32 / 32,
                512, x, w, sc, g, k, n, y, rows);
        }
        launch!(smem WIDE_PROJ_SMEM; self.wide_proj, s, rows / 32, n as u32 / 16, 256,
            x, w, sc, g, k, n, y)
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

fn check_attention(a: &Attention, rows: u32) -> Result<(), CudaError> {
    let ok = (1..=512).contains(&rows)
        && a.pos >= 0
        && a.window >= 0
        && a.capacity > 0
        && a.pos.checked_add(rows as i32).is_some()
        // The ring must keep the first row's window while the tile is written.
        && (a.step != 0
            || a.window == 0 && a.pos + rows as i32 <= a.capacity
            || a.window > 0
                && (a.pos + rows as i32).min(a.window + rows as i32 - 1) <= a.capacity);
    shape(ok, "muse_glimmer_attention", || {
        format!("invalid attention tile (rows={rows}, {a:?})")
    })
}

impl super::MuseGlimmerKernels {
    /// Prepare BF16 rows for a wide exact projection. Same size as the input.
    pub fn pack_wide(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        shape(
            is_wide(rows) && k.is_multiple_of(512) && k.checked_mul(rows).is_some(),
            "muse_glimmer_pack_wide",
            || format!("invalid wide tile (rows={rows}, k={k})"),
        )?;
        let blocks = (k / 4 * rows).div_ceil(256);
        launch!(self.prefill.pack_wide, s, blocks, 1, 256, x, out, k, rows)
    }

    /// Quantize rows to packed NVFP4: nibbles, then E4M3 scales. FAST only.
    pub fn pack_nvfp4(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        rows: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        let n = k.checked_mul(rows).unwrap_or(0);
        shape(
            n > 0 && n <= i32::MAX as u32 && k.is_multiple_of(256),
            "muse_glimmer_pack_nvfp4",
            || format!("invalid NVFP4 tile (rows={rows}, k={k})"),
        )?;
        launch!(
            self.prefill.pack_nvfp4,
            s,
            n / 256,
            1,
            64,
            x,
            out,
            n,
            global
        )
    }

    /// FAST MLP projection of `pack_nvfp4` rows. With `up`, `matrix` is the gate
    /// projection and the output is the SwiGLU product of both. A row has the same bits at
    /// every width up to `STEP_ROWS`.
    pub fn fast_mlp(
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
        shape(
            rows > 0 && k > 0 && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(channels),
            "muse_glimmer_fast_mlp",
            || format!("invalid FAST MLP tile (rows={rows}, k={k}, n={n})"),
        )?;
        let (k64, n64, r64) = (u64::from(k), u64::from(n), u64::from(rows));
        let values =
            |p, rows, tile| tensor_map(p, k64 / 2, rows, [128, tile], CU_TENSOR_MAP_SWIZZLE_128B);
        let scales =
            |p, rows, tile| tensor_map(p, k64 / 16, rows, [16, tile], CU_TENSOR_MAP_SWIZZLE_NONE);
        let mut maps = [const { CUtensorMap([0; 16]) }; 6];
        let narrow = rows as usize <= super::STEP_ROWS;
        let tokens = if narrow { 16 } else { 128 };
        maps[0] = values(x, r64, tokens)?;
        maps[1] = scales(x + r64 * k64 / 2, r64, tokens)?;
        maps[2] = values(matrix.weights, n64, channels)?;
        maps[3] = scales(matrix.scales, n64, channels)?;
        let (g, out) = (matrix.global, matrix.out);
        let (mut ug, mut f) = (0u64, self.prefill.fast_down);
        if let Some(up) = up {
            maps[4] = values(up.weights, n64, channels)?;
            maps[5] = scales(up.scales, n64, channels)?;
            ug = up.global;
            f = self.prefill.fast_gate_up;
        }
        if narrow {
            f = if up.is_some() {
                self.prefill.step_gate_up
            } else {
                self.prefill.step_down
            };
            return launch!(smem STEP_MLP_SMEM; f, s, n / channels, 1, 160,
                maps, g, ug, out, k, n, rows);
        }
        launch!(smem FAST_MLP_SMEM; f, s, rows.div_ceil(128), n / channels, 288,
            maps, g, ug, out, k, n, rows)
    }

    /// `fused` on Tensor Cores. FAST only: the sums differ from `fused`, but a row has the
    /// same bits at every width.
    pub fn step_fused(
        &self,
        s: &CudaStream,
        x: u64,
        m: super::Segments,
        k: i32,
        rows: u32,
    ) -> Result<(), CudaError> {
        let n = super::check_segments(&m, k, rows);
        assert!(k % 256 == 0);
        launch!(self.prefill.step_fused, s, (n as u32).div_ceil(64), 1, 128, x, m, k, rows, n)
    }

    /// FAST projections of one BF16 input through up to four matrices.
    pub fn fast_projections(
        &self,
        s: &CudaStream,
        x: u64,
        matrices: &[(FastProjection, u32)],
        k: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        let ok = rows > 0
            && k > 0
            && k.is_multiple_of(64)
            && (1..=4).contains(&matrices.len())
            && matrices.iter().all(|&(_, n)| n > 0 && n.is_multiple_of(64));
        shape(ok, "muse_glimmer_fast_projections", || {
            format!("invalid FAST projection tile (rows={rows}, k={k}, {matrices:?})")
        })?;
        let map = tensor_map(
            x,
            u64::from(k) * 2,
            u64::from(rows),
            [128, 128],
            CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let mut mats = [FastProjection::default(); 4];
        // CUDA aligns int4 parameters to 16 bytes.
        #[repr(C, align(16))]
        struct Outputs([i32; 4]);
        let mut outputs = Outputs([0; 4]);
        for (i, &(m, n)) in matrices.iter().enumerate() {
            mats[i] = m;
            outputs.0[i] = n as i32;
        }
        let columns = matrices.iter().map(|&(_, n)| n / 64).sum();
        launch!(smem FAST_PROJ_SMEM; self.prefill.fast_proj, s, rows.div_ceil(128), columns, 256,
            map, mats, outputs, k, rows)
    }

    /// Quantize normalized K or V rows `[rows][2][128]` into an NVFP4 plane, at
    /// `pos` or at the position of the device tile `step`.
    pub fn pack_kv(
        &self,
        s: &CudaStream,
        x: u64,
        plane: u64,
        step: u64,
        pos: u32,
        capacity: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.prefill.pack_kv,
            s,
            rows,
            1,
            256,
            x,
            plane,
            step,
            pos,
            capacity
        )
    }

    /// Scratch for `gqa_attention` with `split` or `flash_attention` partials.
    pub fn partial_bytes(rows: usize, splits: usize) -> usize {
        rows * 32 * splits * PARTIAL
    }

    /// Bit-identical to `attention` and `step_attention`, sharing KV loads across query
    /// heads. `split` spreads a few rows over 16 blocks each and needs
    /// `partial_bytes(rows, 8)`; otherwise each block reduces in shared memory.
    pub fn gqa_attention(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
        split: bool,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        let args = *a;
        if !split {
            return launch!(smem GQA_SMEM; self.prefill.gqa_prefill[kv as usize],
                s, 2, rows, 512, args);
        }
        // Smaller grids need more warps per KV head to keep the SMs busy.
        let (f, threads) = if rows == 16 {
            (self.prefill.gqa_split16[kv as usize], 64)
        } else {
            (self.prefill.gqa_split[kv as usize], 128)
        };
        launch!(f, s, 2 * STREAMS, rows, threads, args)?;
        self.merge(s, a, rows, STREAMS)
    }

    /// Share history across six rows with the same eight partials as split GQA.
    pub fn gqa_tree(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        shape(
            a.step == 0 || rows <= super::STEP_ROWS as u32,
            "gqa_tree",
            || format!("invalid Step width {rows}"),
        )?;
        let args = *a;
        launch!(
            self.prefill.gqa_tree[kv as usize],
            s,
            2 * STREAMS,
            rows.div_ceil(6),
            384,
            args,
            rows
        )?;
        self.merge(s, a, rows, STREAMS)
    }

    /// FAST decode uses the same stripe partition even for one row.
    /// Requires partial_bytes(rows, 6) scratch.
    pub fn flash_tree(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        shape(
            rows <= 64 && (a.step == 0 || rows <= super::STEP_ROWS as u32),
            "flash_tree",
            || format!("invalid flash tree width {rows}"),
        )?;
        let args = *a;
        let splits = 6u32;
        // 2 KV heads x 6 splits x 4 row groups fill 48 SMs at M=16 and 32.
        let (f, warps) = if rows <= 16 {
            (self.prefill.flash_tree4[kv as usize], 4)
        } else {
            (self.prefill.flash_tree[kv as usize], 8)
        };
        launch!(
            f,
            s,
            2 * splits,
            rows.div_ceil(warps),
            32 * warps,
            args,
            rows,
            splits
        )?;
        let (partials, gate, out) = (a.partials, a.gate, a.out);
        launch!(
            self.prefill.flash_tree_merge,
            s,
            16,
            rows,
            256,
            partials,
            gate,
            out
        )
    }

    /// FAST causal attention with Tensor Core scores and values. Needs
    /// `partial_bytes(rows, splits)`.
    pub fn flash_attention(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
        splits: u32,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        shape(
            splits > 0 && a.step == 0,
            "muse_glimmer_flash",
            || format!("FAST attention takes causal tiles (splits={splits}, {a:?})"),
        )?;
        let args = *a;
        let f = self.prefill.flash_prefill[kv as usize];
        launch!(f, s, 2 * splits, rows.div_ceil(8), 256, args, rows, splits)?;
        self.merge(s, a, rows, splits)
    }

    fn merge(
        &self,
        s: &CudaStream,
        a: &Attention,
        rows: u32,
        splits: u32,
    ) -> Result<(), CudaError> {
        let (partials, gate, out) = (a.partials, a.gate, a.out);
        launch!(
            self.prefill.att_merge,
            s,
            8,
            rows,
            512,
            partials,
            gate,
            out,
            splits
        )
    }
}
