//! Zero-host-round-trip CUDA backend for the Qwen4 target, on the handwritten `sm_121a`
//! [`Qwen4Kernels`] and the streamed [`Qwen4Weights`].
//!
//! * Every layer runs on the GPU; activations, drafter taps, logits and greedy argmax stay on
//!   the device. The host only uploads token ids and downloads `M` argmax ids (plus the
//!   accepted length) per step; f32 logits are copied lazily by the engine.
//! * Decode (`M = 1`), verify (`M = 1..=8`), commit (`accepted_len` read from the device) and
//!   verify + greedy accept + commit are each **one** CUDA graph; positions and accepted
//!   lengths are device scalars (`Pos::Device` / `Rows::Device`), so a graph replays at any
//!   position with zero mid-layer host syncs.
//! * Verify never mutates committed state. Commit replays only the stateful pieces: PLE
//!   history + conv, 30x DeltaNet conv + recurrent state, 10x QSA indexer tail, the committed
//!   logits row and the device position.
//! * Decode / verify linears run the row-independent GEMV (BF16 or rowwise FP8), so `M = 1`
//!   is bit-identical to row 0 of `M = 8`; prefill (M > 8) runs them on tensor cores.

use std::collections::HashMap;
use std::path::Path;

use bare_cuda::fp8_kernels::Fp8DenseKernels;
use bare_cuda::kernels::InklingKernels;
use bare_cuda::qwen4_kernels::{
    DeltaNetIn, Dense, MoeMode, MoeRouting, MoeScratch, NvFp4Experts, PleTable, Pos, QsaCache,
    QsaIndexer, QsaSelection, Qwen4Kernels, Rows, SharedExpert, DN_CONV_DIM, DN_HEAD_DIM,
    DN_QK_HEADS, DN_V_HEADS, HC, HC_LOWRANK, HIDDEN, IDX_HEADS, IDX_HEAD_DIM, IDX_RATIO,
    PLE_CONV_STATE, QSA_HEADS, QSA_HEAD_DIM, QSA_KV_HEADS, QSA_ROT_DIM, RESID,
};
use bare_cuda::{CudaContext, CudaError, CudaGraphExec, CudaStream, DeviceBuffer};
use bare_runtime::mem_guard::MemoryGuard;

use crate::engine::{MAX_PREFILL_B, MAX_VERIFY_B};
use crate::qwen4_cache::Qwen4DeviceStateView;
use crate::qwen4_config::Qwen4Config;
use crate::qwen4_engine::{
    ExpertMode, Qwen4Backend, Qwen4Batch, Qwen4DeviceStep, Qwen4StepKind, Qwen4TapMode,
};
use crate::qwen4_weights::{
    DenseMatrix, Qwen4HcWeights, Qwen4MoeWeights, Qwen4PleWeights, Qwen4StageWeights, Qwen4Weights,
};

/// Prefill rows per internal launch (bounds the activation scratch).
pub const PREFILL_ROWS: usize = 512;
/// QSA rows per sub-launch inside a prefill (bounds the score / split-K scratch).
pub const QSA_ROWS: usize = 64;

const ATTN_OUT: usize = QSA_HEADS * QSA_HEAD_DIM;
const QG_W: usize = 2 * ATTN_OUT;
const KV_W: usize = QSA_KV_HEADS * QSA_HEAD_DIM;
const IQK_W: usize = (IDX_HEADS + 1) * IDX_HEAD_DIM;
const DN_O: usize = DN_V_HEADS * DN_HEAD_DIM;

fn e(err: CudaError) -> String {
    err.to_string()
}

fn p(b: &DeviceBuffer) -> u64 {
    b.as_device_ptr()
}

fn dense(m: &DenseMatrix) -> Dense {
    Dense {
        w: m.weight_ptr(),
        scale: m.scale_ptr().unwrap_or(0),
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain scalars (i32 / u32) without padding; read-only view.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Zero-initialised device allocations with running byte accounting.
struct Alloc<'a> {
    stream: &'a CudaStream,
    bytes: usize,
}

impl Alloc<'_> {
    fn buf(&mut self, bytes: usize) -> Result<DeviceBuffer, String> {
        let mut b = DeviceBuffer::alloc(bytes.max(16)).map_err(e)?;
        b.memset_zero(self.stream).map_err(e)?;
        self.bytes += b.len_bytes();
        Ok(b)
    }
}

struct DnRt {
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
    /// Verify rows kept for the commit: pre-conv `[8, 8192]`, post-conv `[8, 8192]`, a / b `[8, 32]`.
    pre: DeviceBuffer,
    post: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
}

struct QsaRt {
    k: DeviceBuffer,
    v: DeviceBuffer,
    block_keys: DeviceBuffer,
    tail: DeviceBuffer,
}

struct PleRt {
    hist: DeviceBuffer,
    conv: DeviceBuffer,
    /// Normed verify rows `[8, 8192]` kept for the commit.
    nrows: DeviceBuffer,
}

#[derive(Default)]
struct LayerRt {
    dn: Option<DnRt>,
    qsa: Option<QsaRt>,
    ple: Option<PleRt>,
}

/// Activation scratch for up to `PREFILL_ROWS` rows (QSA pieces up to `QSA_ROWS`).
struct Scratch {
    x: u64,
    normed: u64,
    mixed: u64,
    hc_t: u64,
    block_out: u64,
    dn_pre: u64,
    dn_post: u64,
    dn_z: u64,
    dn_a: u64,
    dn_b: u64,
    dn_o: u64,
    dn_y: u64,
    qg: u64,
    kp: u64,
    vp: u64,
    iqk: u64,
    attn: u64,
    q_out: u64,
    iq: u64,
    scores: u64,
    sel_idx: u64,
    sel_cnt: u64,
    o_part: u64,
    ml: u64,
    tail_s: u64,
    ple_emb: u64,
    ple_kp: u64,
    ple_kn: u64,
    ple_qn: u64,
    ple_v: u64,
    ple_nrows: u64,
    ple_gate: u64,
    routing: MoeRouting,
    moe: MoeScratch,
    moe_out: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
    Verify,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Seq {
    Decode,
    Verify,
    Commit,
    Accept,
}

#[derive(Clone, Copy)]
struct Step {
    m: usize,
    pos: Pos,
    phase: Phase,
    /// First row of this launch in the token / tap buffers.
    row0: usize,
    /// f32 logits destination for rows `logit_from..m` (0 = no projection).
    logits: u64,
    logit_from: usize,
    /// Argmax of every projected row (verify) or only the last one.
    argmax_all: bool,
}

/// Static per-model numbers.
struct Dims {
    vocab: usize,
    topk: usize,
    experts: usize,
    inter: usize,
    sh_inter: usize,
    eps: f32,
    theta: f32,
    budget_blocks: usize,
    max_blocks: usize,
    max_sel: usize,
    ple_eos: u32,
    n_eos: usize,
    mode: MoeMode,
}

/// Device scalars and logits shared by every sequence.
struct Io {
    /// `[MAX_PREFILL_B]` i32 token ids.
    tokens: DeviceBuffer,
    /// `[1]` i32 position of the first uncommitted token.
    pos: DeviceBuffer,
    /// `[1]` i32 accepted length, `[1]` i32 accept budget.
    acc: DeviceBuffer,
    budget: DeviceBuffer,
    /// `[MAX_VERIFY_B + 1]` i32: argmax rows, then the accepted length (accept graph).
    out: DeviceBuffer,
    eos: DeviceBuffer,
    /// `[MAX_VERIFY_B, vocab]` f32 verify logits, `[vocab]` f32 committed row.
    work: DeviceBuffer,
    committed: DeviceBuffer,
}

#[derive(Clone, PartialEq)]
struct TapCfg {
    ptr: u64,
    layers: Vec<usize>,
    mode: Qwen4TapMode,
}

/// Everything a captured sequence reads. Immutable while graphs exist.
struct Net {
    k: Qwen4Kernels,
    stream: CudaStream,
    w: Qwen4Weights,
    d: Dims,
    layers: Vec<LayerRt>,
    s: Scratch,
    io: Io,
    taps: TapCfg,
    _scratch: Vec<DeviceBuffer>,
}

pub struct CudaQwen4Backend {
    // Destroy executable graphs before releasing their modules and buffers.
    graphs: HashMap<(Seq, usize), CudaGraphExec>,
    full: Option<DeviceBuffer>,
    host_taps: Option<DeviceBuffer>,
    fk: Option<Fp8DenseKernels>,
    ik: InklingKernels,
    net: Net,
    graphs_on: bool,
    pos: usize,
    max_seq_len: usize,
    last_verify: usize,
    ctx: CudaContext,
}

impl Drop for CudaQwen4Backend {
    fn drop(&mut self) {
        let _ = self.ctx.set_current();
        let _ = self.net.stream.synchronize();
        self.graphs.clear();
    }
}

impl CudaQwen4Backend {
    /// Streams the checkpoint (`fp8_dense`: rowwise-E4M3 dense matrices) and allocates the
    /// sequence state for `max_seq_len` tokens.
    pub fn load(
        dir: &Path,
        ctx: CudaContext,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(e)?;
        let c = Qwen4Config::from_dir(dir)?;
        check_config(&c, dir)?;
        let w = Qwen4Weights::from_dir(dir, &ctx, guard, fp8_dense)?;
        Self::from_weights(w, ctx, max_seq_len, experts, guard)
    }

    pub fn from_weights(
        w: Qwen4Weights,
        ctx: CudaContext,
        max_seq_len: usize,
        experts: ExpertMode,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(e)?;
        let c = w.config.clone();
        if max_seq_len == 0 || max_seq_len > c.max_position_embeddings {
            return Err(format!("Qwen4 max_seq_len {max_seq_len} out of range"));
        }
        let k = Qwen4Kernels::load().map_err(e)?;
        let stream = CudaStream::new().map_err(e)?;
        let ik = InklingKernels::load().map_err(e)?;
        let fk = if w.fp8_dense {
            Some(Fp8DenseKernels::load().map_err(e)?)
        } else {
            None
        };
        let budget_blocks = c.indexer_budget / c.indexer_compress_ratio;
        let max_sel = 4 * budget_blocks + 3;
        let max_blocks = max_seq_len.div_ceil(IDX_RATIO) + 4;
        let d = Dims {
            vocab: c.vocab_size,
            topk: c.num_experts_per_tok,
            experts: c.num_experts,
            inter: c.moe_intermediate_size,
            sh_inter: c.shared_expert_intermediate_size,
            eps: c.rms_norm_eps,
            theta: c.rope_theta as f32,
            budget_blocks,
            max_blocks,
            max_sel,
            ple_eos: c.ple_eos_token_id,
            n_eos: c.eos_token_ids.len(),
            mode: match experts {
                ExpertMode::W4A16 => MoeMode::W4A16,
                ExpertMode::W4A4 => MoeMode::W4A4,
            },
        };
        // Budget the state + scratch before allocating it.
        let r = PREFILL_ROWS;
        let qsa_layers = w
            .layers
            .iter()
            .filter(|l| matches!(l.stage, Qwen4StageWeights::FullQsa { .. }))
            .count();
        let state_bytes = qsa_layers * (2 * max_seq_len * KV_W * 2 + max_blocks * IDX_HEAD_DIM * 2)
            + (w.layers.len() - qsa_layers)
                * (DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 4 + 3 * DN_CONV_DIM * 2)
            + r * (RESID * 2 * 8 + c.num_experts_per_tok * (HIDDEN + c.moe_intermediate_size) * 2)
            + QSA_ROWS * (max_blocks * 4 + max_sel.div_ceil(64) * QSA_HEADS * QSA_HEAD_DIM * 4)
            + (MAX_VERIFY_B + 1) * c.vocab_size * 4;
        guard
            .check_headroom(state_bytes as u64)
            .map_err(|err| format!("Qwen4 CUDA state budget: {err}"))?;
        let mut keep = Vec::new();
        let mut a = Alloc {
            stream: &stream,
            bytes: 0,
        };
        let mut sbuf = |a: &mut Alloc<'_>, bytes: usize| -> Result<u64, String> {
            let b = a.buf(bytes)?;
            let ptr = p(&b);
            keep.push(b);
            Ok(ptr)
        };
        let splits = Qwen4Kernels::qsa_splits(max_sel);
        let (e_n, topk, it) = (d.experts, d.topk, d.inter);
        let routing = MoeRouting {
            topk_ids: sbuf(&mut a, r * topk * 4)?,
            topk_w: sbuf(&mut a, r * topk * 2)?,
            expert_start: sbuf(&mut a, (e_n + 1) * 4)?,
            pair_list: sbuf(&mut a, r * topk * 4)?,
            active: sbuf(&mut a, e_n * 4)?,
            n_active: sbuf(&mut a, 4)?,
            logits: sbuf(&mut a, r * e_n * 2)?,
        };
        let moe = MoeScratch {
            h: sbuf(&mut a, r * topk.max(2) * it.max(d.sh_inter) * 2)?,
            y: sbuf(&mut a, r * topk * HIDDEN * 2)?,
            sh_h: sbuf(&mut a, r * d.sh_inter * 2)?,
            sh_y: sbuf(&mut a, r * HIDDEN * 2)?,
            sh_gate: sbuf(&mut a, r * 2)?,
        };
        let s = Scratch {
            x: sbuf(&mut a, r * RESID * 2)?,
            normed: sbuf(&mut a, r * RESID * 2)?,
            mixed: sbuf(&mut a, r * HIDDEN * 2)?,
            hc_t: sbuf(&mut a, r * HC_LOWRANK * 2)?,
            block_out: sbuf(&mut a, r * HIDDEN * 2)?,
            dn_pre: sbuf(&mut a, r * DN_CONV_DIM * 2)?,
            dn_post: sbuf(&mut a, r * DN_CONV_DIM * 2)?,
            dn_z: sbuf(&mut a, r * DN_O * 2)?,
            dn_a: sbuf(&mut a, r * DN_V_HEADS * 2)?,
            dn_b: sbuf(&mut a, r * DN_V_HEADS * 2)?,
            dn_o: sbuf(&mut a, r * DN_O * 2)?,
            dn_y: sbuf(&mut a, r * DN_O * 2)?,
            qg: sbuf(&mut a, r * QG_W * 2)?,
            kp: sbuf(&mut a, r * KV_W * 2)?,
            vp: sbuf(&mut a, r * KV_W * 2)?,
            iqk: sbuf(&mut a, r * IQK_W * 2)?,
            attn: sbuf(&mut a, r * ATTN_OUT * 2)?,
            q_out: sbuf(&mut a, QSA_ROWS * ATTN_OUT * 2)?,
            iq: sbuf(&mut a, QSA_ROWS * IDX_HEADS * IDX_HEAD_DIM * 2)?,
            scores: sbuf(&mut a, QSA_ROWS * max_blocks * 4)?,
            sel_idx: sbuf(&mut a, QSA_ROWS * max_sel * 4)?,
            sel_cnt: sbuf(&mut a, QSA_ROWS * 4)?,
            o_part: sbuf(&mut a, QSA_ROWS * QSA_HEADS * splits * QSA_HEAD_DIM * 4)?,
            ml: sbuf(&mut a, QSA_ROWS * QSA_HEADS * splits * 2 * 4)?,
            tail_s: sbuf(&mut a, (QSA_ROWS + IDX_RATIO) * IDX_HEAD_DIM * 2)?,
            ple_emb: sbuf(&mut a, r * c.ple_embed_dim * 2)?,
            ple_kp: sbuf(&mut a, r * RESID * 2)?,
            ple_kn: sbuf(&mut a, r * RESID * 2)?,
            ple_qn: sbuf(&mut a, r * RESID * 2)?,
            ple_v: sbuf(&mut a, r * HIDDEN * 2)?,
            ple_nrows: sbuf(&mut a, r * RESID * 2)?,
            ple_gate: sbuf(&mut a, r * HC * 4)?,
            routing,
            moe,
            moe_out: sbuf(&mut a, r * HIDDEN * 2)?,
        };
        let ple_layers = c.ple_layers_zero_based();
        let mut layers = Vec::with_capacity(w.layers.len());
        for (i, lw) in w.layers.iter().enumerate() {
            let mut rt = LayerRt::default();
            match lw.stage {
                Qwen4StageWeights::Linear { .. } => {
                    rt.dn = Some(DnRt {
                        conv: a.buf(3 * DN_CONV_DIM * 2)?,
                        ssm: a.buf(DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 4)?,
                        pre: a.buf(MAX_VERIFY_B * DN_CONV_DIM * 2)?,
                        post: a.buf(MAX_VERIFY_B * DN_CONV_DIM * 2)?,
                        a: a.buf(MAX_VERIFY_B * DN_V_HEADS * 2)?,
                        b: a.buf(MAX_VERIFY_B * DN_V_HEADS * 2)?,
                    })
                }
                Qwen4StageWeights::FullQsa { .. } => {
                    rt.qsa = Some(QsaRt {
                        k: a.buf(max_seq_len * KV_W * 2)?,
                        v: a.buf(max_seq_len * KV_W * 2)?,
                        block_keys: a.buf(max_blocks * IDX_HEAD_DIM * 2)?,
                        tail: a.buf(16 * IDX_HEAD_DIM * 2)?,
                    })
                }
            }
            if lw.ple.is_some() != ple_layers.contains(&i) {
                return Err(format!("Qwen4 PLE weights / config disagree on layer {i}"));
            }
            if lw.ple.is_some() {
                rt.ple = Some(PleRt {
                    hist: a.buf(8)?,
                    conv: a.buf(PLE_CONV_STATE * RESID * 2)?,
                    nrows: a.buf(MAX_VERIFY_B * RESID * 2)?,
                });
            }
            layers.push(rt);
        }
        let eos: Vec<i32> = c.eos_token_ids.iter().map(|&t| t as i32).collect();
        let mut io = Io {
            tokens: a.buf(MAX_PREFILL_B * 4)?,
            pos: a.buf(4)?,
            acc: a.buf(4)?,
            budget: a.buf(4)?,
            out: a.buf((MAX_VERIFY_B + 1) * 4)?,
            eos: a.buf(eos.len() * 4)?,
            work: a.buf(MAX_VERIFY_B * c.vocab_size * 4)?,
            committed: a.buf(c.vocab_size * 4)?,
        };
        io.eos.copy_from_host(bytes_of(&eos), &stream).map_err(e)?;
        stream.synchronize().map_err(e)?;
        let mut backend = Self {
            net: Net {
                k,
                stream,
                w,
                d,
                layers,
                s,
                io,
                taps: TapCfg {
                    ptr: 0,
                    layers: Vec::new(),
                    mode: Qwen4TapMode::default(),
                },
                _scratch: keep,
            },
            ik,
            fk,
            graphs: HashMap::new(),
            graphs_on: std::env::var("BARE_QWEN4_GRAPHS").map_or(true, |v| v != "0"),
            pos: 0,
            max_seq_len,
            last_verify: 0,
            full: None,
            host_taps: None,
            ctx,
        };
        backend.reset()?;
        Ok(backend)
    }

    pub fn weights(&self) -> &Qwen4Weights {
        &self.net.w
    }

    pub fn moe_mode(&self) -> MoeMode {
        self.net.d.mode
    }

    fn set_taps(&mut self, ptr: u64, layers: &[usize], mode: Qwen4TapMode) {
        let cfg = TapCfg {
            ptr,
            layers: layers.to_vec(),
            mode,
        };
        if cfg != self.net.taps {
            self.graphs.clear();
            self.net.taps = cfg;
        }
    }

    fn launch(&mut self, seq: Seq, m: usize) -> Result<(), String> {
        if !self.graphs_on {
            return self.net.seq(seq, m).map_err(e);
        }
        if !self.graphs.contains_key(&(seq, m)) {
            let net = &self.net;
            let graph = CudaGraphExec::capture(&net.stream, || net.seq(seq, m)).map_err(e)?;
            self.graphs.insert((seq, m), graph);
        }
        self.graphs[&(seq, m)].launch(&self.net.stream).map_err(e)
    }

    fn upload_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.net
            .io
            .tokens
            .copy_from_host(bytes_of(&ids), &self.net.stream)
            .map_err(e)
    }

    fn upload_i32(
        &mut self,
        which: fn(&mut Io) -> &mut DeviceBuffer,
        v: i32,
    ) -> Result<(), String> {
        let stream = &self.net.stream;
        which(&mut self.net.io)
            .copy_from_host(&v.to_le_bytes(), stream)
            .map_err(e)
    }

    fn download_out(&self, n: usize) -> Result<Vec<i32>, String> {
        let mut raw = vec![0u8; n * 4];
        self.net
            .io
            .out
            .copy_to_host(&mut raw, &self.net.stream)
            .map_err(e)?;
        self.net.stream.synchronize().map_err(e)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect())
    }

    /// Largest QSA attention span of positions `base..base + m` (host-side bookkeeping).
    fn attended(&self, base: usize, m: usize) -> usize {
        if m == 0 {
            return 0;
        }
        let p = base + m - 1;
        let complete = (p + 1) / IDX_RATIO;
        complete.min(self.net.d.budget_blocks) * IDX_RATIO + (p + 1) - complete * IDX_RATIO
    }

    fn prefill(&mut self, tokens: &[u32], full_logits: bool) -> Result<Qwen4DeviceStep, String> {
        let n = tokens.len();
        let vocab = self.net.d.vocab;
        self.upload_tokens(tokens)?;
        if full_logits
            && self
                .full
                .as_ref()
                .is_none_or(|b| b.len_bytes() < n * vocab * 4)
        {
            self.full = Some(DeviceBuffer::alloc(n * vocab * 4).map_err(e)?);
        }
        let full = if full_logits {
            self.full.as_ref().map(p)
        } else {
            None
        };
        for r0 in (0..n).step_by(PREFILL_ROWS) {
            let m = (n - r0).min(PREFILL_ROWS);
            let last = r0 + m == n;
            let (logits, logit_from) = match full {
                Some(f) => (f + (r0 * vocab * 4) as u64, 0),
                None if last => (p(&self.net.io.committed), m - 1),
                None => (0, m),
            };
            let st = Step {
                m,
                pos: Pos::Host((self.pos + r0) as i32),
                phase: Phase::Prefill,
                row0: r0,
                logits,
                logit_from,
                argmax_all: false,
            };
            self.net.forward(&st).map_err(e)?;
        }
        let net = &self.net;
        if let Some(f) = full {
            net.k
                .commit_finalize(
                    &net.stream,
                    f,
                    vocab,
                    p(&net.io.committed),
                    vocab,
                    Rows::Host(n as i32),
                    0,
                )
                .map_err(e)?;
        }
        let attended = self.attended(self.pos, n);
        self.pos += n;
        self.upload_i32(|io| &mut io.pos, self.pos as i32)?;
        let argmax = self.download_out(1)?;
        Ok(Qwen4DeviceStep {
            argmax: vec![argmax[0] as u32],
            logits: full.unwrap_or(p(&self.net.io.committed)),
            logit_rows: if full.is_some() { n } else { 1 },
            accepted: None,
            qsa_max_attended: attended,
        })
    }
}

fn check_config(c: &Qwen4Config, dir: &Path) -> Result<(), String> {
    let rot = (c.head_dim as f32 * c.partial_rotary_factor) as usize;
    let ok = c.hidden_size == HIDDEN
        && c.hc_count == HC
        && c.hc_lowrank == HC_LOWRANK
        && c.linear_num_key_heads == DN_QK_HEADS
        && c.linear_num_value_heads == DN_V_HEADS
        && c.linear_key_head_dim == DN_HEAD_DIM
        && c.linear_value_head_dim == DN_HEAD_DIM
        && c.linear_conv_kernel_dim == 4
        && c.num_attention_heads == QSA_HEADS
        && c.num_key_value_heads == QSA_KV_HEADS
        && c.head_dim == QSA_HEAD_DIM
        && rot == QSA_ROT_DIM
        && c.indexer_n_heads == IDX_HEADS
        && c.indexer_head_dim == IDX_HEAD_DIM
        && c.indexer_compress_ratio == IDX_RATIO
        && c.indexer_budget.is_multiple_of(IDX_RATIO)
        && c.ple_embed_dim == HIDDEN
        && c.ngram_size == 3
        && c.ple_conv_kernel_size == 4
        && (1..=8).contains(&c.num_experts_per_tok)
        && c.num_experts <= 512
        && c.shared_expert_intermediate_size.is_multiple_of(8);
    if !ok {
        return Err("Qwen4 config does not match the sm_121a kernel geometry".into());
    }
    let text = std::fs::read(dir.join("config.json")).map_err(|err| err.to_string())?;
    let json: serde_json::Value = serde_json::from_slice(&text).map_err(|err| err.to_string())?;
    if !json["text_config"]["norm_topk_prob"]
        .as_bool()
        .unwrap_or(true)
    {
        return Err("Qwen4 CUDA router requires norm_topk_prob = true".into());
    }
    Ok(())
}

impl Net {
    fn ntaps(&self) -> usize {
        self.taps.layers.len()
    }

    fn tap(
        &self,
        st: &Step,
        layer: usize,
        src: u64,
        lds: usize,
        mean4: bool,
    ) -> Result<(), CudaError> {
        if self.taps.ptr == 0 {
            return Ok(());
        }
        let ld = self.ntaps() * HIDDEN;
        for (slot, _) in self
            .taps
            .layers
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == layer)
        {
            let dst = self.taps.ptr + ((st.row0 * ld + slot * HIDDEN) * 2) as u64;
            self.k
                .tap_rows(&self.stream, src, lds, dst, ld, st.m, HIDDEN, mean4)?;
        }
        Ok(())
    }

    fn mix(&self, hc: &Qwen4HcWeights, m: usize) -> Result<(), CudaError> {
        let (k, s, sc) = (&self.k, &self.stream, &self.s);
        let wl = hc.hc_norm_bf16.len_bytes() / 2;
        k.rmsnorm_1pw_grouped(
            s,
            sc.x,
            RESID,
            p(&hc.hc_norm_bf16),
            wl,
            sc.normed,
            RESID,
            m,
            RESID,
            HIDDEN,
            self.d.eps,
        )?;
        k.hc_mix(
            s,
            sc.normed,
            p(&hc.mix_down_bf16),
            p(&hc.mix_up_bf16),
            sc.hc_t,
            sc.mixed,
            m,
        )
    }

    fn combine(&self, hc: &Qwen4HcWeights, out: u64, m: usize) -> Result<(), CudaError> {
        let inject = hc.block_inject_bf16.as_ref().map_or(0, p);
        self.k
            .hc_combine(&self.stream, self.s.x, self.s.normed, out, inject, m)
    }

    /// One forward launch of `st.m` rows.
    fn forward(&self, st: &Step) -> Result<(), CudaError> {
        let (k, s, sc) = (&self.k, &self.stream, &self.s);
        let ids = p(&self.io.tokens) + (st.row0 * 4) as u64;
        k.embed_repeat4(s, ids, p(&self.w.embed_tokens_bf16), sc.x, st.m, HIDDEN)?;
        let n_layers = self.w.layers.len();
        for l in 0..n_layers {
            let lw = &self.w.layers[l];
            let rt = &self.layers[l];
            if let (Some(pw), Some(pr)) = (&lw.ple, &rt.ple) {
                self.ple(pw, pr, st, ids)?;
            }
            self.mix(&lw.attn_hc, st.m)?;
            match self.taps.mode {
                Qwen4TapMode::AttnHcMixInput => self.tap(st, l, sc.mixed, HIDDEN, false)?,
                Qwen4TapMode::AttnHcMixNext if l > 0 => {
                    self.tap(st, l - 1, sc.mixed, HIDDEN, false)?
                }
                _ => {}
            }
            match &lw.stage {
                Qwen4StageWeights::Linear { .. } => {
                    self.deltanet(&lw.stage, rt.dn.as_ref().expect("DeltaNet state"), st)?
                }
                Qwen4StageWeights::FullQsa { .. } => {
                    self.qsa(&lw.stage, rt.qsa.as_ref().expect("QSA state"), st)?
                }
            }
            self.combine(&lw.attn_hc, sc.block_out, st.m)?;
            self.mix(&lw.mlp_hc, st.m)?;
            self.moe(&lw.moe, st.m)?;
            self.combine(&lw.mlp_hc, sc.moe_out, st.m)?;
            match self.taps.mode {
                Qwen4TapMode::Stream0 => self.tap(st, l, sc.x, RESID, false)?,
                Qwen4TapMode::StreamMean => self.tap(st, l, sc.x, RESID, true)?,
                _ => {}
            }
        }
        self.mix(&self.w.final_hc, st.m)?;
        if self.taps.mode == Qwen4TapMode::AttnHcMixNext {
            self.tap(st, n_layers - 1, sc.mixed, HIDDEN, false)?;
        }
        let rows = st.m - st.logit_from;
        if rows > 0 && st.logits != 0 {
            let v = self.d.vocab;
            let x = sc.mixed + (st.logit_from * HIDDEN * 2) as u64;
            k.dense_linear(
                s,
                x,
                HIDDEN,
                dense(&self.w.lm_head),
                st.logits,
                v,
                rows,
                v,
                HIDDEN,
                true,
            )?;
            let out = p(&self.io.out);
            if st.argmax_all {
                k.argmax_rows(s, st.logits, v, v, rows, out)?;
            } else {
                k.argmax_rows(s, st.logits + ((rows - 1) * v * 4) as u64, v, v, 1, out)?;
            }
        }
        Ok(())
    }

    fn ple(&self, pw: &Qwen4PleWeights, pr: &PleRt, st: &Step, ids: u64) -> Result<(), CudaError> {
        let (k, s, sc, m, eps) = (&self.k, &self.stream, &self.s, st.m, self.d.eps);
        let table = PleTable {
            shard_ptrs: p(&pw.d_shard_ptrs),
            shard_rows: pw.shard_rows as i64,
            weight_scale: pw.weight_scale,
            multipliers: p(&pw.layer_multipliers_i64),
            vocab_sizes: p(&pw.heads_vocab_sizes_i64),
            offsets: p(&pw.heads_offsets_i64),
            eos: self.d.ple_eos as i32,
        };
        let verify = st.phase == Phase::Verify;
        k.ple_hash_gather(s, &table, p(&pr.hist), ids, m, 0, sc.ple_emb, !verify)?;
        k.dense_linear(
            s,
            sc.ple_emb,
            HIDDEN,
            dense(&pw.key_proj),
            sc.ple_kp,
            RESID,
            m,
            RESID,
            HIDDEN,
            false,
        )?;
        let wl = |b: &DeviceBuffer| b.len_bytes() / 2;
        k.rmsnorm_1pw_grouped(
            s,
            sc.ple_kp,
            RESID,
            p(&pw.norm_key_bf16),
            wl(&pw.norm_key_bf16),
            sc.ple_kn,
            RESID,
            m,
            RESID,
            HIDDEN,
            eps,
        )?;
        k.dense_linear(
            s,
            sc.ple_emb,
            HIDDEN,
            dense(&pw.value_proj),
            sc.ple_v,
            HIDDEN,
            m,
            HIDDEN,
            HIDDEN,
            false,
        )?;
        k.rmsnorm_1pw_grouped(
            s,
            sc.x,
            RESID,
            p(&pw.norm_query_bf16),
            wl(&pw.norm_query_bf16),
            sc.ple_qn,
            RESID,
            m,
            RESID,
            HIDDEN,
            eps,
        )?;
        let (nrows, commit) = if verify {
            (p(&pr.nrows), None)
        } else {
            (sc.ple_nrows, Some(Rows::Host(m as i32)))
        };
        k.ple_gate_conv_add(
            s,
            sc.ple_qn,
            sc.ple_kn,
            sc.ple_v,
            p(&pw.norm_conv_bf16),
            p(&pw.conv1d_bf16),
            p(&pr.conv),
            nrows,
            sc.ple_gate,
            sc.x,
            0,
            m,
            eps,
            commit,
        )
    }

    fn dn_in(&self, stage: &Qwen4StageWeights, post: u64, a: u64, b: u64) -> DeltaNetIn {
        let Qwen4StageWeights::Linear {
            a_log_bf16,
            dt_bias_bf16,
            ..
        } = stage
        else {
            unreachable!("DeltaNet stage")
        };
        DeltaNetIn {
            qkv: post,
            ld_qkv: DN_CONV_DIM as i32,
            a,
            b,
            ld_ab: DN_V_HEADS as i32,
            a_log: p(a_log_bf16),
            dt_bias: p(dt_bias_bf16),
        }
    }

    fn deltanet(&self, stage: &Qwen4StageWeights, dn: &DnRt, st: &Step) -> Result<(), CudaError> {
        let Qwen4StageWeights::Linear {
            in_proj_qkv,
            in_proj_z,
            in_proj_a_bf16,
            in_proj_b_bf16,
            conv1d_bf16,
            norm_bf16,
            out_proj,
            ..
        } = stage
        else {
            unreachable!("DeltaNet stage")
        };
        let (k, s, sc, m) = (&self.k, &self.stream, &self.s, st.m);
        let verify = st.phase == Phase::Verify;
        let (pre, post, a, b) = if verify {
            (p(&dn.pre), p(&dn.post), p(&dn.a), p(&dn.b))
        } else {
            (sc.dn_pre, sc.dn_post, sc.dn_a, sc.dn_b)
        };
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            dense(in_proj_qkv),
            pre,
            DN_CONV_DIM,
            m,
            DN_CONV_DIM,
            HIDDEN,
            false,
        )?;
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            dense(in_proj_z),
            sc.dn_z,
            DN_O,
            m,
            DN_O,
            HIDDEN,
            false,
        )?;
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            Dense::bf16(p(in_proj_a_bf16)),
            a,
            DN_V_HEADS,
            m,
            DN_V_HEADS,
            HIDDEN,
            false,
        )?;
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            Dense::bf16(p(in_proj_b_bf16)),
            b,
            DN_V_HEADS,
            m,
            DN_V_HEADS,
            HIDDEN,
            false,
        )?;
        let commit = (!verify).then_some(Rows::Host(m as i32));
        k.deltanet_conv_silu(s, pre, post, p(&dn.conv), p(conv1d_bf16), m, commit)?;
        let inp = self.dn_in(stage, post, a, b);
        match st.phase {
            Phase::Prefill => k.deltanet_prefill_chunk64(s, &inp, p(&dn.ssm), sc.dn_o, m)?,
            Phase::Decode => k.deltanet_step_in_place(s, &inp, p(&dn.ssm), sc.dn_o)?,
            Phase::Verify => k.deltanet_verify_m8(s, &inp, p(&dn.ssm), sc.dn_o, m)?,
        }
        k.rmsnorm_gated_sigmoid(s, sc.dn_o, sc.dn_z, p(norm_bf16), sc.dn_y, m, self.d.eps)?;
        k.dense_linear(
            s,
            sc.dn_y,
            DN_O,
            dense(out_proj),
            sc.block_out,
            HIDDEN,
            m,
            HIDDEN,
            DN_O,
            false,
        )
    }

    fn qsa(&self, stage: &Qwen4StageWeights, q: &QsaRt, st: &Step) -> Result<(), CudaError> {
        let Qwen4StageWeights::FullQsa {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm_bf16,
            k_norm_bf16,
            index_qk_proj_bf16,
            index_q_norm_bf16,
            index_k_norm_bf16,
        } = stage
        else {
            unreachable!("QSA stage")
        };
        let (k, s, sc, m, d) = (&self.k, &self.stream, &self.s, st.m, &self.d);
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            dense(q_proj),
            sc.qg,
            QG_W,
            m,
            QG_W,
            HIDDEN,
            false,
        )?;
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            dense(k_proj),
            sc.kp,
            KV_W,
            m,
            KV_W,
            HIDDEN,
            false,
        )?;
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            dense(v_proj),
            sc.vp,
            KV_W,
            m,
            KV_W,
            HIDDEN,
            false,
        )?;
        k.dense_linear(
            s,
            sc.mixed,
            HIDDEN,
            Dense::bf16(p(index_qk_proj_bf16)),
            sc.iqk,
            IQK_W,
            m,
            IQK_W,
            HIDDEN,
            false,
        )?;
        let cache = QsaCache {
            k: p(&q.k),
            v: p(&q.v),
            block_table: 0,
            page_size: 0,
        };
        let sel = QsaSelection {
            idx: sc.sel_idx,
            count: sc.sel_cnt,
            max_sel: d.max_sel as i32,
        };
        let off = |ptr: u64, r: usize, width: usize| ptr + (r * width * 2) as u64;
        for q0 in (0..m).step_by(QSA_ROWS) {
            let mm = (m - q0).min(QSA_ROWS);
            let pos = match st.pos {
                Pos::Host(base) => Pos::Host(base + q0 as i32),
                device => device,
            };
            k.qsa_qkv_prep(
                s,
                off(sc.qg, q0, QG_W),
                off(sc.kp, q0, KV_W),
                off(sc.vp, q0, KV_W),
                p(q_norm_bf16),
                p(k_norm_bf16),
                sc.q_out,
                &cache,
                mm,
                pos,
                d.theta,
                d.eps,
            )?;
            let raw_tail = if st.phase == Phase::Prefill {
                k.qsa_tail_commit(s, p(&q.tail), sc.tail_s, pos, Rows::Host(0))?;
                sc.tail_s
            } else {
                p(&q.tail)
            };
            let idx = QsaIndexer {
                q_ln: p(index_q_norm_bf16),
                k_ln: p(index_k_norm_bf16),
                block_keys: p(&q.block_keys),
                raw_tail,
                scores: sc.scores,
                max_blocks: d.max_blocks as i32,
                budget_blocks: d.budget_blocks as i32,
            };
            k.qsa_indexer_and_select(
                s,
                off(sc.iqk, q0, IQK_W),
                sc.iq,
                &idx,
                &sel,
                mm,
                pos,
                d.theta,
                d.eps,
            )?;
            k.qsa_sparse_attn_gated(
                s,
                sc.q_out,
                off(sc.qg, q0, QG_W),
                &cache,
                &sel,
                sc.o_part,
                sc.ml,
                off(sc.attn, q0, ATTN_OUT),
                mm,
            )?;
            match st.phase {
                Phase::Prefill => {
                    k.qsa_tail_commit(s, sc.tail_s, p(&q.tail), pos, Rows::Host(mm as i32))?
                }
                Phase::Decode => {
                    k.qsa_tail_commit(s, p(&q.tail), p(&q.tail), pos, Rows::Host(mm as i32))?
                }
                Phase::Verify => {}
            }
        }
        k.dense_linear(
            s,
            sc.attn,
            ATTN_OUT,
            dense(o_proj),
            sc.block_out,
            HIDDEN,
            m,
            HIDDEN,
            ATTN_OUT,
            false,
        )
    }

    fn moe(&self, mw: &Qwen4MoeWeights, m: usize) -> Result<(), CudaError> {
        let d = &self.d;
        let experts = NvFp4Experts {
            w13_packed: p(&mw.w13_packed),
            w13_scale: p(&mw.w13_scale),
            w13_scale2: p(&mw.w13_scale2),
            w13_input_scale: p(&mw.w13_input_scale),
            w2_packed: p(&mw.w2_packed),
            w2_scale: p(&mw.w2_scale),
            w2_scale2: p(&mw.w2_scale2),
            w2_input_scale: p(&mw.w2_input_scale),
            n_experts: d.experts as i32,
            hidden: HIDDEN as i32,
            inter: d.inter as i32,
        };
        let shared = SharedExpert {
            gate: mw.shared_gate.weight_ptr(),
            up: mw.shared_up.weight_ptr(),
            down: mw.shared_down.weight_ptr(),
            gate_logit: p(&mw.shared_expert_gate_bf16),
            inter: d.sh_inter as i32,
            gate_scale: mw.shared_gate.scale_ptr().unwrap_or(0),
            up_scale: mw.shared_up.scale_ptr().unwrap_or(0),
            down_scale: mw.shared_down.scale_ptr().unwrap_or(0),
        };
        let sc = &self.s;
        self.k.moe_forward(
            &self.stream,
            d.mode,
            sc.mixed,
            p(&mw.router_gate_bf16),
            &experts,
            &shared,
            &sc.routing,
            &sc.moe,
            sc.moe_out,
            m,
            d.topk,
        )
    }

    /// Replays the stateful part of the last `m`-row verify for `acc` accepted rows, copies
    /// the committed logits row and advances the device position.
    fn commit(&self, m: usize, acc: Rows) -> Result<(), CudaError> {
        let (k, s) = (&self.k, &self.stream);
        let pos = Pos::Device(p(&self.io.pos));
        for (lw, rt) in self.w.layers.iter().zip(&self.layers) {
            if let Some(pr) = &rt.ple {
                k.ple_commit_state(
                    s,
                    p(&pr.hist),
                    p(&pr.conv),
                    p(&self.io.tokens),
                    p(&pr.nrows),
                    acc,
                )?;
            }
            if let Some(dn) = &rt.dn {
                k.deltanet_conv_commit(s, p(&dn.conv), p(&dn.pre), acc)?;
                let inp = self.dn_in(&lw.stage, p(&dn.post), p(&dn.a), p(&dn.b));
                k.deltanet_commit_m8(s, &inp, p(&dn.ssm), m, acc)?;
            }
            if let Some(q) = &rt.qsa {
                k.qsa_tail_commit(s, p(&q.tail), p(&q.tail), pos, acc)?;
            }
        }
        let v = self.d.vocab;
        k.commit_finalize(
            s,
            p(&self.io.work),
            v,
            p(&self.io.committed),
            v,
            acc,
            p(&self.io.pos),
        )
    }

    /// The launch sequence of one graph.
    fn seq(&self, seq: Seq, m: usize) -> Result<(), CudaError> {
        let pos = Pos::Device(p(&self.io.pos));
        let verify = Step {
            m,
            pos,
            phase: Phase::Verify,
            row0: 0,
            logits: p(&self.io.work),
            logit_from: 0,
            argmax_all: true,
        };
        match seq {
            Seq::Decode => {
                let st = Step {
                    m: 1,
                    pos,
                    phase: Phase::Decode,
                    row0: 0,
                    logits: p(&self.io.committed),
                    logit_from: 0,
                    argmax_all: true,
                };
                self.forward(&st)?;
                self.k
                    .commit_finalize(&self.stream, 0, 0, 0, 0, Rows::Host(1), p(&self.io.pos))
            }
            Seq::Verify => self.forward(&verify),
            Seq::Commit => self.commit(m, Rows::Device(p(&self.io.acc))),
            Seq::Accept => {
                self.forward(&verify)?;
                let acc = p(&self.io.out) + (MAX_VERIFY_B * 4) as u64;
                self.k.accept_greedy(
                    &self.stream,
                    p(&self.io.out),
                    p(&self.io.tokens),
                    m,
                    p(&self.io.eos),
                    self.d.n_eos,
                    p(&self.io.budget),
                    acc,
                )?;
                self.commit(m, Rows::Device(acc))
            }
        }
    }
}

impl Qwen4Backend for CudaQwen4Backend {
    fn ctx(&self) -> &CudaContext {
        &self.ctx
    }
    fn stream(&self) -> &CudaStream {
        &self.net.stream
    }
    fn common_kernels(&self) -> &InklingKernels {
        &self.ik
    }
    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        self.fk.as_ref()
    }
    fn embed_ptr(&self) -> u64 {
        p(&self.net.w.embed_tokens_bf16)
    }
    /// BF16 `lm_head`; under `--fp8-dense` this is the E4M3 matrix and callers must use
    /// [`Self::fp8_unembed`] (the drafter does whenever FP8 kernels are present).
    fn unembed_ptr(&self) -> u64 {
        self.net.w.lm_head.weight_ptr()
    }
    fn fp8_unembed(&self) -> Option<(u64, u64)> {
        let head = &self.net.w.lm_head;
        head.scale_ptr().map(|s| (head.weight_ptr(), s))
    }

    fn reset(&mut self) -> Result<(), String> {
        let stream = &self.net.stream;
        let eos = self.net.d.ple_eos;
        for rt in &mut self.net.layers {
            if let Some(dn) = &mut rt.dn {
                dn.conv.memset_zero(stream).map_err(e)?;
                dn.ssm.memset_zero(stream).map_err(e)?;
            }
            if let Some(q) = &mut rt.qsa {
                q.tail.memset_zero(stream).map_err(e)?;
                q.block_keys.memset_zero(stream).map_err(e)?;
            }
            if let Some(pr) = &mut rt.ple {
                pr.hist
                    .copy_from_host(bytes_of(&[eos, eos]), stream)
                    .map_err(e)?;
                pr.conv.memset_zero(stream).map_err(e)?;
            }
        }
        self.net.io.committed.memset_zero(stream).map_err(e)?;
        self.pos = 0;
        self.last_verify = 0;
        self.upload_i32(|io| &mut io.pos, 0)?;
        self.net.stream.synchronize().map_err(e)
    }

    fn configure_taps(&mut self, ptr: u64, layers: &[usize], mode: Qwen4TapMode) {
        self.set_taps(ptr, layers, mode);
    }

    fn prewarm_verify(&mut self, widths: &[usize]) -> Result<(), String> {
        if !self.graphs_on {
            return Ok(());
        }
        for &m in widths {
            if m == 1 && !self.graphs.contains_key(&(Seq::Decode, 1)) {
                let net = &self.net;
                let graph =
                    CudaGraphExec::capture(&net.stream, || net.seq(Seq::Decode, 1)).map_err(e)?;
                self.graphs.insert((Seq::Decode, 1), graph);
            }
            for seq in [Seq::Verify, Seq::Commit] {
                if !self.graphs.contains_key(&(seq, m)) {
                    let net = &self.net;
                    let graph =
                        CudaGraphExec::capture(&net.stream, || net.seq(seq, m)).map_err(e)?;
                    self.graphs.insert((seq, m), graph);
                }
            }
        }
        Ok(())
    }

    fn prewarm_accept(&mut self, widths: &[(usize, bool)]) -> Result<(), String> {
        if !self.graphs_on {
            return Ok(());
        }
        for &(m, _) in widths {
            if !self.graphs.contains_key(&(Seq::Accept, m)) {
                let net = &self.net;
                let graph =
                    CudaGraphExec::capture(&net.stream, || net.seq(Seq::Accept, m)).map_err(e)?;
                self.graphs.insert((Seq::Accept, m), graph);
            }
        }
        Ok(())
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
        tap_mode: Qwen4TapMode,
        verify: bool,
    ) -> Result<Qwen4Batch, String> {
        let row = tap_layers.len() * HIDDEN * 2;
        if self
            .host_taps
            .as_ref()
            .is_none_or(|b| b.len_bytes() < tokens.len() * row)
        {
            self.host_taps = Some(DeviceBuffer::alloc((tokens.len() * row).max(16)).map_err(e)?);
        }
        let taps = self.host_taps.as_ref().map_or(0, p);
        let kind = if verify {
            Qwen4StepKind::Verify
        } else {
            Qwen4StepKind::Prefill { full_logits: true }
        };
        let step = self.forward_device(tokens, tap_layers, tap_mode, kind, taps)?;
        let mut logits = vec![0u8; step.logit_rows * self.net.d.vocab * 4];
        bare_cuda::copy_from_device_sync(&mut logits, step.logits).map_err(e)?;
        let mut tap_bytes = vec![0u8; tokens.len() * row];
        bare_cuda::copy_from_device_sync(&mut tap_bytes, taps).map_err(e)?;
        Ok(Qwen4Batch {
            logits: logits
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            taps: tap_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect(),
            qsa_max_attended: step.qsa_max_attended,
        })
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        if count > self.last_verify {
            return Err("Qwen4 commit exceeds the verified block".into());
        }
        if count > 0 {
            self.upload_i32(|io| &mut io.acc, count as i32)?;
            self.launch(Seq::Commit, self.last_verify)?;
            self.pos += count;
        }
        self.last_verify = 0;
        Ok(())
    }

    fn device_resident(&self) -> bool {
        true
    }

    fn forward_device(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
        tap_mode: Qwen4TapMode,
        kind: Qwen4StepKind,
        taps: u64,
    ) -> Result<Qwen4DeviceStep, String> {
        let m = tokens.len();
        if m == 0 || m > MAX_PREFILL_B || self.pos + m > self.max_seq_len {
            return Err("empty or over-capacity Qwen4 CUDA forward".into());
        }
        self.ctx.set_current().map_err(e)?;
        self.set_taps(taps, tap_layers, tap_mode);
        self.last_verify = 0;
        let committed = p(&self.net.io.committed);
        match kind {
            Qwen4StepKind::Prefill { full_logits } => self.prefill(tokens, full_logits),
            Qwen4StepKind::Decode => {
                if m != 1 {
                    return Err("Qwen4 decode takes one token".into());
                }
                self.upload_tokens(tokens)?;
                self.launch(Seq::Decode, 1)?;
                let attended = self.attended(self.pos, 1);
                self.pos += 1;
                let out = self.download_out(1)?;
                Ok(Qwen4DeviceStep {
                    argmax: vec![out[0] as u32],
                    logits: committed,
                    logit_rows: 1,
                    accepted: None,
                    qsa_max_attended: attended,
                })
            }
            Qwen4StepKind::Verify => {
                if m > MAX_VERIFY_B {
                    return Err("Qwen4 verify batch must be in 1..=8".into());
                }
                self.upload_tokens(tokens)?;
                self.launch(Seq::Verify, m)?;
                self.last_verify = m;
                let out = self.download_out(m)?;
                Ok(Qwen4DeviceStep {
                    argmax: out.iter().map(|&t| t as u32).collect(),
                    logits: p(&self.net.io.work),
                    logit_rows: m,
                    accepted: None,
                    qsa_max_attended: self.attended(self.pos, m),
                })
            }
            Qwen4StepKind::VerifyAccept { budget } => {
                if m > MAX_VERIFY_B || budget == 0 {
                    return Err("Qwen4 verify batch must be in 1..=8 with a budget".into());
                }
                self.upload_tokens(tokens)?;
                self.upload_i32(|io| &mut io.budget, budget.min(i32::MAX as usize) as i32)?;
                self.launch(Seq::Accept, m)?;
                let out = self.download_out(MAX_VERIFY_B + 1)?;
                let acc = out[MAX_VERIFY_B] as usize;
                if !(1..=m).contains(&acc) {
                    return Err(format!("Qwen4 device acceptance returned {acc} of {m}"));
                }
                let attended = self.attended(self.pos, m);
                self.pos += acc;
                Ok(Qwen4DeviceStep {
                    argmax: out[..acc].iter().map(|&t| t as u32).collect(),
                    logits: committed,
                    logit_rows: 1,
                    accepted: Some(acc),
                    qsa_max_attended: attended,
                })
            }
        }
    }

    fn committed_logits(&self) -> Option<u64> {
        Some(p(&self.net.io.committed))
    }

    fn state_view(&self) -> Option<Qwen4DeviceStateView> {
        let n = &self.net;
        let mut v = Qwen4DeviceStateView {
            pos: self.pos,
            vocab_size: n.d.vocab,
            kv_heads: QSA_KV_HEADS,
            head_dim: QSA_HEAD_DIM,
            indexer_head_dim: IDX_HEAD_DIM,
            indexer_compress_ratio: IDX_RATIO,
            conv_dim: DN_CONV_DIM,
            ssm_heads: DN_V_HEADS,
            ssm_dim: DN_HEAD_DIM,
            logits_ptr: p(&n.io.committed),
            ..Default::default()
        };
        for rt in &n.layers {
            if let Some(dn) = &rt.dn {
                v.linear_conv_bf16.push(p(&dn.conv));
                v.linear_ssm_f32.push(p(&dn.ssm));
            }
            if let Some(q) = &rt.qsa {
                v.qsa_k_bf16.push(p(&q.k));
                v.qsa_v_bf16.push(p(&q.v));
                v.qsa_indexer_block_keys_bf16.push(p(&q.block_keys));
                v.qsa_indexer_raw_tail_bf16.push(p(&q.tail));
            }
            if let Some(pr) = &rt.ple {
                v.ple_token_hist_u32.push(p(&pr.hist));
                v.ple_conv_hist_bf16.push(p(&pr.conv));
            }
        }
        v.num_linear = v.linear_conv_bf16.len();
        v.num_qsa = v.qsa_k_bf16.len();
        v.num_ple = v.ple_token_hist_u32.len();
        Some(v)
    }

    fn restored(&mut self, pos: usize) -> Result<(), String> {
        if pos > self.max_seq_len {
            return Err("restored Qwen4 position exceeds max_seq_len".into());
        }
        self.pos = pos;
        self.last_verify = 0;
        self.upload_i32(|io| &mut io.pos, pos as i32)?;
        self.net.stream.synchronize().map_err(e)
    }

    fn set_cuda_graphs(&mut self, on: bool) {
        self.graphs_on = on;
        if !on {
            self.graphs.clear();
        }
    }

    fn sync(&self) -> Result<(), String> {
        self.net.stream.synchronize().map_err(e)
    }
}
