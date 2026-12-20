//! The assistant shares the target's raw embeddings, LM head and tile workspace.
//! Its non-causal proposal KV is overwritten by causal target features on settle.
use super::*;

pub(super) const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
const MASK: u32 = 201818;
const DC: usize = WINDOW + PREFILL - 1;
const DH: usize = 8 * 128;
const PROJECTIONS: [(usize, usize, usize); 7] = [
    (0, Q, H),
    (1, DH, H),
    (2, DH, H),
    (4, H, Q),
    (5, I, H),
    (6, I, H),
    (7, H, I),
];

struct DraftLayer {
    proj: Vec<Matrix>,
    norms: [u64; 4],
    conv: [(u64, u64); 2],
    k: u64,
    v: u64,
}
pub(super) struct Draft {
    dk: bare_cuda::dflash2_kernels::Dflash2Kernels,
    ik: bare_cuda::kernels::InklingKernels,
    layers: Vec<DraftLayer>,
    fc: Matrix,
    hidden_norm: u64,
    final_norm: u64,
    selector: u64,
    pred: u64,
    succ: u64,
    pub(super) taps: u64,
    temp: [u64; 10],
    pub(super) steps: usize,
    /// Head columns scored by a proposal: the control tokens and the lowest IDs.
    pub(super) columns: usize,
    _arena: UnifiedArena,
}
impl Draft {
    pub(super) fn kv_rings(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.layers.iter().map(|l| (l.k, l.v))
    }
    pub(super) const fn ring_rows() -> usize {
        DC
    }
    pub(super) const fn row_bytes() -> usize {
        DH * 2
    }
    pub(super) fn arena_bytes() -> usize {
        let projections: usize = PROJECTIONS
            .iter()
            .map(|&(_, n, k)| matrix_bytes(n, k))
            .sum();
        let conv = aligned(2 * 2 * H * 2) + aligned(H / 4 * H * 2);
        let layer = projections
            + 2 * conv
            + 2 * aligned(2 * H)
            + 2 * aligned(2 * 128)
            + 2 * aligned(DC * DH * 2);
        let selector = aligned(256 * H * 2) + 2 * aligned(V * 256 * 2);
        let scratch = aligned(TAPS.len() * H * PREFILL * 2) + 10 * aligned(2 * PREFILL * H);
        5 * layer + matrix_bytes(H, TAPS.len() * H) + 2 * aligned(2 * H) + selector + scratch
    }

    pub(super) fn load(dir: &Path, steps: usize, guard: &MemoryGuard) -> Result<Self, String> {
        let cfg = read_json(&dir.join("config.json"))?;
        let d = &cfg["dflash_config"];
        let quant = &cfg["quantization_config"];
        if steps >= B
            || cfg["architectures"] != serde_json::json!(["DFlash2DraftModel"])
            || cfg["hidden_size"] != H
            || cfg["intermediate_size"] != I
            || cfg["vocab_size"] != V
            || cfg["num_hidden_layers"] != 5
            || cfg["num_target_layers"] != L
            || cfg["num_attention_heads"] != 32
            || cfg["num_key_value_heads"] != 8
            || cfg["head_dim"] != 128
            || cfg["is_causal"] != false
            || cfg["sliding_window"] != WINDOW
            || cfg["rope_parameters"]["rope_theta"].as_f64() != Some(500000.)
            || cfg["rms_norm_eps"].as_f64() != Some(1e-5)
            || d["block_size"] != B
            || d["mask_token_id"] != MASK
            || d["target_layer_ids"] != serde_json::json!(TAPS)
            || d["conv_kernel_size"] != 2
            || d["conv_group_size"] != 16
            || d["selector_rank"] != 256
            || d["selector_top_k"] != 16
            || quant["quant_algo"] != "W4A16_NVFP4"
            || quant["group_size"] != 16
        {
            return Err(
                "expected Muse Glimmer 1.5 NVFP4 DFlash-2 assistant and auto or 1..=15 draft steps"
                    .into(),
            );
        }
        let st = ShardedSafetensors::open_dir(dir)?;
        let mut u = Upload {
            st: &st,
            arena: UnifiedArena::allocate_device(Self::arena_bytes(), guard)
                .map_err(|e| e.to_string())?,
            tasks: vec![],
        };
        let mut layers = Vec::new();
        for i in 0..5 {
            let names = PROJECTIONS
                .iter()
                .map(|&(p, n, k)| bind_nvfp4(&st, &format!("layers.{i}.{}", PROJS[p]), n, k))
                .collect::<Result<Vec<_>, _>>()?;
            let mut proj = u.siblings(&names[..3], 1.)?;
            for group in [&names[3..4], &names[4..6], &names[6..]] {
                proj.extend(u.siblings(group, 1.)?);
            }
            let mut t =
                |suffix: &str, shape: &[usize]| u.bf16(&format!("layers.{i}.{suffix}"), shape);
            let norms = [
                t("input_layernorm.weight", &[H])?,
                t("post_attention_layernorm.weight", &[H])?,
                t("self_attn.q_norm.weight", &[128])?,
                t("self_attn.k_norm.weight", &[128])?,
            ];
            let conv = [
                (
                    t("attention_conv.base_kernel", &[2, 2, H])?,
                    t("attention_conv.kernel_projection.weight", &[H / 4, H])?,
                ),
                (
                    t("mlp_conv.base_kernel", &[2, 2, H])?,
                    t("mlp_conv.kernel_projection.weight", &[H / 4, H])?,
                ),
            ];
            layers.push(DraftLayer {
                proj,
                norms,
                conv,
                k: u.alloc(DC * DH * 2)?,
                v: u.alloc(DC * DH * 2)?,
            });
        }
        let fc = u.matrix(&bind_nvfp4(&st, "fc", H, TAPS.len() * H)?, 1.)?;
        let hidden_norm = u.bf16("hidden_norm.weight", &[H])?;
        let final_norm = u.bf16("norm.weight", &[H])?;
        let selector = u.bf16("candidate_selector.hidden_projection.weight", &[256, H])?;
        let pred = u.bf16("candidate_selector.predecessor_codebook", &[V, 256])?;
        let succ = u.bf16("candidate_selector.successor_codebook", &[V, 256])?;
        let taps = u.alloc(TAPS.len() * H * PREFILL * 2)?;
        let mut temp = [0; 10];
        for p in &mut temp {
            *p = u.alloc(2 * PREFILL * H)?;
        }
        run_copy_tasks(&st, &u.tasks)?;
        Ok(Self {
            dk: bare_cuda::dflash2_kernels::Dflash2Kernels::load().map_err(|e| e.to_string())?,
            ik: bare_cuda::kernels::InklingKernels::load().map_err(|e| e.to_string())?,
            layers,
            fc,
            hidden_norm,
            final_norm,
            selector,
            pred,
            succ,
            taps,
            temp,
            steps,
            columns: V,
            _arena: u.arena,
        })
    }

    /// Cache K and V at `pos`, or at the base of the settled tile.
    fn store(
        &self,
        e: &MuseGlimmerEngine,
        l: &DraftLayer,
        k: u64,
        v: u64,
        (base, pos): (u64, usize),
        n: u32,
    ) -> Result<(), CudaError> {
        let (norm, cap) = (l.norms[3], DC as i32);
        e.mg.draft_heads(&e.stream, k, norm, v, l.k, l.v, cap, base, pos as i32, 8, n)
    }
    /// Append target features for `count` tapped rows.
    pub(super) fn context(
        &self,
        e: &MuseGlimmerEngine,
        pos: Option<usize>,
        count: usize,
    ) -> Result<(), CudaError> {
        let s = &e.stream;
        let [x, k, v, ..] = self.temp;
        let n = count as u32;
        let at = pos.map_or((e.step + Step::BASE, 0), |pos| (0, pos));
        e.linear(&self.fc, self.taps, x, n)?;
        self.dk
            .reference_rms(s, n, x, self.hidden_norm, H as i32, 1e-5, x)?;
        for l in &self.layers {
            if prefill::is_wide(n) && e.exec_mode() == ExecMode::Exact {
                // Pack the tapped rows once for both K and V rather than
                // rereading both weight matrices every 16 rows.
                e.wide_linears(x, &[(&l.proj[1], k), (&l.proj[2], v)], n)?;
            } else {
                e.fuse(segments(&l.proj[1..3], &[k, v]), H as i32, x, n)?;
            }
            self.store(e, l, k, v, at, n)?;
        }
        Ok(())
    }
    /// Replace the anchor-only device tile with a proposal.
    pub(super) fn propose(&self, e: &MuseGlimmerEngine) -> Result<(), CudaError> {
        let s = &e.stream;
        let (n, m, h) = (B as u32, B as i32, H as i32);
        let [x, norm, tmp, q, _, _, _, attn, ff, up_out, _, head] = e.scratch;
        let [k, v, conv, delta, hproj, topval, topid, sv, si, _] = self.temp;
        let tile = (e.step, 0);
        e.mg.draft_embed(
            s,
            e.step,
            MASK as i32,
            e.embed.w,
            e.embed.sc,
            e.embed.g,
            x,
            n,
        )?;
        for l in &self.layers {
            for a in 0..2 {
                let (base, proj) = l.conv[a];
                self.dk.reference_rms(s, n, x, l.norms[a], h, 1e-5, norm)?;
                self.ik
                    .linear_bf16_batched(s, norm, proj, m, h, h / 4, delta)?;
                self.dk
                    .dyn_conv(s, conv, norm, base, delta, m, h, h / 16, 16, 0)?;
                if a == 0 {
                    e.fuse(segments(&l.proj[..3], &[q, k, v]), h, conv, n)?;
                    let (norm, cap) = (l.norms[2], DC as i32);
                    e.mg.draft_heads(s, q, norm, 0, 0, 0, cap, e.step, 0, 32, n)?;
                    self.store(e, l, k, v, tile, n)?;
                    e.mg.draft_att(s, q, l.k, l.v, attn, e.step, cap, WINDOW as i32, n)?;
                    e.linear(&l.proj[3], attn, tmp, n)?;
                } else {
                    let (gate, up) = (&l.proj[4], &l.proj[5]);
                    if e.prefill.mode == ExecMode::Fast {
                        e.fuse(segments(&l.proj[4..6], &[ff, up_out]), h, conv, n)?;
                        e.mg.swiglu(s, ff, up_out, n)?;
                    } else {
                        let w = [gate.w, up.w];
                        let sc = [gate.sc, up.sc];
                        e.mg.draft_mlp(s, conv, w, sc, [gate.g, up.g], h, I as i32, ff)?;
                    }
                    e.linear(&l.proj[6], ff, tmp, n)?;
                }
                self.dk
                    .dyn_conv(s, conv, tmp, base, delta, m, h, h / 16, 16, 1)?;
                self.ik.residual_add2(s, x, conv, h * m, x)?;
            }
        }
        self.dk
            .reference_rms(s, n, x, self.final_norm, h, 1e-5, norm)?;
        let src = norm + (2 * H) as u64;
        let columns = self.columns as i32;
        let split = columns - (V - CONTROL) as i32;
        let gap = V as i32 - columns;
        let mut columns_of_head = segments(std::slice::from_ref(&e.head), &[head]);
        columns_of_head.end[0] = columns;
        (columns_of_head.split, columns_of_head.gap) = (split, gap);
        e.fuse(columns_of_head, h, src, n - 1)?;
        // The selector uses unscaled logits, not the target's soft-capped logits.
        e.mg.draft_logits(s, head, e.device_logits, (n - 1) * columns as u32)?;
        self.ik
            .linear_bf16_batched(s, src, self.selector, m - 1, h, 256, hproj)?;
        self.dk.topk16(
            s,
            topval,
            topid,
            sv,
            si,
            e.device_logits,
            m - 1,
            columns,
            128,
        )?;
        e.mg.draft_tree(
            s,
            e.step,
            topid,
            topval,
            hproj,
            self.pred,
            self.succ,
            V as i32,
            split,
            gap,
            self.steps as i32,
        )
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_wide_taps_match_short_tiles_across_assistant_ring_wrap() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let assistant = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
    let mut engine = MuseGlimmerEngine::load_with_dflash2(
        Path::new(&dir),
        CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap(),
        &MemoryGuard::new(Default::default()),
        PREFILL,
        Path::new(&assistant),
        0,
    )
    .unwrap();
    let prompt: Vec<u32> = (0..PREFILL as u32).map(|i| 43 + 131 * i).collect();
    // Keep target positions contiguous from zero, but project these taps
    // across the assistant wrap. Target corrections can mask bad draft KV.
    // Cross the boundary within a launch at every tested width.
    let before_wrap = PREFILL / 2 - 1;
    let mut capture = |width| {
        for (i, tokens) in prompt.chunks(width).enumerate() {
            let pos = i * width;
            if width > B {
                engine.forward_wide(tokens, pos as u32, false).unwrap();
            } else {
                engine.begin(pos, tokens).unwrap();
                engine.forward(Some(pos), width as u32).unwrap();
            }
            let draft = engine.draft.as_ref().unwrap();
            draft
                .context(&engine, Some(DC - before_wrap + pos), width)
                .unwrap();
        }
        let mut result = Vec::new();
        for layer in &engine.draft.as_ref().unwrap().layers {
            for ptr in [layer.k, layer.v] {
                for (slot, rows) in [(DC - before_wrap, before_wrap), (0, PREFILL - before_wrap)] {
                    let src = ptr + (slot * DH * 2) as u64;
                    let mut data = vec![0; rows * DH * 2];
                    bare_cuda::copy_from_device_on_stream(&mut data, src, &engine.stream).unwrap();
                    // Clear the reference so a missing wide write cannot pass.
                    bare_cuda::copy_to_device_sync(src, &vec![0; data.len()]).unwrap();
                    result.push(data);
                }
            }
        }
        result
    };
    let narrow = capture(8);
    for width in [32, 64, 128, PREFILL] {
        for (i, (a, b)) in narrow.iter().zip(capture(width)).enumerate() {
            assert!(
                a == &b,
                "assistant KV mismatch at width {width}, layer {}, part {}",
                i / 4,
                i % 4
            );
        }
    }
}
