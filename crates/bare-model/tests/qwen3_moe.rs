//! Qwen3-MoE backend tests on a tiny synthetic checkpoint written as real files.
//!
//! - `binds_synthetic_checkpoint` (CPU): config parsing + weight binding / validation.
//! - `forward_matches_cpu_reference` (GPU, ignored): engine logits vs a straightforward CPU
//!   forward pass, for tensor-core prefill, exact prefill and graphed single-token decode.
//!   Run with `cargo test --release -p bare-model --test qwen3_moe -- --ignored --nocapture`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use bare_model::{Qwen3MoeConfig, QwenBinding, ShardedSafetensors};

const HIDDEN: usize = 256;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const LAYERS: usize = 2;
const EXPERTS: usize = 16;
const INTER: usize = 128;
const VOCAB: usize = 512;
const EOS: u32 = 1;

fn config_json() -> String {
    format!(
        r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": {HIDDEN},
        "num_hidden_layers": {LAYERS}, "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
        "head_dim": {HEAD_DIM}, "num_experts": {EXPERTS}, "num_experts_per_tok": 8,
        "moe_intermediate_size": {INTER}, "intermediate_size": 512, "norm_topk_prob": true,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "vocab_size": {VOCAB},
        "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": {EOS},
        "mlp_only_layers": [], "decoder_sparse_step": 1}}"#
    )
}

const QUANT_JSON: &str = r#"{"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4",
    "group_size": 16, "exclude_modules": ["lm_head", "model.layers.0.mlp.gate", "model.layers.1.mlp.gate"]}}"#;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0 * 2.0 - 1.0
    }
}

fn bf16(v: f32) -> u16 {
    // Round to nearest even.
    let b = v.to_bits();
    let r = 0x7FFF + ((b >> 16) & 1);
    ((b + r) >> 16) as u16
}
fn f32_of(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn rb(v: f32) -> f32 {
    f32_of(bf16(v))
}

fn e2m1(n: u8) -> f32 {
    let m = n & 7;
    let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][m as usize];
    if n & 8 != 0 { -v } else { v }
}
fn e4m3(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0 {
        s * m / 8.0 * 2f32.powi(-6)
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// NVFP4 linear: packed bytes [out][in/2], fp8 scales [out][in/16], global scale.
struct Nv {
    w: Vec<u8>,
    s: Vec<u8>,
    gs: f32,
    out_f: usize,
    in_f: usize,
}
impl Nv {
    fn random(rng: &mut Rng, out_f: usize, in_f: usize) -> Self {
        let w = (0..out_f * in_f / 2).map(|_| (rng.next() & 0xFF) as u8).collect();
        let s = (0..out_f * in_f / 16).map(|_| 0x30 + (rng.next() % 9) as u8).collect();
        Self { w, s, gs: 0.6 / (in_f as f32).sqrt(), out_f, in_f }
    }
    fn dense(&self) -> Vec<f32> {
        let mut d = vec![0f32; self.out_f * self.in_f];
        for r in 0..self.out_f {
            for k in 0..self.in_f {
                let byte = self.w[r * self.in_f / 2 + k / 2];
                let nib = if k % 2 == 0 { byte & 0xF } else { byte >> 4 };
                d[r * self.in_f + k] = e2m1(nib) * e4m3(self.s[r * self.in_f / 16 + k / 16]) * self.gs;
            }
        }
        d
    }
}

struct Layer {
    in_ln: Vec<u16>,
    post_ln: Vec<u16>,
    q_norm: Vec<u16>,
    k_norm: Vec<u16>,
    q: Nv,
    k: Nv,
    v: Nv,
    o: Nv,
    router: Vec<u16>,
    experts: Vec<(Nv, Nv, Nv)>,
}

struct Model {
    embed: Vec<u16>,
    norm: Vec<u16>,
    lm_head: Vec<u16>,
    layers: Vec<Layer>,
}

fn rand_bf16(rng: &mut Rng, n: usize, scale: f32, offset: f32) -> Vec<u16> {
    (0..n).map(|_| bf16(offset + scale * rng.unit())).collect()
}

fn build_model(seed: u64) -> Model {
    let mut r = Rng(seed);
    let layers = (0..LAYERS)
        .map(|_| {
            let mut experts = Vec::new();
            for _ in 0..EXPERTS {
                let g = Nv::random(&mut r, INTER, HIDDEN);
                let mut u = Nv::random(&mut r, INTER, HIDDEN);
                u.gs = g.gs; // ModelOpt fuses gate/up global scales
                experts.push((g, u, Nv::random(&mut r, HIDDEN, INTER)));
            }
            Layer {
                in_ln: rand_bf16(&mut r, HIDDEN, 0.2, 1.0),
                post_ln: rand_bf16(&mut r, HIDDEN, 0.2, 1.0),
                q_norm: rand_bf16(&mut r, HEAD_DIM, 0.2, 1.0),
                k_norm: rand_bf16(&mut r, HEAD_DIM, 0.2, 1.0),
                q: Nv::random(&mut r, HEADS * HEAD_DIM, HIDDEN),
                k: Nv::random(&mut r, KV_HEADS * HEAD_DIM, HIDDEN),
                v: Nv::random(&mut r, KV_HEADS * HEAD_DIM, HIDDEN),
                o: Nv::random(&mut r, HIDDEN, HEADS * HEAD_DIM),
                router: rand_bf16(&mut r, EXPERTS * HIDDEN, 0.1, 0.0),
                experts,
            }
        })
        .collect();
    Model {
        embed: rand_bf16(&mut r, VOCAB * HIDDEN, 1.0, 0.0),
        norm: rand_bf16(&mut r, HIDDEN, 0.2, 1.0),
        lm_head: rand_bf16(&mut r, VOCAB * HIDDEN, 0.08, 0.0),
        layers,
    }
}

/// Minimal safetensors writer.
fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (&str, Vec<usize>, Vec<u8>)>) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (dtype, shape, bytes)) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut h = serde_json::Value::Object(header).to_string().into_bytes();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn write_model(dir: &Path, m: &Model, skip: Option<&str>, bad_shape: Option<&str>) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config_json()).unwrap();
    std::fs::write(dir.join("hf_quant_config.json"), QUANT_JSON).unwrap();
    let mut t: BTreeMap<String, (&str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), ("BF16", vec![VOCAB, HIDDEN], u16_bytes(&m.embed)));
    t.insert("model.norm.weight".into(), ("BF16", vec![HIDDEN], u16_bytes(&m.norm)));
    t.insert("lm_head.weight".into(), ("BF16", vec![VOCAB, HIDDEN], u16_bytes(&m.lm_head)));
    let nv = |t: &mut BTreeMap<String, (&str, Vec<usize>, Vec<u8>)>, p: &str, w: &Nv| {
        t.insert(format!("{p}.weight"), ("U8", vec![w.out_f, w.in_f / 2], w.w.clone()));
        t.insert(format!("{p}.weight_scale"), ("F8_E4M3", vec![w.out_f, w.in_f / 16], w.s.clone()));
        t.insert(format!("{p}.weight_scale_2"), ("F32", vec![], w.gs.to_le_bytes().to_vec()));
        t.insert(format!("{p}.input_scale"), ("F32", vec![], 1.0f32.to_le_bytes().to_vec()));
    };
    for (li, l) in m.layers.iter().enumerate() {
        let p = format!("model.layers.{li}");
        t.insert(format!("{p}.input_layernorm.weight"), ("BF16", vec![HIDDEN], u16_bytes(&l.in_ln)));
        t.insert(format!("{p}.post_attention_layernorm.weight"), ("BF16", vec![HIDDEN], u16_bytes(&l.post_ln)));
        t.insert(format!("{p}.self_attn.q_norm.weight"), ("BF16", vec![HEAD_DIM], u16_bytes(&l.q_norm)));
        t.insert(format!("{p}.self_attn.k_norm.weight"), ("BF16", vec![HEAD_DIM], u16_bytes(&l.k_norm)));
        t.insert(format!("{p}.mlp.gate.weight"), ("BF16", vec![EXPERTS, HIDDEN], u16_bytes(&l.router)));
        nv(&mut t, &format!("{p}.self_attn.q_proj"), &l.q);
        nv(&mut t, &format!("{p}.self_attn.k_proj"), &l.k);
        nv(&mut t, &format!("{p}.self_attn.v_proj"), &l.v);
        nv(&mut t, &format!("{p}.self_attn.o_proj"), &l.o);
        for (e, (g, u, d)) in l.experts.iter().enumerate() {
            nv(&mut t, &format!("{p}.mlp.experts.{e}.gate_proj"), g);
            nv(&mut t, &format!("{p}.mlp.experts.{e}.up_proj"), u);
            nv(&mut t, &format!("{p}.mlp.experts.{e}.down_proj"), d);
        }
    }
    if let Some(name) = skip {
        t.remove(name).expect("skip target exists");
    }
    if let Some(name) = bad_shape {
        let entry = t.get_mut(name).expect("bad-shape target exists");
        entry.1[0] += 1;
        let extra = entry.2.len() / (entry.1[0] - 1);
        entry.2.extend(std::iter::repeat_n(0u8, extra));
    }
    // Two shards + index, like real checkpoints.
    let names: Vec<String> = t.keys().cloned().collect();
    let (a, b): (Vec<_>, Vec<_>) = names.iter().enumerate().partition(|(i, _)| i % 2 == 0);
    let mut weight_map = serde_json::Map::new();
    for (shard, part) in [("model-00001-of-00002.safetensors", a), ("model-00002-of-00002.safetensors", b)] {
        let mut sub = BTreeMap::new();
        for (_, n) in part {
            let v = t.remove(n).unwrap();
            weight_map.insert(n.clone(), serde_json::Value::String(shard.into()));
            sub.insert(n.clone(), v);
        }
        write_safetensors(&dir.join(shard), &sub);
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::json!({"metadata": {}, "weight_map": weight_map}).to_string(),
    )
    .unwrap();
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bare-qwen3moe-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn binds_synthetic_checkpoint() {
    let m = build_model(7);
    let cfg = Qwen3MoeConfig::from_json(&config_json()).unwrap();

    let ok = temp_dir("ok");
    write_model(&ok, &m, None, None);
    let st = ShardedSafetensors::open_dir(&ok).unwrap();
    let b = QwenBinding::bind(&cfg, &st).unwrap();
    assert_eq!(b.layers.len(), LAYERS);
    assert_eq!(b.layers[1].experts.len(), EXPERTS);
    assert_eq!(b.layers[0].q.out_features, HEADS * HEAD_DIM);
    assert_eq!(bare_model::qwen3_moe::check_quant_config(ok.join("hf_quant_config.json")).unwrap().len(), 3);

    let missing = temp_dir("missing");
    write_model(&missing, &m, Some("model.layers.1.mlp.experts.5.up_proj.weight_scale"), None);
    let err = QwenBinding::bind(&cfg, &ShardedSafetensors::open_dir(&missing).unwrap()).unwrap_err();
    assert!(err.contains("missing tensor model.layers.1.mlp.experts.5.up_proj.weight_scale"), "{err}");

    let shape = temp_dir("shape");
    write_model(&shape, &m, None, Some("model.layers.0.self_attn.k_proj.weight"));
    let err = QwenBinding::bind(&cfg, &ShardedSafetensors::open_dir(&shape).unwrap()).unwrap_err();
    assert!(err.contains("k_proj.weight"), "{err}");

    for d in [ok, missing, shape] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// ---------------------------------------------------------------------------------------
// CPU reference forward (BF16 rounding at the same points as the engine).
// ---------------------------------------------------------------------------------------

fn matvec(w: &[f32], x: &[f32], out_f: usize, in_f: usize) -> Vec<f32> {
    (0..out_f).map(|r| (0..in_f).map(|k| w[r * in_f + k] * x[k]).sum()).collect()
}

fn rmsnorm(x: &[f32], w: &[u16]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + 1e-6).sqrt();
    x.iter().zip(w).map(|(v, g)| rb(v * r * f32_of(*g))).collect()
}

fn rope(x: &mut [f32], pos: usize) {
    let half = HEAD_DIM / 2;
    for i in 0..half {
        let inv = 1e6f32.powf(-2.0 * i as f32 / HEAD_DIM as f32);
        let (s, c) = (pos as f32 * inv).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = rb(a * c - b * s);
        x[i + half] = rb(b * c + a * s);
    }
}

struct Dense {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

/// Logits for every position of `tokens` (causal).
fn reference_logits(m: &Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let dense: Vec<Dense> = m
        .layers
        .iter()
        .map(|l| Dense {
            q: l.q.dense(),
            k: l.k.dense(),
            v: l.v.dense(),
            o: l.o.dense(),
            experts: l.experts.iter().map(|(g, u, d)| (g.dense(), u.dense(), d.dense())).collect(),
        })
        .collect();
    let t_n = tokens.len();
    let mut x: Vec<Vec<f32>> =
        tokens.iter().map(|&t| (0..HIDDEN).map(|i| f32_of(m.embed[t as usize * HIDDEN + i])).collect()).collect();
    let (qd, kvd) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for (l, d) in m.layers.iter().zip(&dense) {
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut qs = Vec::new();
        for (pos, xt) in x.iter().enumerate() {
            let n = rmsnorm(xt, &l.in_ln);
            let mut q: Vec<f32> = matvec(&d.q, &n, qd, HIDDEN).into_iter().map(rb).collect();
            let mut k: Vec<f32> = matvec(&d.k, &n, kvd, HIDDEN).into_iter().map(rb).collect();
            let v: Vec<f32> = matvec(&d.v, &n, kvd, HIDDEN).into_iter().map(rb).collect();
            for h in 0..HEADS {
                let qn = rmsnorm(&q[h * HEAD_DIM..(h + 1) * HEAD_DIM], &l.q_norm);
                q[h * HEAD_DIM..(h + 1) * HEAD_DIM].copy_from_slice(&qn);
                rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos);
            }
            for h in 0..KV_HEADS {
                let kn = rmsnorm(&k[h * HEAD_DIM..(h + 1) * HEAD_DIM], &l.k_norm);
                k[h * HEAD_DIM..(h + 1) * HEAD_DIM].copy_from_slice(&kn);
                rope(&mut k[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let scale = (HEAD_DIM as f32).powf(-0.5);
        for pos in 0..t_n {
            let mut attn = vec![0f32; qd];
            for h in 0..HEADS {
                let kh = h / (HEADS / KV_HEADS);
                let q = &qs[pos][h * HEAD_DIM..(h + 1) * HEAD_DIM];
                let scores: Vec<f32> = (0..=pos)
                    .map(|j| q.iter().zip(&ks[j][kh * HEAD_DIM..(kh + 1) * HEAD_DIM]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let z: f32 = ex.iter().sum();
                for dd in 0..HEAD_DIM {
                    let s: f32 = (0..=pos).map(|j| ex[j] * vs[j][kh * HEAD_DIM + dd]).sum();
                    attn[h * HEAD_DIM + dd] = rb(s / z);
                }
            }
            let o = matvec(&d.o, &attn, HIDDEN, qd);
            for i in 0..HIDDEN {
                x[pos][i] = rb(x[pos][i] + rb(o[i]));
            }
            // MoE
            let n = rmsnorm(&x[pos], &l.post_ln);
            let logits: Vec<f32> = (0..EXPERTS)
                .map(|e| (0..HIDDEN).map(|k| f32_of(l.router[e * HIDDEN + k]) * n[k]).sum())
                .collect();
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            let mut order: Vec<usize> = (0..EXPERTS).collect();
            order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
            let top = &order[..8];
            let wsum: f32 = top.iter().map(|&e| p[e] / z).sum();
            let mut y = vec![0f32; HIDDEN];
            for &e in top {
                let w = p[e] / z / wsum;
                let (g, u, dn) = &d.experts[e];
                let gv = matvec(g, &n, INTER, HIDDEN);
                let uv = matvec(u, &n, INTER, HIDDEN);
                let act: Vec<f32> = gv.iter().zip(&uv).map(|(g, u)| rb(g / (1.0 + (-g).exp()) * u * w)).collect();
                let ye = matvec(dn, &act, HIDDEN, INTER);
                for i in 0..HIDDEN {
                    y[i] += ye[i];
                }
            }
            for i in 0..HIDDEN {
                x[pos][i] = rb(x[pos][i] + rb(y[i]));
            }
        }
    }
    x.iter()
        .map(|xt| {
            let n = rmsnorm(xt, &m.norm);
            (0..VOCAB).map(|v| (0..HIDDEN).map(|k| f32_of(m.lm_head[v * HIDDEN + k]) * n[k]).sum()).collect()
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let ab: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let aa: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    let bb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum();
    ab / (aa.sqrt() * bb.sqrt())
}

fn argmax(a: &[f32]) -> usize {
    a.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

/// Compares engine logits to the reference; top-1 must match unless the reference's top-2
/// margin is within rounding noise.
fn check(tag: &str, pos: usize, got: &[f32], want: &[f32]) {
    let c = cosine(got, want);
    let (ga, wa) = (argmax(got), argmax(want));
    let mut sorted = want.to_vec();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let margin = sorted[0] - sorted[1];
    assert!(c > 0.999, "{tag} pos {pos}: cosine {c}");
    assert!(ga == wa || margin < 0.05, "{tag} pos {pos}: top-1 {ga} vs {wa} (margin {margin})");
}

#[test]
#[ignore = "needs a GPU"]
fn forward_matches_cpu_reference() {
    let m = build_model(11);
    let dir = temp_dir("fwd");
    write_model(&dir, &m, None, None);

    let mut r = Rng(99);
    let tokens: Vec<u32> = (0..46).map(|_| 2 + r.next() % (VOCAB as u32 - 2)).collect();
    let (prompt, tail) = tokens.split_at(40);
    let want = reference_logits(&m, &tokens);

    let dev = bare_cuda::CudaDevice::get(0).unwrap();
    let ctx = bare_cuda::CudaContext::primary(&dev).unwrap();
    let guard = bare_runtime::mem_guard::MemoryGuard::new(bare_runtime::mem_guard::MemoryGuardConfig::default());
    let mut eng = bare_model::Qwen3MoeEngine::load(&dir, ctx, &guard, 256).unwrap();

    for (tag, exact, chunk) in [("mma", false, 1024usize), ("exact", true, 1024), ("mma-chunk16", false, 16), ("m8", false, 8)] {
        eng.set_exact_prefill(exact);
        eng.set_prefill_chunk(chunk);
        eng.reset_caches().unwrap();
        eng.prefill(prompt).unwrap();
        check(tag, prompt.len() - 1, eng.logits(), &want[prompt.len() - 1]);
        let mut worst = cosine(eng.logits(), &want[prompt.len() - 1]);
        for (i, &t) in tail.iter().enumerate() {
            eng.decode_step(t).unwrap();
            let pos = prompt.len() + i;
            check(tag, pos, eng.logits(), &want[pos]);
            worst = worst.min(cosine(eng.logits(), &want[pos]));
        }
        eprintln!("[{tag}] prefill 40 + decode 6: min cosine vs CPU reference = {worst:.6}");
    }
    let _ = std::fs::remove_dir_all(dir);
}
