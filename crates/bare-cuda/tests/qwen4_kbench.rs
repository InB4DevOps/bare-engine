//! Qwen4 kernel parity, determinism, rollback and micro-benchmarks.
//!
//! * Parity vs `fixtures/qwen4_synth/ops_t13.safetensors` with the synthetic checkpoint in
//!   `/tmp/qwen4-synth` (`python3 -P scripts/gen_qwen4_synth.py --out /tmp/qwen4-synth`).
//! * M = 1 vs M = 8 bit-exactness of row 0 for every kernel.
//! * verify -> reject -> commit(k) rollback integrity for PLE, DeltaNet and QSA.
//! * Benchmarks (ignored): `cargo test -p bare-cuda --release --test qwen4_kbench -- --ignored --nocapture`.
//!
//! GPU tests skip (with a message) when no GPU or no synthetic checkpoint is present.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use bare_cuda::qwen4_kernels::*;
use bare_cuda::{
    copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaEvent, CudaStream,
    DeviceBuffer,
};

const EPS: f32 = 1e-6;
const THETA: f32 = 1e7;
/// Norm / HC / RoPE / PLE checks: at most this fraction of elements may sit more than
/// 2 BF16 ulp from the reference (BF16 cancellation in sums such as `gated + c` or the
/// 4-stream mean turns a 1-ulp operand flip into many ulps of a near-zero result).
const ULP_FRAC: f64 = 1e-3;
const SYNTH_DIR: &str = "/tmp/qwen4-synth";
const PFX: &str = "model.language_model.";

// =========================================================================== mini JSON
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(a, _)| a == k).map(|(_, b)| b),
            _ => None,
        }
    }
    fn num(&self) -> f64 {
        match self {
            Json::Num(n) => *n,
            Json::Bool(b) => *b as i32 as f64,
            _ => panic!("not a number: {self:?}"),
        }
    }
    fn str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            _ => panic!("not a string"),
        }
    }
    fn arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            _ => panic!("not an array"),
        }
    }
    fn obj(&self) -> &[(String, Json)] {
        match self {
            Json::Obj(o) => o,
            _ => panic!("not an object"),
        }
    }
}

struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl JsonParser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn value(&mut self) -> Json {
        self.ws();
        match self.s[self.i] {
            b'{' => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let k = match self.value() {
                        Json::Str(k) => k,
                        _ => panic!("json key"),
                    };
                    self.ws();
                    assert_eq!(self.s[self.i], b':');
                    self.i += 1;
                    let val = self.value();
                    v.push((k, val));
                    self.ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Json::Obj(v)
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    v.push(self.value());
                    self.ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Json::Arr(v)
            }
            b'"' => {
                self.i += 1;
                let mut out = String::new();
                while self.s[self.i] != b'"' {
                    if self.s[self.i] == b'\\' {
                        self.i += 1;
                        let c = self.s[self.i];
                        match c {
                            b'n' => out.push('\n'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let hex =
                                    std::str::from_utf8(&self.s[self.i + 1..self.i + 5]).unwrap();
                                out.push(
                                    char::from_u32(u32::from_str_radix(hex, 16).unwrap())
                                        .unwrap_or('?'),
                                );
                                self.i += 4;
                            }
                            c => out.push(c as char),
                        }
                        self.i += 1;
                    } else {
                        let st = self.i;
                        while self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                            self.i += 1;
                        }
                        out.push_str(std::str::from_utf8(&self.s[st..self.i]).unwrap());
                    }
                }
                self.i += 1;
                Json::Str(out)
            }
            b't' => {
                self.i += 4;
                Json::Bool(true)
            }
            b'f' => {
                self.i += 5;
                Json::Bool(false)
            }
            b'n' => {
                self.i += 4;
                Json::Null
            }
            _ => {
                let st = self.i;
                while self.i < self.s.len() && b"+-0123456789.eE".contains(&self.s[self.i]) {
                    self.i += 1;
                }
                Json::Num(
                    std::str::from_utf8(&self.s[st..self.i])
                        .unwrap()
                        .parse()
                        .unwrap(),
                )
            }
        }
    }
}

fn parse_json(s: &[u8]) -> Json {
    JsonParser { s, i: 0 }.value()
}

// =========================================================================== safetensors
#[derive(Clone, Debug)]
struct TInfo {
    dtype: String,
    shape: Vec<usize>,
    begin: u64,
    end: u64,
}

struct St {
    path: PathBuf,
    data_start: u64,
    tensors: HashMap<String, TInfo>,
}

impl St {
    fn open(path: &Path) -> St {
        let mut f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let mut n = [0u8; 8];
        f.read_exact(&mut n).unwrap();
        let n = u64::from_le_bytes(n);
        let mut hdr = vec![0u8; n as usize];
        f.read_exact(&mut hdr).unwrap();
        let j = parse_json(&hdr);
        let mut tensors = HashMap::new();
        for (k, v) in j.obj() {
            if k == "__metadata__" {
                continue;
            }
            let offs = v.get("data_offsets").unwrap().arr();
            tensors.insert(
                k.clone(),
                TInfo {
                    dtype: v.get("dtype").unwrap().str().to_string(),
                    shape: v
                        .get("shape")
                        .unwrap()
                        .arr()
                        .iter()
                        .map(|x| x.num() as usize)
                        .collect(),
                    begin: offs[0].num() as u64,
                    end: offs[1].num() as u64,
                },
            );
        }
        St {
            path: path.to_path_buf(),
            data_start: 8 + n,
            tensors,
        }
    }
    fn info(&self, name: &str) -> &TInfo {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("tensor {name} missing in {}", self.path.display()))
    }
    fn bytes(&self, name: &str) -> Vec<u8> {
        let t = self.info(name);
        let mut f = File::open(&self.path).unwrap();
        f.seek(SeekFrom::Start(self.data_start + t.begin)).unwrap();
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        f.read_exact(&mut v).unwrap();
        v
    }
    /// BF16 / F32 tensor as f32.
    fn f32(&self, name: &str) -> Vec<f32> {
        let t = self.info(name).clone();
        let b = self.bytes(name);
        match t.dtype.as_str() {
            "BF16" => u16s(&b).iter().map(|&x| bf2f(x)).collect(),
            "F32" => f32s(&b),
            d => panic!("dtype {d}"),
        }
    }
}

struct Ckpt {
    dir: PathBuf,
    map: HashMap<String, String>,
    files: RefCell<HashMap<String, St>>,
}

impl Ckpt {
    fn open(dir: &Path) -> Option<Ckpt> {
        let idx = std::fs::read(dir.join("model.safetensors.index.json")).ok()?;
        let j = parse_json(&idx);
        let map = j
            .get("weight_map")?
            .obj()
            .iter()
            .map(|(k, v)| (k.clone(), v.str().to_string()))
            .collect();
        Some(Ckpt {
            dir: dir.to_path_buf(),
            map,
            files: RefCell::new(HashMap::new()),
        })
    }
    fn with<R>(&self, name: &str, f: impl FnOnce(&St) -> R) -> R {
        let file = self
            .map
            .get(name)
            .unwrap_or_else(|| panic!("{name} not in index"))
            .clone();
        let mut files = self.files.borrow_mut();
        let st = files
            .entry(file.clone())
            .or_insert_with(|| St::open(&self.dir.join(&file)));
        f(st)
    }
    fn bytes(&self, name: &str) -> Vec<u8> {
        self.with(name, |s| s.bytes(name))
    }
    fn shape(&self, name: &str) -> Vec<usize> {
        self.with(name, |s| s.info(name).shape.clone())
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        self.with(name, |s| s.f32(name))
    }
}

// =========================================================================== numerics
fn bf2f(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

fn f2bf(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7FC0;
    }
    let r = 0x7FFF + ((b >> 16) & 1);
    ((b + r) >> 16) as u16
}

fn rbf(x: f32) -> f32 {
    bf2f(f2bf(x))
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn i64s(b: &[u8]) -> Vec<i64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn as_bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let n = std::mem::size_of_val(v);
    // SAFETY: plain-old-data slice reinterpreted as bytes of the same length.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n) }.to_vec()
}

fn bf_bytes(v: &[f32]) -> Vec<u8> {
    as_bytes(&v.iter().map(|&x| f2bf(x)).collect::<Vec<u16>>())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf_vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rbf(self.f() * scale)).collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct Cmp {
    cos: f64,
    max_abs: f64,
    ref_absmax: f64,
    max_ulp: f64,
    /// Fraction of elements more than 2 BF16 ulp (of the reference element) away.
    frac_gt2: f64,
}

/// ulp of a BF16 value (spacing at its exponent).
fn bf_ulp(x: f32) -> f64 {
    let e = ((f2bf(x) >> 7) & 0xFF) as i32;
    2f64.powi(e.max(1) - 127 - 7)
}

fn compare(got: &[f32], want: &[f32]) -> Cmp {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let (mut d, mut na, mut nb, mut ma, mut ra, mut mu, mut gt2) =
        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
    for (&a, &b) in got.iter().zip(want) {
        let (a, b) = (a as f64, b as f64);
        d += a * b;
        na += a * a;
        nb += b * b;
        ma = ma.max((a - b).abs());
        ra = ra.max(b.abs());
        let u = (a - b).abs() / bf_ulp(b as f32);
        mu = mu.max(u);
        if u > 2.0 {
            gt2 += 1;
        }
    }
    let cos = if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        d / (na.sqrt() * nb.sqrt()).max(1e-300)
    };
    Cmp {
        cos,
        max_abs: ma,
        ref_absmax: ra,
        max_ulp: mu,
        frac_gt2: gt2 as f64 / got.len().max(1) as f64,
    }
}

struct Report {
    rows: Vec<String>,
    failures: Vec<String>,
}

impl Report {
    fn new() -> Self {
        Report {
            rows: Vec::new(),
            failures: Vec::new(),
        }
    }
    /// `ulp_max`: optional max BF16 ulp; `rel_abs`: optional max |diff| relative to ref absmax.
    /// `frac_max`: max fraction of elements more than 2 BF16 ulp from the reference element
    /// (`Some(0.0)` = every element within 2 ulp); `rel_abs`: max |diff| / ref absmax.
    fn check(
        &mut self,
        name: &str,
        c: Cmp,
        min_cos: f64,
        frac_max: Option<f64>,
        rel_abs: Option<f64>,
    ) {
        let mut ok = c.cos >= min_cos;
        if let Some(f) = frac_max {
            ok &= c.frac_gt2 <= f;
        }
        if let Some(r) = rel_abs {
            ok &= c.max_abs <= r * c.ref_absmax;
        }
        let line = format!(
            "{:<42} cos {:.8}  max|d| {:.2e} (ref absmax {:.2e})  >2ulp {:>8.5}% (max {:.0})  [{}] {}",
            name,
            c.cos,
            c.max_abs,
            c.ref_absmax,
            100.0 * c.frac_gt2,
            c.max_ulp.min(1e9),
            format_args!(
                "cos>={min_cos}{}{}",
                frac_max.map_or(String::new(), |f| format!(", >2ulp<={}%", 100.0 * f)),
                rel_abs.map_or(String::new(), |r| format!(", |d|<={}% absmax", 100.0 * r))
            ),
            if ok { "ok" } else { "FAIL" }
        );
        println!("{line}");
        if !ok {
            self.failures.push(line.clone());
        }
        self.rows.push(line);
    }
    fn exact(&mut self, name: &str, ok: bool, detail: String) {
        let line = format!(
            "{:<40} {} {}",
            name,
            if ok { "bit-exact" } else { "MISMATCH" },
            detail
        );
        println!("{line}");
        if !ok {
            self.failures.push(line.clone());
        }
        self.rows.push(line);
    }
    fn finish(self) {
        assert!(
            self.failures.is_empty(),
            "failures:\n{}",
            self.failures.join("\n")
        );
    }
}

// =========================================================================== GPU helpers
struct Gpu {
    k: Qwen4Kernels,
    s: CudaStream,
    _ctx: CudaContext,
}

fn gpu() -> Option<Gpu> {
    let dev = CudaDevice::get(0).ok()?;
    let ctx = CudaContext::primary(&dev).ok()?;
    let s = CudaStream::new().ok()?;
    let k = Qwen4Kernels::load().expect("load qwen4 cubin");
    Some(Gpu { k, s, _ctx: ctx })
}

fn up(bytes: &[u8]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(bytes.len().max(256)).unwrap();
    copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
    b
}

fn zeros(n: usize) -> DeviceBuffer {
    up(&vec![0u8; n])
}

impl Gpu {
    fn sync(&self) {
        self.s.synchronize().unwrap();
    }
    fn dl(&self, p: u64, n: usize) -> Vec<u8> {
        self.sync();
        let mut v = vec![0u8; n];
        copy_from_device_sync(&mut v, p).unwrap();
        v
    }
    fn dl_bf(&self, p: u64, n: usize) -> Vec<f32> {
        u16s(&self.dl(p, 2 * n)).into_iter().map(bf2f).collect()
    }
    fn dl_u16(&self, p: u64, n: usize) -> Vec<u16> {
        u16s(&self.dl(p, 2 * n))
    }
    fn dl_f32(&self, p: u64, n: usize) -> Vec<f32> {
        f32s(&self.dl(p, 4 * n))
    }
    fn dl_i32(&self, p: u64, n: usize) -> Vec<i32> {
        i32s(&self.dl(p, 4 * n))
    }
    fn clone_buf(&self, b: &DeviceBuffer) -> DeviceBuffer {
        let n = b.len_bytes();
        let c = DeviceBuffer::alloc(n).unwrap();
        bare_cuda::copy_device_async(c.as_device_ptr(), b.as_device_ptr(), n, &self.s).unwrap();
        self.sync();
        c
    }
    fn linear(&self, x: u64, w: u64, m: usize, n: usize, k: usize) -> DeviceBuffer {
        let y = zeros(m * n * 2);
        self.k
            .gemv_bf16(&self.s, x, k, w, y.as_device_ptr(), n, m, n, k)
            .unwrap();
        y
    }
    fn rms(
        &self,
        x: u64,
        w: u64,
        w_len: usize,
        m: usize,
        width: usize,
        group: usize,
    ) -> DeviceBuffer {
        let y = zeros(m * width * 2);
        self.k
            .rmsnorm_1pw_grouped(
                &self.s,
                x,
                width,
                w,
                w_len,
                y.as_device_ptr(),
                width,
                m,
                width,
                group,
                EPS,
            )
            .unwrap();
        y
    }
}

fn p(b: &DeviceBuffer) -> u64 {
    b.as_device_ptr()
}

/// Lazily uploaded synthetic-checkpoint weights.
struct Model {
    ck: Ckpt,
    cache: RefCell<HashMap<String, DeviceBuffer>>,
}

struct LayerMoe {
    experts: NvFp4Experts,
    shared: SharedExpert,
    router: u64,
}

impl Model {
    fn open() -> Option<Model> {
        let ck = Ckpt::open(Path::new(SYNTH_DIR))?;
        Some(Model {
            ck,
            cache: RefCell::new(HashMap::new()),
        })
    }
    fn put(&self, key: &str, bytes: &[u8]) -> u64 {
        let mut c = self.cache.borrow_mut();
        let b = c.entry(key.to_string()).or_insert_with(|| up(bytes));
        b.as_device_ptr()
    }
    fn has(&self, key: &str) -> Option<u64> {
        self.cache.borrow().get(key).map(|b| b.as_device_ptr())
    }
    /// Tensor `model.language_model.<short>` (or a top-level name) on the device.
    fn w(&self, short: &str) -> u64 {
        let name = if self.ck.map.contains_key(short) {
            short.to_string()
        } else {
            format!("{PFX}{short}")
        };
        if let Some(p) = self.has(&name) {
            return p;
        }
        let b = self.ck.bytes(&name);
        self.put(&name, &b)
    }
    fn n_experts(&self) -> usize {
        16
    }
    fn moe(&self, l: usize) -> LayerMoe {
        let e_n = self.n_experts();
        let key = format!("stack{l}");
        let names = [
            "w13p", "w13s", "w13s2", "w13in", "w2p", "w2s", "w2s2", "w2in",
        ];
        if self.has(&format!("{key}.w13p")).is_none() {
            let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); 8];
            for e in 0..e_n {
                let pe = format!("{PFX}layers.{l}.mlp.experts.{e}");
                for pr in ["gate_proj", "up_proj"] {
                    bufs[0].extend(self.ck.bytes(&format!("{pe}.{pr}.weight")));
                    bufs[1].extend(self.ck.bytes(&format!("{pe}.{pr}.weight_scale")));
                    bufs[2].extend(self.ck.bytes(&format!("{pe}.{pr}.weight_scale_2")));
                    bufs[3].extend(self.ck.bytes(&format!("{pe}.{pr}.input_scale")));
                }
                bufs[4].extend(self.ck.bytes(&format!("{pe}.down_proj.weight")));
                bufs[5].extend(self.ck.bytes(&format!("{pe}.down_proj.weight_scale")));
                bufs[6].extend(self.ck.bytes(&format!("{pe}.down_proj.weight_scale_2")));
                bufs[7].extend(self.ck.bytes(&format!("{pe}.down_proj.input_scale")));
            }
            for (n, b) in names.iter().zip(&bufs) {
                self.put(&format!("{key}.{n}"), b);
            }
        }
        let g = |n: &str| self.has(&format!("{key}.{n}")).unwrap();
        let pl = format!("layers.{l}.mlp");
        LayerMoe {
            experts: NvFp4Experts {
                w13_packed: g("w13p"),
                w13_scale: g("w13s"),
                w13_scale2: g("w13s2"),
                w13_input_scale: g("w13in"),
                w2_packed: g("w2p"),
                w2_scale: g("w2s"),
                w2_scale2: g("w2s2"),
                w2_input_scale: g("w2in"),
                n_experts: e_n as i32,
                hidden: HIDDEN as i32,
                inter: 512,
                w13_shared_input_scale: false,
            },
            shared: SharedExpert {
                gate: self.w(&format!("{pl}.shared_expert.gate_proj.weight")),
                up: self.w(&format!("{pl}.shared_expert.up_proj.weight")),
                down: self.w(&format!("{pl}.shared_expert.down_proj.weight")),
                gate_logit: self.w(&format!("{pl}.shared_expert_gate.weight")),
                inter: 512,
                gate_scale: 0,
                up_scale: 0,
                down_scale: 0,
            },
            router: self.w(&format!("{pl}.gate.weight")),
        }
    }
    fn ple_table(&self, l: usize) -> PleTable {
        let pe = format!("layers.{l}.ple.ple_embedding");
        let mut ptrs = Vec::new();
        let mut rows = 0i64;
        for s in 0..4 {
            let n = format!("{pe}.ngram_embedding.shard_{s}.weight");
            rows = self.ck.shape(&format!("{PFX}{n}"))[0] as i64;
            ptrs.push(self.w(&n));
        }
        let scale = f32s(
            &self
                .ck
                .bytes(&format!("{PFX}{pe}.ngram_embedding.weight_scale")),
        )[0];
        PleTable {
            shard_ptrs: self.put(&format!("{pe}.ptrs"), &as_bytes(&ptrs)),
            shard_rows: rows,
            weight_scale: scale,
            multipliers: self.w(&format!("{pe}.layer_multipliers")),
            vocab_sizes: self.w(&format!("{pe}.ngram_heads_vocab_sizes")),
            offsets: self.w(&format!("{pe}.ngram_heads_offsets")),
            eos: 8188,
        }
    }
}

fn setup() -> Option<(Gpu, Model)> {
    let Some(g) = gpu() else {
        eprintln!("SKIP: no CUDA device");
        return None;
    };
    let Some(m) = Model::open() else {
        eprintln!(
            "SKIP: {SYNTH_DIR} missing (python3 -P scripts/gen_qwen4_synth.py --out {SYNTH_DIR})"
        );
        return None;
    };
    Some((g, m))
}

fn fixture() -> St {
    St::open(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/qwen4_synth/ops_t13.safetensors"),
    )
}

// =========================================================================== layer runners
struct DnState {
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
}

impl DnState {
    fn new() -> Self {
        DnState {
            conv: zeros(3 * DN_CONV_DIM * 2),
            ssm: zeros(DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 4),
        }
    }
}

struct DnProj {
    qkv_pre: DeviceBuffer,
    z: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
}

fn dn_proj(g: &Gpu, md: &Model, l: usize, h: u64, m: usize) -> DnProj {
    let w = |n: &str| md.w(&format!("layers.{l}.linear_attn.{n}"));
    DnProj {
        qkv_pre: g.linear(h, w("in_proj_qkv.weight"), m, DN_CONV_DIM, HIDDEN),
        z: g.linear(
            h,
            w("in_proj_z.weight"),
            m,
            DN_V_HEADS * DN_HEAD_DIM,
            HIDDEN,
        ),
        a: g.linear(h, w("in_proj_a.weight"), m, DN_V_HEADS, HIDDEN),
        b: g.linear(h, w("in_proj_b.weight"), m, DN_V_HEADS, HIDDEN),
    }
}

fn dn_in(md: &Model, l: usize, post: u64, pj: &DnProj) -> DeltaNetIn {
    DeltaNetIn {
        qkv: post,
        ld_qkv: DN_CONV_DIM as i32,
        a: p(&pj.a),
        b: p(&pj.b),
        ld_ab: DN_V_HEADS as i32,
        a_log: md.w(&format!("layers.{l}.linear_attn.A_log")),
        dt_bias: md.w(&format!("layers.{l}.linear_attn.dt_bias")),
    }
}

/// Gated norm + out_proj of DeltaNet output `o [m, 32, 128]`.
fn dn_out(g: &Gpu, md: &Model, l: usize, o: u64, z: u64, m: usize) -> DeviceBuffer {
    let y = zeros(m * 4096 * 2);
    g.k.rmsnorm_gated_sigmoid(
        &g.s,
        o,
        z,
        md.w(&format!("layers.{l}.linear_attn.norm.weight")),
        p(&y),
        m,
        EPS,
    )
    .unwrap();
    g.linear(
        p(&y),
        md.w(&format!("layers.{l}.linear_attn.out_proj.weight")),
        m,
        HIDDEN,
        4096,
    )
}

/// Prefill DeltaNet (chunked) with in-launch commits.
fn deltanet_prefill(g: &Gpu, md: &Model, l: usize, h: u64, m: usize, st: &DnState) -> DeviceBuffer {
    let pj = dn_proj(g, md, l, h, m);
    let post = zeros(m * DN_CONV_DIM * 2);
    let cw = md.w(&format!("layers.{l}.linear_attn.conv1d.weight"));
    g.k.deltanet_conv_silu(
        &g.s,
        p(&pj.qkv_pre),
        p(&post),
        p(&st.conv),
        cw,
        m,
        Some(Rows::Host(m as i32)),
    )
    .unwrap();
    let o = zeros(m * 4096 * 2);
    g.k.deltanet_prefill_chunk64(&g.s, &dn_in(md, l, p(&post), &pj), p(&st.ssm), p(&o), m)
        .unwrap();
    dn_out(g, md, l, p(&o), p(&pj.z), m)
}

const SYN_BUDGET_BLOCKS: usize = 16;

struct QsaState {
    cache: QsaCache,
    _bufs: Vec<DeviceBuffer>,
    block_keys: DeviceBuffer,
    tail: DeviceBuffer,
    max_blocks: usize,
    budget_blocks: usize,
}

impl QsaState {
    fn new(max_seq: usize, budget_blocks: usize) -> Self {
        let k = zeros(max_seq * 2 * 256 * 2);
        let v = zeros(max_seq * 2 * 256 * 2);
        let cache = QsaCache {
            k: p(&k),
            v: p(&v),
            block_table: 0,
            page_size: 0,
        };
        QsaState {
            cache,
            _bufs: vec![k, v],
            block_keys: zeros(max_seq.div_ceil(4) * 128 * 2),
            tail: zeros(16 * 128 * 2),
            max_blocks: max_seq.div_ceil(4),
            budget_blocks,
        }
    }
    fn max_sel(&self) -> usize {
        4 * self.budget_blocks + 3
    }
}

struct QsaOut {
    out: DeviceBuffer,
    q_out: DeviceBuffer,
    attn: DeviceBuffer,
    sel_idx: DeviceBuffer,
    sel_cnt: DeviceBuffer,
}

struct QsaProj {
    qg: DeviceBuffer,
    kp: DeviceBuffer,
    vp: DeviceBuffer,
    iqk: DeviceBuffer,
}

fn qsa_proj(g: &Gpu, md: &Model, l: usize, h: u64, m: usize) -> QsaProj {
    let w = |n: &str| md.w(&format!("layers.{l}.self_attn.{n}.weight"));
    QsaProj {
        qg: g.linear(h, w("q_proj"), m, 8192, HIDDEN),
        kp: g.linear(h, w("k_proj"), m, 512, HIDDEN),
        vp: g.linear(h, w("v_proj"), m, 512, HIDDEN),
        iqk: g.linear(h, w("indexer.index_qk_proj"), m, 640, HIDDEN),
    }
}

/// One QSA launch of m rows at `pos`. `raw_tail`: tail buffer to use (persistent tail for
/// small launches, or a scratch seeded by the caller). `o_proj`: also apply the output proj.
#[allow(clippy::too_many_arguments)]
fn qsa_run(
    g: &Gpu,
    md: &Model,
    l: usize,
    pj: &QsaProj,
    row0: usize,
    m: usize,
    pos: Pos,
    st: &QsaState,
    raw_tail: u64,
) -> QsaOut {
    let w = |n: &str| md.w(&format!("layers.{l}.self_attn.{n}.weight"));
    let q_out = zeros(m * 16 * 256 * 2);
    let qg = p(&pj.qg) + (row0 * 8192 * 2) as u64;
    g.k.qsa_qkv_prep(
        &g.s,
        qg,
        p(&pj.kp) + (row0 * 512 * 2) as u64,
        p(&pj.vp) + (row0 * 512 * 2) as u64,
        w("q_norm"),
        w("k_norm"),
        p(&q_out),
        &st.cache,
        m,
        pos,
        THETA,
        EPS,
    )
    .unwrap();
    let iq = zeros(m * 4 * 128 * 2);
    let scores = zeros(m * st.max_blocks * 4);
    let max_sel = st.max_sel();
    let sel_idx = zeros(m * max_sel * 4);
    let sel_cnt = zeros(m * 4);
    let idx = QsaIndexer {
        q_ln: w("indexer.q_layernorm"),
        k_ln: w("indexer.k_layernorm"),
        block_keys: p(&st.block_keys),
        raw_tail,
        scores: p(&scores),
        max_blocks: st.max_blocks as i32,
        budget_blocks: st.budget_blocks as i32,
    };
    let sel = QsaSelection {
        idx: p(&sel_idx),
        count: p(&sel_cnt),
        max_sel: max_sel as i32,
    };
    g.k.qsa_indexer_and_select(
        &g.s,
        p(&pj.iqk) + (row0 * 640 * 2) as u64,
        p(&iq),
        &idx,
        &sel,
        m,
        pos,
        THETA,
        EPS,
    )
    .unwrap();
    let splits = Qwen4Kernels::qsa_splits(max_sel);
    let o_part = zeros(m * 16 * splits * 256 * 4);
    let ml = zeros(m * 16 * splits * 2 * 4);
    let attn = zeros(m * 4096 * 2);
    g.k.qsa_sparse_attn_gated(
        &g.s,
        p(&q_out),
        qg,
        &st.cache,
        &sel,
        p(&o_part),
        p(&ml),
        p(&attn),
        m,
    )
    .unwrap();
    let out = g.linear(p(&attn), w("o_proj"), m, HIDDEN, 4096);
    QsaOut {
        out,
        q_out,
        attn,
        sel_idx,
        sel_cnt,
    }
}

/// Prefill-style QSA launch: scratch tail seeded from and committed back to the state.
fn qsa_prefill(
    g: &Gpu,
    md: &Model,
    l: usize,
    h: u64,
    m: usize,
    pos: usize,
    st: &QsaState,
) -> QsaOut {
    let pj = qsa_proj(g, md, l, h, m);
    let scratch = zeros((m + 4) * 128 * 2);
    g.k.qsa_tail_commit(
        &g.s,
        p(&st.tail),
        p(&scratch),
        Pos::Host(pos as i32),
        Rows::Host(0),
    )
    .unwrap();
    let o = qsa_run(g, md, l, &pj, 0, m, Pos::Host(pos as i32), st, p(&scratch));
    g.k.qsa_tail_commit(
        &g.s,
        p(&scratch),
        p(&st.tail),
        Pos::Host(pos as i32),
        Rows::Host(m as i32),
    )
    .unwrap();
    o
}

struct PleState {
    hist: DeviceBuffer,
    conv: DeviceBuffer,
}

impl PleState {
    fn new() -> Self {
        PleState {
            hist: up(&as_bytes(&[8188u32, 8188])),
            conv: zeros(PLE_CONV_STATE * RESID * 2),
        }
    }
}

struct PleOut {
    emb: DeviceBuffer,
    row_ids: DeviceBuffer,
    gate: DeviceBuffer,
    ple_out: DeviceBuffer,
}

/// PLE on `x` (in place) with committing launches.
fn ple_prefill(g: &Gpu, md: &Model, l: usize, x: u64, ids: u64, m: usize, st: &PleState) -> PleOut {
    let tab = md.ple_table(l);
    let w = |n: &str| md.w(&format!("layers.{l}.ple.{n}.weight"));
    let emb = zeros(m * 2048 * 2);
    let row_ids = zeros(m * 16 * 8);
    g.k.ple_hash_gather(&g.s, &tab, p(&st.hist), ids, m, p(&row_ids), p(&emb), true)
        .unwrap();
    let kp = g.linear(p(&emb), w("key_proj"), m, RESID, 2048);
    let kn = g.rms(p(&kp), w("norm_key"), RESID, m, RESID, HIDDEN);
    let qn = g.rms(x, w("norm_query"), RESID, m, RESID, HIDDEN);
    let v = g.linear(p(&emb), w("value_proj"), m, HIDDEN, 2048);
    let n_rows = zeros(m * RESID * 2);
    let gate = zeros(m * 4 * 4);
    let ple_out = zeros(m * RESID * 2);
    g.k.ple_gate_conv_add(
        &g.s,
        p(&qn),
        p(&kn),
        p(&v),
        w("norm_conv"),
        w("conv1d"),
        p(&st.conv),
        p(&n_rows),
        p(&gate),
        x,
        p(&ple_out),
        m,
        EPS,
        Some(Rows::Host(m as i32)),
    )
    .unwrap();
    PleOut {
        emb,
        row_ids,
        gate,
        ple_out,
    }
}

struct MoeBufs {
    routing: MoeRouting,
    scratch: MoeScratch,
    _bufs: Vec<DeviceBuffer>,
}

fn moe_bufs(m: usize, topk: usize, e: usize, inter: usize) -> MoeBufs {
    let sizes = [
        m * topk * 4,
        m * topk * 2,
        (e + 1) * 4,
        m * topk * 4,
        e * 4,
        4,
        m * topk * inter * 2,
        m * topk * HIDDEN * 2,
        m * 512 * 2,
        m * HIDDEN * 2,
        m * 2,
        m * e * 2,
    ];
    let b: Vec<DeviceBuffer> = sizes.iter().map(|&n| zeros(n)).collect();
    MoeBufs {
        routing: MoeRouting {
            topk_ids: p(&b[0]),
            topk_w: p(&b[1]),
            expert_start: p(&b[2]),
            pair_list: p(&b[3]),
            active: p(&b[4]),
            n_active: p(&b[5]),
            logits: p(&b[11]),
        },
        scratch: MoeScratch {
            h: p(&b[6]),
            y: p(&b[7]),
            sh_h: p(&b[8]),
            sh_y: p(&b[9]),
            sh_gate: p(&b[10]),
        },
        _bufs: b,
    }
}

fn moe_run(
    g: &Gpu,
    md: &Model,
    l: usize,
    x: u64,
    m: usize,
    mode: MoeMode,
    shared: bool,
) -> (DeviceBuffer, MoeBufs) {
    let lm = md.moe(l);
    let mb = moe_bufs(m, 8, md.n_experts(), 512);
    let out = zeros(m * HIDDEN * 2);
    if shared {
        g.k.moe_forward(
            &g.s,
            mode,
            x,
            lm.router,
            &lm.experts,
            &lm.shared,
            &mb.routing,
            &mb.scratch,
            p(&out),
            m,
            8,
        )
        .unwrap();
    } else {
        g.k.moe_router(&g.s, x, lm.router, m, md.n_experts(), 8, &mb.routing, 0)
            .unwrap();
        g.k.moe_align(&g.s, &mb.routing, m, 8, md.n_experts())
            .unwrap();
        g.k.moe_experts(&g.s, mode, x, &lm.experts, &mb.routing, &mb.scratch, m, 8)
            .unwrap();
        g.k.moe_combine(&g.s, &mb.routing, &mb.scratch, false, p(&out), m, 8)
            .unwrap();
    }
    (out, mb)
}

/// Hyper-connection mix: returns (mixed [m, 2048], normed [m, 8192]).
fn hc_mix(g: &Gpu, md: &Model, pfx: &str, x: u64, m: usize) -> (DeviceBuffer, DeviceBuffer) {
    let normed = g.rms(
        x,
        md.w(&format!("{pfx}.hc_norm.weight")),
        RESID,
        m,
        RESID,
        HIDDEN,
    );
    let t = zeros(m * 256 * 2);
    let mixed = zeros(m * HIDDEN * 2);
    g.k.hc_mix(
        &g.s,
        p(&normed),
        md.w(&format!("{pfx}.input_mix_weight_down.weight")),
        md.w(&format!("{pfx}.input_mix_weight_up.weight")),
        p(&t),
        p(&mixed),
        m,
    )
    .unwrap();
    (mixed, normed)
}

fn hc_combine(g: &Gpu, md: &Model, pfx: &str, x: u64, normed: u64, out: u64, m: usize) {
    g.k.hc_combine(
        &g.s,
        x,
        normed,
        out,
        md.w(&format!("{pfx}.block_inject_weight.weight")),
        m,
    )
    .unwrap();
}

// =========================================================================== CPU references
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x as f64 * y as f64)
        .sum::<f64>() as f32
}

/// Router reference: bf16 logits, softmax fp32, top-k (ties -> lower id), bf16 weights.
fn router_ref(x: &[f32], w: &[f32], e: usize, topk: usize) -> (Vec<i32>, Vec<f32>) {
    let h = HIDDEN;
    let m = x.len() / h;
    let (mut ids, mut ws) = (Vec::new(), Vec::new());
    for r in 0..m {
        let lg: Vec<f32> = (0..e)
            .map(|j| rbf(dot(&x[r * h..(r + 1) * h], &w[j * h..(j + 1) * h])))
            .collect();
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = lg.iter().map(|&v| (v - mx).exp()).collect();
        let s: f32 = ex.iter().sum();
        let pr: Vec<f32> = ex.iter().map(|&v| v / s).collect();
        let mut ord: Vec<usize> = (0..e).collect();
        ord.sort_by(|&a, &b| pr[b].partial_cmp(&pr[a]).unwrap().then(a.cmp(&b)));
        let top = &ord[..topk];
        let ts: f32 = top.iter().map(|&i| pr[i]).sum();
        for &i in top {
            ids.push(i as i32);
            ws.push(rbf(pr[i] / ts));
        }
    }
    (ids, ws)
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn e4m3_dec(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let mt = (b & 7) as f32;
    if e == 0 {
        s * mt / 8.0 * 2f32.powi(-6)
    } else {
        s * (1.0 + mt / 8.0) * 2f32.powi(e - 7)
    }
}

/// Round a non-negative value to E4M3 (nearest, ties to even code, saturating at 448).
fn e4m3_rne(x: f32) -> f32 {
    let mut best = (f32::INFINITY, 0u8);
    for c in 0u8..=126 {
        let v = e4m3_dec(c);
        let d = (v - x).abs();
        if d < best.0 || (d == best.0 && c % 2 == 0) {
            best = (d, c);
        }
    }
    e4m3_dec(best.1)
}

fn e2m1_rne(x: f32) -> f32 {
    let a = x.abs().min(6.0);
    let mut idx = 0usize;
    for i in 0..7 {
        let mid = (E2M1[i] + E2M1[i + 1]) / 2.0;
        if a > mid || (a == mid && i % 2 == 1) {
            idx = i + 1;
        }
    }
    E2M1[idx] * x.signum() * if x == 0.0 { 0.0 } else { 1.0 }
}

fn fake_quant(x: &[f32], s: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (o, g) in out.chunks_mut(16).zip(x.chunks(16)) {
        let amax = g.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let bs = e4m3_rne((amax / (6.0 * s)).min(448.0));
        let den = bs * s;
        for (oo, &v) in o.iter_mut().zip(g) {
            *oo = if den > 0.0 {
                e2m1_rne(v / den) * den
            } else {
                0.0
            };
        }
    }
    out
}

fn dequant_nvfp4(packed: &[u8], scale: &[u8], s2: f32, n: usize, k: usize) -> Vec<f32> {
    let mut w = vec![0f32; n * k];
    for r in 0..n {
        for j in 0..k / 2 {
            let b = packed[r * k / 2 + j];
            let sc = e4m3_dec(scale[r * k / 16 + j / 8]);
            for (q, nib) in [b & 0xF, b >> 4].into_iter().enumerate() {
                let v = E2M1[(nib & 7) as usize] * if nib & 8 != 0 { -1.0 } else { 1.0 };
                w[r * k + 2 * j + q] = v * sc * s2;
            }
        }
    }
    w
}

/// Oracle W4A4 routed-expert output (no shared expert) for rows `x` with routing ids / w.
type ExpertRef = (Vec<f32>, Vec<f32>, Vec<f32>, [f32; 3]);

fn w4a4_ref(md: &Model, l: usize, x: &[f32], ids: &[i32], wts: &[f32], topk: usize) -> Vec<f32> {
    let (h, it) = (HIDDEN, 512);
    let m = x.len() / h;
    let mut out = vec![0f32; m * h];
    let mut cache: HashMap<i32, ExpertRef> = HashMap::new();
    let mut experts: Vec<i32> = ids.to_vec();
    experts.sort();
    experts.dedup();
    for &e in &experts {
        let pe = format!("{PFX}layers.{l}.mlp.experts.{e}");
        let f = |n: &str| f32s(&md.ck.bytes(&format!("{pe}.{n}")))[0];
        let g = dequant_nvfp4(
            &md.ck.bytes(&format!("{pe}.gate_proj.weight")),
            &md.ck.bytes(&format!("{pe}.gate_proj.weight_scale")),
            f("gate_proj.weight_scale_2"),
            it,
            h,
        );
        let u = dequant_nvfp4(
            &md.ck.bytes(&format!("{pe}.up_proj.weight")),
            &md.ck.bytes(&format!("{pe}.up_proj.weight_scale")),
            f("up_proj.weight_scale_2"),
            it,
            h,
        );
        let d = dequant_nvfp4(
            &md.ck.bytes(&format!("{pe}.down_proj.weight")),
            &md.ck.bytes(&format!("{pe}.down_proj.weight_scale")),
            f("down_proj.weight_scale_2"),
            h,
            it,
        );
        cache.insert(
            e,
            (
                g,
                u,
                d,
                [
                    f("gate_proj.input_scale"),
                    f("up_proj.input_scale"),
                    f("down_proj.input_scale"),
                ],
            ),
        );
    }
    for r in 0..m {
        let xr = &x[r * h..(r + 1) * h];
        let mut slots: Vec<usize> = (0..topk).collect();
        slots.sort_by_key(|&k| ids[r * topk + k]);
        let mut acc = vec![0f32; h];
        for k in slots {
            let (g, u, d, s) = &cache[&ids[r * topk + k]];
            let xg = fake_quant(xr, s[0]);
            let xu = fake_quant(xr, s[1]);
            let act: Vec<f32> = (0..it)
                .map(|j| {
                    let gv = rbf(dot(&xg, &g[j * h..(j + 1) * h]));
                    let uv = rbf(dot(&xu, &u[j * h..(j + 1) * h]));
                    rbf(rbf(gv / (1.0 + (-gv).exp())) * uv)
                })
                .collect();
            let aq = fake_quant(&act, s[2]);
            for (c, a) in acc.iter_mut().enumerate() {
                let y = rbf(dot(&aq, &d[c * it..(c + 1) * it]));
                *a = rbf(*a + rbf(y * wts[r * topk + k]));
            }
        }
        out[r * h..(r + 1) * h].copy_from_slice(&acc);
    }
    out
}

// =========================================================================== parity
#[test]
fn qwen4_parity_ops_t13() {
    let Some((g, md)) = setup() else { return };
    let fx = fixture();
    let ids64 = i64s(&fx.bytes("prompt_ids"));
    let m = ids64.len();
    let ids32: Vec<i32> = ids64.iter().map(|&v| v as i32).collect();
    let ids = up(&as_bytes(&ids32));
    let mut rep = Report::new();
    let fxb = |n: &str| up(&fx.bytes(n));
    let cmp_bf = |b: &DeviceBuffer, n: &str| compare(&g.dl_bf(p(b), fx.f32(n).len()), &fx.f32(n));
    const NORM: f64 = 0.99999;
    const GEMM: f64 = 0.9999;

    for &l in &[0usize, 1, 3] {
        let ahc = format!("layers.{l}.attn_hyper_connection");
        let mhc = format!("layers.{l}.mlp_hyper_connection");
        // ---- PLE (layer 1), from x_in
        let x_attn = if l == 1 {
            let st = PleState::new();
            let x = fxb("L1.x_in");
            let po = ple_prefill(&g, &md, 1, p(&x), p(&ids), m, &st);
            let rid = i64s(&g.dl(p(&po.row_ids), m * 16 * 8));
            let want = i64s(&fx.bytes("L1.ple_ids"));
            let bad = rid.iter().zip(&want).filter(|(a, b)| a != b).count();
            rep.exact(
                "L1.ple_ids",
                bad == 0,
                format!("{bad}/{} differ", want.len()),
            );
            let emb = g.dl_u16(p(&po.emb), m * 2048);
            let wemb = u16s(&fx.bytes("L1.ple_emb"));
            let bad = emb.iter().zip(&wemb).filter(|(a, b)| a != b).count();
            rep.exact(
                "L1.ple_emb (fp8 gather)",
                bad == 0,
                format!("{bad}/{} differ", wemb.len()),
            );
            rep.check(
                "L1.ple_gate",
                compare(&g.dl_f32(p(&po.gate), m * 4), &fx.f32("L1.ple_gate")),
                NORM,
                Some(ULP_FRAC),
                None,
            );
            rep.check(
                "L1.ple_out (gate+norm+conv)",
                cmp_bf(&po.ple_out, "L1.ple_out"),
                NORM,
                Some(ULP_FRAC),
                None,
            );
            let (mixed_ch, _) = hc_mix(&g, &md, &ahc, p(&x), m);
            rep.check(
                "L1.attn_in chained after our PLE",
                cmp_bf(&mixed_ch, "L1.attn_in"),
                NORM,
                None,
                None,
            );
            // op-level input: the oracle's x + ple_out (one BF16 add)
            let xi = fx.f32("L1.x_in");
            let po_f = fx.f32("L1.ple_out");
            let xa: Vec<f32> = xi.iter().zip(&po_f).map(|(&a, &b)| rbf(a + b)).collect();
            up(&bf_bytes(&xa))
        } else {
            fxb(&format!("L{l}.x_in"))
        };
        // ---- attention-side mix
        let (mixed, _) = hc_mix(&g, &md, &ahc, p(&x_attn), m);
        rep.check(
            &format!("L{l}.attn_in (rms + hc_mix)"),
            cmp_bf(&mixed, &format!("L{l}.attn_in")),
            NORM,
            Some(ULP_FRAC),
            None,
        );
        // ---- mixer block from the fixture input
        let h = fxb(&format!("L{l}.attn_in"));
        if l == 3 {
            let st = QsaState::new(64, SYN_BUDGET_BLOCKS);
            let o = qsa_prefill(&g, &md, l, p(&h), m, 0, &st);
            rep.check(
                "L3.qsa_block_keys",
                compare(
                    &g.dl_bf(p(&st.block_keys), 3 * 128),
                    &fx.f32("L3.qsa_block_keys"),
                ),
                NORM,
                Some(ULP_FRAC),
                None,
            );
            let cnt = g.dl_i32(p(&o.sel_cnt), m);
            let idx = g.dl_i32(p(&o.sel_idx), m * st.max_sel());
            let mut mat = vec![0u8; m * m];
            for r in 0..m {
                for j in 0..cnt[r] as usize {
                    mat[r * m + idx[r * st.max_sel() + j] as usize] = 1;
                }
            }
            let want = fx.bytes("L3.qsa_select");
            rep.exact("L3.qsa_select", mat == want, format!("counts {cnt:?}"));
            rep.check(
                "L3.attn_out (QSA + o_proj)",
                cmp_bf(&o.out, "L3.attn_out"),
                GEMM,
                None,
                Some(0.01),
            );
        } else {
            let st = DnState::new();
            let o = deltanet_prefill(&g, &md, l, p(&h), m, &st);
            rep.check(
                &format!("L{l}.attn_out (DeltaNet chunk64)"),
                cmp_bf(&o, &format!("L{l}.attn_out")),
                GEMM,
                None,
                Some(0.01),
            );
            // recurrent verify of the first 8 rows from a zero state vs the same chunked prefill
            let pj = dn_proj(&g, &md, l, p(&h), 8);
            let post = zeros(8 * DN_CONV_DIM * 2);
            let st2 = DnState::new();
            let cw = md.w(&format!("layers.{l}.linear_attn.conv1d.weight"));
            g.k.deltanet_conv_silu(&g.s, p(&pj.qkv_pre), p(&post), p(&st2.conv), cw, 8, None)
                .unwrap();
            let ov = zeros(8 * 4096 * 2);
            let ia = dn_in(&md, l, p(&post), &pj);
            g.k.deltanet_verify_m8(&g.s, &ia, p(&st2.ssm), p(&ov), 8)
                .unwrap();
            let oc = zeros(8 * 4096 * 2);
            let st3 = DnState::new();
            g.k.deltanet_prefill_chunk64(&g.s, &ia, p(&st3.ssm), p(&oc), 8)
                .unwrap();
            rep.check(
                &format!("L{l}.deltanet verify_m8 vs chunk64 (o)"),
                compare(&g.dl_bf(p(&ov), 8 * 4096), &g.dl_bf(p(&oc), 8 * 4096)),
                GEMM,
                None,
                None,
            );
            g.k.deltanet_commit_m8(&g.s, &ia, p(&st2.ssm), 8, Rows::Host(8))
                .unwrap();
            let n = DN_V_HEADS * 128 * 128;
            rep.check(
                &format!("L{l}.deltanet state commit_m8 vs chunk64"),
                compare(&g.dl_f32(p(&st2.ssm), n), &g.dl_f32(p(&st3.ssm), n)),
                GEMM,
                None,
                None,
            );
        }
        // ---- combine (fixture block output)
        let xin = g.clone_buf(&x_attn);
        let attn_out = fxb(&format!("L{l}.attn_out"));
        let normed_fx = {
            let (_, n) = hc_mix(&g, &md, &ahc, p(&xin), m);
            n
        };
        hc_combine(&g, &md, &ahc, p(&xin), p(&normed_fx), p(&attn_out), m);
        rep.check(
            &format!("L{l}.x_mid (hc_combine)"),
            cmp_bf(&xin, &format!("L{l}.x_mid")),
            NORM,
            Some(ULP_FRAC),
            None,
        );
        // ---- mlp mix
        let xm = fxb(&format!("L{l}.x_mid"));
        let (mixed2, normed2) = hc_mix(&g, &md, &mhc, p(&xm), m);
        rep.check(
            &format!("L{l}.mlp_in (rms + hc_mix)"),
            cmp_bf(&mixed2, &format!("L{l}.mlp_in")),
            NORM,
            Some(ULP_FRAC),
            None,
        );
        // ---- MoE (fixture input)
        let hm = fxb(&format!("L{l}.mlp_in"));
        let (out, mb) = moe_run(&g, &md, l, p(&hm), m, MoeMode::W4A16, true);
        rep.check(
            &format!("L{l}.moe_out (W4A16 + shared)"),
            cmp_bf(&out, &format!("L{l}.moe_out")),
            GEMM,
            None,
            Some(0.01),
        );
        let rid = g.dl_i32(mb.routing.topk_ids, m * 8);
        let rw = g.dl_bf(mb.routing.topk_w, m * 8);
        let xf = fx.f32(&format!("L{l}.mlp_in"));
        let (want_ids, want_w) = router_ref(
            &xf,
            &md.ck.f32(&format!("{PFX}layers.{l}.mlp.gate.weight")),
            md.n_experts(),
            8,
        );
        rep.exact(
            &format!("L{l}.router top-8 ids"),
            rid == want_ids,
            String::new(),
        );
        rep.check(
            &format!("L{l}.router weights"),
            compare(&rw, &want_w),
            NORM,
            Some(0.0),
            None,
        );
        let (out4, _) = moe_run(&g, &md, l, p(&hm), m, MoeMode::W4A4, false);
        let want4 = w4a4_ref(&md, l, &xf, &want_ids, &want_w, 8);
        rep.check(
            &format!("L{l}.moe routed W4A4 vs oracle w4a4"),
            compare(&g.dl_bf(p(&out4), m * HIDDEN), &want4),
            0.999,
            None,
            None,
        );
        // ---- final combine
        let xo = fxb(&format!("L{l}.x_mid"));
        let mo = fxb(&format!("L{l}.moe_out"));
        hc_combine(&g, &md, &mhc, p(&xo), p(&normed2), p(&mo), m);
        rep.check(
            &format!("L{l}.x_out (hc_combine)"),
            cmp_bf(&xo, &format!("L{l}.x_out")),
            NORM,
            Some(ULP_FRAC),
            None,
        );
    }

    // ---- full 6-layer forward from token ids (chained kernels), final mixer and logits
    let x = zeros(m * RESID * 2);
    g.k.embed_repeat4(&g.s, p(&ids), md.w("embed_tokens.weight"), p(&x), m, HIDDEN)
        .unwrap();
    let ple_st = PleState::new();
    for l in 0..6 {
        let ahc = format!("layers.{l}.attn_hyper_connection");
        let mhc = format!("layers.{l}.mlp_hyper_connection");
        if l == 1 {
            ple_prefill(&g, &md, 1, p(&x), p(&ids), m, &ple_st);
        }
        let (h, normed) = hc_mix(&g, &md, &ahc, p(&x), m);
        let o = if l == 3 || l == 5 {
            qsa_prefill(
                &g,
                &md,
                l,
                p(&h),
                m,
                0,
                &QsaState::new(64, SYN_BUDGET_BLOCKS),
            )
            .out
        } else {
            deltanet_prefill(&g, &md, l, p(&h), m, &DnState::new())
        };
        hc_combine(&g, &md, &ahc, p(&x), p(&normed), p(&o), m);
        let (h2, normed2) = hc_mix(&g, &md, &mhc, p(&x), m);
        let (mo, _) = moe_run(&g, &md, l, p(&h2), m, MoeMode::W4A16, true);
        hc_combine(&g, &md, &mhc, p(&x), p(&normed2), p(&mo), m);
        if [0, 1, 3].contains(&l) {
            rep.check(
                &format!("chain L{l}.x_out"),
                cmp_bf(&x, &format!("L{l}.x_out")),
                0.999,
                None,
                None,
            );
        }
    }
    let (fin, _) = hc_mix(&g, &md, "hyper_connection_mixer", p(&x), m);
    rep.check(
        "chain final_hidden (mixer)",
        cmp_bf(&fin, "final_hidden"),
        0.999,
        None,
        None,
    );
    let logits = g.linear(p(&fin), md.w("lm_head.weight"), m, 8192, HIDDEN);
    let lg = g.dl_bf(p(&logits), m * 8192);
    let wl = fx.f32("logits");
    rep.check("chain logits", compare(&lg, &wl), 0.999, None, None);
    let am = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0, f32::MIN), |a, (i, &x)| if x > a.1 { (i, x) } else { a })
            .0
    };
    let agree = (0..m)
        .filter(|&r| am(&lg[r * 8192..(r + 1) * 8192]) == am(&wl[r * 8192..(r + 1) * 8192]))
        .count();
    println!("chain logits top-1 agreement {agree}/{m}");
    rep.finish();
}

// =========================================================================== QSA selection vs CPU (block dropping)
#[test]
fn qwen4_qsa_select_topk_vs_cpu() {
    let Some((g, md)) = setup() else { return };
    let mut rep = Report::new();
    for &(base, budget) in &[(300usize, 16usize), (301, 16), (8000, 512), (2050, 512)] {
        let m = 8;
        let st = QsaState::new(base + m + 8, budget);
        let mut rng = Rng(0x5EED ^ base as u64);
        // random committed block keys (the launch materializes the blocks it completes)
        let nb = base / 4;
        let bk = rng.bf_vec(nb * 128, 1.0);
        copy_to_device_sync(p(&st.block_keys), &bf_bytes(&bk)).unwrap();
        let h = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));
        let pj = qsa_proj(&g, &md, 3, p(&h), m);
        let o = qsa_run(
            &g,
            &md,
            3,
            &pj,
            0,
            m,
            Pos::Host(base as i32),
            &st,
            p(&st.tail),
        );
        // reference from the GPU's iq / block keys
        let iq = zeros(m * 512 * 2);
        let pre = Qwen4Kernels::load().unwrap();
        pre.qsa_indexer_and_select(
            &g.s,
            p(&pj.iqk),
            p(&iq),
            &QsaIndexer {
                q_ln: md.w("layers.3.self_attn.indexer.q_layernorm.weight"),
                k_ln: md.w("layers.3.self_attn.indexer.k_layernorm.weight"),
                block_keys: p(&st.block_keys),
                raw_tail: p(&st.tail),
                scores: p(&zeros(m * st.max_blocks * 4)),
                max_blocks: st.max_blocks as i32,
                budget_blocks: budget as i32,
            },
            &QsaSelection {
                idx: p(&zeros(m * st.max_sel() * 4)),
                count: p(&zeros(m * 4)),
                max_sel: st.max_sel() as i32,
            },
            m,
            Pos::Host(base as i32),
            THETA,
            EPS,
        )
        .unwrap();
        let iqf = g.dl_bf(p(&iq), m * 512);
        let bkf = g.dl_bf(p(&st.block_keys), st.max_blocks * 128);
        let cnt = g.dl_i32(p(&o.sel_cnt), m);
        let idx = g.dl_i32(p(&o.sel_idx), m * st.max_sel());
        let mut ok = true;
        for r in 0..m {
            let pos = base + r;
            let c = (pos + 1) / 4;
            let sc: Vec<f32> = (0..c)
                .map(|b| {
                    (0..4)
                        .map(|hh| {
                            dot(
                                &iqf[(r * 4 + hh) * 128..(r * 4 + hh + 1) * 128],
                                &bkf[b * 128..(b + 1) * 128],
                            )
                            .max(0.0)
                        })
                        .sum::<f32>()
                        / 128f32.sqrt()
                })
                .collect();
            let mut ord: Vec<usize> = (0..c).collect();
            ord.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap().then(a.cmp(&b)));
            let mut sel: Vec<usize> = ord[..budget.min(c)].to_vec();
            sel.sort();
            let mut want: Vec<i32> = sel
                .iter()
                .flat_map(|&b| (0..4).map(move |j| (4 * b + j) as i32))
                .collect();
            want.extend((4 * c..=pos).map(|t| t as i32));
            let got = &idx[r * st.max_sel()..r * st.max_sel() + cnt[r] as usize];
            if got != want.as_slice() {
                ok = false;
                println!(
                    "row {r} pos {pos}: got {} keys, want {}",
                    got.len(),
                    want.len()
                );
            }
        }
        rep.exact(
            &format!(
                "qsa_select base {base} budget {budget} (C up to {})",
                (base + m) / 4
            ),
            ok,
            format!("counts {cnt:?}"),
        );
    }
    rep.finish();
}

// =========================================================================== M = 1 vs M = 8
struct Exact<'a> {
    g: &'a Gpu,
    rep: Report,
}

impl Exact<'_> {
    /// Row 0 of an M = 8 result vs the M = 1 result (`bytes` per row).
    fn row0(&mut self, name: &str, b8: u64, b1: u64, bytes: usize) {
        let a = self.g.dl(b8, bytes);
        let b = self.g.dl(b1, bytes);
        let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        self.rep
            .exact(name, bad == 0, format!("({bad}/{bytes} bytes differ)"));
    }
}

/// Warm a QSA state with a committed prefill of `n` random tokens.
fn qsa_warm(g: &Gpu, md: &Model, l: usize, n: usize, st: &QsaState, seed: u64) {
    let mut rng = Rng(seed);
    let h = up(&bf_bytes(&rng.bf_vec(n * HIDDEN, 1.0)));
    qsa_prefill(g, md, l, p(&h), n, 0, st);
}

/// Warm a DeltaNet state with a committed prefill of `n` random tokens.
fn dn_warm(g: &Gpu, md: &Model, l: usize, n: usize, st: &DnState, seed: u64) {
    let mut rng = Rng(seed);
    let h = up(&bf_bytes(&rng.bf_vec(n * HIDDEN, 1.0)));
    deltanet_prefill(g, md, l, p(&h), n, st);
}

#[test]
fn qwen4_hc_full_prefill_tile_matches_split_batches_bitexact() {
    let Some(g) = gpu() else { return };
    const ROWS: usize = 512;
    const HALF: usize = ROWS / 2;
    const BF16_BYTES: usize = std::mem::size_of::<u16>();
    let mut rng = Rng(0x4843_0512);
    let normed = up(&bf_bytes(&rng.bf_vec(ROWS * RESID, 2.0)));
    let down = up(&bf_bytes(&rng.bf_vec(HC_LOWRANK * RESID, 0.02)));
    let up_weights = up(&bf_bytes(&rng.bf_vec(RESID * HC_LOWRANK, 0.15)));
    let scratch = zeros(ROWS * HC_LOWRANK * BF16_BYTES);
    let full = zeros(ROWS * HIDDEN * BF16_BYTES);
    let split = zeros(ROWS * HIDDEN * BF16_BYTES);

    g.k.hc_mix(
        &g.s, p(&normed), p(&down), p(&up_weights), p(&scratch), p(&full), ROWS,
    )
    .unwrap();
    // The smaller launches use the reference path on the same input rows.
    for row in [0, HALF] {
        g.k.hc_mix(
            &g.s,
            p(&normed) + (row * RESID * BF16_BYTES) as u64,
            p(&down),
            p(&up_weights),
            p(&scratch),
            p(&split) + (row * HIDDEN * BF16_BYTES) as u64,
            HALF,
        )
        .unwrap();
    }

    let full = g.dl_u16(p(&full), ROWS * HIDDEN);
    let split = g.dl_u16(p(&split), ROWS * HIDDEN);
    if let Some((index, (got, want))) = full.iter().zip(&split).enumerate().find(|(_, (a, b))| a != b)
    {
        panic!(
            "HC mix differs at row {}, column {}: {got:#06x} != {want:#06x}",
            index / HIDDEN,
            index % HIDDEN,
        );
    }
}

#[test]
fn qwen4_w13_full_prefill_tile_matches_split_batches_bitexact() {
    let Some(g) = gpu() else { return };
    const ROWS: usize = 512;
    const INTER: usize = 512;
    const EXPERTS: usize = 11;
    const TOPK: usize = 2;
    let mut rng = Rng(0x5713_0512);
    let mut bank = Vec::new();
    let mut experts = rand_experts(&mut rng, EXPERTS, &mut bank);
    // Mix equal and distinct gate/up scales within the same launch.
    let scales: Vec<f32> = (0..EXPERTS)
        .flat_map(|e| {
            let gate = 0.0013 * (2 * e + 1) as f32;
            let up = if e % 2 == 0 { gate } else { 0.0013 * (2 * e + 2) as f32 };
            [gate, up]
        })
        .collect();
    let scales = up(&as_bytes(&scales));
    experts.w13_input_scale = p(&scales);
    let x = up(&bf_bytes(&rng.bf_vec(ROWS * HIDDEN, 3.0)));
    let deltas = up(&bf_bytes(&rng.bf_vec(ROWS * TOPK * 2 * INTER, 0.25)));
    // Keep hot experts, plus groups of 15, 16, 17 and zero pairs in one launch.
    let ids: Vec<i32> = (0..ROWS)
        .flat_map(|r| {
            let second = match r {
                0..15 => 7,
                15..31 => 8,
                31..48 => 9,
                _ => (r + 3) % 7,
            };
            [r % 7, second]
        })
        .map(|e| e as i32)
        .collect();

    let run = |start: usize, rows: usize, lora: bool, save_h: bool| {
        let b = moe_bufs(rows, TOPK, EXPERTS, INTER);
        let pairs = start * TOPK..(start + rows) * TOPK;
        copy_to_device_sync(b.routing.topk_ids, &as_bytes(&ids[pairs])).unwrap();
        g.k.moe_align(&g.s, &b.routing, rows, TOPK, EXPERTS).unwrap();
        let nbytes = rows * TOPK * INTER * 2;
        let h_out = save_h.then(|| zeros(nbytes));
        let delta = if lora {
            p(&deltas) + (start * TOPK * 2 * INTER * 2) as u64
        } else {
            0
        };
        g.k.moe_stage_lora(
            &g.s, MoeMode::W4A4, p(&x) + (start * HIDDEN * 2) as u64, &experts,
            &b.routing, &b.scratch, rows, TOPK, 1, delta, h_out.as_ref().map_or(0, p),
        ).unwrap();
        g.k.moe_stage(
            &g.s, MoeMode::W4A4, p(&x) + (start * HIDDEN * 2) as u64, &experts,
            &b.routing, &b.scratch, rows, TOPK, 2,
        ).unwrap();
        let mut outputs = vec![
            ("packed W2 input", INTER, g.dl(b.scratch.h, nbytes)),
            ("BF16 W2 output", HIDDEN, g.dl(b.scratch.y, rows * TOPK * HIDDEN * 2)),
        ];
        if let Some(h) = h_out {
            outputs.push(("BF16 h", INTER, g.dl(p(&h), nbytes)));
        }
        outputs
    };

    for (lora, save_h) in [(false, false), (false, true), (true, true)] {
        let full = run(0, ROWS, lora, save_h);
        // Compare both halves and every verification width, including the
        // first batch above the small-batch dispatch boundary.
        let splits = [(0, ROWS / 2), (ROWS / 2, ROWS / 2)]
            .into_iter()
            .chain((0..48).step_by(8).map(|start| (start, 8)))
            .chain((1..=9).map(|rows| (ROWS - rows, rows)));
        for (start, rows) in splits {
            let batch = run(start, rows, lora, save_h);
            for ((label, width, whole), (_, _, part)) in full.iter().zip(&batch) {
                let offset = start * TOPK * width * 2;
                let actual = &whole[offset..offset + part.len()];
                if let Some(byte) = actual.iter().zip(part).position(|(a, b)| a != b) {
                    panic!("{label}, LoRA={lora}, byte {}: {} != {}", offset + byte, actual[byte], part[byte]);
                }
            }
        }
    }
}

#[test]
fn qwen4_hc_wide_prefill_tiles_1024_2048_match_512_and_256_bitexact() {
    let Some(g) = gpu() else { return };
    const BF16_BYTES: usize = std::mem::size_of::<u16>();
    for rows in [1024usize, 2048] {
        let mut rng = Rng(0x4843_1024 ^ rows as u64);
        let normed = up(&bf_bytes(&rng.bf_vec(rows * RESID, 2.0)));
        let down = up(&bf_bytes(&rng.bf_vec(HC_LOWRANK * RESID, 0.02)));
        let up_weights = up(&bf_bytes(&rng.bf_vec(RESID * HC_LOWRANK, 0.15)));
        let scratch = zeros(rows * HC_LOWRANK * BF16_BYTES);
        let wide = zeros(rows * HIDDEN * BF16_BYTES);

        g.k.hc_mix(
            &g.s,
            p(&normed),
            p(&down),
            p(&up_weights),
            p(&scratch),
            p(&wide),
            rows,
        )
        .unwrap();
        let wide_bits = g.dl_u16(p(&wide), rows * HIDDEN);

        for chunk in [512usize, 256] {
            let split = zeros(rows * HIDDEN * BF16_BYTES);
            for row in (0..rows).step_by(chunk) {
                g.k.hc_mix(
                    &g.s,
                    p(&normed) + (row * RESID * BF16_BYTES) as u64,
                    p(&down),
                    p(&up_weights),
                    p(&scratch),
                    p(&split) + (row * HIDDEN * BF16_BYTES) as u64,
                    chunk,
                )
                .unwrap();
            }
            let split_bits = g.dl_u16(p(&split), rows * HIDDEN);
            if let Some((index, (got, want))) = wide_bits
                .iter()
                .zip(&split_bits)
                .enumerate()
                .find(|(_, (a, b))| a != b)
            {
                panic!(
                    "HC mix rows={rows} vs chunk={chunk} differs at row {}, col {}: {got:#06x} != {want:#06x}",
                    index / HIDDEN,
                    index % HIDDEN,
                );
            }
        }
    }
}

#[test]
fn qwen4_hc_stage3_all_paths_match_reference_bitexact() {
    let Some(g) = gpu() else { return };
    const BF16_BYTES: usize = std::mem::size_of::<u16>();
    const MAX_M: usize = 1025;
    let mut rng = Rng(0x4843_5733);
    let mut normed_f = rng.bf_vec(MAX_M * RESID, 2.0);
    // Inject explicit -0.0f values on row 0 across all 4 streams to exercise IEEE-754 -0.0f handling.
    for c in (0..HIDDEN).step_by(37) {
        for s in 0..HC {
            normed_f[s * HIDDEN + c] = -0.0f32;
        }
    }
    let normed = up(&bf_bytes(&normed_f));
    let down = up(&bf_bytes(&rng.bf_vec(HC_LOWRANK * RESID, 0.02)));
    let up_weights = up(&bf_bytes(&rng.bf_vec(RESID * HC_LOWRANK, 0.15)));

    for &m in &[
        0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 77, 256, 511, 512, 513,
        512 + 23, 512 + 24, 512 + 25, 1024, 1025,
    ] {
        let scratch_got = zeros(m.max(1) * HC_LOWRANK * BF16_BYTES);
        let scratch_ref = zeros(m.max(1) * HC_LOWRANK * BF16_BYTES);
        // A final group of eight may be padded internally, but must never store its padding.
        let out_bytes = m * HIDDEN * BF16_BYTES;
        let guard = 8 * HIDDEN * BF16_BYTES;
        let mixed_got = up(&vec![0xa5; out_bytes + guard]);
        let mixed_ref = zeros(m.max(1) * HIDDEN * BF16_BYTES);

        g.k.hc_mix(
            &g.s,
            p(&normed),
            p(&down),
            p(&up_weights),
            p(&scratch_got),
            p(&mixed_got),
            m,
        )
        .unwrap();
        g.k.hc_mix_reference(
            &g.s,
            p(&normed),
            p(&down),
            p(&up_weights),
            p(&scratch_ref),
            p(&mixed_ref),
            m,
        )
        .unwrap();

        let tail = g.dl(p(&mixed_got) + out_bytes as u64, guard);
        assert!(tail.iter().all(|&b| b == 0xa5), "hc_up_mix overran M={m}");
        if m == 0 {
            continue;
        }
        let s_got = g.dl_u16(p(&scratch_got), m * HC_LOWRANK);
        let s_ref = g.dl_u16(p(&scratch_ref), m * HC_LOWRANK);
        if let Some((idx, (a, b))) = s_got
            .iter()
            .zip(&s_ref)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            panic!(
                "Stage 3 hc_down m={m} differs at row {}, col {}: {a:#06x} != {b:#06x}",
                idx / HC_LOWRANK,
                idx % HC_LOWRANK
            );
        }
        let m_got = g.dl_u16(p(&mixed_got), m * HIDDEN);
        let m_ref = g.dl_u16(p(&mixed_ref), m * HIDDEN);
        if let Some((idx, (a, b))) = m_got
            .iter()
            .zip(&m_ref)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            panic!(
                "Stage 3 hc_up_mix m={m} differs at row {}, col {}: {a:#06x} != {b:#06x}",
                idx / HIDDEN,
                idx % HIDDEN
            );
        }
    }

    // Print isolated GPU kernel timings (reference vs Stage 3) across decode and prefill widths.
    for &(m, iters) in &[(1usize, 80usize), (3, 80), (8, 80), (512, 30), (1024, 20)] {
        let scratch = zeros(m * HC_LOWRANK * BF16_BYTES);
        let mixed = zeros(m * HIDDEN * BF16_BYTES);
        let ref_us = time_us(&g, iters, || {
            g.k.hc_mix_reference(
                &g.s,
                p(&normed),
                p(&down),
                p(&up_weights),
                p(&scratch),
                p(&mixed),
                m,
            )
            .unwrap()
        });
        let opt_us = time_us(&g, iters, || {
            g.k.hc_mix(
                &g.s,
                p(&normed),
                p(&down),
                p(&up_weights),
                p(&scratch),
                p(&mixed),
                m,
            )
            .unwrap()
        });
        println!(
            "Stage 3 hc_mix M={m:4}: ref {ref_us:7.2} us -> opt {opt_us:7.2} us ({:.2}x)",
            ref_us / opt_us
        );
    }
}

/// Phase 4 A1: the decode HC kernels (`m` = 1..=8) must stay byte-identical to the frozen
/// pre-Phase-4 kernels (`*_v0`). Also prints per-kernel DRAM bandwidth: the timed loop cycles
/// through `HC_DEC_COPIES` distinct weight sets (64 MiB total, > GB10's 24 MiB L2), like the 80
/// distinct HC weight pairs a real decode step streams.
const HC_DEC_COPIES: usize = 8;
const GB10_PEAK_GBS: f64 = 273.0;

#[test]
fn qwen4_hc_decode_kernels_match_v0_bitexact() {
    let Some(g) = gpu() else { return };
    const B: usize = std::mem::size_of::<u16>();
    let mut rng = Rng(0x4843_4445_4344);
    let mut normed_f = rng.bf_vec(8 * RESID, 2.0);
    for i in (0..8 * RESID).step_by(41) {
        normed_f[i] = -0.0f32;
    }
    for i in (5..8 * RESID).step_by(997) {
        normed_f[i] = 0.0f32;
    }
    let normed = up(&bf_bytes(&normed_f));
    // Weight scales span tiny/large dots so silu/sigmoid saturate on some outputs.
    let scales = [(0.02f32, 0.15f32), (0.002, 0.02), (0.2, 1.5), (0.05, 0.5)];
    let downs: Vec<DeviceBuffer> = (0..HC_DEC_COPIES)
        .map(|i| up(&bf_bytes(&rng.bf_vec(HC_LOWRANK * RESID, scales[i % 4].0))))
        .collect();
    let ups: Vec<DeviceBuffer> = (0..HC_DEC_COPIES)
        .map(|i| up(&bf_bytes(&rng.bf_vec(RESID * HC_LOWRANK, scales[i % 4].1))))
        .collect();
    let s_bytes = 8 * HC_LOWRANK * B;
    let x_bytes = 8 * HIDDEN * B;
    let guard = 4096;

    for m in 1..=8usize {
        for w in 0..HC_DEC_COPIES {
            let s_old = up(&vec![0x5a; s_bytes + guard]);
            let s_new = up(&vec![0x5a; s_bytes + guard]);
            g.k.hc_down_decode_v0(&g.s, p(&normed), p(&downs[w]), p(&s_old), m)
                .unwrap();
            g.k.hc_down_decode(&g.s, p(&normed), p(&downs[w]), p(&s_new), m)
                .unwrap();
            let (a, b) = (
                g.dl(p(&s_old), s_bytes + guard),
                g.dl(p(&s_new), s_bytes + guard),
            );
            if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
                panic!(
                    "hc_down_decode m={m} w={w}: byte {i} differs ({:#04x} vs {:#04x})",
                    a[i], b[i]
                );
            }
            let x_old = up(&vec![0xa5; x_bytes + guard]);
            let x_new = up(&vec![0xa5; x_bytes + guard]);
            g.k.hc_up_mix_decode_v0(&g.s, p(&s_old), p(&ups[w]), p(&normed), p(&x_old), m)
                .unwrap();
            g.k.hc_up_mix_decode(&g.s, p(&s_old), p(&ups[w]), p(&normed), p(&x_new), m)
                .unwrap();
            let (a, b) = (
                g.dl(p(&x_old), x_bytes + guard),
                g.dl(p(&x_new), x_bytes + guard),
            );
            if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
                panic!(
                    "hc_up_mix_decode m={m} w={w}: byte {i} differs ({:#04x} vs {:#04x})",
                    a[i], b[i]
                );
            }
        }
    }

    let scratch = zeros(s_bytes);
    let mixed = zeros(x_bytes);
    let w_bytes = (HC_LOWRANK * RESID * B) as f64;
    let gbs = |us: f64| w_bytes / (us * 1e3);
    let pct = |us: f64| 100.0 * gbs(us) / GB10_PEAK_GBS;
    // Median of 7 trials of 200 launches; old and new trials are interleaved.
    println!("hc decode (cold weights, {HC_DEC_COPIES} rotating 4 MiB sets, median of 7): us | GB/s | % of {GB10_PEAK_GBS} GB/s");
    for m in 1..=8usize {
        let mut it = 0usize;
        let mut t = [[0.0f64; 7]; 4];
        for trial in 0..7 {
            t[0][trial] = time_us(&g, 200, || {
                it += 1;
                g.k.hc_down_decode_v0(
                    &g.s,
                    p(&normed),
                    p(&downs[it % HC_DEC_COPIES]),
                    p(&scratch),
                    m,
                )
                .unwrap()
            });
            t[1][trial] = time_us(&g, 200, || {
                it += 1;
                g.k.hc_down_decode(
                    &g.s,
                    p(&normed),
                    p(&downs[it % HC_DEC_COPIES]),
                    p(&scratch),
                    m,
                )
                .unwrap()
            });
            t[2][trial] = time_us(&g, 200, || {
                it += 1;
                let w = &ups[it % HC_DEC_COPIES];
                g.k.hc_up_mix_decode_v0(&g.s, p(&scratch), p(w), p(&normed), p(&mixed), m)
                    .unwrap()
            });
            t[3][trial] = time_us(&g, 200, || {
                it += 1;
                let w = &ups[it % HC_DEC_COPIES];
                g.k.hc_up_mix_decode(&g.s, p(&scratch), p(w), p(&normed), p(&mixed), m)
                    .unwrap()
            });
        }
        let [d0, d1, u0, u1] = t.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[3]
        });
        println!(
            "  m={m}: down v0 {d0:6.2} us {:5.0} GB/s {:3.0}% -> new {d1:6.2} us {:5.0} GB/s {:3.0}% | \
             up_mix v0 {u0:6.2} us {:5.0} GB/s {:3.0}% -> new {u1:6.2} us {:5.0} GB/s {:3.0}%",
            gbs(d0), pct(d0), gbs(d1), pct(d1), gbs(u0), pct(u0), gbs(u1), pct(u1)
        );
    }
}

/// Paired back-to-back `hc_down_decode -> hc_up_mix_decode` PDL check:
/// verifies CUDA graph capture + replay bit-exactness against eager non-PDL,
/// and measures paired cold-weight latency (standard vs PDL) at m = 2..=8.
#[test]
fn qwen4_hc_decode_pdl_graph_and_timing() {
    let Some(g) = gpu() else { return };
    const B: usize = std::mem::size_of::<u16>();
    let mut rng = Rng(0x5044_4c5f_4843);
    let normed = up(&bf_bytes(&rng.bf_vec(8 * RESID, 2.0)));
    let downs: Vec<_> = (0..HC_DEC_COPIES).map(|_| up(&bf_bytes(&rng.bf_vec(HC_LOWRANK * RESID, 0.25)))).collect();
    let ups: Vec<_> = (0..HC_DEC_COPIES).map(|_| up(&bf_bytes(&rng.bf_vec(HC * HIDDEN * HC_LOWRANK, 0.25)))).collect();
    let scratch = zeros(8 * HC_LOWRANK * B);
    let ref_mixed = zeros(8 * HIDDEN * B);
    let pdl_mixed = zeros(8 * HIDDEN * B);

    println!("hc decode pair (down -> up_mix, cold weights, median of 7):");
    for m in 1..=8usize {
        // Eager non-PDL reference vs CUDA-graph-captured PDL.
        g.k.hc_down_decode(&g.s, p(&normed), p(&downs[0]), p(&scratch), m).unwrap();
        g.k.hc_up_mix_decode_no_pdl(&g.s, p(&scratch), p(&ups[0]), p(&normed), p(&ref_mixed), m).unwrap();
        let expected = g.dl(p(&ref_mixed), m * HIDDEN * B);

        let graph = bare_cuda::CudaGraphExec::capture(&g.s, || {
            g.k.hc_down_decode(&g.s, p(&normed), p(&downs[0]), p(&scratch), m)?;
            g.k.hc_up_mix_decode(&g.s, p(&scratch), p(&ups[0]), p(&normed), p(&pdl_mixed), m)
        })
        .unwrap();
        graph.launch(&g.s).unwrap();
        let actual = g.dl(p(&pdl_mixed), m * HIDDEN * B);
        assert!(expected == actual, "PDL graph mixed differs from non-PDL at m={m}");

        let mut t = [[0.0f64; 7]; 2];
        let mut it = 0usize;
        for trial in 0..7 {
            t[0][trial] = time_us(&g, 200, || {
                it += 1;
                let idx = it % HC_DEC_COPIES;
                g.k.hc_down_decode(&g.s, p(&normed), p(&downs[idx]), p(&scratch), m).unwrap();
                g.k.hc_up_mix_decode_no_pdl(&g.s, p(&scratch), p(&ups[idx]), p(&normed), p(&ref_mixed), m).unwrap();
            });
            t[1][trial] = time_us(&g, 200, || {
                it += 1;
                let idx = it % HC_DEC_COPIES;
                g.k.hc_down_decode(&g.s, p(&normed), p(&downs[idx]), p(&scratch), m).unwrap();
                g.k.hc_up_mix_decode(&g.s, p(&scratch), p(&ups[idx]), p(&normed), p(&pdl_mixed), m).unwrap();
            });
        }
        let [no_pdl, pdl] = t.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[3]
        });
        println!(
            "  m={m}: std {no_pdl:6.2} us -> pdl {pdl:6.2} us (delta {:+.2} us, {:.2}x)",
            pdl - no_pdl,
            no_pdl / pdl
        );
    }
}

/// The current prefill `hc_down` tiling (`qwen4_hc_down_silu_prefill_bf16`) against the
/// previous one (`qwen4_hc_down_silu_prefill_v1_bf16`): `t` scratch and `mixed` must match byte
/// for byte at every row count, including the 8 / 9 decode-prefill switch, the 319 / 320
/// v1-to-tiled switch and the 511 / 512 / 513 sub-slice boundary, for plain and
/// wide-dynamic-range inputs (with -0.0 entries).
#[test]
fn qwen4_hc_down_prefill_matches_v1_bitexact() {
    let Some(g) = gpu() else { return };
    const BF16_BYTES: usize = std::mem::size_of::<u16>();
    const MAX_M: usize = 1025;
    let rows: &[usize] = &[
        1, 7, 8, 9, 10, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 77, 255, 256, 257, 319, 320, 321,
        480, 500, 511, 512, 513, 535, 543, 544, 831, 832, 833, 1023, 1024, 1025,
    ];
    for wide in [false, true] {
        let mut rng = Rng(0x4844_0b17 ^ wide as u64);
        // Wide inputs scale each element by 2^e, e in [-12, 12], so partial sums of very
        // different magnitudes meet in the reduction tree and any reordering shows up.
        let mut spread = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let v = rng.f() * scale;
                    let e = if wide {
                        (rng.next() % 25) as i32 - 12
                    } else {
                        0
                    };
                    rbf(v * 2f32.powi(e))
                })
                .collect()
        };
        let mut normed_f = spread(MAX_M * RESID, 2.0);
        for c in (0..RESID).step_by(29) {
            normed_f[c] = -0.0;
            normed_f[RESID * 9 + c] = -0.0;
        }
        let mut down_f = spread(HC_LOWRANK * RESID, 0.02);
        for c in (0..RESID).step_by(31) {
            down_f[c] = -0.0;
        }
        let normed = up(&bf_bytes(&normed_f));
        let down = up(&bf_bytes(&down_f));
        let up_weights = up(&bf_bytes(&spread(RESID * HC_LOWRANK, 0.15)));
        for &m in rows {
            let scratch_new = zeros(m * HC_LOWRANK * BF16_BYTES);
            let scratch_old = zeros(m * HC_LOWRANK * BF16_BYTES);
            let out_bytes = m * HIDDEN * BF16_BYTES;
            let guard = 8 * HIDDEN * BF16_BYTES;
            let mixed_new = up(&vec![0xa5; out_bytes + guard]);
            let mixed_old = zeros(out_bytes);
            g.k.hc_mix(
                &g.s,
                p(&normed),
                p(&down),
                p(&up_weights),
                p(&scratch_new),
                p(&mixed_new),
                m,
            )
            .unwrap();
            g.k.hc_mix_prefill_v1(
                &g.s,
                p(&normed),
                p(&down),
                p(&up_weights),
                p(&scratch_old),
                p(&mixed_old),
                m,
            )
            .unwrap();
            // Also force the chain-tiled kernel below its 320-row dispatch threshold.
            let scratch_tiled = zeros(m * HC_LOWRANK * BF16_BYTES);
            let mixed_tiled = up(&vec![0xa5; out_bytes + guard]);
            g.k.hc_mix_prefill_tiled(
                &g.s,
                p(&normed),
                p(&down),
                p(&up_weights),
                p(&scratch_tiled),
                p(&mixed_tiled),
                m,
            )
            .unwrap();
            let t_old = g.dl_u16(p(&scratch_old), m * HC_LOWRANK);
            let x_old = g.dl_u16(p(&mixed_old), m * HIDDEN);
            for (label, scratch, mixed) in [
                ("auto", &scratch_new, &mixed_new),
                ("tiled", &scratch_tiled, &mixed_tiled),
            ] {
                let tail = g.dl(p(mixed) + out_bytes as u64, guard);
                assert!(
                    tail.iter().all(|&b| b == 0xa5),
                    "hc_mix {label} overran M={m}"
                );
                let t_new = g.dl_u16(p(scratch), m * HC_LOWRANK);
                if let Some((i, (a, b))) = t_new
                    .iter()
                    .zip(&t_old)
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                {
                    panic!(
                        "hc_down {label} wide={wide} M={m} differs at row {}, col {}: {a:#06x} != {b:#06x}",
                        i / HC_LOWRANK,
                        i % HC_LOWRANK
                    );
                }
                let x_new = g.dl_u16(p(mixed), m * HIDDEN);
                if let Some((i, (a, b))) = x_new
                    .iter()
                    .zip(&x_old)
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                {
                    panic!(
                        "hc_mix {label} wide={wide} M={m} differs at row {}, col {}: {a:#06x} != {b:#06x}",
                        i / HIDDEN,
                        i % HIDDEN
                    );
                }
            }
        }
        println!(
            "hc_down prefill v1 == auto == tiled, wide={wide}: {} row counts byte-identical",
            rows.len()
        );
    }

    // Timings: whole hc_mix (v1 vs current `hc_down`) up to a full 4096-row prefill pass.
    const T_M: usize = 4096;
    let mut rng = Rng(0x4844_7133);
    let normed = up(&bf_bytes(&rng.bf_vec(T_M * RESID, 2.0)));
    let down = up(&bf_bytes(&rng.bf_vec(HC_LOWRANK * RESID, 0.02)));
    let up_weights = up(&bf_bytes(&rng.bf_vec(RESID * HC_LOWRANK, 0.15)));
    let scratch = zeros(T_M * HC_LOWRANK * BF16_BYTES);
    let mixed = zeros(T_M * HIDDEN * BF16_BYTES);
    for &(m, iters) in &[
        (9usize, 60usize),
        (64, 60),
        (320, 40),
        (512, 30),
        (1024, 20),
        (4096, 8),
    ] {
        let run = |v1: bool| {
            time_us(&g, iters, || {
                let f = if v1 {
                    Qwen4Kernels::hc_mix_prefill_v1
                } else {
                    Qwen4Kernels::hc_mix
                };
                f(
                    &g.k,
                    &g.s,
                    p(&normed),
                    p(&down),
                    p(&up_weights),
                    p(&scratch),
                    p(&mixed),
                    m,
                )
                .unwrap()
            })
        };
        let (v1_a, new_a, new_b, v1_b) = (run(true), run(false), run(false), run(true));
        let (v1_us, new_us) = ((v1_a + v1_b) / 2.0, (new_a + new_b) / 2.0);
        println!(
            "hc_mix (v1 -> current hc_down) M={m:4}: {v1_us:8.1} us -> {new_us:8.1} us ({:.2}x)",
            v1_us / new_us
        );
    }
}

#[test]
fn qwen4_hc_combine_rmsnorm_matches_sequential_inplace_and_outofplace_bitexact() {
    let Some(g) = gpu() else { return };
    const BF16_BYTES: usize = std::mem::size_of::<u16>();
    const MAX_M: usize = 1024;
    let mut rng = Rng(0x4342_524D);
    let x_init = bf_bytes(&rng.bf_vec(MAX_M * RESID, 1.5));
    let normed_init = bf_bytes(&rng.bf_vec(MAX_M * RESID, 1.0));
    let block_out = up(&bf_bytes(&rng.bf_vec(MAX_M * HIDDEN, 0.8)));
    let inject = up(&bf_bytes(&rng.bf_vec(HC * RESID, 0.05)));
    let norm_w_2k = up(&bf_bytes(&rng.bf_vec(HIDDEN, 0.1)));
    let norm_w_8k = up(&bf_bytes(&rng.bf_vec(RESID, 0.1)));

    // Negative checks: invalid w_len must fail cleanly.
    let dummy = zeros(RESID * BF16_BYTES);
    for bad_wlen in [0usize, 2047, 3000, 16384] {
        assert!(
            g.k.hc_combine_rmsnorm(
                &g.s,
                p(&dummy),
                p(&dummy),
                p(&block_out),
                p(&inject),
                p(&norm_w_2k),
                bad_wlen,
                p(&dummy),
                1,
                EPS,
            )
            .is_err(),
            "expected invalid w_len={bad_wlen} to fail"
        );
    }

    for (w_len, norm_w) in [(HIDDEN, &norm_w_2k), (RESID, &norm_w_8k)] {
        for &m in &[1usize, 3, 8, 17, 64, 512, 1024] {
            let x_bytes = m * RESID * BF16_BYTES;
            // Reference sequential: hc_combine(x_seq, normed_seq) -> rmsnorm_1pw_grouped(x_seq -> normed_seq_out)
            let x_seq = up(&x_init[..x_bytes]);
            let normed_seq_in = up(&normed_init[..x_bytes]);
            let normed_seq_out = zeros(x_bytes);
            g.k.hc_combine(
                &g.s,
                p(&x_seq),
                p(&normed_seq_in),
                p(&block_out),
                p(&inject),
                m,
            )
            .unwrap();
            g.k.rmsnorm_1pw_grouped(
                &g.s,
                p(&x_seq),
                RESID,
                p(norm_w),
                w_len,
                p(&normed_seq_out),
                RESID,
                m,
                RESID,
                HIDDEN,
                EPS,
            )
            .unwrap();
            let want_x = g.dl(p(&x_seq), x_bytes);
            let want_n = g.dl(p(&normed_seq_out), x_bytes);

            // 1. Out-of-place fused
            let x_oop = up(&x_init[..x_bytes]);
            let n_oop_in = up(&normed_init[..x_bytes]);
            let n_oop_out = zeros(x_bytes);
            g.k.hc_combine_rmsnorm(
                &g.s,
                p(&x_oop),
                p(&n_oop_in),
                p(&block_out),
                p(&inject),
                p(norm_w),
                w_len,
                p(&n_oop_out),
                m,
                EPS,
            )
            .unwrap();
            assert_eq!(g.dl(p(&x_oop), x_bytes), want_x, "oop x differs m={m} w_len={w_len}");
            assert_eq!(
                g.dl(p(&n_oop_out), x_bytes),
                want_n,
                "oop normed differs m={m} w_len={w_len}"
            );

            // 2. In-place fused (`normed_out == normed_in`)
            let x_inp = up(&x_init[..x_bytes]);
            let n_inp = up(&normed_init[..x_bytes]);
            g.k.hc_combine_rmsnorm(
                &g.s,
                p(&x_inp),
                p(&n_inp),
                p(&block_out),
                p(&inject),
                p(norm_w),
                w_len,
                p(&n_inp),
                m,
                EPS,
            )
            .unwrap();
            assert_eq!(g.dl(p(&x_inp), x_bytes), want_x, "inplace x differs m={m} w_len={w_len}");
            assert_eq!(
                g.dl(p(&n_inp), x_bytes),
                want_n,
                "inplace normed differs m={m} w_len={w_len}"
            );
        }
    }

    for &(m, iters) in &[(1usize, 120usize), (3, 120), (8, 120), (512, 40), (1024, 30)] {
        let x_buf = up(&x_init[..m * RESID * BF16_BYTES]);
        let n_buf = up(&normed_init[..m * RESID * BF16_BYTES]);
        let seq_us = time_us(&g, iters, || {
            g.k.hc_combine(&g.s, p(&x_buf), p(&n_buf), p(&block_out), p(&inject), m)
                .unwrap();
            g.k.rmsnorm_1pw_grouped(
                &g.s,
                p(&x_buf),
                RESID,
                p(&norm_w_2k),
                HIDDEN,
                p(&n_buf),
                RESID,
                m,
                RESID,
                HIDDEN,
                EPS,
            )
            .unwrap();
        });
        let fused_us = time_us(&g, iters, || {
            g.k.hc_combine_rmsnorm(
                &g.s,
                p(&x_buf),
                p(&n_buf),
                p(&block_out),
                p(&inject),
                p(&norm_w_2k),
                HIDDEN,
                p(&n_buf),
                m,
                EPS,
            )
            .unwrap();
        });
        println!(
            "Stage 3 hc_combine+rmsnorm M={m:4}: seq {seq_us:7.2} us -> fused {fused_us:7.2} us ({:.2}x)",
            seq_us / fused_us
        );
    }
}

#[test]
fn qwen4_w13_wide_prefill_tiles_1024_2048_match_512_and_small_batches_bitexact() {
    let Some(g) = gpu() else { return };
    const INTER: usize = 512;
    const EXPERTS: usize = 16;
    const TOPK: usize = 8;
    for total_rows in [1024usize, 2048] {
        let mut rng = Rng(0x5713_1024 ^ total_rows as u64);
        let mut bank = Vec::new();
        let mut experts = rand_experts(&mut rng, EXPERTS, &mut bank);
        let scales: Vec<f32> = (0..EXPERTS)
            .flat_map(|e| {
                let gate = 0.0011 * (2 * e + 1) as f32;
                let up = if e % 2 == 0 {
                    gate
                } else {
                    0.0011 * (2 * e + 2) as f32
                };
                [gate, up]
            })
            .collect();
        let scales = up(&as_bytes(&scales));
        experts.w13_input_scale = p(&scales);
        let x = up(&bf_bytes(&rng.bf_vec(total_rows * HIDDEN, 3.0)));
        let deltas = up(&bf_bytes(&rng.bf_vec(total_rows * TOPK * 2 * INTER, 0.25)));
        let ids: Vec<i32> = (0..total_rows)
            .flat_map(|r| {
                (0..TOPK).map(move |k| ((r * 3 + k * 5 + (r / 64)) % EXPERTS) as i32)
            })
            .collect();

        let run = |start: usize, rows: usize, lora: bool, save_h: bool| {
            let b = moe_bufs(rows, TOPK, EXPERTS, INTER);
            let pairs = start * TOPK..(start + rows) * TOPK;
            copy_to_device_sync(b.routing.topk_ids, &as_bytes(&ids[pairs])).unwrap();
            g.k.moe_align(&g.s, &b.routing, rows, TOPK, EXPERTS)
                .unwrap();
            let nbytes = rows * TOPK * INTER * 2;
            let h_out = save_h.then(|| zeros(nbytes));
            let delta = if lora {
                p(&deltas) + (start * TOPK * 2 * INTER * 2) as u64
            } else {
                0
            };
            g.k.moe_stage_lora(
                &g.s,
                MoeMode::W4A4,
                p(&x) + (start * HIDDEN * 2) as u64,
                &experts,
                &b.routing,
                &b.scratch,
                rows,
                TOPK,
                1,
                delta,
                h_out.as_ref().map_or(0, p),
            )
            .unwrap();
            g.k.moe_stage(
                &g.s,
                MoeMode::W4A4,
                p(&x) + (start * HIDDEN * 2) as u64,
                &experts,
                &b.routing,
                &b.scratch,
                rows,
                TOPK,
                2,
            )
            .unwrap();
            let mut outputs = vec![
                ("packed W2 input", INTER, g.dl(b.scratch.h, nbytes)),
                (
                    "BF16 W2 output",
                    HIDDEN,
                    g.dl(b.scratch.y, rows * TOPK * HIDDEN * 2),
                ),
            ];
            if let Some(h) = h_out {
                outputs.push(("BF16 h", INTER, g.dl(p(&h), nbytes)));
            }
            outputs
        };

        for (lora, save_h) in [(false, false), (false, true), (true, true)] {
            let wide = run(0, total_rows, lora, save_h);
            let mut splits: Vec<(usize, usize)> = (0..total_rows)
                .step_by(512)
                .map(|s| (s, 512))
                .chain((0..total_rows).step_by(256).map(|s| (s, 256)))
                .chain((1..=9).map(|rows| (total_rows - rows, rows)))
                .collect();
            splits.dedup();
            for (start, rows) in splits {
                let batch = run(start, rows, lora, save_h);
                for ((label, width, whole), (_, _, part)) in wide.iter().zip(&batch) {
                    let offset = start * TOPK * width * 2;
                    let actual = &whole[offset..offset + part.len()];
                    if let Some(byte) = actual.iter().zip(part).position(|(a, b)| a != b) {
                        panic!(
                            "total_rows={total_rows} split=({start},{rows}) {label}, LoRA={lora}, byte {}: {} != {}",
                            offset + byte,
                            actual[byte],
                            part[byte]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn qwen4_m1_vs_m8_bitexact() {
    let Some((g, md)) = setup() else { return };
    let mut ex = Exact {
        g: &g,
        rep: Report::new(),
    };
    let mut rng = Rng(0xC0FFEE);
    let g = &g;
    let m = 8;
    let ids: Vec<i32> = (0..m)
        .map(|i| {
            if i == 3 {
                8188
            } else {
                (rng.next() % 8188) as i32
            }
        })
        .collect();
    let ids_b = up(&as_bytes(&ids));
    let x = up(&bf_bytes(&rng.bf_vec(m * RESID, 2.0)));
    let h = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));

    // embedding
    let (e8, e1) = (zeros(m * RESID * 2), zeros(RESID * 2));
    g.k.embed_repeat4(
        &g.s,
        p(&ids_b),
        md.w("embed_tokens.weight"),
        p(&e8),
        m,
        HIDDEN,
    )
    .unwrap();
    g.k.embed_repeat4(
        &g.s,
        p(&ids_b),
        md.w("embed_tokens.weight"),
        p(&e1),
        1,
        HIDDEN,
    )
    .unwrap();
    ex.row0("embed_repeat4", p(&e8), p(&e1), RESID * 2);
    // norms
    let hcn = md.w("layers.0.attn_hyper_connection.hc_norm.weight");
    let (n8, n1) = (
        g.rms(p(&x), hcn, RESID, m, RESID, HIDDEN),
        g.rms(p(&x), hcn, RESID, 1, RESID, HIDDEN),
    );
    ex.row0("rmsnorm_1pw group 2048", p(&n8), p(&n1), RESID * 2);
    let qn = md.w("layers.3.self_attn.q_norm.weight");
    let (a8, a1) = (
        g.rms(p(&x), qn, 256, m, 4096, 256),
        g.rms(p(&x), qn, 256, 1, 4096, 256),
    );
    ex.row0("rmsnorm_1pw group 256", p(&a8), p(&a1), 4096 * 2);
    let iqn = md.w("layers.3.self_attn.indexer.q_layernorm.weight");
    let (b8, b1) = (
        g.rms(p(&x), iqn, 128, m, 512, 128),
        g.rms(p(&x), iqn, 128, 1, 512, 128),
    );
    ex.row0("rmsnorm_1pw group 128", p(&b8), p(&b1), 512 * 2);
    let z = up(&bf_bytes(&rng.bf_vec(m * 4096, 3.0)));
    let (y8, y1) = (zeros(m * 4096 * 2), zeros(4096 * 2));
    let nw = md.w("layers.0.linear_attn.norm.weight");
    g.k.rmsnorm_gated_sigmoid(&g.s, p(&x), p(&z), nw, p(&y8), m, EPS)
        .unwrap();
    g.k.rmsnorm_gated_sigmoid(&g.s, p(&x), p(&z), nw, p(&y1), 1, EPS)
        .unwrap();
    ex.row0("rmsnorm_gated_sigmoid", p(&y8), p(&y1), 4096 * 2);
    // gemv
    let w = md.w("layers.0.linear_attn.in_proj_z.weight");
    let (l8, l1) = (
        g.linear(p(&h), w, m, 4096, HIDDEN),
        g.linear(p(&h), w, 1, 4096, HIDDEN),
    );
    ex.row0("gemv_bf16", p(&l8), p(&l1), 4096 * 2);
    // hyper-connections
    let pfx = "layers.0.attn_hyper_connection";
    let (m8, nn8) = hc_mix(g, &md, pfx, p(&x), m);
    let (m1, nn1) = hc_mix(g, &md, pfx, p(&x), 1);
    ex.row0("hc_mix", p(&m8), p(&m1), HIDDEN * 2);
    let (x8, x1) = (g.clone_buf(&x), g.clone_buf(&x));
    hc_combine(g, &md, pfx, p(&x8), p(&nn8), p(&h), m);
    hc_combine(g, &md, pfx, p(&x1), p(&nn1), p(&h), 1);
    ex.row0("hc_combine", p(&x8), p(&x1), RESID * 2);

    // PLE (non-committing, same committed state)
    let tab = md.ple_table(1);
    let st = PleState::new();
    let (emb8, emb1, r8, r1) = (zeros(m * 4096), zeros(4096), zeros(m * 128), zeros(128));
    g.k.ple_hash_gather(
        &g.s,
        &tab,
        p(&st.hist),
        p(&ids_b),
        m,
        p(&r8),
        p(&emb8),
        false,
    )
    .unwrap();
    g.k.ple_hash_gather(
        &g.s,
        &tab,
        p(&st.hist),
        p(&ids_b),
        1,
        p(&r1),
        p(&emb1),
        false,
    )
    .unwrap();
    ex.row0("ple_hash_gather emb", p(&emb8), p(&emb1), 4096);
    ex.row0("ple_hash_gather row ids", p(&r8), p(&r1), 128);
    let conv = up(&bf_bytes(&rng.bf_vec(PLE_CONV_STATE * RESID, 1.0)));
    let kn = up(&bf_bytes(&rng.bf_vec(m * RESID, 1.0)));
    let v = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));
    let pw = |n: &str| md.w(&format!("layers.1.ple.{n}.weight"));
    let run_ple = |mm: usize, xx: &DeviceBuffer| {
        let (nr, gt, po) = (zeros(mm * RESID * 2), zeros(mm * 16), zeros(mm * RESID * 2));
        g.k.ple_gate_conv_add(
            &g.s,
            p(&n8),
            p(&kn),
            p(&v),
            pw("norm_conv"),
            pw("conv1d"),
            p(&conv),
            p(&nr),
            p(&gt),
            p(xx),
            p(&po),
            mm,
            EPS,
            None,
        )
        .unwrap();
        (nr, gt, po)
    };
    let (xp8, xp1) = (g.clone_buf(&x), g.clone_buf(&x));
    let (_, gt8, po8) = run_ple(m, &xp8);
    let (_, gt1, po1) = run_ple(1, &xp1);
    ex.row0("ple_gate_conv_add gate", p(&gt8), p(&gt1), 16);
    ex.row0("ple_gate_conv_add out", p(&po8), p(&po1), RESID * 2);
    ex.row0("ple_gate_conv_add x", p(&xp8), p(&xp1), RESID * 2);

    // DeltaNet
    let dst = DnState::new();
    dn_warm(g, &md, 0, 37, &dst, 7);
    let pj = dn_proj(g, &md, 0, p(&h), m);
    let cw = md.w("layers.0.linear_attn.conv1d.weight");
    let (c8, c1) = (zeros(m * DN_CONV_DIM * 2), zeros(DN_CONV_DIM * 2));
    g.k.deltanet_conv_silu(&g.s, p(&pj.qkv_pre), p(&c8), p(&dst.conv), cw, m, None)
        .unwrap();
    g.k.deltanet_conv_silu(&g.s, p(&pj.qkv_pre), p(&c1), p(&dst.conv), cw, 1, None)
        .unwrap();
    ex.row0("deltanet_conv_silu", p(&c8), p(&c1), DN_CONV_DIM * 2);
    let inp = dn_in(&md, 0, p(&c8), &pj);
    let (o8, o1) = (zeros(m * 8192), zeros(8192));
    g.k.deltanet_verify_m8(&g.s, &inp, p(&dst.ssm), p(&o8), m)
        .unwrap();
    g.k.deltanet_verify_m8(&g.s, &inp, p(&dst.ssm), p(&o1), 1)
        .unwrap();
    ex.row0("deltanet_verify_m8", p(&o8), p(&o1), 8192);
    let (s8, s1) = (g.clone_buf(&dst.ssm), g.clone_buf(&dst.ssm));
    let (q8, q1) = (zeros(m * 8192), zeros(8192));
    g.k.deltanet_prefill_chunk64(&g.s, &inp, p(&s8), p(&q8), m)
        .unwrap();
    g.k.deltanet_prefill_chunk64(&g.s, &inp, p(&s1), p(&q1), 1)
        .unwrap();
    ex.row0("deltanet_prefill_chunk64 (row 0)", p(&q8), p(&q1), 8192);

    // QSA (verify-style launches at pos 39 over a warmed cache; budget 16 blocks)
    let qst = QsaState::new(128, SYN_BUDGET_BLOCKS);
    qsa_warm(g, &md, 3, 39, &qst, 11);
    let qpj = qsa_proj(g, &md, 3, p(&h), m);
    let r8 = qsa_run(g, &md, 3, &qpj, 0, m, Pos::Host(39), &qst, p(&qst.tail));
    let r1 = qsa_run(g, &md, 3, &qpj, 0, 1, Pos::Host(39), &qst, p(&qst.tail));
    ex.row0("qsa_qkv_prep q", p(&r8.q_out), p(&r1.q_out), 8192);
    ex.row0("qsa_select count", p(&r8.sel_cnt), p(&r1.sel_cnt), 4);
    ex.row0(
        "qsa_select idx",
        p(&r8.sel_idx),
        p(&r1.sel_idx),
        qst.max_sel() * 4,
    );
    ex.row0("qsa_sparse_attn_gated", p(&r8.attn), p(&r1.attn), 8192);
    // paged cache (page 16, reversed page order) gives the same attention
    {
        let page = 16usize;
        let pages = 128 / page;
        let rowb = 2 * 256 * 2;
        let kc = g.dl(qst.cache.k, 128 * rowb);
        let vc = g.dl(qst.cache.v, 128 * rowb);
        let table: Vec<i32> = (0..pages as i32).rev().collect();
        let (mut kp, mut vp) = (vec![0u8; 128 * rowb], vec![0u8; 128 * rowb]);
        for pos in 0..128 {
            let dst = (table[pos / page] as usize * page + pos % page) * rowb;
            kp[dst..dst + rowb].copy_from_slice(&kc[pos * rowb..(pos + 1) * rowb]);
            vp[dst..dst + rowb].copy_from_slice(&vc[pos * rowb..(pos + 1) * rowb]);
        }
        let (kb, vb, tb) = (up(&kp), up(&vp), up(&as_bytes(&table)));
        let cache = QsaCache {
            k: p(&kb),
            v: p(&vb),
            block_table: p(&tb),
            page_size: page as i32,
        };
        let sel = QsaSelection {
            idx: p(&r8.sel_idx),
            count: p(&r8.sel_cnt),
            max_sel: qst.max_sel() as i32,
        };
        let splits = Qwen4Kernels::qsa_splits(qst.max_sel());
        let (op, ml, out) = (
            zeros(m * 16 * splits * 1024),
            zeros(m * 16 * splits * 8),
            zeros(m * 8192),
        );
        g.k.qsa_sparse_attn_gated(
            &g.s,
            p(&r8.q_out),
            p(&qpj.qg),
            &cache,
            &sel,
            p(&op),
            p(&ml),
            p(&out),
            m,
        )
        .unwrap();
        ex.row0(
            "qsa attn paged vs contiguous (all 8 rows)",
            p(&out),
            p(&r8.attn),
            m * 8192,
        );
    }

    // MoE
    for mode in [MoeMode::W4A16, MoeMode::W4A4] {
        let (o8, mb8) = moe_run(g, &md, 0, p(&h), m, mode, true);
        let (o1, mb1) = moe_run(g, &md, 0, p(&h), 1, mode, true);
        ex.row0(
            &format!("moe_router ids ({mode:?})"),
            mb8.routing.topk_ids,
            mb1.routing.topk_ids,
            32,
        );
        ex.row0(
            &format!("moe_router weights ({mode:?})"),
            mb8.routing.topk_w,
            mb1.routing.topk_w,
            16,
        );
        ex.row0(
            &format!("moe_forward out ({mode:?})"),
            p(&o8),
            p(&o1),
            HIDDEN * 2,
        );
    }
    ex.rep.finish();
}

// =========================================================================== rollback
#[test]
fn qwen4_rollback_verify_reject_commit() {
    let Some((g, md)) = setup() else { return };
    let g = &g;
    let mut rep = Report::new();
    let m = 8;
    let same = |rep: &mut Report, name: &str, a: &[u8], b: &[u8]| {
        let bad = a.iter().zip(b).filter(|(x, y)| x != y).count();
        if bad != 0 {
            rep.exact(name, false, format!("{bad}/{} bytes differ", a.len()));
        }
        bad == 0
    };
    let mut rng = Rng(0xBADC0DE);
    let ids: Vec<i32> = (0..m)
        .map(|i| {
            if i == 2 || i == 3 {
                8188
            } else {
                (rng.next() % 8188) as i32
            }
        })
        .collect();
    let ids_b = up(&as_bytes(&ids));
    let x0 = up(&bf_bytes(&rng.bf_vec(m * RESID, 2.0)));
    let h = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));
    let qn = up(&bf_bytes(&rng.bf_vec(m * RESID, 1.0)));
    let kn = up(&bf_bytes(&rng.bf_vec(m * RESID, 1.0)));
    let v = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));
    let tab = md.ple_table(1);
    let pw = |n: &str| md.w(&format!("layers.1.ple.{n}.weight"));
    let conv0 = bf_bytes(&rng.bf_vec(PLE_CONV_STATE * RESID, 1.0));
    let dn0 = DnState::new();
    dn_warm(g, &md, 0, 29, &dn0, 3);
    let pj = dn_proj(g, &md, 0, p(&h), m);
    let cw = md.w("layers.0.linear_attn.conv1d.weight");
    let base = 41usize; // QSA committed length (41 % 4 = 1: tail entry present)
    let q0 = QsaState::new(128, SYN_BUDGET_BLOCKS);
    qsa_warm(g, &md, 3, base, &q0, 5);
    let qpj = qsa_proj(g, &md, 3, p(&h), m);
    let rowb = 2 * 256 * 2;

    for k in 0..=m {
        let dev_k = up(&as_bytes(&[k as i32]));
        let acc = if k % 2 == 1 {
            Rows::Device(p(&dev_k))
        } else {
            Rows::Host(k as i32)
        };
        let mut ok = true;
        // ---------------- PLE
        {
            let (ha, hb) = (up(&as_bytes(&[8188u32, 77])), up(&as_bytes(&[8188u32, 77])));
            let (ca, cb) = (up(&conv0), up(&conv0));
            let (xa, xb) = (g.clone_buf(&x0), g.clone_buf(&x0));
            let (ea, eb) = (zeros(m * 4096), zeros(m * 4096));
            let (nra, gta) = (zeros(m * RESID * 2), zeros(m * 16));
            g.k.ple_hash_gather(&g.s, &tab, p(&ha), p(&ids_b), m, 0, p(&ea), false)
                .unwrap();
            g.k.ple_gate_conv_add(
                &g.s,
                p(&qn),
                p(&kn),
                p(&v),
                pw("norm_conv"),
                pw("conv1d"),
                p(&ca),
                p(&nra),
                p(&gta),
                p(&xa),
                0,
                m,
                EPS,
                None,
            )
            .unwrap();
            ok &= same(
                &mut rep,
                "ple verify left hist untouched",
                &g.dl(p(&ha), 8),
                &as_bytes(&[8188u32, 77]),
            );
            ok &= same(
                &mut rep,
                "ple verify left conv untouched",
                &g.dl(p(&ca), conv0.len()),
                &conv0,
            );
            g.k.ple_commit_state(&g.s, p(&ha), p(&ca), p(&ids_b), p(&nra), acc)
                .unwrap();
            for t in 0..k {
                let off = |b: &DeviceBuffer, w: usize| p(b) + (t * w) as u64;
                let (nr, gt) = (zeros(RESID * 2), zeros(16));
                g.k.ple_hash_gather(
                    &g.s,
                    &tab,
                    p(&hb),
                    off(&ids_b, 4),
                    1,
                    0,
                    off(&eb, 4096),
                    true,
                )
                .unwrap();
                g.k.ple_gate_conv_add(
                    &g.s,
                    off(&qn, RESID * 2),
                    off(&kn, RESID * 2),
                    off(&v, HIDDEN * 2),
                    pw("norm_conv"),
                    pw("conv1d"),
                    p(&cb),
                    p(&nr),
                    p(&gt),
                    off(&xb, RESID * 2),
                    0,
                    1,
                    EPS,
                    Some(Rows::Host(1)),
                )
                .unwrap();
            }
            ok &= same(
                &mut rep,
                &format!("ple hist k={k}"),
                &g.dl(p(&ha), 8),
                &g.dl(p(&hb), 8),
            );
            ok &= same(
                &mut rep,
                &format!("ple conv k={k}"),
                &g.dl(p(&ca), conv0.len()),
                &g.dl(p(&cb), conv0.len()),
            );
            ok &= same(
                &mut rep,
                &format!("ple emb rows k={k}"),
                &g.dl(p(&ea), k * 4096),
                &g.dl(p(&eb), k * 4096),
            );
            ok &= same(
                &mut rep,
                &format!("ple x rows k={k}"),
                &g.dl(p(&xa), k * RESID * 2),
                &g.dl(p(&xb), k * RESID * 2),
            );
        }
        // ---------------- DeltaNet
        {
            let (sa, sb) = (
                DnState {
                    conv: g.clone_buf(&dn0.conv),
                    ssm: g.clone_buf(&dn0.ssm),
                },
                DnState {
                    conv: g.clone_buf(&dn0.conv),
                    ssm: g.clone_buf(&dn0.ssm),
                },
            );
            let conv_before = g.dl(p(&sa.conv), 3 * DN_CONV_DIM * 2);
            let ssm_n = DN_V_HEADS * 128 * 128 * 4;
            let ssm_before = g.dl(p(&sa.ssm), ssm_n);
            let post = zeros(m * DN_CONV_DIM * 2);
            g.k.deltanet_conv_silu(&g.s, p(&pj.qkv_pre), p(&post), p(&sa.conv), cw, m, None)
                .unwrap();
            let oa = zeros(m * 8192);
            let ia = dn_in(&md, 0, p(&post), &pj);
            g.k.deltanet_verify_m8(&g.s, &ia, p(&sa.ssm), p(&oa), m)
                .unwrap();
            ok &= same(
                &mut rep,
                "deltanet verify left conv untouched",
                &g.dl(p(&sa.conv), conv_before.len()),
                &conv_before,
            );
            ok &= same(
                &mut rep,
                "deltanet verify left ssm untouched",
                &g.dl(p(&sa.ssm), ssm_n),
                &ssm_before,
            );
            g.k.deltanet_conv_commit(&g.s, p(&sa.conv), p(&pj.qkv_pre), acc)
                .unwrap();
            g.k.deltanet_commit_m8(&g.s, &ia, p(&sa.ssm), m, acc)
                .unwrap();
            let ob = zeros(m * 8192);
            for t in 0..k {
                let pt = zeros(DN_CONV_DIM * 2);
                let row = |b: &DeviceBuffer, w: usize| p(b) + (t * w) as u64;
                g.k.deltanet_conv_silu(
                    &g.s,
                    row(&pj.qkv_pre, DN_CONV_DIM * 2),
                    p(&pt),
                    p(&sb.conv),
                    cw,
                    1,
                    Some(Rows::Host(1)),
                )
                .unwrap();
                let mut ib = dn_in(&md, 0, p(&pt), &pj);
                ib.a = row(&pj.a, 64);
                ib.b = row(&pj.b, 64);
                g.k.deltanet_step_in_place(&g.s, &ib, p(&sb.ssm), row(&ob, 8192))
                    .unwrap();
            }
            ok &= same(
                &mut rep,
                &format!("deltanet conv k={k}"),
                &g.dl(p(&sa.conv), conv_before.len()),
                &g.dl(p(&sb.conv), conv_before.len()),
            );
            ok &= same(
                &mut rep,
                &format!("deltanet ssm k={k}"),
                &g.dl(p(&sa.ssm), ssm_n),
                &g.dl(p(&sb.ssm), ssm_n),
            );
            ok &= same(
                &mut rep,
                &format!("deltanet o rows k={k}"),
                &g.dl(p(&oa), k * 8192),
                &g.dl(p(&ob), k * 8192),
            );
        }
        // ---------------- QSA
        {
            let clone = |s: &QsaState| {
                let n = QsaState::new(128, SYN_BUDGET_BLOCKS);
                for (d, src) in [
                    (n.cache.k, s.cache.k),
                    (n.cache.v, s.cache.v),
                    (p(&n.block_keys), p(&s.block_keys)),
                    (p(&n.tail), p(&s.tail)),
                ] {
                    let len = if d == p(&n.tail) {
                        16 * 256
                    } else if d == p(&n.block_keys) {
                        32 * 256
                    } else {
                        128 * rowb
                    };
                    bare_cuda::copy_device_async(d, src, len, &g.s).unwrap();
                }
                g.sync();
                n
            };
            let (qa, qb) = (clone(&q0), clone(&q0));
            let kv_before = g.dl(qa.cache.k, base * rowb);
            let bk_before = g.dl(p(&qa.block_keys), base / 4 * 256);
            let tail_before = g.dl(p(&qa.tail), base % 4 * 256);
            let ra = qsa_run(
                g,
                &md,
                3,
                &qpj,
                0,
                m,
                Pos::Host(base as i32),
                &qa,
                p(&qa.tail),
            );
            ok &= same(
                &mut rep,
                "qsa verify left K rows < pos untouched",
                &g.dl(qa.cache.k, base * rowb),
                &kv_before,
            );
            ok &= same(
                &mut rep,
                "qsa verify left block keys untouched",
                &g.dl(p(&qa.block_keys), base / 4 * 256),
                &bk_before,
            );
            ok &= same(
                &mut rep,
                "qsa verify left committed tail untouched",
                &g.dl(p(&qa.tail), base % 4 * 256),
                &tail_before,
            );
            g.k.qsa_tail_commit(&g.s, p(&qa.tail), p(&qa.tail), Pos::Host(base as i32), acc)
                .unwrap();
            let mut outs_b = Vec::new();
            for t in 0..k {
                let rb = qsa_run(
                    g,
                    &md,
                    3,
                    &qpj,
                    t,
                    1,
                    Pos::Host((base + t) as i32),
                    &qb,
                    p(&qb.tail),
                );
                g.k.qsa_tail_commit(
                    &g.s,
                    p(&qb.tail),
                    p(&qb.tail),
                    Pos::Host((base + t) as i32),
                    Rows::Host(1),
                )
                .unwrap();
                outs_b.extend(g.dl(p(&rb.attn), 8192));
            }
            let nb = base + k;
            ok &= same(
                &mut rep,
                &format!("qsa K cache k={k}"),
                &g.dl(qa.cache.k, nb * rowb),
                &g.dl(qb.cache.k, nb * rowb),
            );
            ok &= same(
                &mut rep,
                &format!("qsa V cache k={k}"),
                &g.dl(qa.cache.v, nb * rowb),
                &g.dl(qb.cache.v, nb * rowb),
            );
            ok &= same(
                &mut rep,
                &format!("qsa block keys k={k}"),
                &g.dl(p(&qa.block_keys), nb / 4 * 256),
                &g.dl(p(&qb.block_keys), nb / 4 * 256),
            );
            ok &= same(
                &mut rep,
                &format!("qsa tail k={k}"),
                &g.dl(p(&qa.tail), nb % 4 * 256),
                &g.dl(p(&qb.tail), nb % 4 * 256),
            );
            ok &= same(
                &mut rep,
                &format!("qsa attn rows k={k}"),
                &g.dl(p(&ra.attn), k * 8192),
                &outs_b,
            );
        }
        rep.exact(
            &format!(
                "rollback k={k} ({})",
                if matches!(acc, Rows::Device(_)) {
                    "device len"
                } else {
                    "host len"
                }
            ),
            ok,
            String::from("PLE hist+conv, DeltaNet conv+ssm, QSA K/V+block keys+tail, outputs"),
        );
    }
    rep.finish();
}

// =========================================================================== benchmarks
fn time_us<F: FnMut()>(g: &Gpu, iters: usize, mut f: F) -> f64 {
    for _ in 0..3 {
        f();
    }
    let start = CudaEvent::new().unwrap();
    let end = CudaEvent::new().unwrap();
    start.record(&g.s).unwrap();
    for _ in 0..iters {
        f();
    }
    end.record(&g.s).unwrap();
    end.synchronize().unwrap();
    end.elapsed_ms(&start).unwrap() as f64 * 1000.0 / iters as f64
}

fn rand_bytes(rng: &mut Rng, n: usize, f: impl Fn(u64) -> u8) -> Vec<u8> {
    (0..n).map(|_| f(rng.next())).collect()
}

/// Random NVFP4 expert bank at the real shape (E experts, H 2048, I 512).
fn rand_experts(rng: &mut Rng, e: usize, bufs: &mut Vec<DeviceBuffer>) -> NvFp4Experts {
    let (h, it) = (HIDDEN, 512);
    let mut put = |v: Vec<u8>| {
        let b = up(&v);
        let ptr = p(&b);
        bufs.push(b);
        ptr
    };
    let scale = |x: u64| 0x30 + (x % 16) as u8; // ue4m3 ~0.5 .. 0.94
    NvFp4Experts {
        w13_packed: put(rand_bytes(rng, e * 2 * it * h / 2, |x| x as u8)),
        w13_scale: put(rand_bytes(rng, e * 2 * it * h / 16, scale)),
        w13_scale2: put(as_bytes(&vec![0.002f32; 2 * e])),
        w13_input_scale: put(as_bytes(&vec![0.0016f32; 2 * e])),
        w2_packed: put(rand_bytes(rng, e * h * it / 2, |x| x as u8)),
        w2_scale: put(rand_bytes(rng, e * h * it / 16, scale)),
        w2_scale2: put(as_bytes(&vec![0.002f32; e])),
        w2_input_scale: put(as_bytes(&vec![0.0075f32; e])),
        n_experts: e as i32,
        hidden: h as i32,
        inter: it as i32,
        w13_shared_input_scale: false,
    }
}

#[test]
#[ignore = "benchmark: cargo test -p bare-cuda --release --test qwen4_kbench -- --ignored --nocapture"]
fn qwen4_kbench_timings() {
    let Some((g, md)) = setup() else { return };
    let g = &g;
    let mut rng = Rng(0xBE7C4);
    let iters = 50;
    let mut rows: Vec<(String, f64, f64)> = Vec::new();
    let mut bufs = Vec::new();
    let exp256 = rand_experts(&mut rng, 256, &mut bufs);
    let router256 = up(&bf_bytes(&rng.bf_vec(256 * HIDDEN, 0.05)));
    let shared = md.moe(0).shared;
    // QSA state: 8196 committed tokens, real budget 512 blocks -> 2051 attended keys at pos 8195
    let qst = QsaState::new(8200, 512);
    copy_to_device_sync(qst.cache.k, &bf_bytes(&rng.bf_vec(8200 * 512, 1.0))).unwrap();
    copy_to_device_sync(qst.cache.v, &bf_bytes(&rng.bf_vec(8200 * 512, 1.0))).unwrap();
    copy_to_device_sync(p(&qst.block_keys), &bf_bytes(&rng.bf_vec(2050 * 128, 1.0))).unwrap();
    copy_to_device_sync(p(&qst.tail), &bf_bytes(&rng.bf_vec(16 * 128, 1.0))).unwrap();
    let tab = md.ple_table(1);
    let pw = |n: &str| md.w(&format!("layers.1.ple.{n}.weight"));
    for &m in &[1usize, 8] {
        let mut t: Vec<(String, f64)> = Vec::new();
        let x = up(&bf_bytes(&rng.bf_vec(m * RESID, 2.0)));
        let h = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));
        let normed = zeros(m * RESID * 2);
        let hcn = md.w("layers.0.attn_hyper_connection.hc_norm.weight");
        t.push((
            "rmsnorm_1pw 8192/g2048".into(),
            time_us(g, iters, || {
                g.k.rmsnorm_1pw_grouped(
                    &g.s,
                    p(&x),
                    RESID,
                    hcn,
                    RESID,
                    p(&normed),
                    RESID,
                    m,
                    RESID,
                    HIDDEN,
                    EPS,
                )
                .unwrap()
            }),
        ));
        let (tt, mixed) = (zeros(m * 512), zeros(m * HIDDEN * 2));
        let pfx = "layers.0.attn_hyper_connection";
        let (dw, uw, iw) = (
            md.w(&format!("{pfx}.input_mix_weight_down.weight")),
            md.w(&format!("{pfx}.input_mix_weight_up.weight")),
            md.w(&format!("{pfx}.block_inject_weight.weight")),
        );
        t.push((
            "hc_mix (down+silu, up+sigmoid+mean)".into(),
            time_us(g, iters, || {
                g.k.hc_mix(&g.s, p(&normed), dw, uw, p(&tt), p(&mixed), m)
                    .unwrap()
            }),
        ));
        t.push((
            "hc_combine".into(),
            time_us(g, iters, || {
                g.k.hc_combine(&g.s, p(&x), p(&normed), p(&h), iw, m)
                    .unwrap()
            }),
        ));
        // PLE
        let ids = up(&as_bytes(
            &(0..m as i32).map(|i| 100 + 37 * i).collect::<Vec<_>>(),
        ));
        let (hist, emb) = (up(&as_bytes(&[8188u32, 8188])), zeros(m * 4096));
        t.push((
            "ple_hash_gather (verify)".into(),
            time_us(g, iters, || {
                g.k.ple_hash_gather(&g.s, &tab, p(&hist), p(&ids), m, 0, p(&emb), false)
                    .unwrap()
            }),
        ));
        let (conv, nr, gt, v) = (
            zeros(9 * RESID * 2),
            zeros(m * RESID * 2),
            zeros(m * 16),
            up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0))),
        );
        t.push((
            "ple_gate_conv_add (verify)".into(),
            time_us(g, iters, || {
                g.k.ple_gate_conv_add(
                    &g.s,
                    p(&normed),
                    p(&normed),
                    p(&v),
                    pw("norm_conv"),
                    pw("conv1d"),
                    p(&conv),
                    p(&nr),
                    p(&gt),
                    p(&x),
                    0,
                    m,
                    EPS,
                    None,
                )
                .unwrap()
            }),
        ));
        // DeltaNet
        let dst = DnState::new();
        let pre = up(&bf_bytes(&rng.bf_vec(m * DN_CONV_DIM, 1.0)));
        let post = zeros(m * DN_CONV_DIM * 2);
        let cw = md.w("layers.0.linear_attn.conv1d.weight");
        t.push((
            "deltanet_conv_silu".into(),
            time_us(g, iters, || {
                g.k.deltanet_conv_silu(&g.s, p(&pre), p(&post), p(&dst.conv), cw, m, None)
                    .unwrap()
            }),
        ));
        let ab = up(&bf_bytes(&rng.bf_vec(m * 32, 1.0)));
        let inp = DeltaNetIn {
            qkv: p(&post),
            ld_qkv: DN_CONV_DIM as i32,
            a: p(&ab),
            b: p(&ab),
            ld_ab: 32,
            a_log: md.w("layers.0.linear_attn.A_log"),
            dt_bias: md.w("layers.0.linear_attn.dt_bias"),
        };
        let o = zeros(m * 8192);
        t.push((
            "deltanet_verify_m8".into(),
            time_us(g, iters, || {
                g.k.deltanet_verify_m8(&g.s, &inp, p(&dst.ssm), p(&o), m)
                    .unwrap()
            }),
        ));
        t.push((
            "deltanet_commit_m8 (all rows)".into(),
            time_us(g, iters, || {
                g.k.deltanet_commit_m8(&g.s, &inp, p(&dst.ssm), m, Rows::Host(m as i32))
                    .unwrap()
            }),
        ));
        // QSA at 2051 attended keys (pos 8195 - m + 1 .. 8195)
        let qpj = QsaProj {
            qg: up(&bf_bytes(&rng.bf_vec(m * 8192, 1.0))),
            kp: up(&bf_bytes(&rng.bf_vec(m * 512, 1.0))),
            vp: up(&bf_bytes(&rng.bf_vec(m * 512, 1.0))),
            iqk: up(&bf_bytes(&rng.bf_vec(m * 640, 1.0))),
        };
        let pos = Pos::Host((8196 - m) as i32);
        let wq = |n: &str| md.w(&format!("layers.3.self_attn.{n}.weight"));
        let q_out = zeros(m * 8192);
        t.push((
            "qsa_qkv_prep".into(),
            time_us(g, iters, || {
                g.k.qsa_qkv_prep(
                    &g.s,
                    p(&qpj.qg),
                    p(&qpj.kp),
                    p(&qpj.vp),
                    wq("q_norm"),
                    wq("k_norm"),
                    p(&q_out),
                    &qst.cache,
                    m,
                    pos,
                    THETA,
                    EPS,
                )
                .unwrap()
            }),
        ));
        let (iq, sc, si, scn) = (
            zeros(m * 1024),
            zeros(m * qst.max_blocks * 4),
            zeros(m * qst.max_sel() * 4),
            zeros(m * 4),
        );
        let idx = QsaIndexer {
            q_ln: wq("indexer.q_layernorm"),
            k_ln: wq("indexer.k_layernorm"),
            block_keys: p(&qst.block_keys),
            raw_tail: p(&qst.tail),
            scores: p(&sc),
            max_blocks: qst.max_blocks as i32,
            budget_blocks: 512,
        };
        let sel = QsaSelection {
            idx: p(&si),
            count: p(&scn),
            max_sel: qst.max_sel() as i32,
        };
        t.push((
            "qsa_indexer_and_select (C=2049, top 512)".into(),
            time_us(g, iters, || {
                g.k.qsa_indexer_and_select(
                    &g.s,
                    p(&qpj.iqk),
                    p(&iq),
                    &idx,
                    &sel,
                    m,
                    pos,
                    THETA,
                    EPS,
                )
                .unwrap()
            }),
        ));
        let cnt = g.dl_i32(p(&scn), m);
        let splits = Qwen4Kernels::qsa_splits(qst.max_sel());
        let (op, ml, out) = (
            zeros(m * 16 * splits * 1024),
            zeros(m * 16 * splits * 8),
            zeros(m * 8192),
        );
        t.push((
            format!("qsa_sparse_attn_gated ({} keys)", cnt[m - 1]),
            time_us(g, iters, || {
                g.k.qsa_sparse_attn_gated(
                    &g.s,
                    p(&q_out),
                    p(&qpj.qg),
                    &qst.cache,
                    &sel,
                    p(&op),
                    p(&ml),
                    p(&out),
                    m,
                )
                .unwrap()
            }),
        ));
        // MoE, 256 experts
        for topk in [8usize, 4] {
            let mb = moe_bufs(m, topk, 256, 512);
            let out = zeros(m * HIDDEN * 2);
            t.push((
                format!("moe_router E256 top{topk}"),
                time_us(g, iters, || {
                    g.k.moe_router(&g.s, p(&h), p(&router256), m, 256, topk, &mb.routing, 0)
                        .unwrap()
                }),
            ));
            for mode in [MoeMode::W4A16, MoeMode::W4A4] {
                g.k.moe_router(&g.s, p(&h), p(&router256), m, 256, topk, &mb.routing, 0)
                    .unwrap();
                g.k.moe_align(&g.s, &mb.routing, m, topk, 256).unwrap();
                let us = time_us(g, iters, || {
                    g.k.moe_experts(
                        &g.s,
                        mode,
                        p(&h),
                        &exp256,
                        &mb.routing,
                        &mb.scratch,
                        m,
                        topk,
                    )
                    .unwrap()
                });
                let active = g.dl_i32(mb.routing.n_active, 1)[0] as usize;
                // packed + ue4m3 scales of w13 (2 I x H) and w2 (H x I) per active expert
                let bytes = active * (2 * 512 * HIDDEN + HIDDEN * 512) * 9 / 16;
                let w13 = time_us(g, iters, || {
                    g.k.moe_stage(
                        &g.s,
                        mode,
                        p(&h),
                        &exp256,
                        &mb.routing,
                        &mb.scratch,
                        m,
                        topk,
                        1,
                    )
                    .unwrap()
                });
                let w2 = time_us(g, iters, || {
                    g.k.moe_stage(
                        &g.s,
                        mode,
                        p(&h),
                        &exp256,
                        &mb.routing,
                        &mb.scratch,
                        m,
                        topk,
                        2,
                    )
                    .unwrap()
                });
                println!("moe experts {mode:?} M={m} top{topk}: {active} active experts, {:.1} MB, {us:.1} us ({:.0} GB/s; w13 {w13:.1} us {:.0} GB/s, w2 {w2:.1} us {:.0} GB/s)",
                    bytes as f64 / 1e6, bytes as f64 / us / 1e3, bytes as f64 * 2.0 / 3.0 / w13 / 1e3, bytes as f64 / 3.0 / w2 / 1e3);
                t.push((format!("moe experts {mode:?} E256 top{topk}"), us));
                t.push((
                    format!("moe_forward {mode:?} E256 top{topk} (+shared)"),
                    time_us(g, iters, || {
                        g.k.moe_forward(
                            &g.s,
                            mode,
                            p(&h),
                            p(&router256),
                            &exp256,
                            &shared,
                            &mb.routing,
                            &mb.scratch,
                            p(&out),
                            m,
                            topk,
                        )
                        .unwrap()
                    }),
                ));
            }
        }
        // L2-cold routed MoE (decode reality: 16 rotating inputs -> different expert sets)
        {
            let mb = moe_bufs(m, 8, 256, 512);
            let out = zeros(m * HIDDEN * 2);
            let hs: Vec<DeviceBuffer> = (0..16)
                .map(|_| up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0))))
                .collect();
            let mut it = 0usize;
            t.push((
                "moe_forward W4A4 E256 top8 (+shared) L2-cold".into(),
                time_us(g, iters, || {
                    it += 1;
                    g.k.moe_forward(
                        &g.s,
                        MoeMode::W4A4,
                        p(&hs[it % hs.len()]),
                        p(&router256),
                        &exp256,
                        &shared,
                        &mb.routing,
                        &mb.scratch,
                        p(&out),
                        m,
                        8,
                    )
                    .unwrap()
                }),
            ));
        }
        for (name, us) in t {
            if m == 1 {
                rows.push((name, us, 0.0));
            } else if let Some(r) = rows.iter_mut().find(|r| {
                r.0 == name || (r.0.starts_with("qsa_sparse") && name.starts_with("qsa_sparse"))
            }) {
                r.2 = us;
            }
        }
    }
    // dense linear: BF16 vs rowwise FP8 (GEMV path for M <= 8), DRAM-resident weights
    let mut dense_rows = Vec::new();
    for &(n, k, what) in &[
        (12288usize, 2048usize, "proj 12288x2048"),
        (2048, 8192, "proj 2048x8192"),
        (65536, 2048, "stream 65536x2048"),
    ] {
        let wb = up(&bf_bytes(&rng.bf_vec(n * k, 0.02)));
        let w8 = up(&(0..n * k).map(|i| (i as u8) & 0x77).collect::<Vec<u8>>());
        let sc = up(&as_bytes(&vec![0.01f32; n]));
        let y = zeros(8 * n * 4);
        let x = up(&bf_bytes(&rng.bf_vec(8 * k, 1.0)));
        for &m in &[1usize, 8] {
            let mut cells = Vec::new();
            for (dense, bytes) in [
                (Dense::bf16(p(&wb)), n * k * 2),
                (
                    Dense {
                        w: p(&w8),
                        scale: p(&sc),
                    },
                    n * k,
                ),
            ] {
                let us = time_us(g, iters, || {
                    g.k.dense_gemv(&g.s, p(&x), k, dense, p(&y), n, m, n, k, false)
                        .unwrap()
                });
                cells.push((us, bytes as f64 / us / 1e3));
            }
            dense_rows.push((format!("dense {what} M={m}"), cells));
        }
    }
    // projected 40-layer step (real config: 30 DeltaNet + 10 QSA layers, PLE on 1 layer,
    // vocab 248320): measured per-layer kernels + L2-cold dense GEMVs at the real shapes.
    let cold = |n: usize, k: usize, fp8: bool, m: usize| -> f64 {
        let bytes = n * k * if fp8 { 1 } else { 2 };
        let copies = (256usize << 20).div_ceil(bytes).clamp(1, 32);
        let ws: Vec<DeviceBuffer> = (0..copies)
            .map(|c| {
                up(&(0..bytes)
                    .map(|i| ((i + c) as u8) & 0x37)
                    .collect::<Vec<u8>>())
            })
            .collect();
        let sc = up(&as_bytes(&vec![0.01f32; n]));
        let x = up(&bf_bytes(&vec![0.5f32; 8 * k]));
        let y = zeros(8 * n * 4);
        let mut it = 0usize;
        time_us(g, 20, || {
            it += 1;
            let w = p(&ws[it % copies]);
            let d = if fp8 {
                Dense { w, scale: p(&sc) }
            } else {
                Dense::bf16(w)
            };
            g.k.dense_gemv(&g.s, p(&x), k, d, p(&y), n, m, n, k, n > 100_000)
                .unwrap()
        })
    };
    let get = |name: &str, m: usize| -> f64 {
        rows.iter()
            .find(|r| r.0.starts_with(name))
            .map(|r| if m == 1 { r.1 } else { r.2 })
            .unwrap_or_else(|| panic!("missing row {name}"))
    };
    println!(
        "\nprojected 40-layer step (us)            {:>10} {:>10} {:>10} {:>10}",
        "M=1 bf16", "M=1 fp8", "M=8 bf16", "M=8 fp8"
    );
    let mut proj = [[0.0f64; 2]; 2];
    let mut parts: Vec<(String, [[f64; 2]; 2])> = Vec::new();
    for (mi, &m) in [1usize, 8].iter().enumerate() {
        for (fi, fp8) in [false, true].into_iter().enumerate() {
            let dn_dense =
                cold(12288, 2048, fp8, m) + cold(64, 2048, fp8, m) + cold(2048, 4096, fp8, m);
            let qsa_dense = cold(8192, 2048, fp8, m)
                + 2.0 * cold(512, 2048, fp8, m)
                + cold(640, 2048, fp8, m)
                + cold(2048, 4096, fp8, m);
            let lm_head = cold(248320, 2048, fp8, m);
            let common = 2.0 * get("rmsnorm_1pw", m)
                + 2.0 * get("hc_mix", m)
                + 2.0 * get("hc_combine", m)
                + get("moe_forward W4A4 E256 top8 (+shared) L2-cold", m);
            let dn = get("deltanet_conv_silu", m)
                + get("deltanet_verify_m8", m)
                + if m > 1 {
                    get("deltanet_commit_m8", m)
                } else {
                    0.0
                };
            let qsa = get("qsa_qkv_prep", m)
                + get("qsa_indexer_and_select", m)
                + get("qsa_sparse_attn_gated", m);
            let ple = get("ple_hash_gather", m) + get("ple_gate_conv_add", m);
            let items = [
                ("30 x DeltaNet mixer kernels", 30.0 * dn),
                (
                    "30 x DeltaNet dense (in_proj qkvz/ba, out_proj)",
                    30.0 * dn_dense,
                ),
                ("10 x QSA mixer kernels", 10.0 * qsa),
                ("10 x QSA dense (q/k/v/indexer, o_proj)", 10.0 * qsa_dense),
                ("40 x norms + hc mix/combine + MoE W4A4 top8", 40.0 * common),
                ("1 x PLE", ple),
                ("lm_head 248320 x 2048 (f32 out)", lm_head),
            ];
            for (name, us) in items {
                proj[mi][fi] += us;
                match parts.iter_mut().find(|p| p.0 == name) {
                    Some(p) => p.1[mi][fi] = us,
                    None => {
                        let mut v = [[0.0; 2]; 2];
                        v[mi][fi] = us;
                        parts.push((name.to_string(), v));
                    }
                }
            }
        }
    }
    for (name, v) in &parts {
        println!(
            "{name:<48} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            v[0][0], v[0][1], v[1][0], v[1][1]
        );
    }
    println!(
        "{:<48} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
        "total (us)", proj[0][0], proj[0][1], proj[1][0], proj[1][1]
    );
    // prefill
    let mut pre_rows = Vec::new();
    for &m in &[64usize, 512, 2048] {
        let dst = DnState::new();
        let post = up(&bf_bytes(&rng.bf_vec(m * DN_CONV_DIM, 1.0)));
        let ab = up(&bf_bytes(&rng.bf_vec(m * 32, 1.0)));
        let inp = DeltaNetIn {
            qkv: p(&post),
            ld_qkv: DN_CONV_DIM as i32,
            a: p(&ab),
            b: p(&ab),
            ld_ab: 32,
            a_log: md.w("layers.0.linear_attn.A_log"),
            dt_bias: md.w("layers.0.linear_attn.dt_bias"),
        };
        let o = zeros(m * 8192);
        pre_rows.push((
            m,
            time_us(g, 10, || {
                g.k.deltanet_prefill_chunk64(&g.s, &inp, p(&dst.ssm), p(&o), m)
                    .unwrap()
            }),
        ));
    }
    println!(
        "\n{:<48} {:>10} {:>10}",
        "kernel (real shapes)", "M=1 us", "M=8 us"
    );
    for (n, a, b) in &rows {
        println!("{n:<48} {a:>10.1} {b:>10.1}");
    }
    println!(
        "\n{:<48} {:>16} {:>16}",
        "dense gemv (us, GB/s)", "BF16", "FP8 rowwise"
    );
    for (n, c) in &dense_rows {
        println!(
            "{n:<48} {:>8.1} {:>5.0}GB/s {:>8.1} {:>5.0}GB/s",
            c[0].0, c[0].1, c[1].0, c[1].1
        );
    }
    for (m, us) in pre_rows {
        println!(
            "{:<48} {:>10.1}",
            format!("deltanet_prefill_chunk64 M={m}"),
            us
        );
    }
}

// =========================================================================== CUDA graph
/// verify -> commit with device-side position and accepted length, captured once in a CUDA
/// graph and replayed for several k; results must equal eager launches with host values.
#[test]
fn qwen4_graph_verify_commit_device_len() {
    let Some((g, md)) = setup() else { return };
    let g = &g;
    let mut rep = Report::new();
    let m = 8;
    let mut rng = Rng(0x6A4F);
    let h = up(&bf_bytes(&rng.bf_vec(m * HIDDEN, 1.0)));
    let base = 42usize;
    // pristine states
    let dn0 = DnState::new();
    dn_warm(g, &md, 0, 23, &dn0, 9);
    let q0 = QsaState::new(128, SYN_BUDGET_BLOCKS);
    qsa_warm(g, &md, 3, base, &q0, 13);
    let pj = dn_proj(g, &md, 0, p(&h), m);
    let qpj = qsa_proj(g, &md, 3, p(&h), m);
    let cw = md.w("layers.0.linear_attn.conv1d.weight");
    let wq = |n: &str| md.w(&format!("layers.3.self_attn.{n}.weight"));
    let snapshot = |src: &DnState, sq: &QsaState, dst: &DnState, dq: &QsaState| {
        for (d, s, n) in [
            (p(&dst.conv), p(&src.conv), 3 * DN_CONV_DIM * 2),
            (p(&dst.ssm), p(&src.ssm), DN_V_HEADS * 128 * 128 * 4),
            (dq.cache.k, sq.cache.k, 128 * 1024),
            (dq.cache.v, sq.cache.v, 128 * 1024),
            (p(&dq.block_keys), p(&sq.block_keys), 32 * 256),
            (p(&dq.tail), p(&sq.tail), 16 * 256),
        ] {
            bare_cuda::copy_device_async(d, s, n, &g.s).unwrap();
        }
        g.sync();
    };
    // persistent buffers used by the graph
    let (dg, qg) = (DnState::new(), QsaState::new(128, SYN_BUDGET_BLOCKS));
    let d_pos = up(&as_bytes(&[base as i32]));
    let d_k = up(&as_bytes(&[0i32]));
    let post = zeros(m * DN_CONV_DIM * 2);
    let o = zeros(m * 8192);
    let q_out = zeros(m * 8192);
    let iq = zeros(m * 1024);
    let scores = zeros(m * qg.max_blocks * 4);
    let (sel_i, sel_c) = (zeros(m * qg.max_sel() * 4), zeros(m * 4));
    let splits = Qwen4Kernels::qsa_splits(qg.max_sel());
    let (op, ml, attn) = (
        zeros(m * 16 * splits * 1024),
        zeros(m * 16 * splits * 8),
        zeros(m * 8192),
    );
    let idx = QsaIndexer {
        q_ln: wq("indexer.q_layernorm"),
        k_ln: wq("indexer.k_layernorm"),
        block_keys: p(&qg.block_keys),
        raw_tail: p(&qg.tail),
        scores: p(&scores),
        max_blocks: qg.max_blocks as i32,
        budget_blocks: qg.budget_blocks as i32,
    };
    let sel = QsaSelection {
        idx: p(&sel_i),
        count: p(&sel_c),
        max_sel: qg.max_sel() as i32,
    };
    let run = |pos: Pos, acc: Rows| -> Result<(), bare_cuda::CudaError> {
        let k = &g.k;
        k.deltanet_conv_silu(&g.s, p(&pj.qkv_pre), p(&post), p(&dg.conv), cw, m, None)?;
        let inp = dn_in(&md, 0, p(&post), &pj);
        k.deltanet_verify_m8(&g.s, &inp, p(&dg.ssm), p(&o), m)?;
        k.deltanet_conv_commit(&g.s, p(&dg.conv), p(&pj.qkv_pre), acc)?;
        k.deltanet_commit_m8(&g.s, &inp, p(&dg.ssm), m, acc)?;
        k.qsa_qkv_prep(
            &g.s,
            p(&qpj.qg),
            p(&qpj.kp),
            p(&qpj.vp),
            wq("q_norm"),
            wq("k_norm"),
            p(&q_out),
            &qg.cache,
            m,
            pos,
            THETA,
            EPS,
        )?;
        k.qsa_indexer_and_select(&g.s, p(&qpj.iqk), p(&iq), &idx, &sel, m, pos, THETA, EPS)?;
        k.qsa_sparse_attn_gated(
            &g.s,
            p(&q_out),
            p(&qpj.qg),
            &qg.cache,
            &sel,
            p(&op),
            p(&ml),
            p(&attn),
            m,
        )?;
        k.qsa_tail_commit(&g.s, p(&qg.tail), p(&qg.tail), pos, acc)
    };
    let graph = bare_cuda::CudaGraphExec::capture(&g.s, || {
        run(Pos::Device(p(&d_pos)), Rows::Device(p(&d_k)))
    })
    .unwrap();
    let state_bytes = |dq: &QsaState, ds: &DnState| -> Vec<u8> {
        let mut v = g.dl(p(&ds.conv), 3 * DN_CONV_DIM * 2);
        v.extend(g.dl(p(&ds.ssm), DN_V_HEADS * 128 * 128 * 4));
        for (b, n) in [
            (dq.cache.k, 128 * 1024),
            (dq.cache.v, 128 * 1024),
            (p(&dq.block_keys), 32 * 256),
            (p(&dq.tail), 16 * 256),
        ] {
            v.extend(g.dl(b, n));
        }
        v.extend(g.dl(p(&o), m * 8192));
        v.extend(g.dl(p(&attn), m * 8192));
        v
    };
    for k in [0usize, 3, 5, 8] {
        snapshot(&dn0, &q0, &dg, &qg);
        copy_to_device_sync(p(&d_k), &as_bytes(&[k as i32])).unwrap();
        graph.launch(&g.s).unwrap();
        let a = state_bytes(&qg, &dg);
        snapshot(&dn0, &q0, &dg, &qg);
        run(Pos::Host(base as i32), Rows::Host(k as i32)).unwrap();
        let b = state_bytes(&qg, &dg);
        let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        rep.exact(
            &format!("graph replay (device pos/len) k={k} vs eager"),
            bad == 0,
            format!("{bad}/{} bytes differ", a.len()),
        );
    }
    rep.finish();
}

// =========================================================================== dense linears
fn e4m3_quant_rows(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let table: HashMap<u32, u8> = (0u8..=0x7e)
        .chain(0x80..=0xfe)
        .map(|c| (e4m3_dec(c).to_bits(), c))
        .collect();
    let mut codes = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n);
    let mut deq = Vec::with_capacity(n * k);
    for row in w.chunks_exact(k) {
        let amax = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let s = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        scales.push(s);
        for &v in row {
            let q = e4m3_rne(v / s);
            codes.push(table[&q.to_bits()]);
            deq.push(q);
        }
    }
    (codes, scales, deq)
}

/// BF16 / rowwise-FP8 dense GEMV and tensor-core GEMM against an f64 CPU reference;
/// GEMV rows are bit-identical across M = 1..=8.
#[test]
fn qwen4_dense_linear_fp8_bf16() {
    let Some(g) = gpu() else { return };
    let g = &g;
    let mut rep = Report::new();
    let mut rng = Rng(0xD3A5E);
    let (n, k) = (1000usize, 2048usize);
    let w = rng.bf_vec(n * k, 0.05);
    let (codes, scales, deq) = e4m3_quant_rows(&w, n, k);
    let wb = up(&bf_bytes(&w));
    let (wf, sf) = (up(&codes), up(&as_bytes(&scales)));
    for &m in &[1usize, 8, 77] {
        let x = rng.bf_vec(m * k, 1.0);
        let xb = up(&bf_bytes(&x));
        for (fmt, dense, wref, sc) in [
            ("bf16", Dense::bf16(p(&wb)), &w, None),
            (
                "fp8",
                Dense {
                    w: p(&wf),
                    scale: p(&sf),
                },
                &deq,
                Some(&scales),
            ),
        ] {
            let want: Vec<f32> = (0..m * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    let d = dot(&x[r * k..(r + 1) * k], &wref[c * k..(c + 1) * k]);
                    rbf(sc.map_or(d, |s| d * s[c]))
                })
                .collect();
            for (path, mma) in [("gemv", false), ("mma", true)] {
                let y = zeros(m * n * 4);
                if mma {
                    g.k.dense_gemm_mma(&g.s, p(&xb), k, dense, p(&y), n, m, n, k, true)
                        .unwrap();
                } else {
                    g.k.dense_gemv(&g.s, p(&xb), k, dense, p(&y), n, m, n, k, true)
                        .unwrap();
                }
                let got = g.dl_f32(p(&y), m * n);
                rep.check(
                    &format!("dense {fmt} {path} M={m} (f32 out)"),
                    compare(&got, &want),
                    0.99999,
                    Some(ULP_FRAC * 10.0),
                    None,
                );
            }
        }
    }
    // Row independence of the GEMV (BF16 output).
    let x8 = up(&bf_bytes(&rng.bf_vec(8 * k, 1.0)));
    for (fmt, dense) in [
        ("bf16", Dense::bf16(p(&wb))),
        (
            "fp8",
            Dense {
                w: p(&wf),
                scale: p(&sf),
            },
        ),
    ] {
        let y8 = zeros(8 * n * 2);
        g.k.dense_gemv(&g.s, p(&x8), k, dense, p(&y8), n, 8, n, k, false)
            .unwrap();
        let all = g.dl(p(&y8), 8 * n * 2);
        let mut bad = 0;
        for r in 0..8 {
            let y1 = zeros(n * 2);
            g.k.dense_gemv(
                &g.s,
                p(&x8) + (r * k * 2) as u64,
                k,
                dense,
                p(&y1),
                n,
                1,
                n,
                k,
                false,
            )
            .unwrap();
            bad += (g.dl(p(&y1), n * 2) != all[r * n * 2..(r + 1) * n * 2]) as usize;
        }
        rep.exact(
            &format!("dense {fmt} gemv M=1 == row r of M=8"),
            bad == 0,
            format!("{bad}/8 rows differ"),
        );
    }
    rep.finish();
}

#[test]
fn qwen4_qsa_stage_all_paths_match_reference_bitexact() {
    let Some(g) = gpu() else { return };
    const MAX_POS: usize = 33000;
    const MAX_BLOCKS: usize = MAX_POS / IDX_RATIO + 32;
    const BUDGET_BLOCKS: usize = 512;
    const MAX_SEL: usize = IDX_RATIO * BUDGET_BLOCKS + (IDX_RATIO - 1);
    const MAX_M: usize = 65;

    let mut rng = Rng(0x5153_4134);
    let q_ln = up(&bf_bytes(&rng.bf_vec(IDX_HEAD_DIM, 0.25)));
    let k_ln = up(&bf_bytes(&rng.bf_vec(IDX_HEAD_DIM, 0.25)));

    // Populate 32K+ block_keys, injecting deliberate identical duplicate block keys so radix top-k
    // selection hits multi-way ties at `kth` and exercises ascending-index tie-breaking.
    let mut bkeys_f = rng.bf_vec(MAX_BLOCKS * IDX_HEAD_DIM, 1.0);
    let tie_template: Vec<f32> = (0..IDX_HEAD_DIM)
        .map(|d| if d % 2 == 0 { 1.75 } else { -1.25 })
        .collect();
    for b in (12..2400).step_by(23) {
        bkeys_f[b * IDX_HEAD_DIM..(b + 1) * IDX_HEAD_DIM].copy_from_slice(&tie_template);
    }
    let bkeys_init = bf_bytes(&bkeys_f);
    let tail_init = bf_bytes(&rng.bf_vec((MAX_M + IDX_RATIO + 16) * IDX_HEAD_DIM, 1.0));
    let iqk = up(&bf_bytes(&rng.bf_vec(
        MAX_M * (IDX_HEADS + 1) * IDX_HEAD_DIM,
        1.0,
    )));
    let q_in = up(&bf_bytes(&rng.bf_vec(
        MAX_M * QSA_HEADS * QSA_HEAD_DIM,
        1.0,
    )));
    let qg_in = up(&bf_bytes(&rng.bf_vec(
        MAX_M * QSA_HEADS * 2 * QSA_HEAD_DIM,
        1.0,
    )));

    // 32K+ contiguous KV cache (33,000 * 1 KiB = ~32.2 MiB K + ~32.2 MiB V > 24 MiB L2).
    let k_cache_buf = up(&bf_bytes(&rng.bf_vec(
        MAX_POS * QSA_KV_HEADS * QSA_HEAD_DIM,
        1.0,
    )));
    let v_cache_buf = up(&bf_bytes(&rng.bf_vec(
        MAX_POS * QSA_KV_HEADS * QSA_HEAD_DIM,
        1.0,
    )));
    let page_size: i32 = 16;
    let n_pages = MAX_POS.div_ceil(page_size as usize);
    let page_perm: Vec<i32> = (0..n_pages)
        .map(|pg| ((pg * 173 + 19) % n_pages) as i32)
        .collect();
    let block_table_buf = up(&as_bytes(&page_perm));

    let splits = Qwen4Kernels::qsa_splits(MAX_SEL);
    let bkeys_ref = up(&bkeys_init);
    let bkeys_got = up(&bkeys_init);
    let tail_ref = up(&tail_init);
    let tail_got = up(&tail_init);
    let iq_ref = zeros(MAX_M * IDX_HEADS * IDX_HEAD_DIM * 2);
    let iq_got = zeros(MAX_M * IDX_HEADS * IDX_HEAD_DIM * 2);
    let sc_ref = zeros(MAX_M * MAX_BLOCKS * 4);
    let sc_got = zeros(MAX_M * MAX_BLOCKS * 4);
    let si_ref = zeros(MAX_M * MAX_SEL * 4);
    let si_got = zeros(MAX_M * MAX_SEL * 4);
    let cnt_ref = zeros(MAX_M * 4);
    let cnt_got = zeros(MAX_M * 4);
    let op_ref = zeros(MAX_M * QSA_HEADS * splits * QSA_HEAD_DIM * 4);
    let ml_ref = zeros(MAX_M * QSA_HEADS * splits * 2 * 4);
    let op_got = zeros(MAX_M * QSA_HEADS * splits * QSA_HEAD_DIM * 4);
    let ml_got = zeros(MAX_M * QSA_HEADS * splits * 2 * 4);
    let out_ref = zeros(MAX_M * QSA_HEADS * QSA_HEAD_DIM * 2);
    let out_got = zeros(MAX_M * QSA_HEADS * QSA_HEAD_DIM * 2);

    for &base in &[0i32, 3, 17, 500, 2000, 2048, 8128, 32704] {
        let d_pos_buf = up(&as_bytes(&[base]));
        for &(pos_tag, pos) in &[
            ("host", Pos::Host(base)),
            ("dev", Pos::Device(p(&d_pos_buf))),
        ] {
            for &m in &[1usize, 7, 8, 15, 16, 63, 64, 65] {
                if pos_tag == "dev" && m > 16 {
                    continue;
                }
                copy_to_device_sync(p(&bkeys_ref), &bkeys_init).unwrap();
                copy_to_device_sync(p(&bkeys_got), &bkeys_init).unwrap();
                copy_to_device_sync(p(&tail_ref), &tail_init).unwrap();
                copy_to_device_sync(p(&tail_got), &tail_init).unwrap();

                let idx_r = QsaIndexer {
                    q_ln: p(&q_ln),
                    k_ln: p(&k_ln),
                    block_keys: p(&bkeys_ref),
                    raw_tail: p(&tail_ref),
                    scores: p(&sc_ref),
                    max_blocks: MAX_BLOCKS as i32,
                    budget_blocks: BUDGET_BLOCKS as i32,
                };
                let sel_r = QsaSelection {
                    idx: p(&si_ref),
                    count: p(&cnt_ref),
                    max_sel: MAX_SEL as i32,
                };
                let idx_g = QsaIndexer {
                    q_ln: p(&q_ln),
                    k_ln: p(&k_ln),
                    block_keys: p(&bkeys_got),
                    raw_tail: p(&tail_got),
                    scores: p(&sc_got),
                    max_blocks: MAX_BLOCKS as i32,
                    budget_blocks: BUDGET_BLOCKS as i32,
                };
                let sel_g = QsaSelection {
                    idx: p(&si_got),
                    count: p(&cnt_got),
                    max_sel: MAX_SEL as i32,
                };

                g.k.qsa_indexer_and_select_ref(
                    &g.s,
                    p(&iqk),
                    p(&iq_ref),
                    &idx_r,
                    &sel_r,
                    m,
                    pos,
                    THETA,
                    EPS,
                )
                .unwrap();
                g.k.qsa_indexer_and_select(
                    &g.s,
                    p(&iqk),
                    p(&iq_got),
                    &idx_g,
                    &sel_g,
                    m,
                    pos,
                    THETA,
                    EPS,
                )
                .unwrap();

                let cr = g.dl_i32(p(&cnt_ref), m);
                let cg = g.dl_i32(p(&cnt_got), m);
                assert_eq!(
                    cg, cr,
                    "sel_count mismatch at base={base} pos={pos_tag} m={m}"
                );
                let ir = g.dl_i32(p(&si_ref), m * MAX_SEL);
                let ig = g.dl_i32(p(&si_got), m * MAX_SEL);
                for r in 0..m {
                    let n = cr[r] as usize;
                    assert_eq!(
                        &ig[r * MAX_SEL..r * MAX_SEL + n],
                        &ir[r * MAX_SEL..r * MAX_SEL + n],
                        "sel_idx mismatch at base={base} pos={pos_tag} m={m} row={r}"
                    );
                }

                for &(kv_tag, cache) in &[
                    (
                        "contig",
                        QsaCache {
                            k: p(&k_cache_buf),
                            v: p(&v_cache_buf),
                            block_table: 0,
                            page_size: 0,
                        },
                    ),
                    (
                        "paged16",
                        QsaCache {
                            k: p(&k_cache_buf),
                            v: p(&v_cache_buf),
                            block_table: p(&block_table_buf),
                            page_size,
                        },
                    ),
                ] {
                    g.k.qsa_sparse_attn_gated_ref(
                        &g.s,
                        p(&q_in),
                        p(&qg_in),
                        &cache,
                        &sel_r,
                        p(&op_ref),
                        p(&ml_ref),
                        p(&out_ref),
                        m,
                    )
                    .unwrap();
                    let want = g.dl_u16(p(&out_ref), m * QSA_HEADS * QSA_HEAD_DIM);

                    for &sub_rows in &[8usize, 16, 64] {
                        if kv_tag == "paged16" && sub_rows != QSA_ATTN_SUBROWS {
                            continue;
                        }
                        g.k.qsa_sparse_attn_gated_subrows(
                            &g.s,
                            p(&q_in),
                            p(&qg_in),
                            &cache,
                            &sel_g,
                            p(&op_got),
                            p(&ml_got),
                            p(&out_got),
                            m,
                            Some(pos),
                            sub_rows,
                        )
                        .unwrap();
                        let got = g.dl_u16(p(&out_got), m * QSA_HEADS * QSA_HEAD_DIM);
                        if let Some((idx, (a, b))) =
                            got.iter().zip(&want).enumerate().find(|(_, (a, b))| a != b)
                        {
                            panic!(
                                "QSA attn mismatch base={base} pos={pos_tag} kv={kv_tag} sub={sub_rows} m={m} at elem {idx}: {a:#06x} != {b:#06x}"
                            );
                        }
                    }
                }
            }
        }
    }

    // GPU CudaEvent microbenchmark across dense (512), 8K, and 32K KV contexts.
    let cache = QsaCache {
        k: p(&k_cache_buf),
        v: p(&v_cache_buf),
        block_table: 0,
        page_size: 0,
    };
    for &(label, base, m, iters) in &[
        ("prefill_512_M64", 512i32, 64usize, 40usize),
        ("prefill_8k_M64", 8128, 64, 30),
        ("prefill_32k_M64", 32704, 64, 25),
        ("verify_32k_M8", 32704, 8, 60),
        ("decode_32k_M1", 32704, 1, 80),
    ] {
        let pos = if m <= 8 {
            let d_pos = up(&as_bytes(&[base]));
            let us_idx_ref = {
                let idx = QsaIndexer {
                    q_ln: p(&q_ln),
                    k_ln: p(&k_ln),
                    block_keys: p(&bkeys_ref),
                    raw_tail: p(&tail_ref),
                    scores: p(&sc_ref),
                    max_blocks: MAX_BLOCKS as i32,
                    budget_blocks: BUDGET_BLOCKS as i32,
                };
                let sel = QsaSelection {
                    idx: p(&si_ref),
                    count: p(&cnt_ref),
                    max_sel: MAX_SEL as i32,
                };
                time_us(&g, iters, || {
                    g.k.qsa_indexer_and_select_ref(
                        &g.s,
                        p(&iqk),
                        p(&iq_ref),
                        &idx,
                        &sel,
                        m,
                        Pos::Device(p(&d_pos)),
                        THETA,
                        EPS,
                    )
                    .unwrap()
                })
            };
            let idx = QsaIndexer {
                q_ln: p(&q_ln),
                k_ln: p(&k_ln),
                block_keys: p(&bkeys_got),
                raw_tail: p(&tail_got),
                scores: p(&sc_got),
                max_blocks: MAX_BLOCKS as i32,
                budget_blocks: BUDGET_BLOCKS as i32,
            };
            let sel = QsaSelection {
                idx: p(&si_got),
                count: p(&cnt_got),
                max_sel: MAX_SEL as i32,
            };
            let us_idx_opt = time_us(&g, iters, || {
                g.k.qsa_indexer_and_select(
                    &g.s,
                    p(&iqk),
                    p(&iq_got),
                    &idx,
                    &sel,
                    m,
                    Pos::Device(p(&d_pos)),
                    THETA,
                    EPS,
                )
                .unwrap()
            });
            let us_attn_ref = time_us(&g, iters, || {
                g.k.qsa_sparse_attn_gated_ref(
                    &g.s,
                    p(&q_in),
                    p(&qg_in),
                    &cache,
                    &sel,
                    p(&op_ref),
                    p(&ml_ref),
                    p(&out_ref),
                    m,
                )
                .unwrap()
            });
            let us_attn_opt = time_us(&g, iters, || {
                g.k.qsa_sparse_attn_gated_at(
                    &g.s,
                    p(&q_in),
                    p(&qg_in),
                    &cache,
                    &sel,
                    p(&op_got),
                    p(&ml_got),
                    p(&out_got),
                    m,
                    Some(Pos::Device(p(&d_pos))),
                )
                .unwrap()
            });
            println!(
                "QSA {label:16}: idx {us_idx_ref:6.1} -> {us_idx_opt:6.1} us ({:.2}x) | attn {us_attn_ref:6.1} -> {us_attn_opt:6.1} us ({:.2}x)",
                us_idx_ref / us_idx_opt,
                us_attn_ref / us_attn_opt
            );
            continue;
        } else {
            Pos::Host(base)
        };

        let idx_r = QsaIndexer {
            q_ln: p(&q_ln),
            k_ln: p(&k_ln),
            block_keys: p(&bkeys_ref),
            raw_tail: p(&tail_ref),
            scores: p(&sc_ref),
            max_blocks: MAX_BLOCKS as i32,
            budget_blocks: BUDGET_BLOCKS as i32,
        };
        let sel_r = QsaSelection {
            idx: p(&si_ref),
            count: p(&cnt_ref),
            max_sel: MAX_SEL as i32,
        };
        let idx_g = QsaIndexer {
            q_ln: p(&q_ln),
            k_ln: p(&k_ln),
            block_keys: p(&bkeys_got),
            raw_tail: p(&tail_got),
            scores: p(&sc_got),
            max_blocks: MAX_BLOCKS as i32,
            budget_blocks: BUDGET_BLOCKS as i32,
        };
        let sel_g = QsaSelection {
            idx: p(&si_got),
            count: p(&cnt_got),
            max_sel: MAX_SEL as i32,
        };
        let us_idx_ref = time_us(&g, iters, || {
            g.k.qsa_indexer_and_select_ref(
                &g.s,
                p(&iqk),
                p(&iq_ref),
                &idx_r,
                &sel_r,
                m,
                pos,
                THETA,
                EPS,
            )
            .unwrap()
        });
        let us_idx_opt = time_us(&g, iters, || {
            g.k.qsa_indexer_and_select(
                &g.s,
                p(&iqk),
                p(&iq_got),
                &idx_g,
                &sel_g,
                m,
                pos,
                THETA,
                EPS,
            )
            .unwrap()
        });
        let us_attn_ref = time_us(&g, iters, || {
            g.k.qsa_sparse_attn_gated_ref(
                &g.s,
                p(&q_in),
                p(&qg_in),
                &cache,
                &sel_g,
                p(&op_ref),
                p(&ml_ref),
                p(&out_ref),
                m,
            )
            .unwrap()
        });
        let us_sub64 = time_us(&g, iters, || {
            g.k.qsa_sparse_attn_gated_subrows(
                &g.s,
                p(&q_in),
                p(&qg_in),
                &cache,
                &sel_g,
                p(&op_got),
                p(&ml_got),
                p(&out_got),
                m,
                Some(pos),
                64,
            )
            .unwrap()
        });
        let us_sub16 = time_us(&g, iters, || {
            g.k.qsa_sparse_attn_gated_subrows(
                &g.s,
                p(&q_in),
                p(&qg_in),
                &cache,
                &sel_g,
                p(&op_got),
                p(&ml_got),
                p(&out_got),
                m,
                Some(pos),
                16,
            )
            .unwrap()
        });
        let us_sub8 = time_us(&g, iters, || {
            g.k.qsa_sparse_attn_gated_subrows(
                &g.s,
                p(&q_in),
                p(&qg_in),
                &cache,
                &sel_g,
                p(&op_got),
                p(&ml_got),
                p(&out_got),
                m,
                Some(pos),
                8,
            )
            .unwrap()
        });
        println!(
            "QSA {label:16}: idx {us_idx_ref:6.1} -> {us_idx_opt:6.1} us ({:.2}x) | attn ref {us_attn_ref:6.1} -> sub64 {us_sub64:6.1}, sub16 {us_sub16:6.1} ({:.2}x), sub8 {us_sub8:6.1} ({:.2}x)",
            us_idx_ref / us_idx_opt,
            us_attn_ref / us_sub16,
            us_attn_ref / us_sub8
        );
    }
}

#[test]
fn grouped_dense_bitexact() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(0x4519abcd);
    for (k, widths, fp8_count) in [
        (2048, &[8192, 4096, 32, 32][..], 2),
        (2048, &[8192, 512, 512, 640][..], 3),
        (4096, &[2048][..], 0),
        (2048, &[248320][..], 1),
        (256, &[17, 33, 7, 129][..], 2),
    ] {
        let x = up(&bf_bytes(&rng.bf_vec(1025 * k, 1.0)));
        let mut buffers = Vec::new();
        let mut weights = Vec::new();
        for (idx, &n) in widths.iter().enumerate() {
            if idx < fp8_count {
                // Repeat a finite E4M3 panel for the full vocabulary. Scales vary per row.
                let panel: Vec<_> = (0..k * n.min(257))
                    .map(|_| (rng.next() as u8) & 0xfe)
                    .collect();
                let mut codes = panel.repeat((n * k).div_ceil(panel.len()));
                codes.truncate(n * k);
                let w = up(&codes);
                let scale = up(&as_bytes(&rng.bf_vec(n, 0.01)));
                weights.push(Dense {
                    w: p(&w),
                    scale: p(&scale),
                });
                buffers.extend([w, scale]);
            } else {
                let w = up(&bf_bytes(&rng.bf_vec(n * k, 0.05)));
                weights.push(Dense::bf16(p(&w)));
                buffers.push(w);
            }
        }
        let total = widths.iter().sum::<usize>();
        let actual = DeviceBuffer::alloc(total * 1025 * 4).unwrap();
        let reference = DeviceBuffer::alloc(total * 1025 * 4).unwrap();
        for f32_out in [false, true] {
            let elem = if f32_out { 4 } else { 2 };
            for m in [1, 2, 3, 7, 8, 9, 63, 64, 65, 512, 1024, 1025] {
                let mut offset = 0;
                let mut group = Vec::new();
                for (&w, &n) in weights.iter().zip(widths) {
                    g.k.dense_linear(
                        &g.s,
                        p(&x),
                        k,
                        w,
                        p(&reference) + offset,
                        n,
                        m,
                        n,
                        k,
                        f32_out,
                    )
                    .unwrap();
                    group.push((w, p(&actual) + offset, n, n));
                    offset += (m * n * elem) as u64;
                }
                g.k.dense_linear_grouped(&g.s, p(&x), k, m, k, &group, f32_out)
                    .unwrap();
                let compare = |a, b, len| {
                    for start in (0..len).step_by(8 << 20) {
                        let size = (len - start).min(8 << 20);
                        let got = g.dl(a + start as u64, size);
                        let want = g.dl(b + start as u64, size);
                        if got != want {
                            let byte =
                                start + got.iter().zip(want).position(|(&v, w)| v != w).unwrap();
                            panic!("M={m} widths={widths:?} f32={f32_out} byte={byte}");
                        }
                    }
                };
                compare(p(&actual), p(&reference), m * total * elem);
                if m == 8 {
                    for r in 0..8 {
                        let solo: Vec<_> = group
                            .iter()
                            .map(|&(w, y, ld, n)| (w, p(&reference) + (y - p(&actual)), ld, n))
                            .collect();
                        g.k.dense_linear_grouped(
                            &g.s,
                            p(&x) + (r * k * 2) as u64,
                            k,
                            1,
                            k,
                            &solo,
                            f32_out,
                        )
                        .unwrap();
                        for (&(_, y, _, n), &(_, z, _, _)) in group.iter().zip(&solo) {
                            compare(y + (r * n * elem) as u64, z, n * elem);
                        }
                    }
                }
            }
        }
    }
}

/// Quantizing each token once (shared input scales) gives the same packed W2 input,
/// BF16 W2 output and LoRA `h` bytes as quantizing once per routed pair.
#[test]
fn qwen4_w13_token_pack_matches_pair_pack_bitexact() {
    let Some(g) = gpu() else { return };
    const INTER: usize = 512;
    const EXPERTS: usize = 64;
    const TOPK: usize = 8;
    for (rows, skewed, same_gate_up) in
        [(512usize, false, true), (512, true, false), (4096, false, false), (4096, true, true)]
    {
        let mut rng = Rng(0x7041_4b00 ^ rows as u64 ^ (skewed as u64) << 20);
        let mut bank = Vec::new();
        let mut experts = rand_experts(&mut rng, EXPERTS, &mut bank);
        let (gate, upv) = (0.0017f32, if same_gate_up { 0.0017f32 } else { 0.0023 });
        let scales = up(&as_bytes(&(0..EXPERTS).flat_map(|_| [gate, upv]).collect::<Vec<f32>>()));
        experts.w13_input_scale = p(&scales);
        let x = up(&bf_bytes(&rng.bf_vec(rows * HIDDEN, 3.0)));
        let deltas = up(&bf_bytes(&rng.bf_vec(rows * TOPK * 2 * INTER, 0.25)));
        let ids: Vec<i32> = (0..rows)
            .flat_map(|r| {
                (0..TOPK).map(move |k| {
                    if skewed && k < 3 {
                        (k * 5) as i32 // three hot experts in every token
                    } else {
                        ((r * 7 + k * 13 + r / 3) % EXPERTS) as i32
                    }
                })
            })
            .collect();
        // Distinct experts within each token, as the router guarantees.
        let ids: Vec<i32> = ids
            .chunks(TOPK)
            .flat_map(|t| {
                let mut seen = Vec::with_capacity(TOPK);
                for &e in t {
                    let mut e = e;
                    while seen.contains(&e) {
                        e = (e + 1) % EXPERTS as i32;
                    }
                    seen.push(e);
                }
                seen
            })
            .collect();
        let run = |token_pack: bool, lora: bool| {
            let mut ex = experts;
            ex.w13_shared_input_scale = token_pack;
            let b = moe_bufs(rows, TOPK, EXPERTS, INTER);
            copy_to_device_sync(b.routing.topk_ids, &as_bytes(&ids)).unwrap();
            g.k.moe_align(&g.s, &b.routing, rows, TOPK, EXPERTS).unwrap();
            let nbytes = rows * TOPK * INTER * 2;
            let h_out = zeros(nbytes);
            g.k.moe_stage_lora(
                &g.s, MoeMode::W4A4, p(&x), &ex, &b.routing, &b.scratch, rows, TOPK, 1,
                if lora { p(&deltas) } else { 0 }, p(&h_out),
            )
            .unwrap();
            let h = g.dl(b.scratch.h, nbytes);
            g.k.moe_stage(&g.s, MoeMode::W4A4, p(&x), &ex, &b.routing, &b.scratch, rows, TOPK, 2)
                .unwrap();
            [("packed W2 input", h), ("BF16 h", g.dl(p(&h_out), nbytes)),
             ("BF16 W2 output", g.dl(b.scratch.y, rows * TOPK * HIDDEN * 2))]
        };
        for lora in [false, true] {
            let pair = run(false, lora);
            let token = run(true, lora);
            for ((label, a), (_, b)) in pair.iter().zip(&token) {
                if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                    panic!("{label}, rows {rows}, skewed {skewed}, LoRA {lora}, byte {i}: {} != {}", a[i], b[i]);
                }
            }
        }
        eprintln!("rows {rows} skewed {skewed} gate==up {same_gate_up}: token pack == pair pack (0 bytes differ)");
    }
}

#[test]
fn qwen4_fast_prefill_accuracy_and_timing() {
    let Some((g, md)) = setup() else { return };
    let mut report = Report::new();
    let mut rng = Rng(0x5749_4843);
    let down = md.w("layers.0.attn_hyper_connection.input_mix_weight_down.weight");
    let up_weight = md.w("layers.0.attn_hyper_connection.input_mix_weight_up.weight");
    for m in [64, 512, 2048, 4096] {
        let x = up(&bf_bytes(&rng.bf_vec(m * RESID, 1.75)));
        let t = zeros(m * HC_LOWRANK * 2);
        let dots = zeros(m * RESID * 2);
        let out = zeros(m * HIDDEN * 2);
        let hc = |fast| {
            if fast {
                g.k.hc_mix_fast(&g.s, p(&x), down, up_weight, p(&t), p(&dots), p(&out), m)
            } else {
                g.k.hc_mix(&g.s, p(&x), down, up_weight, p(&t), p(&out), m)
            }.unwrap();
        };
        hc(false);
        let want = g.dl_bf(p(&out), m * HIDDEN);
        let low = g.dl_bf(p(&t), m * HC_LOWRANK);
        hc(true);
        let got = g.dl_bf(p(&out), m * HIDDEN);
        let mid = g.dl_bf(p(&t), m * HC_LOWRANK);
        report.check(&format!("HC down M={m}"), compare(&mid, &low), 0.9999, None, Some(0.01));
        let mix = compare(&got, &want);
        eprintln!("HC M={m} uncapped reference-spacing ULP max={:e}", mix.max_ulp);
        report.check(&format!("HC mix M={m}"), mix, 0.99999, Some(ULP_FRAC), None);
        hc(true);
        assert!(bits_equal(&got, &g.dl_bf(p(&out), m * HIDDEN)));
        assert!(bits_equal(&mid, &g.dl_bf(p(&t), m * HC_LOWRANK)));
        let a = time_us(&g, 10, || hc(false));
        let b = time_us(&g, 10, || hc(true));
        eprintln!("HC M={m} exact={a:.2}us fast={b:.2}us speedup={:.3}", a / b);

        let pj = dn_proj(&g, &md, 0, p(&x), m);
        let st = DnState::new();
        dn_warm(&g, &md, 0, 13, &st, 0x123);
        let post = zeros(m * DN_CONV_DIM * 2);
        g.k.deltanet_conv_silu(&g.s, p(&pj.qkv_pre), p(&post), p(&st.conv),
            md.w("layers.0.linear_attn.conv1d.weight"), m, None).unwrap();
        let inp = dn_in(&md, 0, p(&post), &pj);
        let state_len = DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM;
        let o = zeros(m * 4096 * 2);
        let wy = |fast, state| {
            if fast {
                g.k.deltanet_prefill_chunk64_fast(&g.s, &inp, state, p(&o), m)
            } else {
                g.k.deltanet_prefill_chunk64(&g.s, &inp, state, p(&o), m)
            }.unwrap();
        };
        let run = |fast| {
            let state = g.clone_buf(&st.ssm);
            wy(fast, p(&state));
            (g.dl_bf(p(&o), m * 4096), g.dl_f32(p(&state), state_len))
        };
        let (reference, rs) = run(false);
        let (actual, fs) = run(true);
        let (again, second) = run(true);
        assert!(bits_equal(&actual, &again) && bits_equal(&fs, &second));
        report.check(&format!("WY output M={m}"), compare(&actual, &reference), 0.9999, None, Some(0.01));
        let state = compare(&fs, &rs);
        eprintln!("WY FP32 state M={m} cos={} max_abs={}", state.cos, state.max_abs);
        assert!(state.cos >= 0.9999);
        let base = g.clone_buf(&st.ssm);
        let fast = g.clone_buf(&st.ssm);
        let a = time_us(&g, 10, || wy(false, p(&base)));
        let b = time_us(&g, 10, || wy(true, p(&fast)));
        eprintln!("WY M={m} exact={a:.2}us fast={b:.2}us speedup={:.3}", a / b);
    }
    assert!(report.failures.is_empty(), "{:?}", report.failures);
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}
