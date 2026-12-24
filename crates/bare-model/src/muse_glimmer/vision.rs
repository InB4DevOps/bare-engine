//! Single-image ViT-G/14 perception tower for the Glimmer 1.5 serving package.
use crate::safetensors::{DType, SafetensorsArchive};
use bare_cuda::CudaEvent;
use bare_cuda::{ffi, ffi::memory::RegisteredStagingBuffer, muse_glimmer_vision_kernels::VisionKernels, CudaStream};
use bare_runtime::{
    arena::{UnifiedArena, DEFAULT_ARENA_ALIGN},
    mem_guard::MemoryGuard,
};
use image::RgbImage;
use std::{path::Path, sync::Mutex};

pub const IMAGE_TOKEN_ID: u32 = 200092;
pub const EMBEDDING_WIDTH: usize = 6656;
pub struct MuseGlimmerImageProcessor;
/// `bytes` as an image source for [`MuseGlimmerImageProcessor::from_source`].
pub fn data_uri(bytes: &[u8]) -> String {
    use base64::Engine;
    let data = base64::engine::general_purpose::STANDARD.encode(bytes);
    format!("data:application/octet-stream;base64,{data}")
}

pub struct Patches {
    pub grid_thw: [u32; 3],
    pub values: Vec<u16>,
}

/// Tokens that enclose the placeholders of one image.
pub const IMAGE_START_ID: u32 = 200080;
pub const IMAGE_END_ID: u32 = 200081;

impl Patches {
    /// Placeholder rows of this image: one per 2x2 patches.
    pub fn rows(&self) -> usize {
        self.grid_thw[1] as usize * self.grid_thw[2] as usize / 4
    }

    /// One ID per placeholder row, derived from the pixels. They stand in for
    /// `<|patch|>` wherever prompts are compared, so that prefix reuse never mixes up two
    /// images. The high bit keeps them apart from text tokens.
    pub fn cache_ids(&self) -> Vec<u32> {
        let words = self.grid_thw.iter().flat_map(|&n| [n as u16, (n >> 16) as u16]);
        let mut hash = words.chain(self.values.iter().copied()).fold(0xcbf29ce484222325u64, |h, w| {
            (h ^ u64::from(w)).wrapping_mul(0x100000001b3)
        });
        let rows = 0..self.rows();
        rows.map(|_| {
            // SplitMix64.
            hash = hash.wrapping_add(0x9e3779b97f4a7c15);
            let z = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            0x8000_0000 | (z ^ (z >> 31)) as u32
        })
        .collect()
    }
}

/// Replace each `<|patch|>` in `ids` by its image: start, [`Patches::cache_ids`], end.
/// Also returns the position of every image's first row.
pub fn expand_images(ids: &[u32], images: &[Patches]) -> Result<(Vec<u32>, Vec<usize>), String> {
    let slots = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    if slots != images.len() {
        return Err(format!("prompt has {slots} image placeholders for {} images", images.len()));
    }
    let (mut out, mut starts, mut next) = (Vec::with_capacity(ids.len()), vec![], images.iter());
    for &id in ids {
        match next.as_slice().first().filter(|_| id == IMAGE_TOKEN_ID) {
            Some(image) => {
                out.push(IMAGE_START_ID);
                starts.push(out.len());
                out.extend(image.cache_ids());
                out.push(IMAGE_END_ID);
                next.next();
            }
            None => out.push(id),
        }
    }
    Ok((out, starts))
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 32767 + ((b >> 16) & 1)) >> 16) as u16
}

// CPython's set(product(...)) iterates by bucket, which breaks exact
// aspect-ratio ties (especially squares). At most four distinct pairs.
fn bucket_order(pairs: [(u32, u32); 4]) -> impl Iterator<Item = (u32, u32)> {
    let mut slots = [None; 8];
    for pair in pairs {
        let mut hash = 2870177450012600261u64;
        for n in [pair.0, pair.1] {
            hash = hash
                .wrapping_add(u64::from(n).wrapping_mul(14029467366897019727))
                .rotate_left(31)
                .wrapping_mul(11400714785074694791);
        }
        hash = hash.wrapping_add(2 ^ (2870177450012600261 ^ 3527539));
        let mut i = hash as usize & 7;
        while slots[i].is_some() && slots[i] != Some(pair) {
            hash >>= 5;
            i = (i * 5 + 1 + (hash as usize & 7)) & 7;
        }
        slots[i] = Some(pair);
    }
    slots.into_iter().flatten()
}

pub fn smart_resize(height: u32, width: u32) -> (u32, u32) {
    let (mut h, mut w) = (height as f64 / 28., width as f64 / 28.);
    if h * w > 4096. {
        let ratio = w / h;
        h = (4096. / ratio).sqrt();
        w = h * ratio;
    }
    let (a, b, c, d) = (
        h.floor() as u32,
        h.ceil() as u32,
        w.floor() as u32,
        w.ceil() as u32,
    );
    let err = |(x, y): (u32, u32)| (x as f64 / y as f64 - height as f64 / width as f64).abs();
    let (x, y) = bucket_order([(a, c), (a, d), (b, c), (b, d)])
        .filter(|&(x, y)| x > 0 && y > 0 && x as u64 * y as u64 <= 4096)
        .min_by(|&l, &r| err(l).total_cmp(&err(r)))
        .unwrap_or_else(|| {
            (
                h.round_ties_even().clamp(1., 4096.) as u32,
                w.round_ties_even().clamp(1., 4096.) as u32,
            )
        });
    (28 * x, 28 * y)
}

// The locked image build omits its optional WebP codec. Resolve the system
// decoder only for WebP inputs so other formats have no extra dependency.
fn webp(bytes: &[u8]) -> Result<RgbImage, String> {
    unsafe {
        let lib = libc::dlopen(c"libwebp.so.7".as_ptr(), libc::RTLD_LOCAL | libc::RTLD_NOW);
        if lib.is_null() {
            return Err("WebP requires libwebp.so.7".into());
        }
        let decode = libc::dlsym(lib, c"WebPDecodeRGB".as_ptr());
        let free = libc::dlsym(lib, c"WebPFree".as_ptr());
        let result = if decode.is_null() || free.is_null() {
            Err("missing WebP functions".into())
        } else {
            let decode: unsafe extern "C" fn(*const u8, usize, *mut i32, *mut i32) -> *mut u8 =
                std::mem::transmute(decode);
            let free: unsafe extern "C" fn(*mut u8) = std::mem::transmute(free);
            let (mut w, mut h) = (0, 0);
            let data = decode(bytes.as_ptr(), bytes.len(), &mut w, &mut h);
            if data.is_null() {
                Err("invalid WebP".into())
            } else {
                let rgb = std::slice::from_raw_parts(data, w as usize * h as usize * 3).to_vec();
                free(data);
                RgbImage::from_raw(w as u32, h as u32, rgb).ok_or("invalid WebP dimensions".into())
            }
        };
        libc::dlclose(lib);
        result
    }
}

impl MuseGlimmerImageProcessor {
    pub fn from_source(src: &str) -> Result<Patches, String> {
        Self::process(&crate::vision::load_image_source(src)?)
    }
    pub fn process(bytes: &[u8]) -> Result<Patches, String> {
        let img = if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
            webp(bytes)?
        } else {
            image::load_from_memory(bytes)
                .map_err(|e| e.to_string())?
                .into_rgb8()
        };
        let (h, w) = smart_resize(img.height(), img.width());
        // Torchvision CPU Lanczos rounds and saturates its horizontal uint8
        // pass before filtering vertically.
        let filter = image::imageops::FilterType::Lanczos3;
        let horizontal = image::imageops::resize(&img, w, img.height(), filter);
        let rgb = image::imageops::resize(&horizontal, w, h, filter);
        let mut values = Vec::with_capacity((h * w * 6) as usize);
        for y in (0..h).step_by(14) {
            for x in (0..w).step_by(14) {
                for c in 0..3 {
                    for i in y..y + 14 {
                        for j in x..x + 14 {
                            values.push(bf16((rgb.get_pixel(j, i)[c] as f32 - 127.5) / 127.5));
                        }
                    }
                }
                values.extend_from_within(values.len() - 588..);
            }
        }
        Ok(Patches {
            grid_thw: [1, h / 14, w / 14],
            values,
        })
    }
}

pub struct WindowLayout {
    pub index: Vec<u32>,
    pub shuffle: Vec<u32>,
    pub offsets: Vec<u32>,
}
impl WindowLayout {
    pub fn new(h: u32, w: u32) -> Self {
        let (mut index, mut shuffle, mut offsets) = (vec![], vec![], vec![0]);
        for y in (0..h).step_by(32) {
            for x in (0..w).step_by(32) {
                for i in y..h.min(y + 32) {
                    for j in x..w.min(x + 32) {
                        index.push(i * w + j);
                        shuffle.push((i / 2 * (w / 2) + j / 2) * 4 + i % 2 * 2 + j % 2);
                    }
                }
                offsets.push(index.len() as u32);
            }
        }
        Self {
            index,
            shuffle,
            offsets,
        }
    }
}

fn err(e: impl ToString) -> String {
    e.to_string()
}
fn alloc(a: &mut UnifiedArena, n: usize) -> Result<u64, String> {
    a.alloc_aligned(n, DEFAULT_ARENA_ALIGN)
        .map(|p| p.device_ptr)
        .map_err(err)
}
/// Copy `data` on `s` and wait for it. The synchronous driver copies run on the default stream,
/// which fails while another thread captures a graph on a blocking stream, and which does not
/// order work on the encoder's non-blocking one.
fn copy_in<T: Copy>(s: &CudaStream, ptr: u64, data: &[T]) -> Result<(), String> {
    let n = std::mem::size_of_val(data);
    let code = unsafe { ffi::cuMemcpyHtoDAsync_v2(ptr, data.as_ptr().cast(), n, s.raw()) };
    // Even a failed call must not leave a copy that reads `data`.
    let done = s.synchronize().map_err(err);
    if code != 0 {
        return Err(format!("vision upload failed {code}"));
    }
    done
}
fn upload<T: Copy>(s: &CudaStream, a: &mut UnifiedArena, data: &[T]) -> Result<u64, String> {
    let ptr = alloc(a, std::mem::size_of_val(data))?;
    copy_in(s, ptr, data)?;
    Ok(ptr)
}
/// Bytes of a file that are copied at once.
const STAGING_BYTES: usize = 16 << 20;
/// As [`upload`], for data of a mapped file. Copies straight from the mapping take several times
/// longer, above all while other lanes keep the GPU busy.
fn upload_mapped(
    s: &CudaStream,
    staging: &mut RegisteredStagingBuffer,
    a: &mut UnifiedArena,
    data: &[u8],
) -> Result<u64, String> {
    let ptr = alloc(a, data.len())?;
    let mut at = ptr;
    for part in data.chunks(staging.len()) {
        let host = &mut staging.as_mut_slice()[..part.len()];
        host.copy_from_slice(part);
        copy_in(s, at, host)?;
        at += part.len() as u64;
    }
    Ok(ptr)
}
struct Linear {
    w: u64,
    scale: u64,
    bias: u64,
    n: u32,
    k: u32,
}
struct Norm {
    w: u64,
    b: u64,
}
struct Layer {
    pre: Norm,
    qkv: Linear,
    proj: Linear,
    post: Norm,
    up: Linear,
    down: Linear,
}
/// Stages used to isolate numerical differences without changing the execution path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VisionStage {
    Image,
    Patch,
    Block(usize),
    Adapter,
}

struct Workspace {
    start: CudaEvent,
    end: CudaEvent,
    /// Non-blocking, so that the engine's stream and its graph captures never meet it.
    stream: CudaStream,
    arena: UnifiedArena,
}

// Pixels, residual and temporary rows, three attention operands, MLP expansion,
// two permutation arrays and two FP8 passes including their scale bytes.
const ROW_BYTES: usize = 2 * (1176 + 7 * 1536 + 8960) + 8 + 1536 * 66 / 32;
pub struct MuseGlimmerVisionEncoder {
    workspace: Mutex<Workspace>,
    kernels: VisionKernels,
    _weights: UnifiedArena,
    patch: Linear,
    position: u64,
    pre: Norm,
    layers: Vec<Layer>,
    post: Norm,
    adapter1: Linear,
    adapter2: Linear,
    projection: Linear,
    // Keep the primary CUDA context alive until workspace, kernels and weights drop.
    _ctx: bare_cuda::CudaContext,
}

impl Drop for MuseGlimmerVisionEncoder {
    fn drop(&mut self) {
        let _ = self._ctx.set_current();
    }
}

impl MuseGlimmerVisionEncoder {
    pub fn load(dir: impl AsRef<Path>, guard: &MemoryGuard) -> Result<Self, String> {
        use DType::*;
        let dev = bare_cuda::CudaDevice::get(0).map_err(err)?;
        let ctx = bare_cuda::CudaContext::primary(&dev).map_err(err)?;
        ctx.set_current().map_err(err)?;
        let archive =
            SafetensorsArchive::open(dir.as_ref().join("model-00005-of-00005.safetensors"))?;
        let kernels = VisionKernels::load()?;
        let mut workspace = Workspace {
            arena: UnifiedArena::allocate_device(
                16384 * ROW_BYTES + 11 * DEFAULT_ARENA_ALIGN,
                guard,
            )
            .map_err(err)?,
            stream: CudaStream::new_non_blocking().map_err(err)?,
            start: CudaEvent::new().map_err(err)?,
            end: CudaEvent::new().map_err(err)?,
        };
        // Reserve the extra bytes for both BF16 MLP matrices. FC1 replaces
        // 8 packed bytes + 1 scale per 16 weights. FC2 replaces 32 bytes
        // + 1 exponent per 32 weights. Attention remains packed MXFP8.
        let mlp_elements = 50 * 8960 * 1536;
        let mut arena = UnifiedArena::allocate_device(
            archive.file_size_bytes()
                + mlp_elements * (32 - 8 - 1) / 16
                + mlp_elements * 31 / 32
                + archive.len() * DEFAULT_ARENA_ALIGN,
            guard,
        )
        .map_err(err)?;
        let mut staging = RegisteredStagingBuffer::new(STAGING_BYTES).map_err(err)?;
        let mut get = |name: &str, dtype, shape: &[usize]| {
            if name.ends_with("mlp.fc2.weight") {
                workspace.arena.reset();
                let t = archive.get(&format!("model.vision_{name}"))?;
                t.expect_dtype(F8E4M3)?;
                t.expect_shape(&[1536, 8960])?;
                let w = upload_mapped(&workspace.stream, &mut staging, &mut workspace.arena, t.data)?;
                let t = archive.get(&format!("model.vision_{name}_scale_inv"))?;
                t.expect_dtype(U8)?;
                t.expect_shape(&[1536, 280])?;
                let scales = upload_mapped(&workspace.stream, &mut staging, &mut workspace.arena, t.data)?;
                let expanded = alloc(&mut arena, 1536 * 8960 * 2)?;
                unsafe { kernels.expand_fc2(&workspace.stream, w, scales, expanded)? };
                workspace.stream.synchronize().map_err(err)?;
                return Ok(expanded);
            }
            if name.ends_with("mlp.fc1.weight") {
                workspace.arena.reset();
                let mut stage = |suffix: &str, ty, shape: &[usize]| {
                    let t = archive.get(&format!("model.vision_{name}{suffix}"))?;
                    t.expect_dtype(ty)?;
                    t.expect_shape(shape)?;
                    upload_mapped(&workspace.stream, &mut staging, &mut workspace.arena, t.data)
                };
                let w = stage("", U8, &[8960, 768])?;
                let local = stage("_scale", F8E4M3, &[8960, 96])?;
                let global = stage("_scale_2", F32, &[1])?;
                let expanded = alloc(&mut arena, 8960 * 1536 * 2)?;
                unsafe { kernels.expand_fc1(&workspace.stream, w, local, global, expanded)? };
                workspace.stream.synchronize().map_err(err)?;
                return Ok(expanded);
            }
            if name.contains(".attn.qkv.") {
                // All component arrays have 256-byte-aligned lengths. Pack
                // directly in device memory, without retaining separate copies.
                let mut part_shape = shape.to_vec();
                part_shape[0] /= 3;
                let mut base = 0;
                for (i, key) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                    let name = name.replace("qkv", key);
                    let t = archive.get(&format!("model.vision_{name}"))?;
                    t.expect_dtype(dtype)?;
                    t.expect_shape(&part_shape)?;
                    let ptr = upload_mapped(&workspace.stream, &mut staging, &mut arena, t.data)?;
                    if i == 0 {
                        base = ptr;
                    }
                    if ptr != base + (i * t.data.len()) as u64 {
                        return Err("non-contiguous QKV".into());
                    }
                }
                return Ok(base);
            }
            let t = archive.get(&format!("model.vision_{name}"))?;
            t.expect_shape(shape)?;
            t.expect_dtype(dtype)?;
            upload_mapped(&workspace.stream, &mut staging, &mut arena, t.data)
        };
        let position = get(
            "tower.patch_embedder.position_embedding_table.weight",
            BF16,
            &[1024, 1536],
        )?;
        let mut norm = |name: &str| -> Result<Norm, String> {
            Ok(Norm {
                w: get(&format!("{name}.weight"), BF16, &[1536])?,
                b: get(&format!("{name}.bias"), BF16, &[1536])?,
            })
        };
        let pre = norm("tower.ln_pre")?;
        let post = norm("tower.ln_post")?;
        let mut norms = vec![];
        for i in 0..50 {
            norms.push((
                norm(&format!("tower.layers.{i}.norm1"))?,
                norm(&format!("tower.layers.{i}.norm2"))?,
            ));
        }
        let mut linear = |name: &str, n: usize, k: usize, dtype| -> Result<Linear, String> {
            let mut load =
                |suffix: &str, ty, shape: &[usize]| get(&format!("{name}.{suffix}"), ty, shape);
            let w = load("weight", dtype, &[n, if dtype == U8 { k / 2 } else { k }])?;
            let scale = match dtype {
                F8E4M3 if !name.ends_with("mlp.fc2") => load("weight_scale_inv", U8, &[n, k / 32])?,
                _ => 0,
            };
            let bias = if dtype == BF16 {
                0
            } else {
                load("bias", BF16, &[n])?
            };
            Ok(Linear {
                w,
                scale,
                bias,
                n: n as u32,
                k: k as u32,
            })
        };
        let mut layers = vec![];
        for (i, (pre, post)) in norms.into_iter().enumerate() {
            let mut layer =
                |name: &str, n, k, dtype| linear(&format!("tower.layers.{i}.{name}"), n, k, dtype);
            layers.push(Layer {
                pre,
                post,
                qkv: layer("attn.qkv", 4608, 1536, F8E4M3)?,
                proj: layer("attn.proj", 1536, 1536, F8E4M3)?,
                up: layer("mlp.fc1", 8960, 1536, U8)?,
                down: layer("mlp.fc2", 1536, 8960, F8E4M3)?,
            });
        }
        Ok(Self {
            position,
            pre,
            post,
            layers,
            patch: linear("tower.patch_embedder.patch_embedding", 1536, 1176, BF16)?,
            adapter1: linear("adapter.fc1", 4096, 6144, BF16)?,
            adapter2: linear("adapter.fc2", 4096, 4096, BF16)?,
            projection: linear("projection", 6656, 4096, BF16)?,
            workspace: Mutex::new(workspace),
            kernels,
            _weights: arena,
            _ctx: ctx,
        })
    }

    /// Returns row-major BF16 bits, one row per image placeholder.
    pub fn encode_image(&self, bytes: &[u8], guard: &MemoryGuard) -> Result<Vec<u16>, String> {
        self.encode(&MuseGlimmerImageProcessor::process(bytes)?, guard)
    }
    pub fn encode(&self, input: &Patches, _guard: &MemoryGuard) -> Result<Vec<u16>, String> {
        Ok(self.run_stage(input, VisionStage::Image)?.0)
    }

    /// BF16 input/output, plus CUDA event time excluding H2D and D2H.
    /// Block 49 includes post-norm and pixel shuffle. Block inputs are
    /// already in window order. Adapter input is channel-major merged.
    pub fn run_stage(
        &self,
        input: &Patches,
        stage: VisionStage,
    ) -> Result<(Vec<u16>, f32), String> {
        let pixels_in = matches!(stage, VisionStage::Patch | VisionStage::Image);
        let width = if pixels_in { 1176 } else { 1536 };
        let [frames, h, w] = input.grid_thw;
        if frames != 1
            || h == 0
            || w == 0
            || h % 2 != 0
            || w % 2 != 0
            || u64::from(h) * u64::from(w) > 16384
            || matches!(stage,VisionStage::Block(i) if i>=50)
            || input.values.len() != (h * w * width) as usize
        {
            return Err("invalid Glimmer patch grid".into());
        }
        let rows = h * w;
        let layout = WindowLayout::new(h, w);
        let mut workspace = self.workspace.lock().map_err(err)?;
        let Workspace {
            arena,
            stream: s,
            start,
            end,
        } = &mut *workspace;
        arena.reset();
        let pixels = if pixels_in {
            upload(s, arena, &input.values)?
        } else {
            0
        };
        let idx = upload(s, arena, &layout.index)?;
        let shuffle = upload(s, arena, &layout.shuffle)?;
        let packed = alloc(arena, rows as usize * 1536 * 66 / 32)?;
        let mut buf = |width| alloc(arena, rows as usize * width * 2);
        let (x, y, q, k, v, tmp) = (
            buf(1536)?,
            buf(1536)?,
            buf(1536)?,
            buf(1536)?,
            buf(1536)?,
            buf(8960)?,
        );
        let compensation = buf(3072)?;
        let mut output = x;
        let mut count = rows as usize * 1536;
        if !pixels_in {
            let dst = if stage == VisionStage::Adapter { y } else { x };
            copy_in(s, dst, &input.values)?;
        }
        start.record(s).map_err(err)?;
        let f = &self.kernels;
        // All pointers below belong to the two guarded arenas. Each call uses
        // the same stream, including reuse of tmp for projected features.
        unsafe {
            let run = |l: &Linear, m, a, b, gelu: bool, residual_error| {
                if l.scale != 0 {
                    f.split_activation(s, a, packed, m * l.k)?;
                    return f.mx_linear(
                        s,
                        packed,
                        l.w,
                        l.scale,
                        l.bias,
                        b,
                        m,
                        l.n,
                        l.k,
                        residual_error,
                    );
                }
                if l.k.is_multiple_of(32) {
                    return f.dense(
                        s,
                        a,
                        l.w,
                        l.bias,
                        b,
                        m,
                        l.n,
                        l.k,
                        gelu.into(),
                        residual_error,
                    );
                }
                f.linear(
                    s,
                    a,
                    l.w,
                    l.scale,
                    0,
                    l.bias,
                    b,
                    m,
                    l.n,
                    l.k,
                    gelu.into(),
                    0,
                )
            };
            let norm = |l: &Norm, a, b, gather, scatter| {
                f.mg_norm(s, a, b, l.w, l.b, 1536, gather, scatter, rows, 0)
            };
            if pixels_in {
                run(&self.patch, rows, pixels, y, false, 0)?;
                f.position(s, y, self.position, h, w)?;
                norm(&self.pre, y, x, idx, 0)?;
            }
            if matches!(stage, VisionStage::Image | VisionStage::Block(_)) {
                let code = ffi::cuMemsetD8Async(compensation, 0, count * 4, s.raw());
                if code != 0 {
                    return Err(format!("residual init failed {code}"));
                }
            }
            for (i, l) in self.layers.iter().enumerate() {
                if stage != VisionStage::Image && stage != VisionStage::Block(i) {
                    continue;
                }
                f.mg_norm(s, x, y, l.pre.w, l.pre.b, 1536, 0, 0, rows, compensation)?;
                run(&l.qkv, rows, y, tmp, false, 0)?;
                f.split_rotate(s, tmp, q, k, v, idx, w, rows)?;
                let full = [0, rows];
                let offsets = if i % 4 == 3 || i == 49 {
                    &full[..]
                } else {
                    &layout.offsets
                };
                for seg in offsets.windows(2) {
                    f.flash(s, q, k, v, y, seg[0], seg[1] - seg[0])?;
                }
                run(&l.proj, rows, y, x, false, compensation)?;
                norm(&l.post, x, y, 0, 0)?;
                run(&l.up, rows, y, tmp, true, 0)?;
                run(&l.down, rows, tmp, x, false, compensation)?;
            }
            if matches!(stage, VisionStage::Image | VisionStage::Block(49)) {
                norm(&self.post, x, y, 0, shuffle)?;
                output = y;
            }
            if matches!(stage, VisionStage::Image | VisionStage::Adapter) {
                run(&self.adapter1, rows / 4, y, x, true, 0)?;
                run(&self.adapter2, rows / 4, x, y, true, 0)?;
                run(&self.projection, rows / 4, y, tmp, false, 0)?;
                f.mg_norm(s, tmp, tmp, 0, 0, 6656, 0, 0, rows / 4, 0)?;
                output = tmp;
                count = rows as usize / 4 * EMBEDDING_WIDTH;
            }
        }
        end.record(s).map_err(err)?;
        end.synchronize().map_err(err)?;
        let ms = end.elapsed_ms(start).map_err(err)?;
        let mut result = vec![0u16; count];
        let code = unsafe {
            ffi::cuMemcpyDtoHAsync_v2(result.as_mut_ptr().cast(), output, count * 2, s.raw())
        };
        s.synchronize().map_err(err)?;
        if code != 0 {
            return Err(format!("vision download failed {code}"));
        }
        Ok((result, ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_cuda::{CudaContext, CudaDevice, CudaError, CudaGraphExec};

    /// The engine captures graphs on a blocking stream while another thread loads the encoder.
    #[test]
    #[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
    fn load_and_encode_run_beside_a_graph_capture() {
        let dir = std::env::var("MUSE_GLIMMER_DIR").unwrap();
        let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let guard = MemoryGuard::new(Default::default());
        let engine = CudaStream::new().unwrap();
        let grid_thw = [1, 32, 32];
        let values = (0..32 * 32 * 1176).map(|i| bf16((i * 31 % 255) as f32 / 127.5 - 1.)).collect();
        let patches = Patches { grid_thw, values };
        let run = || {
            ctx.set_current().map_err(err)?;
            let vision = MuseGlimmerVisionEncoder::load(&dir, &guard)?;
            vision.encode(&patches, &guard)
        };
        let mut beside = Err("not run".into());
        let graph = CudaGraphExec::capture(&engine, || {
            beside = std::thread::scope(|s| s.spawn(run).join().unwrap());
            Ok::<_, CudaError>(())
        });
        let beside = beside.unwrap();
        graph.unwrap();
        assert!(beside == run().unwrap(), "a capture changed the features");
    }
}
