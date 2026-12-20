//! Single-image ViT-G/14 perception tower for the Glimmer 1.5 serving package.
use crate::safetensors::{DType, SafetensorsArchive};
use bare_cuda::{ffi, muse_glimmer_vision_kernels::VisionKernels, CudaStream};
use bare_runtime::{
    arena::{UnifiedArena, DEFAULT_ARENA_ALIGN},
    mem_guard::MemoryGuard,
};
use image::RgbImage;
use std::path::Path;

pub const IMAGE_TOKEN_ID: u32 = 200092;
pub const EMBEDDING_WIDTH: usize = 6656;
pub struct MuseGlimmerImageProcessor;
pub struct Patches {
    pub grid_thw: [u32; 3],
    pub values: Vec<u16>,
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
fn upload<T: Copy>(a: &mut UnifiedArena, data: &[T]) -> Result<u64, String> {
    let n = std::mem::size_of_val(data);
    let ptr = alloc(a, n)?;
    let code = unsafe { ffi::cuMemcpyHtoD_v2(ptr, data.as_ptr().cast(), n) };
    if code != 0 {
        return Err(format!("vision upload failed {code}"));
    }
    Ok(ptr)
}
struct Linear {
    w: u64,
    scale: u64,
    global: u64,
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
    q: Linear,
    k: Linear,
    v: Linear,
    proj: Linear,
    post: Norm,
    up: Linear,
    down: Linear,
}
pub struct MuseGlimmerVisionEncoder {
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
}

impl MuseGlimmerVisionEncoder {
    pub fn load(dir: impl AsRef<Path>, guard: &MemoryGuard) -> Result<Self, String> {
        use DType::*;
        let archive =
            SafetensorsArchive::open(dir.as_ref().join("model-00005-of-00005.safetensors"))?;
        let mut arena = UnifiedArena::allocate_device(
            archive.file_size_bytes() + archive.len() * DEFAULT_ARENA_ALIGN,
            guard,
        )
        .map_err(err)?;
        let mut get = |name: &str, dtype, shape: &[usize]| {
            let t = archive.get(&format!("model.vision_{name}"))?;
            t.expect_shape(shape)?;
            t.expect_dtype(dtype)?;
            upload(&mut arena, t.data)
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
            let (scale, global) = match dtype {
                U8 => (
                    load("weight_scale", F8E4M3, &[n, k / 16])?,
                    load("weight_scale_2", F32, &[1])?,
                ),
                F8E4M3 => (load("weight_scale_inv", U8, &[n, k / 32])?, 0),
                _ => (0, 0),
            };
            let bias = if dtype == BF16 {
                0
            } else {
                load("bias", BF16, &[n])?
            };
            Ok(Linear {
                w,
                scale,
                global,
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
                q: layer("attn.q_proj", 1536, 1536, F8E4M3)?,
                k: layer("attn.k_proj", 1536, 1536, F8E4M3)?,
                v: layer("attn.v_proj", 1536, 1536, F8E4M3)?,
                proj: layer("attn.proj", 1536, 1536, F8E4M3)?,
                up: layer("mlp.fc1", 8960, 1536, U8)?,
                down: layer("mlp.fc2", 1536, 8960, F8E4M3)?,
            });
        }
        Ok(Self {
            kernels: VisionKernels::load()?,
            position,
            pre,
            post,
            layers,
            patch: linear("tower.patch_embedder.patch_embedding", 1536, 1176, BF16)?,
            adapter1: linear("adapter.fc1", 4096, 6144, BF16)?,
            adapter2: linear("adapter.fc2", 4096, 4096, BF16)?,
            projection: linear("projection", 6656, 4096, BF16)?,
            _weights: arena,
        })
    }

    /// Returns row-major BF16 bits, one row per image placeholder.
    pub fn encode_image(&self, bytes: &[u8], guard: &MemoryGuard) -> Result<Vec<u16>, String> {
        self.encode(&MuseGlimmerImageProcessor::process(bytes)?, guard)
    }
    pub fn encode(&self, input: &Patches, guard: &MemoryGuard) -> Result<Vec<u16>, String> {
        let [frames, h, w] = input.grid_thw;
        if frames != 1
            || h == 0
            || w == 0
            || h % 2 != 0
            || w % 2 != 0
            || u64::from(h) * u64::from(w) > 16384
            || input.values.len() != (h * w * 1176) as usize
        {
            return Err("invalid Glimmer patch grid".into());
        }
        let rows = h * w;
        let layout = WindowLayout::new(h, w);
        let mut arena = UnifiedArena::allocate_device(
            rows as usize * (2 * (1176 + 5 * 1536 + 8960) + 8 + 8960 * 66 / 32)
                + 10 * DEFAULT_ARENA_ALIGN,
            guard,
        )
        .map_err(err)?;
        let pixels = upload(&mut arena, &input.values)?;
        let idx = upload(&mut arena, &layout.index)?;
        let shuffle = upload(&mut arena, &layout.shuffle)?;
        let packed = alloc(&mut arena, rows as usize * 8960 * 66 / 32)?;
        let mut buf = |width| alloc(&mut arena, rows as usize * width * 2);
        let (x, y, q, k, v, tmp) = (
            buf(1536)?,
            buf(1536)?,
            buf(1536)?,
            buf(1536)?,
            buf(1536)?,
            buf(8960)?,
        );
        let s = CudaStream::new().map_err(err)?;
        let f = &self.kernels;
        // All pointers below belong to the two guarded arenas. Each call uses
        // the same stream, including reuse of tmp for projected features.
        unsafe {
            let run = |l: &Linear, m, a, b, gelu: bool, skip| {
                if l.scale != 0 && l.global == 0 {
                    f.split_activation(&s, a, packed, m * l.k)?;
                    return f.mx_linear(&s, packed, l.w, l.scale, l.bias, b, m, l.n, l.k, skip);
                }
                f.linear(
                    &s,
                    a,
                    l.w,
                    l.scale,
                    l.global,
                    l.bias,
                    b,
                    m,
                    l.n,
                    l.k,
                    gelu.into(),
                    skip,
                )
            };
            let norm = |l: &Norm, a, b, gather, scatter| {
                f.mg_norm(&s, a, b, l.w, l.b, 1536, gather, scatter, rows)
            };
            run(&self.patch, rows, pixels, y, false, 0)?;
            f.position(&s, y, self.position, h, w)?;
            norm(&self.pre, y, x, idx, 0)?;
            for (i, l) in self.layers.iter().enumerate() {
                norm(&l.pre, x, y, 0, 0)?;
                // Q/K/V consume identical normalized rows.
                f.split_activation(&s, y, packed, rows * 1536)?;
                for (p, dst) in [(&l.q, q), (&l.k, k), (&l.v, v)] {
                    f.mx_linear(&s, packed, p.w, p.scale, p.bias, dst, rows, p.n, p.k, 0)?;
                }
                f.rotate(&s, q, k, idx, w, rows)?;
                let full = [0, rows];
                let offsets = if i % 4 == 3 || i == 49 {
                    &full[..]
                } else {
                    &layout.offsets
                };
                for seg in offsets.windows(2) {
                    f.flash(&s, q, k, v, y, seg[0], seg[1] - seg[0])?;
                }
                run(&l.proj, rows, y, x, false, x)?;
                norm(&l.post, x, y, 0, 0)?;
                run(&l.up, rows, y, tmp, true, 0)?;
                run(&l.down, rows, tmp, x, false, x)?;
            }
            norm(&self.post, x, y, 0, shuffle)?;
            run(&self.adapter1, rows / 4, y, x, true, 0)?;
            run(&self.adapter2, rows / 4, x, y, true, 0)?;
            run(&self.projection, rows / 4, y, tmp, false, 0)?;
            f.mg_norm(&s, tmp, tmp, 0, 0, 6656, 0, 0, rows / 4)?;
        }
        s.synchronize().map_err(err)?;
        let mut result = vec![0u16; rows as usize / 4 * EMBEDDING_WIDTH];
        let code =
            unsafe { ffi::cuMemcpyDtoH_v2(result.as_mut_ptr().cast(), tmp, result.len() * 2) };
        if code != 0 {
            return Err(format!("vision download failed {code}"));
        }
        Ok(result)
    }
}
