use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use base64::Engine as _;
use image::GenericImageView;

use bare_cuda::ffi::cuMemcpyHtoD_v2;
use bare_cuda::vision_kernels::VisionKernels;
use bare_cuda::{CudaStream, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use crate::config::VisionConfig;
use crate::safetensors::{DType, SafetensorsArchive, TensorView};

const IMAGE_PLACEHOLDER_TOKEN_ID: u32 = 200054;
const IMAGE_CONTENT_TOKEN_ID: u32 = 200005;

pub fn image_placeholder_token_id() -> u32 {
    IMAGE_PLACEHOLDER_TOKEN_ID
}

pub fn image_content_token_id() -> u32 {
    IMAGE_CONTENT_TOKEN_ID
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> Result<(), String> {
    while !dst.is_empty() {
        let n = file
            .read_at(dst, offset)
            .map_err(|e| format!("pread failed at offset {offset}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF at offset {offset}"));
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Preprocesses raw image bytes (PNG/JPEG/BMP/PPM) into Inkling-2 ViT native 20x20x3 BF16 patches.
/// Returns `(patches_bf16_with_cls_row0, merged_rows, merged_cols)`.
pub fn preprocess_image_bytes(bytes: &[u8]) -> Result<(Vec<u16>, usize, usize), String> {
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image: {e}"))?;
    let (w_u32, h_u32) = dyn_img.dimensions();
    let width = w_u32 as usize;
    let height = h_u32 as usize;
    if width == 0 || height == 0 {
        return Err(String::from("image has zero dimensions"));
    }

    let rgba = dyn_img.to_rgba8();
    let raw = rgba.as_raw();
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let si = (y * width + x) * 4;
            let di = (y * width + x) * 3;
            let a = raw[si + 3] as u16;
            if a == 255 {
                rgb[di] = raw[si];
                rgb[di + 1] = raw[si + 1];
                rgb[di + 2] = raw[si + 2];
            } else {
                let bg: u16 = if ((x / 8) + (y / 8)) % 2 == 0 { 204 } else { 153 };
                rgb[di] = ((raw[si] as u16 * a + bg * (255 - a) + 127) / 255) as u8;
                rgb[di + 1] = ((raw[si + 1] as u16 * a + bg * (255 - a) + 127) / 255) as u8;
                rgb[di + 2] = ((raw[si + 2] as u16 * a + bg * (255 - a) + 127) / 255) as u8;
            }
        }
    }

    let rows = height.div_ceil(40);
    let cols = width.div_ceil(40);
    let h_native = rows * 2;
    let w_native = cols * 2;
    let patch_dim = 20 * 20 * 3;
    let total_rows = 1 + h_native * w_native;
    let mut out = vec![0u16; total_rows * patch_dim];
    let pad_bf16 = f32_to_bf16_bits(2.0 * (-1.0f32 / 255.0) - 1.0);

    for ry in 0..h_native {
        for cx in 0..w_native {
            let row_idx = 1 + ry * w_native + cx;
            let dst_base = row_idx * patch_dim;
            for py in 0..20 {
                let iy = ry * 20 + py;
                for px in 0..20 {
                    let ix = cx * 20 + px;
                    let off = dst_base + (py * 20 + px) * 3;
                    if iy < height && ix < width {
                        let s = (iy * width + ix) * 3;
                        out[off] = f32_to_bf16_bits(2.0 * (rgb[s] as f32 / 255.0) - 1.0);
                        out[off + 1] = f32_to_bf16_bits(2.0 * (rgb[s + 1] as f32 / 255.0) - 1.0);
                        out[off + 2] = f32_to_bf16_bits(2.0 * (rgb[s + 2] as f32 / 255.0) - 1.0);
                    } else {
                        out[off] = pad_bf16;
                        out[off + 1] = pad_bf16;
                        out[off + 2] = pad_bf16;
                    }
                }
            }
        }
    }

    Ok((out, rows, cols))
}

pub fn load_image_source(src: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = src.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .ok_or_else(|| String::from("invalid data URI"))?;
        if !header.contains(";base64") {
            return Err(String::from("only base64 data URIs are supported"));
        }
        return base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .map_err(|e| format!("base64 image decode failed: {e}"));
    }
    let path = src.strip_prefix("file://").unwrap_or(src);
    std::fs::read(path).map_err(|e| format!("failed to read image {path}: {e}"))
}

struct VisionLayerWeights {
    ln1_w: u64,
    ln1_b: u64,
    q_w: u64,
    q_b: u64,
    k_w: u64,
    k_b: u64,
    v_w: u64,
    v_b: u64,
    out_w: u64,
    out_b: u64,
    ls1_gamma: u64,
    ln2_w: u64,
    ln2_b: u64,
    fc_w: u64,
    fc_b: u64,
    proj_w: u64,
    proj_b: u64,
    ls2_gamma: u64,
}

pub struct VisionEngine {
    cfg: VisionConfig,
    vk: VisionKernels,
    _arena: UnifiedArena,
    patch_embed_w: u64,
    pos_embed: u64,
    cls_embed: u64,
    cls_pos_embed: u64,
    ln_pre_w: u64,
    ln_pre_b: u64,
    layers: Vec<VisionLayerWeights>,
    proj_in_w: u64,
    proj_out_w: u64,
}

impl VisionEngine {
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: VisionConfig,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        let model_dir = model_dir.as_ref();
        let st_path = model_dir.join("model-00001-of-00001.safetensors");
        let archive = SafetensorsArchive::open(&st_path)?;
        let vk = VisionKernels::load().map_err(|e| e.to_string())?;

        let mut total_bytes = 0usize;
        let mut count = 0usize;
        for name in archive.names() {
            if name.starts_with("model.visual.") {
                let view = archive.get(name)?;
                total_bytes += view.data.len();
                count += 1;
            }
        }
        if count == 0 {
            return Err(String::from("no model.visual.* tensors found in checkpoint"));
        }

        let arena_bytes = total_bytes + count * DEFAULT_ARENA_ALIGN;
        let mut arena =
            UnifiedArena::allocate_device(arena_bytes, guard).map_err(|e| e.to_string())?;
        let file = File::open(archive.file_path())
            .map_err(|e| format!("failed to open {}: {e}", archive.file_path().display()))?;
        let mut stage = Vec::<u8>::new();

        let mut load = |name: &str| -> Result<u64, String> {
            let view: TensorView<'_> = archive.get(name)?;
            if view.meta.dtype != DType::BF16 {
                return Err(format!("expected BF16 for {name}, got {:?}", view.meta.dtype));
            }
            let nbytes = view.data.len();
            let slice = arena
                .alloc_aligned(nbytes.max(16), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            stage.resize(nbytes, 0);
            read_exact_at(&file, &mut stage, archive.tensor_file_offset(&view))?;
            let code =
                unsafe { cuMemcpyHtoD_v2(slice.device_ptr, stage.as_ptr() as *const _, nbytes) };
            if code != bare_cuda::ffi::CUDA_SUCCESS {
                return Err(format!("cuMemcpyHtoD_v2 failed for {name} (code {code})"));
            }
            Ok(slice.device_ptr)
        };

        let patch_embed_w = load("model.visual.backbone.embeddings.patch_embedding.weight")?;
        let pos_embed = load("model.visual.backbone.embeddings.position_embedding")?;
        let cls_embed = load("model.visual.backbone.embeddings.class_embedding")?;
        let cls_pos_embed = load("model.visual.backbone.embeddings.cls_position_embedding")?;
        let ln_pre_w = load("model.visual.backbone.ln_pre.weight")?;
        let ln_pre_b = load("model.visual.backbone.ln_pre.bias")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.visual.backbone.layers.{i}");
            layers.push(VisionLayerWeights {
                ln1_w: load(&format!("{p}.ln_1.weight"))?,
                ln1_b: load(&format!("{p}.ln_1.bias"))?,
                q_w: load(&format!("{p}.self_attn.q_proj.weight"))?,
                q_b: load(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: load(&format!("{p}.self_attn.k_proj.weight"))?,
                k_b: load(&format!("{p}.self_attn.k_proj.bias"))?,
                v_w: load(&format!("{p}.self_attn.v_proj.weight"))?,
                v_b: load(&format!("{p}.self_attn.v_proj.bias"))?,
                out_w: load(&format!("{p}.self_attn.out_proj.weight"))?,
                out_b: load(&format!("{p}.self_attn.out_proj.bias"))?,
                ls1_gamma: load(&format!("{p}.ls_1.gamma"))?,
                ln2_w: load(&format!("{p}.ln_2.weight"))?,
                ln2_b: load(&format!("{p}.ln_2.bias"))?,
                fc_w: load(&format!("{p}.mlp.c_fc.weight"))?,
                fc_b: load(&format!("{p}.mlp.c_fc.bias"))?,
                proj_w: load(&format!("{p}.mlp.c_proj.weight"))?,
                proj_b: load(&format!("{p}.mlp.c_proj.bias"))?,
                ls2_gamma: load(&format!("{p}.ls_2.gamma"))?,
            });
        }

        let proj_in_w = load("model.visual.proj_in.weight")?;
        let proj_out_w = load("model.visual.proj_out.weight")?;

        Ok(Self {
            cfg,
            vk,
            _arena: arena,
            patch_embed_w,
            pos_embed,
            cls_embed,
            cls_pos_embed,
            ln_pre_w,
            ln_pre_b,
            layers,
            proj_in_w,
            proj_out_w,
        })
    }

    /// Encodes raw image bytes into GPU BF16 embeddings `[num_tokens, text_hidden_size]`.
    pub fn encode_image(
        &self,
        stream: &CudaStream,
        bytes: &[u8],
    ) -> Result<(DeviceBuffer, usize), String> {
        let (patches_bf16, rows, cols) = preprocess_image_bytes(bytes)?;
        let m = self.cfg.adapter_merge_size;
        let h_native = rows * m;
        let w_native = cols * m;
        let seq_len = 1 + h_native * w_native;
        let num_tokens = rows * cols;
        let width = self.cfg.hidden_size;
        let inter = (width as f32 * self.cfg.mlp_ratio) as usize;
        let proj_h = self.cfg.projection_hidden_dim;
        let text_h = self.cfg.text_hidden_size;
        let patch_dim = 3 * self.cfg.native_patch_size * self.cfg.native_patch_size;
        let head_dim = width / self.cfg.num_attention_heads;

        let mut patches_buf =
            DeviceBuffer::alloc_managed(patches_bf16.len() * 2).map_err(|e| e.to_string())?;
        unsafe {
            patches_buf
                .as_host_slice_mut::<u16>()
                .copy_from_slice(&patches_bf16);
        }

        let mut hidden = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let mut normed = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let q = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let k = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let v = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let attn_out = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let proj_out = DeviceBuffer::alloc(seq_len * width * 2).map_err(|e| e.to_string())?;
        let mlp_mid = DeviceBuffer::alloc(seq_len * inter * 2).map_err(|e| e.to_string())?;
        let pooled =
            DeviceBuffer::alloc(num_tokens * 4 * width * 2).map_err(|e| e.to_string())?;
        let proj_mid =
            DeviceBuffer::alloc(num_tokens * proj_h * 2).map_err(|e| e.to_string())?;
        let out_embeds =
            DeviceBuffer::alloc(num_tokens * text_h * 2).map_err(|e| e.to_string())?;

        self.vk
            .gemm(
                stream,
                patches_buf.as_device_ptr(),
                self.patch_embed_w,
                0,
                seq_len as i32,
                patch_dim as i32,
                width as i32,
                hidden.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;

        self.vk
            .pos_embed_cls(
                stream,
                hidden.as_device_ptr(),
                self.pos_embed,
                self.cls_embed,
                self.cls_pos_embed,
                h_native as i32,
                w_native as i32,
                self.cfg.posemb_grid_size as i32,
                width as i32,
            )
            .map_err(|e| e.to_string())?;

        self.vk
            .layernorm(
                stream,
                seq_len as u32,
                hidden.as_device_ptr(),
                self.ln_pre_w,
                self.ln_pre_b,
                width as i32,
                self.cfg.layer_norm_eps,
                normed.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        std::mem::swap(&mut hidden, &mut normed);

        let scale = (head_dim as f32).powf(-0.5);
        for l in &self.layers {
            self.vk
                .layernorm(
                    stream,
                    seq_len as u32,
                    hidden.as_device_ptr(),
                    l.ln1_w,
                    l.ln1_b,
                    width as i32,
                    self.cfg.layer_norm_eps,
                    normed.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;

            for (w, b, dst) in [
                (l.q_w, l.q_b, q.as_device_ptr()),
                (l.k_w, l.k_b, k.as_device_ptr()),
                (l.v_w, l.v_b, v.as_device_ptr()),
            ] {
                self.vk
                    .gemm(
                        stream,
                        normed.as_device_ptr(),
                        w,
                        b,
                        seq_len as i32,
                        width as i32,
                        width as i32,
                        dst,
                    )
                    .map_err(|e| e.to_string())?;
            }

            self.vk
                .rope_2d(
                    stream,
                    q.as_device_ptr(),
                    k.as_device_ptr(),
                    seq_len as i32,
                    w_native as i32,
                    self.cfg.num_attention_heads as i32,
                    head_dim as i32,
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .attn(
                    stream,
                    q.as_device_ptr(),
                    k.as_device_ptr(),
                    v.as_device_ptr(),
                    seq_len as i32,
                    self.cfg.num_attention_heads as i32,
                    head_dim as i32,
                    scale,
                    attn_out.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .gemm(
                    stream,
                    attn_out.as_device_ptr(),
                    l.out_w,
                    l.out_b,
                    seq_len as i32,
                    width as i32,
                    width as i32,
                    proj_out.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .layerscale_add(
                    stream,
                    hidden.as_device_ptr(),
                    proj_out.as_device_ptr(),
                    l.ls1_gamma,
                    seq_len as i32,
                    width as i32,
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .layernorm(
                    stream,
                    seq_len as u32,
                    hidden.as_device_ptr(),
                    l.ln2_w,
                    l.ln2_b,
                    width as i32,
                    self.cfg.layer_norm_eps,
                    normed.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .gemm(
                    stream,
                    normed.as_device_ptr(),
                    l.fc_w,
                    l.fc_b,
                    seq_len as i32,
                    width as i32,
                    inter as i32,
                    mlp_mid.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .gelu(stream, mlp_mid.as_device_ptr(), (seq_len * inter) as i32)
                .map_err(|e| e.to_string())?;

            self.vk
                .gemm(
                    stream,
                    mlp_mid.as_device_ptr(),
                    l.proj_w,
                    l.proj_b,
                    seq_len as i32,
                    inter as i32,
                    width as i32,
                    proj_out.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;

            self.vk
                .layerscale_add(
                    stream,
                    hidden.as_device_ptr(),
                    proj_out.as_device_ptr(),
                    l.ls2_gamma,
                    seq_len as i32,
                    width as i32,
                )
                .map_err(|e| e.to_string())?;
        }

        self.vk
            .spatial_pool_2x2(
                stream,
                hidden.as_device_ptr(),
                rows as i32,
                cols as i32,
                width as i32,
                pooled.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;

        self.vk
            .gemm(
                stream,
                pooled.as_device_ptr(),
                self.proj_in_w,
                0,
                num_tokens as i32,
                (4 * width) as i32,
                proj_h as i32,
                proj_mid.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;

        self.vk
            .gelu(stream, proj_mid.as_device_ptr(), (num_tokens * proj_h) as i32)
            .map_err(|e| e.to_string())?;

        self.vk
            .gemm(
                stream,
                proj_mid.as_device_ptr(),
                self.proj_out_w,
                0,
                num_tokens as i32,
                proj_h as i32,
                text_h as i32,
                out_embeds.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;

        stream.synchronize().map_err(|e| e.to_string())?;
        Ok((out_embeds, num_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn vision_preprocessor_pads_and_patches_40x40() {
        let img = ImageBuffer::from_fn(50, 30, |_x, _y| Rgb([255u8, 0u8, 0u8]));
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let (patches, rows, cols) = preprocess_image_bytes(&png_bytes).unwrap();
        assert_eq!((rows, cols), (1, 2)); // 30->1*40, 50->2*40
        // 1 CLS row + (2*4) native 20x20x3 patches = 9 rows
        assert_eq!(patches.len(), 9 * 1200);
        // CLS row is zero
        assert!(patches[..1200].iter().all(|&b| b == 0));
        // Top-left pixel of patch 1 should be pure red: R=+1.0 (0x3F80), G=-1.0 (0xBF80), B=-1.0
        assert_eq!(patches[1200], 0x3F80);
        assert_eq!(patches[1201], 0xBF80);
        assert_eq!(patches[1202], 0xBF80);
    }
}
