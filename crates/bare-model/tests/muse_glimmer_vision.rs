use bare_cuda::{
    muse_glimmer_vision_kernels::VisionKernels, CudaContext, CudaDevice, CudaStream, DeviceBuffer,
};
use bare_model::muse_glimmer::vision::*;
use bare_runtime::mem_guard::MemoryGuard;
use std::io::Cursor;
fn rgb(w: u32, h: u32) -> Vec<u8> {
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            (x * 255 / w) as u8,
            (y * 255 / h) as u8,
            ((x / 32 + y / 32) % 2 * 200) as u8,
        ])
    });
    let mut dst = Cursor::new(Vec::new());
    img.write_to(&mut dst, image::ImageFormat::Png).unwrap();
    dst.into_inner()
}
fn float(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
fn bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 32767 + ((b >> 16) & 1)) >> 16) as u16
}
#[test]
fn resize_patch_and_window() {
    assert_eq!(smart_resize(504, 896), (504, 896));
    assert_eq!(smart_resize(3584, 3584), (1792, 1792));
    assert_eq!(smart_resize(1, 1), (28, 28));
    let p = MuseGlimmerImageProcessor::process(&rgb(56, 28)).unwrap();
    assert_eq!(p.grid_thw, [1, 2, 4]);
    for row in p.values.as_chunks::<1176>().0 {
        assert_eq!(row[..588], row[588..]);
    }
    assert_eq!(p.values[1176], bits(63. * 2. / 255. - 1.));
    assert_eq!(float(p.values[1176 + 196]), -1.);
    assert_eq!(p.values[2 * 1176 + 392 + 4], bits(200. * 2. / 255. - 1.));
    let l = WindowLayout::new(36, 64);
    assert_eq!(l.offsets, [0, 1024, 2048, 2176, 2304]);
    assert_eq!(&l.index[31..34], &[31, 64, 65]);
    assert_eq!(&l.shuffle[..4], &[0, 1, 4, 5]);
    assert_eq!(l.shuffle[32], 2);
    assert_eq!(l.index[1024], 32);
}

fn device<T: Copy>(v: &[T]) -> DeviceBuffer {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) };
    let b = DeviceBuffer::alloc(bytes.len()).unwrap();
    bare_cuda::copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
    b
}
fn read(b: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut data = vec![0; 2 * n];
    bare_cuda::copy_from_device_sync(&mut data, b.as_device_ptr()).unwrap();
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|p| float(u16::from_le_bytes([p[0], p[1]])))
        .collect()
}
#[test]
fn kernel_reference() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let f = VisionKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let ptr = DeviceBuffer::as_device_ptr;
    let x = device(&[bits(0.5); 32]);
    let w = device(&[0x38u8; 32]);
    let scale = device(&[124u8, 56]);
    let global = device(&[0.25f32]);
    let bias = device(&[bits(-0.25)]);
    let out = device(&[0u16]);
    unsafe {
        f.linear(
            &s,
            ptr(&x),
            ptr(&w),
            ptr(&scale),
            0,
            ptr(&bias),
            ptr(&out),
            1,
            1,
            32,
            0,
            0,
        )
        .unwrap();
        s.synchronize().unwrap();
        assert_eq!(read(&out, 1), [32. * 0.5 * 2f32.powi(124 - 127) - 0.25]);
        let mx = device(&[0u8; 66]);
        let input = device(&[bits(0.52734375); 32]);
        f.split_activation(&s, ptr(&input), ptr(&mx), 32).unwrap();
        f.mx_linear(
            &s,
            ptr(&mx),
            ptr(&w),
            ptr(&scale),
            ptr(&bias),
            ptr(&out),
            1,
            1,
            32,
            0,
        )
        .unwrap();
        s.synchronize().unwrap();
        assert_eq!(
            read(&out, 1),
            [32. * 0.52734375 * 2f32.powi(124 - 127) - 0.25]
        );
        let packed = device(&[0x29u8; 16]);
        let local = device(&[56u8, 48]);
        f.linear(
            &s,
            ptr(&x),
            ptr(&packed),
            ptr(&local),
            ptr(&global),
            ptr(&bias),
            ptr(&out),
            1,
            1,
            32,
            1,
            0,
        )
        .unwrap();
        s.synchronize().unwrap();
        // 8 pairs per group, low nibble -0.5 then high +1, GELU(0.5).
        assert_eq!(read(&out, 1), [float(bits(0.34573123))]);
        // Probe a partial final attention tile with a nonzero segment offset.
        // Uniform logits should average every value, including future rows.
        let empty = device(&vec![0u16; 18 * 1536]);
        let values = device(
            &(0..18 * 1536)
                .map(|p| bits((p / 1536) as f32))
                .collect::<Vec<_>>(),
        );
        let result = device(&vec![0u16; 18 * 1536]);
        f.flash(
            &s,
            ptr(&empty),
            ptr(&empty),
            ptr(&values),
            ptr(&result),
            1,
            17,
        )
        .unwrap();
        s.synchronize().unwrap();
        let data = read(&result, 18 * 1536);
        assert!(data[..1536].iter().all(|&x| x == 0.));
        assert!(data[1536..].iter().all(|&x| x == 9.));

        // Two channels, four patches. Norm preserves the signs, and the
        // merged output must have all four values of channel zero first.
        let x = device(&[1., -1., 1., -1., -1., 1., 1., -1.].map(bits));
        let weights = device(&[bits(1.); 2]);
        let scatter = device(&[0u32, 1, 2, 3]);
        f.mg_norm(
            &s,
            ptr(&x),
            ptr(&result),
            ptr(&weights),
            ptr(&empty),
            2,
            0,
            ptr(&scatter),
            4,
            0,
        )
        .unwrap();
        s.synchronize().unwrap();
        assert_eq!(read(&result, 8), [1., 1., -1., 1., -1., -1., 1., -1.]);
        let table = device(&vec![bits(1.); 1024 * 1536]);
        let a = device(&vec![0u16; 64 * 2 * 1536]);
        f.position(&s, ptr(&a), ptr(&table), 64, 2).unwrap();
        s.synchronize().unwrap();
        let z = read(&a, 64 * 2 * 1536);
        assert_eq!((z[0], z[3072], z[z.len() - 1]), (0.75, 1., 0.75));
        let idx = device(&[2u32]);
        let mut head = vec![0u16; 1536];
        head[..48].fill(bits(1.));
        let q = device(&head);
        let k = device(&head);
        let joined = device(&head.repeat(3));
        f.split_rotate(
            &s,
            ptr(&joined),
            ptr(&q),
            ptr(&k),
            ptr(&result),
            ptr(&idx),
            4,
            1,
        )
        .unwrap();
        s.synchronize().unwrap();
        let result = read(&q, 96);
        for i in 0..48 {
            let a = if i < 24 { 3. } else { 1. } * 10000f32.powf(-((i % 24) as f32) / 24.);
            assert_eq!(result[i], float(bits(a.cos())));
            assert_eq!(result[i + 48], float(bits(a.sin())));
        }
    }
}

const REFERENCE: &str = r#"
import sys, torch, numpy as np
from PIL import Image
from safetensors.torch import load_file
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
 MuseGlimmerConfig,MuseGlimmerVisionModel,MuseGlimmerVisionAdapter,MuseGlimmerRMSNorm)
from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
torch.set_grad_enabled(False)
root=sys.argv[1]
cfg=MuseGlimmerConfig.from_pretrained(root,local_files_only=True)
vc=cfg.vision_config
assert vc.rope_parameters['rope_type']=='axial'
vc._attn_implementation='sdpa'
with torch.device('meta'):
 tower=MuseGlimmerVisionModel(vc)
 adapter=MuseGlimmerVisionAdapter(cfg)
 projection=torch.nn.Linear(4096,6656,bias=False)
tower.rotary_emb.inv_freq=tower.rotary_emb.compute_axial_rope_parameters(vc,device="cuda")[0]
norm=MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps,with_scale=False)
sd=load_file(root+'/model-00005-of-00005.safetensors',device='cuda:0')
lut=torch.tensor([0,.5,1,1.5,2,3,4,6],device='cuda')
lut=torch.cat((lut,-lut))
assert vc.hidden_act==cfg.projector_hidden_act=='gelu'
torch.backends.cuda.matmul.allow_tf32=False
def unpack(key):
 w=sd[key]
 if w.dtype==torch.uint8:
  codes=torch.stack((w&15,w>>4),dim=-1).flatten(1).long()
  return lut[codes]*sd[key+'_scale'].float().repeat_interleave(16,1)*sd[key+'_scale_2']
 if w.dtype==torch.float8_e4m3fn:
  return w.float()*torch.exp2(sd[key+'_scale_inv'].float()-127).repeat_interleave(32,1)
 return w.float()
modules=[(tower,'tower'),(adapter,'adapter'),(projection,'projection')]
for mod,name in modules:
 mod.load_state_dict({k:unpack('model.vision_'+name+'.'+k) for k in mod.state_dict()},assign=True)
 mod.float().eval()
del sd
def image(w,h):
 y,x=np.indices((h,w))
 img=Image.fromarray(np.stack([x*255//w,y*255//h,(x//32+y//32)%2*200],axis=-1).astype('uint8'))
 inp=MuseGlimmerImageProcessor()(images=[img],return_tensors='pt')
 return inp.pixel_values.cuda(),inp.image_grid_thw.cuda()
def run(pair,backend):
 vc._attn_implementation=backend
 z=tower(*pair).last_hidden_state
 return z,norm(projection(adapter(z)))
def emit(x):
 x=x.contiguous().cpu()
 if x.dtype==torch.bfloat16: x=x.view(torch.int16)
 sys.stdout.buffer.write(x.numpy().tobytes())
images=[image(448,448),image(896,504)]
truth=[run(pair,'eager')[1] for pair in images]
# Cast parameters only. The axial frequency buffer must remain FP32.
for mod,_ in modules:
 for param in mod.parameters(): param.data=param.data.bfloat16()
for pair,fp32 in zip(images,truth):
 eager=run(pair,'eager')[1]
 inputs={}
 outputs={}
 def save(i):
  def hook(module,args,out):
   inputs[i]=args[0]
   outputs[i]=out
  return hook
 handles=[tower.layers[i].register_forward_hook(save(i)) for i in [0,3,49]]
 merged,sdpa=run(pair,'sdpa')
 for handle in handles:handle.remove()
 for x in [fp32,sdpa,eager,pair[0].bfloat16(),inputs[0],outputs[0],inputs[3],outputs[3],inputs[49],merged]:
  emit(x)
emit(image(103,71)[0].bfloat16())
"#;

fn take_bf16(src: &mut &[u8], count: usize) -> Vec<u16> {
    let (data, rest) = src.split_at(count * 2);
    *src = rest;
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn metrics(
    label: &str,
    actual: &[u16],
    expected: impl ExactSizeIterator<Item = f32>,
) -> (f64, f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let (mut xx, mut xy, mut yy, mut ae, mut max) = (0., 0., 0., 0., 0f64);
    for (&a, b) in actual.iter().zip(expected) {
        let x = float(a) as f64;
        let y = b as f64;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        ae += (x - y).abs();
        max = max.max((x - y).abs());
    }
    let cos = xy / (xx * yy).sqrt();
    let mae = ae / actual.len() as f64;
    assert!(cos.is_finite() && mae.is_finite(), "non-finite {label}");
    eprintln!("{label} cosine={cos:.9} MAE={mae:.8} max={max:.7}");
    (cos, mae, max)
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn checkpoint() {
    let dir = std::env::var("MUSE_GLIMMER_DIR").unwrap();
    let reference =
        std::process::Command::new("/home/decapostos/.local/opt/tensorfold-studio/venv/bin/python")
            .args(["-c", REFERENCE, &dir])
            .stderr(std::process::Stdio::inherit())
            .output()
            .unwrap();
    assert!(reference.status.success());
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let guard = MemoryGuard::new(Default::default());
    let model = MuseGlimmerVisionEncoder::load(dir, &guard).unwrap();
    let mut src = reference.stdout.as_slice();
    let mut failures = Vec::new();
    for (w, h) in [(448, 448), (896, 504)] {
        let bytes = rgb(w, h);
        let start = std::time::Instant::now();
        let patches = MuseGlimmerImageProcessor::process(&bytes).unwrap();
        let cpu = start.elapsed().as_secs_f64() * 1000.;
        let grid_thw = patches.grid_thw;
        let rows = (w * h / 196) as usize;
        let count = rows / 4 * EMBEDDING_WIDTH;
        let (truth, rest) = src.split_at(count * 4);
        src = rest;
        let fp32 = || {
            truth
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
        };
        let sdpa = take_bf16(&mut src, count);
        let eager = take_bf16(&mut src, count);
        let mut input = take_bf16(&mut src, rows * 1176);
        assert!(patches.values == input, "processor mismatch");
        eprintln!("{w}x{h}");
        for stage in [
            VisionStage::Patch,
            VisionStage::Block(0),
            VisionStage::Block(3),
            VisionStage::Block(49),
            VisionStage::Adapter,
        ] {
            if matches!(stage, VisionStage::Block(3 | 49)) {
                input = take_bf16(&mut src, rows * 1536);
            }
            let (actual, ms) = model
                .run_stage(
                    &Patches {
                        grid_thw,
                        values: input,
                    },
                    stage,
                )
                .unwrap();
            input = if stage == VisionStage::Adapter {
                sdpa.clone()
            } else {
                take_bf16(&mut src, rows * 1536)
            };
            let (cos, mae, _) = metrics(
                &format!("{stage:?} {ms:.3}ms"),
                &actual,
                input.iter().copied().map(float),
            );
            if !(cos > 0.9999 && mae < 0.002) {
                failures.push(format!("{w} {stage:?}"));
            }
        }
        let actual = model.encode(&patches, &guard).unwrap();
        let mut times = [0f32; 5];
        for ms in &mut times {
            let (again, elapsed) = model.run_stage(&patches, VisionStage::Image).unwrap();
            assert!(again == actual, "non-deterministic encode");
            *ms = elapsed;
        }
        times.sort_by(f32::total_cmp);
        eprintln!(
            "cpu_preprocess_ms={cpu:.3} gpu_encode_ms={:.3} samples={times:?}",
            times[2]
        );
        let (s, sm, _) = metrics("SDPA vs FP32", &sdpa, fp32());
        let (e, em, _) = metrics("eager vs FP32", &eager, fp32());
        let (b, bm, _) = metrics("BARE vs FP32", &actual, fp32());
        metrics("BARE vs SDPA", &actual, sdpa.iter().copied().map(float));
        if !(b >= 0.985 && b >= s.min(e) && bm <= sm.max(em) * 1.05) {
            failures.push(format!("{w} FP32"));
        }
    }
    let actual = MuseGlimmerImageProcessor::process(&rgb(103, 71)).unwrap();
    let expected = take_bf16(&mut src, actual.values.len());
    let (cos, mae, max) = metrics("Lanczos", &actual.values, expected.into_iter().map(float));
    assert!(src.is_empty() && cos > 0.9995 && mae < 0.005 && max < 0.025);
    assert!(failures.is_empty(), "failed stages: {failures:?}");
}

#[test]
fn partial_tiles() {
    const M: usize = 17;
    const N: usize = 19;
    const K: usize = 64;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let f = VisionKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let ptr = DeviceBuffer::as_device_ptr;
    let x: Vec<_> = (0..M * K)
        .map(|p| {
            if p / K == 8 {
                0.
            } else {
                ((p * 13 + p / K * 7) % 29) as f32 / 16. - 0.75
            }
        })
        .collect();
    let a = device(&x.iter().map(|&v| bits(v)).collect::<Vec<_>>());
    let mx = device(&vec![0u8; M * K / 32 * 66]);
    let out = device(&vec![0u16; M * N + 1]);
    let bias = device(&[bits(0.125); N]);
    let scales: Vec<u8> = (0..N * K / 32).map(|p| 124 + (p % 4) as u8).collect();
    let scale = device(&scales);
    let global = device(&[0.5f32]);
    let local = device(
        &(0..N * K / 16)
            .map(|i| if i % 2 == 0 { 56u8 } else { 48 })
            .collect::<Vec<_>>(),
    );
    let code = |i: usize| (i * 3 + i / K * 5) % 4;
    let fp8 = device(
        &(0..N * K)
            .map(|i| [0x38u8, 0xb0, 0x40, 0xbc][code(i)])
            .collect::<Vec<_>>(),
    );
    let fp4 = device(
        &(0..N * K / 2)
            .map(|i| {
                let nib = |p| [2u8, 9, 4, 11][code(p)];
                nib(i * 2) | (nib(i * 2 + 1) << 4)
            })
            .collect::<Vec<_>>(),
    );
    let base = |i| [1f32, -0.5, 2., -1.5][code(i)];
    let bf = device(&(0..N * K).map(|i| bits(base(i))).collect::<Vec<_>>());
    unsafe {
        f.split_activation(&s, ptr(&a), ptr(&mx), (M * K) as u32)
            .unwrap();
        for kind in 0..4 {
            if kind == 0 {
                f.mx_linear(
                    &s,
                    ptr(&mx),
                    ptr(&fp8),
                    ptr(&scale),
                    ptr(&bias),
                    ptr(&out),
                    17,
                    19,
                    64,
                    0,
                )
                .unwrap();
            } else if kind == 3 {
                f.dense(
                    &s,
                    ptr(&a),
                    ptr(&bf),
                    ptr(&bias),
                    ptr(&out),
                    17,
                    19,
                    64,
                    0,
                    0,
                )
                .unwrap();
            } else {
                let (w, l, g) = if kind == 1 {
                    (ptr(&fp4), ptr(&local), ptr(&global))
                } else {
                    (ptr(&bf), 0, 0)
                };
                f.linear(
                    &s,
                    ptr(&a),
                    w,
                    l,
                    g,
                    ptr(&bias),
                    ptr(&out),
                    17,
                    19,
                    64,
                    0,
                    0,
                )
                .unwrap();
            }
            s.synchronize().unwrap();
            let got = read(&out, M * N + 1);
            assert_eq!(got[M * N], 0.);
            for i in 0..M {
                for j in 0..N {
                    let sum = (0..K)
                        .map(|l| {
                            let p = j * K + l;
                            let factor = match kind {
                                0 => 2f32.powi(i32::from(scales[p / 32]) - 127),
                                1 => {
                                    if l % 32 < 16 {
                                        0.5
                                    } else {
                                        0.25
                                    }
                                }
                                _ => 1.,
                            };
                            x[i * K + l] * base(p) * factor
                        })
                        .sum::<f32>();
                    assert_eq!(
                        got[i * N + j],
                        float(bits(sum + 0.125)),
                        "kind={kind} row={i} col={j}"
                    );
                }
            }
        }
        // The head pitch is fixed at 96. Exercise a 17 x 19 score rectangle
        // with 64 nonzero features, zero-padding the remaining dimensions.
        let mut queries = vec![0u16; N * 1536];
        let mut keys = queries.clone();
        let mut values = queries.clone();
        for i in 0..N {
            for d in 0..K {
                queries[i * 1536 + d] = bits(if i < M { (i + 1) as f32 / 32. } else { 0. });
                keys[i * 1536 + d] = bits(i as f32 / 32.);
            }
            for d in 0..96 {
                values[i * 1536 + d] = bits(((i + d) % 11 + 1) as f32);
            }
        }
        let (q, k, v, dst) = (
            device(&queries),
            device(&keys),
            device(&values),
            device(&queries),
        );
        f.flash(&s, ptr(&q), ptr(&k), ptr(&v), ptr(&dst), 0, N as u32)
            .unwrap();
        s.synchronize().unwrap();
        let got = read(&dst, 1536 * N);
        for i in 0..M {
            let probs: Vec<_> = (0..N)
                .map(|j| ((i + 1) as f32 * (j as f32 - 18.) / 16. / 96f32.sqrt()).exp())
                .collect();
            for d in 0..96 {
                let sum = probs
                    .iter()
                    .enumerate()
                    .map(|(j, &p)| float(bits(p)) * float(values[j * 1536 + d]))
                    .sum::<f32>();
                let expected = bits(sum / probs.iter().sum::<f32>());
                assert!(
                    bits(got[i * 1536 + d]).abs_diff(expected) <= 1,
                    "flash row={i} dim={d}"
                );
            }
        }
    }
}

#[test]
fn muse_image_rows_are_keyed_by_content() {
    let image = |seed: u16| Patches { grid_thw: [1, 4, 6], values: (0..4 * 6 * 1176).map(|i| i as u16 ^ seed).collect() };
    let (a, b) = (image(0), image(1));
    assert_eq!(a.rows(), 6);
    assert_eq!(a.cache_ids(), image(0).cache_ids());
    assert!(a.cache_ids().iter().zip(b.cache_ids()).all(|(&x, y)| x != y && x >= 0x8000_0000));
    let (ids, starts) = expand_images(&[1, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID], &[a, b]).unwrap();
    assert_eq!((ids.len(), starts), (18, vec![2, 11]));
    assert_eq!((ids[1], ids[8], ids[9], ids[10], ids[17]), (200080, 200081, 2, 200080, 200081));
    assert!(expand_images(&[1, 2], &[image(0)]).is_err());
}
