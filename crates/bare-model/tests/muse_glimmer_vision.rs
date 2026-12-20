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
        f.rotate(&s, ptr(&q), ptr(&k), ptr(&idx), 4, 1).unwrap();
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
def unpack(key):
 w=sd[key]
 if w.dtype==torch.uint8:
  codes=torch.stack((w&15,w>>4),dim=-1).flatten(1).long()
  return (lut[codes]*sd[key+'_scale'].float().repeat_interleave(16,1)*sd[key+'_scale_2']).bfloat16()
 if w.dtype==torch.float8_e4m3fn:
  return (w.float()*torch.exp2(sd[key+'_scale_inv'].float()-127).repeat_interleave(32,1)).bfloat16()
 return w
for mod,name in [(tower,'tower'),(adapter,'adapter'),(projection,'projection')]:
 mod.load_state_dict({k:unpack('model.vision_'+name+'.'+k) for k in mod.state_dict()},assign=True)
 mod.eval()
processor=MuseGlimmerImageProcessor()
for w,h in [(448,448),(896,504),(103,71)]:
 y,x=np.indices((h,w))
 img=Image.fromarray(np.stack([x*255//w,y*255//h,(x//32+y//32)%2*200],axis=-1).astype('uint8'))
 inp=processor(images=[img],return_tensors='pt')
 if w==103:
  out=inp.pixel_values.bfloat16()
 else:
  z=tower(inp.pixel_values.cuda(),inp.image_grid_thw.cuda()).last_hidden_state
  out=norm(projection(adapter(z)))
 sys.stdout.buffer.write(out.contiguous().view(torch.int16).cpu().numpy().tobytes())
"#;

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
    let mut expected = reference.stdout.as_slice();
    let mut ok = true;
    for (w, h) in [(448, 448), (896, 504), (103, 71)] {
        let bytes = rgb(w, h);
        let start = std::time::Instant::now();
        let actual = if w == 103 {
            MuseGlimmerImageProcessor::process(&bytes).unwrap().values
        } else {
            model.encode_image(&bytes, &guard).unwrap()
        };
        let ms = start.elapsed().as_secs_f64() * 1000.;
        if w != 103 {
            assert_eq!(actual.len(), (w * h / 784) as usize * 6656);
        }
        let (data, rest) = expected.split_at(actual.len() * 2);
        expected = rest;
        let (mut xx, mut xy, mut yy, mut ae, mut max) = (0., 0., 0., 0., 0f64);
        for (&a, b) in actual.iter().zip(data.as_chunks::<2>().0.iter()) {
            let x = float(a) as f64;
            let y = float(u16::from_le_bytes([b[0], b[1]])) as f64;
            xx += x * x;
            xy += x * y;
            yy += y * y;
            ae += (x - y).abs();
            max = max.max((x - y).abs());
        }
        let cos = xy / (xx * yy).sqrt();
        let mae = ae / actual.len() as f64;
        eprintln!("{w}x{h} {ms:.2} ms cosine={cos:.9} MAE={mae:.7} max={max:.7}");
        ok &= cos > 0.9995
            && if w == 103 {
                mae < 0.005 && max < 0.025
            } else {
                mae < 0.02 && max < 0.5
            };
    }
    assert!(expected.is_empty() && ok);
}
