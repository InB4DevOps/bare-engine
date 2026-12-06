use super::*;
use crate::qwen4::{Qwen4Config, Qwen4Weights};
use bare_cuda::{CudaContext, CudaDevice};

#[test]
#[ignore = "GB10 QSA single-row component benchmark; run in release mode"]
fn qsa_single_row_grouped_vs_serial() {
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let path = std::path::Path::new(&dir);
    let cfg = Qwen4Config::from_dir(path).unwrap();
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let ops = Ops::new(Qwen4Weights::open(path, &cfg).unwrap()).unwrap();
    let p = "model.language_model.layers.3.self_attn";
    let row: Vec<_> = (0..2048).map(|d| bf16((d as f32 * 0.013).cos())).collect();
    for pos in [3, 2055, 131071] {
        let mut state = Qsa::new(pos + 1).unwrap();
        let mut seed = 997u32;
        // Upload initialized finite cache rows in chunks; fixture setup is untimed.
        let block: Vec<u16> = (0..65536)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as u16 & 0x807f) | ((((seed >> 8) % 12 + 120) as u16) << 7)
            })
            .collect();
        for cache in [&state.keys, &state.values, &state.compressed] {
            for off in (0..cache.len_bytes()).step_by(block.len() * 2) {
                let count = block.len().min((cache.len_bytes() - off) / 2);
                copy_to_device_sync(cache.as_device_ptr() + off as u64, bytes(&block[..count]))
                    .unwrap();
            }
        }
        let mut run = |grouped: bool| {
            state.group_sum.fill(0.5);
            if grouped {
                state
                    .forward_tile(&ops, p, std::slice::from_ref(&row), pos)
                    .unwrap()
                    .pop()
                    .unwrap()
            } else {
                state.forward(&ops, p, &row, pos).unwrap()
            }
        };
        assert!(
            bytes(&run(false)) == bytes(&run(true)),
            "single-row bits at {pos}"
        );
        let mut times = [Vec::new(), Vec::new()];
        for repeat in 0..7 {
            for pass in 0..2 {
                let which = (pass + repeat) % 2;
                let begin = std::time::Instant::now();
                for _ in 0..24 {
                    std::hint::black_box(run(which == 1));
                }
                times[which].push(begin.elapsed() / 24);
            }
        }
        for samples in &mut times {
            samples.sort_unstable();
        }
        eprintln!(
            "single row pos={pos}, median of 7 x 24: serial={:?} grouped={:?}",
            times[0][3], times[1][3]
        );
    }
}

#[test]
#[ignore = "requires GB10 and pinned Qwen4 weights"]
fn qsa_tile_matches_scalar_rows_and_continuation_across_sparse_boundary() {
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let path = std::path::Path::new(&dir);
    let cfg = Qwen4Config::from_dir(path).unwrap();
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let ops = Ops::new(Qwen4Weights::open(path, &cfg).unwrap()).unwrap();
    let p = "model.language_model.layers.3.self_attn";
    let rows: Vec<Vec<_>> = (0..17)
        .map(|t| {
            (0..2048)
                .map(|d| bf16(((d + t * 71) as f32 * 0.0037).cos()))
                .collect()
        })
        .collect();
    for (start, n) in [(0, 3), (3, 5), (2046, 16), (2055, 9), (16375, 16)] {
        let init = || {
            let mut state = Qsa::new(start + n + 1).unwrap();
            // A nontrivial prefix makes wrong causal IDs/cache offsets observable.
            for (cache, len, scale) in [
                (&state.keys, start * 512, 0.012),
                (&state.values, start * 512, 0.031),
                (&state.compressed, start / 4 * 128, 0.073),
            ] {
                let packed: Vec<u16> = (0..len)
                    .map(|i| (bf16((i as f32 * scale).sin()).to_bits() >> 16) as u16)
                    .collect();
                copy_to_device_sync(cache.as_device_ptr(), bytes(&packed)).unwrap();
            }
            state.group_sum.fill((start % 4) as f32);
            state
        };
        let mut scalar = init();
        let mut tiled = init();
        let before = std::time::Instant::now();
        let expected: Vec<_> = (0..n)
            .map(|i| scalar.forward(&ops, p, &rows[i], start + i).unwrap())
            .collect();
        let scalar_time = before.elapsed();
        let before = std::time::Instant::now();
        let actual = tiled.forward_tile(&ops, p, &rows[..n], start).unwrap();
        eprintln!(
            "QSA rows={n} start={start}: scalar={scalar_time:?}, tile={:?}",
            before.elapsed()
        );
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert!(bytes(a) == bytes(b), "row {i}, start {start}");
        }
        for (lhs, rhs, first, end, width) in [
            (&scalar.keys, &tiled.keys, start, start + n, 1024),
            (&scalar.values, &tiled.values, start, start + n, 1024),
            (
                &scalar.compressed,
                &tiled.compressed,
                start / 4,
                (start + n) / 4,
                256,
            ),
        ] {
            let read = |cache: &DeviceBuffer| {
                let mut out = vec![0; (end - first) * width];
                bare_cuda::copy_from_device_sync(
                    &mut out,
                    cache.as_device_ptr() + (first * width) as u64,
                )
                .unwrap();
                out
            };
            assert!(read(lhs) == read(rhs), "cache at start {start}");
        }
        assert_eq!(bytes(&scalar.group_sum), bytes(&tiled.group_sum));
        let a = scalar.forward(&ops, p, &rows[n], start + n).unwrap();
        let b = tiled
            .forward_tile(&ops, p, &rows[n..=n], start + n)
            .unwrap();
        assert!(
            bytes(&a) == bytes(&b[0]),
            "continuation after start {start}"
        );
    }
}
