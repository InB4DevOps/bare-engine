//! Concurrent Muse Glimmer lanes: isolation and scheduling on a CPU model, and parity with one
//! lane on the real 30B checkpoint (`MUSE_GLIMMER_DIR` and `MUSE_GLIMMER_ASSISTANT`).
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::muse_glimmer::cache::{LaneEngine, LaneGate, LaneRequest, MuseCacheIdentity, MuseLanes};
use bare_model::{
    generate_guided_stream, BareModelEngine, BareTokenizer, ExecMode, MuseGlimmerEngine, SamplingParams,
};
use bare_runtime::mem_guard::MemoryGuard;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::time::{Duration, Instant};

const VOCAB: usize = 64;

/// The next-token distribution depends on every token of the sequence.
fn scores(ids: &[u32]) -> Vec<f32> {
    let hash = ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &id| {
        (h ^ u64::from(id)).wrapping_mul(0x100_0000_01b3)
    });
    let score = |i: u64| ((hash ^ i.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x2545_f491_4f6c_dd1d) >> 48) as f32;
    (0..VOCAB as u64).map(|i| score(i) / 8192.).collect()
}
fn argmax(xs: &[f32]) -> u32 {
    (0..xs.len()).fold(0, |b, i| if xs[i] > xs[b] { i } else { b }) as u32
}

#[derive(Clone, Default)]
struct MockLane {
    ids: Vec<u32>,
    /// Verified proposals, and the scratch row of the last consumed one.
    tile: Vec<u32>,
    row: usize,
}
/// Like the real engine, all results live in scratch that any later work overwrites.
struct Mock {
    lanes: Vec<MockLane>,
    scratch: Vec<Vec<f32>>,
    rounds: Vec<usize>,
    log: Vec<&'static str>,
    panic_on: Option<u32>,
    /// How long a round holds the device.
    round_time: Duration,
}
impl Mock {
    fn new(lanes: usize) -> Self {
        Self { lanes: vec![MockLane::default(); lanes], scratch: vec![], rounds: vec![], log: vec![], panic_on: None, round_time: Duration::ZERO }
    }
    fn prefill(&mut self, lane: usize, ids: &[u32]) {
        self.log.push("turn");
        self.lanes[lane].ids.extend(ids);
        self.lanes[lane].tile.clear();
        self.lanes[lane].row = 0;
        self.scratch = vec![scores(&self.lanes[lane].ids)];
    }
}
impl LaneEngine for Mock {
    fn lanes(&self) -> usize {
        self.lanes.len()
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn max_seq_len(&self) -> usize {
        4096
    }
    fn pos(&self, lane: usize) -> usize {
        self.lanes[lane].ids.len()
    }
    fn is_stop_token(&self, _: u32) -> bool {
        false
    }
    fn follow(&mut self, lane: usize, token: u32) -> Option<u32> {
        let l = &mut self.lanes[lane];
        l.ids.push(token);
        if l.tile.first() != Some(&token) {
            l.tile.clear();
            return None;
        }
        l.tile.remove(0);
        l.row += 1;
        Some(argmax(&self.scratch[l.row]))
    }
    fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String> {
        self.log.push("round");
        std::thread::sleep(self.round_time);
        self.rounds.push(requests.len());
        self.scratch.clear();
        let mut next = Vec::new();
        for r in requests {
            assert!(self.panic_on != Some(r.token), "mock failure");
            let l = &mut self.lanes[r.lane];
            assert_eq!(l.ids.last(), Some(&r.token));
            l.row = self.scratch.len();
            // Propose the greedy continuation, then a wrong token.
            let mut ids = l.ids.clone();
            self.scratch.push(scores(&ids));
            next.push(argmax(self.scratch.last().unwrap()));
            for i in 0..(r.token as usize % 5).min(r.cap - 1) {
                let id = argmax(self.scratch.last().unwrap()) ^ u32::from(i == 3);
                l.tile.push(id);
                ids.push(id);
                self.scratch.push(scores(&ids));
            }
        }
        Ok(next)
    }
    fn read_logits(&mut self, lane: usize, out: &mut [f32]) -> Result<(), String> {
        out.copy_from_slice(&self.scratch[self.lanes[lane].row]);
        Ok(())
    }
    fn recover(&mut self) {
        self.lanes.fill(MockLane::default());
    }
}

fn sampled(seed: u64) -> SamplingParams {
    SamplingParams { temperature: 0.9, top_p: 0.95, top_k: 20, seed: Some(seed), ..Default::default() }
}
fn params(i: usize) -> SamplingParams {
    if i.is_multiple_of(2) { SamplingParams::default() } else { sampled(i as u64) }
}

/// Decode `prompt` on `lane` after a prompt of three chunks. `on_token` returns false to leave.
fn reply(
    gate: &LaneGate<Mock>,
    lane: usize,
    prompt: &[u32],
    n: usize,
    params: &SamplingParams,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<Vec<u32>, String> {
    let turn = gate.turn();
    turn.run(|e| {
        e.lanes[lane] = MockLane::default();
        Ok(())
    })?;
    let (head, last) = prompt.split_at(prompt.len() - 2);
    for chunk in head.chunks(3) {
        turn.run(|e| {
            e.prefill(lane, chunk);
            Ok(())
        })?;
    }
    let (_, mut model) = turn.decode(lane, |e| {
        e.prefill(lane, last);
        Ok(())
    })?;
    let first = argmax(model.logits());
    let mut each = |ids: &[u32]| on_token(ids[0]);
    generate_guided_stream(&mut model, params.history(prompt), first, n, params, None, &mut each, Instant::now())
        .map(|out| out.token_ids)
}

/// The same model, one token at a time and without a gate.
fn expected(prompt: &[u32], n: usize, params: &SamplingParams) -> Vec<u32> {
    let gate = LaneGate::new(Mock::new(1));
    let got = reply(&gate, 0, prompt, n, params, &mut |_| true).unwrap();
    if params.is_greedy() {
        let mut ids = prompt.to_vec();
        for &id in &got {
            assert_eq!(id, argmax(&scores(&ids)));
            ids.push(id);
        }
    }
    got
}

#[test]
fn concurrent_lanes_match_lone_ones_and_share_rounds() {
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| (0..9 + i).map(|t| (t * 7 + i) % 64).collect()).collect();
    let want: Vec<_> = (0..8).map(|i| expected(&prompts[i], 60 + 9 * i, &params(i))).collect();
    for lanes in [2, 4, 8] {
        let gate = LaneGate::new(Mock::new(lanes));
        // Two replies per lane, so that turns also meet running lanes.
        for _ in 0..20 {
            std::thread::scope(|s| {
                for lane in 0..lanes {
                    let (gate, prompts, want) = (&gate, &prompts, &want);
                    s.spawn(move || {
                        for i in [lane, (lane + 3) % 8] {
                            let got = reply(gate, lane, &prompts[i], 60 + 9 * i, &params(i), &mut |_| true);
                            assert_eq!(got.unwrap(), want[i], "lane {lane} reply {i}");
                        }
                    });
                }
            });
        }
        gate.peek(|e| {
            assert!(e.rounds.contains(&lanes), "no full round of {lanes}");
        });
    }
}

#[test]
fn a_leaving_client_frees_its_lane_and_leaves_the_others_alone() {
    let prompt = |i: u32| (0..12).map(|t| (t * 5 + i) % 64).collect::<Vec<u32>>();
    let want: Vec<_> = (0..4).map(|i| expected(&prompt(i as u32), 200, &params(i))).collect();
    let gate = LaneGate::new(Mock::new(4));
    std::thread::scope(|s| {
        for i in 0..4 {
            let (gate, want, prompt) = (&gate, &want, &prompt);
            s.spawn(move || {
                let mut seen = 0;
                let mut stay = |_| {
                    seen += 1;
                    i != 1 || seen < 17
                };
                let got = reply(gate, i, &prompt(i as u32), 200, &params(i), &mut stay).unwrap();
                let n = if i == 1 { 17 } else { 200 };
                assert_eq!(got, want[i][..n]);
                if i == 1 {
                    // The lane serves another request while the others go on.
                    let again = reply(gate, 1, &prompt(3), 200, &params(3), &mut |_| true);
                    assert_eq!(again.unwrap(), want[3]);
                }
            });
        }
    });
    // Nobody is left to wait for.
    assert_eq!(reply(&gate, 2, &prompt(0), 200, &params(0), &mut |_| true).unwrap(), want[0]);
}

#[test]
fn prompt_chunks_and_rounds_alternate() {
    let gate = LaneGate::new(Mock::new(2));
    let decoding = AtomicUsize::new(0);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut count = |_| {
                decoding.fetch_add(1, SeqCst);
                true
            };
            reply(&gate, 0, &[1, 2, 3], 2000, &sampled(1), &mut count).unwrap()
        });
        while decoding.load(SeqCst) < 5 {
            std::thread::yield_now();
        }
        let turn = gate.turn();
        turn.run(|e| {
            e.log.clear();
            Ok(())
        })
        .unwrap();
        for _ in 0..8 {
            turn.run(|e| {
                e.prefill(1, &[4]);
                Ok(())
            })
            .unwrap();
        }
        let log = gate.peek(|e| e.log.clone());
        assert!(decoding.load(SeqCst) < 2000, "the reply ended too early");
        assert!(!log.windows(2).any(|w| w == ["turn", "turn"]), "{log:?}");
    });
}

#[test]
fn a_greedy_lane_does_not_lock_out_new_requests() {
    let mut mock = Mock::new(2);
    mock.round_time = Duration::from_millis(1);
    let gate = LaneGate::new(mock);
    let left = AtomicBool::new(false);
    std::thread::scope(|s| {
        // Its thread needs the gate again right after each round.
        s.spawn(|| reply(&gate, 0, &[1, 2, 3], 4000, &SamplingParams::default(), &mut |_| !left.load(SeqCst)));
        std::thread::sleep(Duration::from_millis(20));
        let rounds = || gate.peek(|e| e.rounds.len());
        let mut most = 0;
        for _ in 0..50 {
            let before = rounds();
            gate.turn().run(|_| Ok(())).unwrap();
            most = most.max(rounds() - before);
        }
        left.store(true, SeqCst);
        assert!(most <= 3, "a request waited for {most} rounds");
    });
}

#[test]
fn a_panic_fails_running_lanes_and_later_ones_work() {
    let gate = LaneGate::new(Mock::new(3));
    let results: Vec<_> = std::thread::scope(|s| {
        let run = |lane: usize| {
            let gate = &gate;
            s.spawn(move || {
                let mut arm = |_| {
                    // Once every lane decodes.
                    gate.peek(|e| {
                        if e.lanes.iter().all(|l| l.ids.len() > 8) {
                            e.panic_on = e.lanes[0].ids.last().copied();
                        }
                    });
                    true
                };
                reply(gate, lane, &[lane as u32 + 1, 9, 9], 4000, &sampled(5), &mut arm)
            })
        };
        [0, 1, 2].map(run).into_iter().map(|t| t.join()).collect()
    });
    assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1, "one thread panics");
    assert!(results.iter().flatten().all(|r| r.is_err()), "the others report an error");
    gate.peek(|e| e.panic_on = None);
    let want = expected(&[1, 2, 3], 50, &sampled(2));
    for lane in 0..3 {
        assert_eq!(reply(&gate, lane, &[1, 2, 3], 50, &sampled(2), &mut |_| true).unwrap(), want);
    }
}

fn model_dir() -> PathBuf {
    std::env::var_os("MUSE_GLIMMER_DIR").unwrap().into()
}
fn assistant_dir() -> PathBuf {
    let sibling = || format!("{}-assistant", model_dir().display()).into();
    std::env::var_os("MUSE_GLIMMER_ASSISTANT").map_or_else(sibling, PathBuf::from)
}
fn load(mode: ExecMode, nvfp4: bool, drafted: bool) -> (MuseGlimmerEngine, MemoryGuard) {
    let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let (guard, dir) = (MemoryGuard::new(Default::default()), model_dir());
    let mut e = if drafted {
        MuseGlimmerEngine::load_with_dflash2(&dir, ctx, &guard, CONTEXT, &assistant_dir(), 0)
    } else {
        MuseGlimmerEngine::load(&dir, ctx, &guard, CONTEXT)
    }
    .unwrap();
    e.set_exec_mode(mode).unwrap();
    e.set_nvfp4_kv(nvfp4).unwrap();
    (e, guard)
}

const CONTEXT: usize = 4400;

struct Case {
    prompt: Vec<u32>,
    tokens: usize,
    params: SamplingParams,
}
/// Text of different lengths, some of which crosses the wrap of the 2,175-slot local rings.
fn cases(tok: &BareTokenizer) -> Vec<Case> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let ids = |file: &str| tok.encode(&std::fs::read_to_string(src.join(file)).unwrap(), false).unwrap();
    let (a, b) = (ids("lookup.rs"), ids("engine.rs"));
    let prompts = [
        a[..300].to_vec(),
        [&a[..1040], &a[..1000]].concat(),
        b[500..2560].to_vec(),
        tok.encode("The history of the printing press begins", false).unwrap(),
        [&a[..600], &a[..24]].concat(),
        b[4000..4100].to_vec(),
        b[7000..9140].to_vec(),
        a[900..1500].to_vec(),
    ];
    let make = |(i, prompt)| {
        let params = match i % 3 {
            0 => SamplingParams::default(),
            1 => SamplingParams { temperature: 0.2, top_p: 0.8, top_k: 8, seed: Some(7), ..Default::default() },
            _ => SamplingParams { temperature: 1., top_p: 0.95, top_k: 0, seed: Some(11), ..Default::default() },
        };
        Case { prompt, tokens: 90 + 10 * (i % 4), params }
    };
    prompts.into_iter().enumerate().map(make).collect()
}

/// Tokens of a reply and the distribution after the last one.
type Output = (Vec<u32>, Vec<u32>);

fn decode(model: &mut dyn BareModelEngine, first: u32, c: &Case) -> Output {
    let history = c.params.history(&c.prompt);
    let out = generate_guided_stream(
        model, history, first, c.tokens, &c.params, None, &mut |_| true, Instant::now(),
    )
    .unwrap();
    model.decode_step(*out.token_ids.last().unwrap()).unwrap();
    let bits = model.logits().iter().map(|l| l.to_bits()).collect();
    (out.token_ids, bits)
}

fn check_parity(mode: ExecMode, drafted: bool) {
    let tok = BareTokenizer::from_dir(model_dir()).unwrap();
    let cases = cases(&tok);
    for nvfp4 in [false, true] {
        let (mut e, guard) = load(mode, nvfp4, drafted);
        let want: Vec<Output> = cases
            .iter()
            .map(|c| {
                e.reset_caches().unwrap();
                let first = e.prefill(&c.prompt).unwrap();
                decode(&mut e, first, c)
            })
            .collect();
        let assistant = drafted.then(assistant_dir);
        let identity =
            MuseCacheIdentity::from_engine(&model_dir(), &e, mode, nvfp4, assistant.as_deref()).unwrap();
        let lanes = MuseLanes::new(e, 8, &guard, identity, 1, None).unwrap();
        let gate = LaneGate::new(lanes);
        for n in [2, 3, 4, 8] {
            let before = gate.peek(|e| e.rounds());
            // Every lane also serves a case that another one had before.
            std::thread::scope(|s| {
                for lane in 0..n {
                    let (gate, cases, want) = (&gate, &cases, &want);
                    s.spawn(move || {
                        for i in (lane..cases.len()).step_by(n) {
                            let i = (i + n) % cases.len();
                            let c = &cases[i];
                            let turn = gate.turn();
                            let prefill = |e: &mut MuseLanes| {
                                e.with_lane(lane, |e, _| {
                                    e.reset_caches()?;
                                    e.prefill(&c.prompt)
                                })
                            };
                            let (first, mut model) = turn.decode(lane, prefill).unwrap();
                            let got = decode(&mut model, first, c);
                            let at = got.0.iter().zip(&want[i].0).position(|(a, b)| a != b);
                            let label = format!("{mode:?} nvfp4={nvfp4} drafted={drafted} lanes={n} case={i}");
                            assert!(got.0 == want[i].0, "{label}: tokens differ at {at:?}");
                            assert!(got.1 == want[i].1, "{label}: logits differ");
                        }
                    });
                }
            });
            let after = gate.peek(|e| e.rounds());
            println!("{mode:?} nvfp4={nvfp4} drafted={drafted} lanes={n}: identical, {before:?} -> {after:?}");
            assert!(after.shared > before.shared);
        }
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn fast_drafted_lanes_match_one_lane() {
    check_parity(ExecMode::Fast, true);
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn fast_plain_lanes_match_one_lane() {
    check_parity(ExecMode::Fast, false);
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn exact_drafted_lanes_match_one_lane() {
    check_parity(ExecMode::Exact, true);
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn exact_plain_lanes_match_one_lane() {
    check_parity(ExecMode::Exact, false);
}

/// Chats that one lane serves in turn. Most share a header, some also the first words of the
/// message, and the last two continue the reply before them.
fn chats(tok: &BareTokenizer, i: usize) -> Vec<Case> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let text = std::fs::read_to_string(src.join("lookup.rs")).unwrap();
    let a = tok.encode(&text, false).unwrap();
    let after = |shared: usize, from: usize, n: usize| [&a[..shared], &a[from..from + n]].concat();
    let prompts = [
        // Two unrelated ones, so that no lane has anything else in its cache.
        a[2000 + 100 * i..2100 + 100 * i].to_vec(),
        a[1500 + 100 * i..1590 + 100 * i].to_vec(),
        after(149, 1000 + 7 * i, 20 + i),
        after(150, 700 + 9 * i, 900 - 200 * i),
        after(150, 1200, 16),
        after(149, 1300 + i, 25),
        Vec::new(),
        Vec::new(),
    ];
    let make = |(j, prompt)| {
        let params = match (i + j) % 2 {
            0 => SamplingParams::default(),
            _ => SamplingParams { temperature: 0.6, top_p: 0.9, top_k: 20, seed: Some(3), ..Default::default() },
        };
        Case { prompt, tokens: 50 + 10 * ((i + j) % 4), params }
    };
    prompts.into_iter().enumerate().map(make).collect()
}

/// Serve `chats` on `lane` through its prefix cache. Returns the reused tokens of each as well.
fn converse(gate: &LaneGate<MuseLanes>, lane: usize, chats: &[Case]) -> Vec<(usize, Output)> {
    let mut done: Vec<(usize, Output)> = Vec::new();
    let mut last = Vec::new();
    for c in chats {
        let mut prompt = c.prompt.clone();
        if prompt.is_empty() {
            prompt = [&last[..], &done.last().unwrap().1.0, &chats[0].prompt[..30]].concat();
        }
        let c = Case { prompt, tokens: c.tokens, params: c.params.clone() };
        let turn = gate.turn();
        let reuse = turn.run(|e| e.with_lane(lane, |e, cache| cache.prepare(e, &c.prompt))).unwrap().reuse;
        let prefill = |e: &mut MuseLanes| {
            e.with_lane(lane, |e, cache| {
                let first = e.prefill(&c.prompt[reuse..])?;
                cache.checkpoint_prompt(e)?;
                Ok(first)
            })
        };
        let (first, mut model) = turn.decode(lane, prefill).unwrap();
        done.push((reuse, decode(&mut model, first, &c)));
        last = c.prompt;
    }
    done
}

fn check_reuse(mode: ExecMode) {
    let tok = BareTokenizer::from_dir(model_dir()).unwrap();
    let chats: Vec<_> = (0..4).map(|i| chats(&tok, i)).collect();
    for nvfp4 in [false, true] {
        let (e, guard) = load(mode, nvfp4, true);
        let identity =
            MuseCacheIdentity::from_engine(&model_dir(), &e, mode, nvfp4, Some(&assistant_dir())).unwrap();
        let gate = LaneGate::new(MuseLanes::new(e, 4, &guard, identity, 1, None).unwrap());
        let want: Vec<_> = (0..4).map(|i| converse(&gate, i, &chats[i])).collect();
        for shift in 0..3 {
            let before = gate.peek(|e| e.rounds());
            std::thread::scope(|s| {
                for lane in 0..4 {
                    let (gate, chats, want) = (&gate, &chats, &want);
                    s.spawn(move || {
                        let i = (lane + shift) % 4;
                        let got = converse(gate, lane, &chats[i]);
                        // The first two only clear the cache.
                        for (j, (got, want)) in got.iter().zip(&want[i]).enumerate().skip(2) {
                            let label = format!("{mode:?} nvfp4={nvfp4} lane={lane} chats={i} chat={j}");
                            assert_eq!(got.0, want.0, "{label}: reused tokens");
                            assert!(got.1.0 == want.1.0, "{label}: tokens differ");
                            assert!(got.1.1 == want.1.1, "{label}: logits differ");
                        }
                    });
                }
            });
            assert!(gate.peek(|e| e.rounds()).shared > before.shared);
        }
        let reused: Vec<Vec<_>> = want.iter().map(|w| w.iter().map(|r| r.0).collect()).collect();
        println!("{mode:?} nvfp4={nvfp4}: identical with reuse {reused:?}");
        assert!(reused.iter().all(|r| r[3..].iter().any(|&n| n > 0)));
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn lanes_that_reuse_prefixes_match_one_lane() {
    check_reuse(ExecMode::Fast);
    check_reuse(ExecMode::Exact);
}
