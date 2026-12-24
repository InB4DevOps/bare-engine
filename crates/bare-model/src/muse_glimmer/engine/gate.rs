//! Orders the GPU work of concurrent sequences, one thread per sequence.
//!
//! Decoding threads meet at every round: once each of them needs a new tile, one thread
//! verifies all tiles together. Prompt work takes turns between rounds. Nothing else runs
//! while a sequence still reads results of the last round, so rounds can share scratch
//! memory.
use crate::BareModelEngine;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, MutexGuard};

/// A sequence whose last token no tile has verified yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneRequest {
    pub lane: usize,
    /// The last resident token.
    pub token: u32,
    /// Tokens the sequence can still use, at least one.
    pub cap: usize,
}

/// Lanes that share one device. Calls never overlap.
pub trait LaneEngine: Send {
    fn lanes(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    /// Tokens that `lane` holds.
    fn pos(&self, lane: usize) -> usize;
    fn is_stop_token(&self, token: u32) -> bool;
    /// Append `token`. Returns the next token if the lane's last tile verified it.
    fn follow(&mut self, lane: usize, token: u32) -> Option<u32>;
    /// Verify one tile per request and return the token after each, in order.
    fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String>;
    /// The distribution after the lane's last token.
    fn read_logits(&mut self, lane: usize, out: &mut [f32]) -> Result<(), String>;
    /// Drop all sequences after a panic.
    fn recover(&mut self);
}

enum Phase {
    Idle,
    /// Reads the last round or picks a token.
    Decoding,
    Waiting(LaneRequest),
    Ready(Result<u32, String>),
}

struct State<E> {
    engine: E,
    phases: Vec<Phase>,
    /// Turns in arrival order. Only the first may run.
    turns: VecDeque<u64>,
    next_turn: u64,
    /// A turn ran after the last round.
    turn_ran: bool,
    /// Counts recoveries. Turns and models from before the last one are void.
    epoch: u64,
}

const LOST: &str = "another Muse Glimmer lane failed";

impl<E> State<E> {
    fn check(&self, epoch: u64) -> Result<(), String> {
        if self.epoch == epoch { Ok(()) } else { Err(LOST.into()) }
    }
    /// No lane still uses the results of the last round.
    fn settled(&self) -> bool {
        let busy = |p: &Phase| matches!(p, Phase::Decoding | Phase::Ready(_));
        !self.phases.iter().any(busy)
    }
    fn waiting(&self) -> bool {
        self.phases.iter().any(|p| matches!(p, Phase::Waiting(_)))
    }
    fn round_due(&self) -> bool {
        self.settled() && self.waiting() && (self.turns.is_empty() || self.turn_ran)
    }
    fn turn_due(&self, turn: u64) -> bool {
        self.turns.front() == Some(&turn) && self.settled() && !(self.waiting() && self.turn_ran)
    }
}

/// Shares a [`LaneEngine`] between threads.
pub struct LaneGate<E> {
    state: Mutex<State<E>>,
    wake: Condvar,
    /// Threads about to lock `state`. Rounds hold the lock and mutexes are not fair, so a lane
    /// that needs round after round would keep them out.
    entering: AtomicUsize,
}

impl<E: LaneEngine> LaneGate<E> {
    pub fn new(engine: E) -> Self {
        let phases = (0..engine.lanes()).map(|_| Phase::Idle).collect();
        Self {
            state: Mutex::new(State {
                engine,
                phases,
                turns: VecDeque::new(),
                next_turn: 0,
                turn_ran: false,
                epoch: 0,
            }),
            wake: Condvar::new(),
            entering: AtomicUsize::new(0),
        }
    }

    fn recover<'a>(&self, mut state: MutexGuard<'a, State<E>>) -> MutexGuard<'a, State<E>> {
        self.state.clear_poison();
        state.engine.recover();
        state.epoch += 1;
        for phase in &mut state.phases {
            if matches!(phase, Phase::Waiting(_) | Phase::Ready(Ok(_))) {
                *phase = Phase::Ready(Err(LOST.into()));
            }
        }
        self.wake.notify_all();
        state
    }

    fn lock(&self) -> MutexGuard<'_, State<E>> {
        self.entering.fetch_add(1, SeqCst);
        let state = self.state.lock();
        // Rounds that waited for the last one go on.
        if self.entering.fetch_sub(1, SeqCst) == 1 {
            self.wake.notify_all();
        }
        state.unwrap_or_else(|e| self.recover(e.into_inner()))
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State<E>>) -> MutexGuard<'a, State<E>> {
        self.wake.wait(state).unwrap_or_else(|e| self.recover(e.into_inner()))
    }

    /// Host-only access that may interleave with a round. `f` must not start device work.
    pub fn peek<R>(&self, f: impl FnOnce(&mut E) -> R) -> R {
        f(&mut self.lock().engine)
    }

    /// Queue for device work outside of rounds.
    pub fn turn(&self) -> Turn<'_, E> {
        let mut state = self.lock();
        let id = state.next_turn;
        state.next_turn += 1;
        state.turns.push_back(id);
        Turn { gate: self, id, epoch: state.epoch }
    }

    /// Consume `token` and return the next one, joining a round if no tile verified it.
    fn step(
        &self,
        (lane, epoch): (usize, u64),
        token: u32,
        cap: usize,
        logits: Option<&mut [f32]>,
    ) -> Result<u32, String> {
        let mut state = self.lock();
        state.check(epoch)?;
        let next = match state.engine.follow(lane, token) {
            Some(next) => next,
            None => {
                state.phases[lane] = Phase::Waiting(LaneRequest { lane, token, cap });
                self.wake.notify_all();
                loop {
                    if matches!(state.phases[lane], Phase::Ready(_)) {
                        break;
                    }
                    if state.round_due() && self.entering.load(SeqCst) == 0 {
                        self.round(&mut state);
                        continue;
                    }
                    state = self.wait(state);
                }
                match std::mem::replace(&mut state.phases[lane], Phase::Decoding) {
                    Phase::Ready(result) => result?,
                    _ => unreachable!(),
                }
            }
        };
        if let Some(logits) = logits {
            state.engine.read_logits(lane, logits)?;
        }
        Ok(next)
    }

    fn round(&self, state: &mut State<E>) {
        let requests: Vec<_> = state
            .phases
            .iter()
            .filter_map(|p| match p {
                Phase::Waiting(request) => Some(*request),
                _ => None,
            })
            .collect();
        let results = state.engine.verify(&requests);
        for (i, r) in requests.iter().enumerate() {
            let result = results.as_ref().map(|next| next[i]).map_err(Clone::clone);
            state.phases[r.lane] = Phase::Ready(result);
        }
        state.turn_ran = false;
        self.wake.notify_all();
    }
}

/// A place in the queue for device work. The queue moves on when it is dropped.
pub struct Turn<'a, E: LaneEngine> {
    gate: &'a LaneGate<E>,
    id: u64,
    epoch: u64,
}

impl<'g, E: LaneEngine> Turn<'g, E> {
    /// Run `f` once earlier turns are done and no lane reads the last round. If lanes wait
    /// for a round, one runs between two calls. Fails if a panic elsewhere dropped the state
    /// that earlier calls left.
    pub fn run<R>(&self, f: impl FnOnce(&mut E) -> Result<R, String>) -> Result<R, String> {
        self.locked(f).map(|(result, _)| result)
    }

    /// Whether a lane other than `lane` is generating, so that device work here delays it.
    pub fn others_decoding(&self, lane: usize) -> bool {
        let state = self.gate.lock();
        state.phases.iter().enumerate().any(|(i, p)| i != lane && !matches!(p, Phase::Idle))
    }

    /// Run the last work of a prompt with `f` and let `lane` join the rounds at once, before
    /// one overwrites the results. Rounds wait for the returned model whenever it is not in a
    /// call, so drop it when the reply is complete.
    pub fn decode<R>(
        self,
        lane: usize,
        f: impl FnOnce(&mut E) -> Result<R, String>,
    ) -> Result<(R, LaneModel<'g, E>), String> {
        let (result, mut state) = self.locked(f)?;
        assert!(matches!(state.phases[lane], Phase::Idle), "lane {lane} already decodes");
        let mut logits = vec![0.; state.engine.vocab_size()];
        state.engine.read_logits(lane, &mut logits)?;
        state.phases[lane] = Phase::Decoding;
        let model = LaneModel {
            gate: self.gate,
            lane,
            epoch: self.epoch,
            pos: state.engine.pos(lane),
            vocab: logits.len(),
            max_seq_len: state.engine.max_seq_len(),
            logits,
        };
        // Leaving the queue takes the lock again.
        drop(state);
        Ok((result, model))
    }

    fn locked<R>(
        &self,
        f: impl FnOnce(&mut E) -> Result<R, String>,
    ) -> Result<(R, MutexGuard<'g, State<E>>), String> {
        let mut state = self.gate.lock();
        while !state.turn_due(self.id) {
            state = self.gate.wait(state);
        }
        state.check(self.epoch)?;
        let result = f(&mut state.engine);
        state.turn_ran = true;
        self.gate.wake.notify_all();
        result.map(|result| (result, state))
    }
}

impl<E: LaneEngine> Drop for Turn<'_, E> {
    fn drop(&mut self) {
        self.gate.lock().turns.retain(|&id| id != self.id);
        self.gate.wake.notify_all();
    }
}

/// One lane as an engine for `generate_guided_stream`.
pub struct LaneModel<'a, E: LaneEngine> {
    gate: &'a LaneGate<E>,
    lane: usize,
    epoch: u64,
    pos: usize,
    vocab: usize,
    max_seq_len: usize,
    logits: Vec<f32>,
}

impl<E: LaneEngine> LaneModel<'_, E> {
    fn cap(&self, remaining: usize) -> Result<usize, String> {
        match remaining.min(self.max_seq_len - self.pos) {
            0 => Err("exhausted Muse Glimmer lane capacity".into()),
            cap => Ok(cap),
        }
    }

    fn check(&self, token: u32) -> Result<(), String> {
        if token as usize >= self.vocab {
            return Err(format!("invalid Muse Glimmer token {token}"));
        }
        Ok(())
    }
}

impl<E: LaneEngine> Drop for LaneModel<'_, E> {
    fn drop(&mut self) {
        self.gate.lock().phases[self.lane] = Phase::Idle;
        self.gate.wake.notify_all();
    }
}

impl<E: LaneEngine> BareModelEngine for LaneModel<'_, E> {
    fn model_type(&self) -> &'static str {
        "muse_glimmer"
    }
    fn eos_token_id(&self) -> u32 {
        200001
    }
    fn is_stop_token(&self, token: u32) -> bool {
        self.gate.peek(|e| e.is_stop_token(token))
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        Err("a decoding lane cannot be reset".into())
    }
    fn prefix_reuse_len(&self, _: &[u32]) -> usize {
        0
    }
    fn prefill(&mut self, _: &[u32]) -> Result<u32, String> {
        Err("prompts run in a turn of the lane gate".into())
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.check(token)?;
        let cap = self.cap(usize::MAX)?;
        let next = self.gate.step((self.lane, self.epoch), token, cap, Some(&mut self.logits))?;
        self.pos += 1;
        Ok(next)
    }
    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        self.check(token)?;
        let cap = self.cap(remaining)?;
        let next = self.gate.step((self.lane, self.epoch), token, cap, None)?;
        self.pos += 1;
        Ok(next)
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn sync_logits(&mut self) -> Result<(), String> {
        let mut state = self.gate.lock();
        state.check(self.epoch)?;
        state.engine.read_logits(self.lane, &mut self.logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mock(usize);

    impl LaneEngine for Mock {
        fn lanes(&self) -> usize {
            self.0
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn max_seq_len(&self) -> usize {
            64
        }
        fn pos(&self, _: usize) -> usize {
            0
        }
        fn is_stop_token(&self, _: u32) -> bool {
            false
        }
        fn follow(&mut self, _: usize, _: u32) -> Option<u32> {
            None
        }
        fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String> {
            Ok(requests.iter().map(|r| r.token).collect())
        }
        fn read_logits(&mut self, _: usize, _: &mut [f32]) -> Result<(), String> {
            Ok(())
        }
        fn recover(&mut self) {}
    }

    /// What a prompt on each of the lanes sees.
    fn seen(gate: &LaneGate<Mock>) -> Vec<bool> {
        let turn = gate.turn();
        (0..gate.peek(|e| e.lanes())).map(|lane| turn.others_decoding(lane)).collect()
    }

    #[test]
    fn others_decoding_ignores_idle_lanes_and_the_lane_itself() {
        let gate = LaneGate::new(Mock(3));
        assert_eq!(seen(&gate), [false; 3]);
        let request = LaneRequest { lane: 1, token: 0, cap: 1 };
        let busy = [Phase::Decoding, Phase::Waiting(request), Phase::Ready(Ok(0)), Phase::Ready(Err("lost".into()))];
        for phase in busy {
            gate.lock().phases[1] = phase;
            assert_eq!(seen(&gate), [true, false, true]);
        }
        gate.lock().phases[1] = Phase::Idle;
        assert_eq!(seen(&gate), [false; 3]);
    }

    #[test]
    fn others_decoding_follows_the_models_of_other_lanes() {
        let gate = LaneGate::new(Mock(2));
        // A prompt that is still running does not count.
        let prompt = gate.turn();
        prompt.run(|_| Ok(())).unwrap();
        assert_eq!(seen(&gate), [false, false]);
        let (_, mut first) = prompt.decode(0, |_| Ok(())).unwrap();
        assert_eq!(seen(&gate), [false, true]);
        first.greedy_step(1, 8).unwrap();
        assert_eq!(seen(&gate), [false, true]);
        let turn = gate.turn();
        drop(first);
        // The same turn sees the other lane finish.
        assert!(!turn.others_decoding(1));
        let (_, second) = turn.decode(1, |_| Ok(())).unwrap();
        assert_eq!(seen(&gate), [true, false]);
        drop(second);
        assert_eq!(seen(&gate), [false, false]);
    }
}
