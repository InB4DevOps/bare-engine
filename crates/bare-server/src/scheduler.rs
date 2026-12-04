//! Connection-independent inference scheduling.

use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use crate::{
    GenerateParams, GenerateStats, InferenceBackend, ResponseFormat, ServerMetrics, StreamEvent,
};

pub enum ServerChunk {
    Event(usize, StreamEvent),
    Finished(usize, Result<GenerateStats, String>),
    Count(Result<usize, String>),
}

/// One pending queue entry, reserved before parsing and released on dequeue.
/// Running jobs (including every lane of an active batch) no longer occupy it.
pub(crate) struct QueueSlot(Arc<RequestQueue>);

impl QueueSlot {
    pub fn enqueue(self, job: BatchRequest) -> bool {
        self.0.sender.clone().send((self, job)).is_ok()
    }
}

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.0.available.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) struct RequestQueue {
    available: AtomicUsize,
    sender: mpsc::Sender<(QueueSlot, BatchRequest)>,
}

impl RequestQueue {
    pub fn new(capacity: usize) -> (Arc<Self>, mpsc::Receiver<(QueueSlot, BatchRequest)>) {
        let (sender, receiver) = mpsc::channel();
        let queue = Self { available: AtomicUsize::new(capacity), sender };
        (Arc::new(queue), receiver)
    }

    pub fn try_reserve(self: &Arc<Self>) -> Option<QueueSlot> {
        self.available
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .ok()
            .map(|_| QueueSlot(self.clone()))
    }
}

/// One HTTP request. A batch backend can interleave events from several requests
/// and from the choices within each request.
pub struct BatchRequest {
    pub params: GenerateParams,
    pub choices: usize,
    pub count_only: bool,
    sender: mpsc::Sender<ServerChunk>,
    metrics: Arc<ServerMetrics>,
    cancelled: Arc<AtomicBool>,
}

impl BatchRequest {
    pub(crate) fn channel(
        params: GenerateParams,
        choices: usize,
        count_only: bool,
        metrics: Arc<ServerMetrics>,
    ) -> (Self, ConnectionEvents) {
        let (sender, receiver) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let response = ConnectionEvents {
            receiver,
            cancelled: cancelled.clone(),
        };
        (
            Self {
                params,
                choices,
                count_only,
                sender,
                metrics,
                cancelled,
            },
            response,
        )
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn choice_params(&self, index: usize) -> GenerateParams {
        let mut params = self.params.clone();
        params.seed = params.seed.map(|seed| seed.wrapping_add(index as u64));
        params.choice_index = index;
        params.choice_count = self.choices;
        params
    }

    /// Returns false when the connection stopped receiving events.
    pub fn event(&self, index: usize, event: StreamEvent) -> bool {
        !self.is_cancelled() && self.sender.send(ServerChunk::Event(index, event)).is_ok()
    }

    pub fn finish(&self, index: usize, result: Result<GenerateStats, String>) -> bool {
        self.metrics.record(&result);
        self.sender
            .send(ServerChunk::Finished(index, result))
            .is_ok()
    }

    pub fn finish_count(&self, result: Result<usize, String>) {
        let _ = self.sender.send(ServerChunk::Count(result));
    }
}

pub(crate) struct ConnectionEvents {
    pub receiver: mpsc::Receiver<ServerChunk>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for ConnectionEvents {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

pub trait BatchInferenceBackend {
    fn strict_text_api() -> bool where Self: Sized { false }
    fn model_id(&self) -> &str;
    fn max_batch_size(&self) -> usize;

    /// Connection-side validation, before SSE headers, refusal handling or GPU work.
    fn request_validator(&self) -> crate::RequestValidator {
        crate::text_prompt_validator()
    }

    fn count_tokens_validator(&self) -> Option<crate::RequestValidator> {
        None
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String>
    where
        Self: Sized,
    {
        if format.is_structured() {
            Err("structured output is unavailable on this backend".into())
        } else {
            Ok(())
        }
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>);
}

impl<B: InferenceBackend> BatchInferenceBackend for B {
    fn strict_text_api() -> bool { B::strict_text_api() }
    fn request_validator(&self) -> crate::RequestValidator {
        InferenceBackend::request_validator(self)
    }
    fn count_tokens_validator(&self) -> Option<crate::RequestValidator> {
        InferenceBackend::count_tokens_validator(self)
    }
    fn model_id(&self) -> &str {
        InferenceBackend::model_id(self)
    }
    fn max_batch_size(&self) -> usize {
        1
    }
    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        B::validate_response_format(format)
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        for job in jobs {
            if job.count_only {
                job.finish_count(self.count_tokens(&job.params));
                continue;
            }
            for index in 0..job.choices {
                if job.is_cancelled() {
                    break;
                }
                let result = self.generate_cancellable(&job.choice_params(index), &|| job.is_cancelled(), &mut |event| {
                    job.event(index, event)
                });
                let failed = result.is_err();
                if !job.finish(index, result) || failed {
                    break;
                }
            }
        }
    }
}

pub(crate) fn run(
    mut backend: impl BatchInferenceBackend,
    rx: mpsc::Receiver<(QueueSlot, BatchRequest)>,
    metrics: &ServerMetrics,
) {
    while let Ok((slot, first)) = rx.recv() {
        drop(slot);
        let capacity = backend.max_batch_size().max(1);
        let mut jobs = Vec::with_capacity(capacity);
        if !first.is_cancelled() {
            jobs.push(first);
        }
        if capacity > 1 {
            let deadline = std::time::Instant::now() + Duration::from_millis(2);
            while jobs.len() < capacity {
                let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    break;
                };
                match rx.recv_timeout(rem) {
                    Ok((slot, next)) => {
                        drop(slot);
                        if !next.is_cancelled() {
                            jobs.push(next);
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        while jobs.len() < capacity {
            let Ok((_, next)) = rx.try_recv() else { break };
            if !next.is_cancelled() {
                jobs.push(next);
            }
        }
        if jobs.is_empty() {
            continue;
        }
        let _active = metrics.active(jobs.len());
        // A panicking backend must not take the worker down with it: the unwind drops
        // the in-flight jobs (closing their channels, so each waiting connection answers
        // 500) and the loop keeps serving later requests.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.run_batch(jobs)));
        if let Err(payload) = outcome {
            let reason = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic payload");
            eprintln!("bare-server: inference backend panicked ({reason}); failed the in-flight batch and kept the worker running");
        }
    }
}

/// Receives on the connection thread, periodically checking for a disconnected
/// peer even when the scheduler is busy with another request.
pub(crate) fn receive(stream: &TcpStream, rx: &mpsc::Receiver<ServerChunk>) -> Option<ServerChunk> {
    loop {
        if crate::client_disconnected(stream) {
            return None;
        }
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(event) => return Some(event),
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Lets the wire encoders preserve their per-choice callbacks. This adapter lives
/// entirely on the connection thread and never calls into an inference backend.
pub(crate) struct ResponseEvents<'a> {
    pub rx: &'a mpsc::Receiver<ServerChunk>,
}

impl ResponseEvents<'_> {
    pub(crate) fn choice(
        &self,
        stream: &mut TcpStream,
        mut event: impl FnMut(&mut TcpStream, StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        loop {
            match receive(stream, self.rx) {
                Some(ServerChunk::Event(_, chunk)) => {
                    if !event(stream, chunk) {
                        break;
                    }
                }
                Some(ServerChunk::Finished(_, result)) => return result,
                _ => break,
            }
        }
        Err(ErrorKind::ConnectionAborted.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{serve_connections, ServeConfig};
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::time::Instant;

    const OPENAI: &str = "/v1/chat/completions";

    fn start(
        backend: impl BatchInferenceBackend + Send + 'static,
        connections: usize,
    ) -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            serve_connections(
                listener.incoming().take(connections),
                backend,
                ServeConfig {
                    max_queue: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        });
        addr
    }

    fn http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Value,
    ) -> BufReader<TcpStream> {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let body = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        BufReader::new(stream)
    }

    fn headers(response: &mut impl BufRead) -> String {
        let mut head = String::new();
        loop {
            let start = head.len();
            assert!(response.read_line(&mut head).unwrap() > 0);
            if &head[start..] == "\r\n" {
                return head;
            }
        }
    }

    fn frame(response: &mut impl BufRead) -> String {
        let mut data = String::new();
        loop {
            let start = data.len();
            assert!(response.read_line(&mut data).unwrap() > 0);
            if &data[start..] == "\n" {
                return data;
            }
        }
    }

    fn chat(prompt: &str) -> Value {
        json!({"messages":[{"role":"user","content":prompt}],"stream":true})
    }

    struct GateBackend {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
        disconnected: mpsc::Sender<()>,
    }

    impl BatchInferenceBackend for GateBackend {
        fn request_validator(&self) -> crate::RequestValidator {
            Arc::new(|params| {
                if params.prompt == "overflow" {
                    return Err("overflow reached validation".into());
                }
                Ok(())
            })
        }
        fn model_id(&self) -> &str {
            "batch"
        }
        fn max_batch_size(&self) -> usize {
            2
        }
        fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
            if jobs[0].params.prompt == "hold" {
                self.entered.send(()).unwrap();
                self.release.recv_timeout(Duration::from_secs(5)).unwrap();
                jobs[0].finish(0, Ok(GenerateStats::default()));
                return;
            }
            assert_eq!(jobs.len(), 2);
            for job in &jobs {
                job.event(
                    0,
                    StreamEvent::Content(format!("first {}", job.params.prompt)),
                );
            }
            let cancelled = jobs
                .iter()
                .find(|job| job.params.prompt == "cancel")
                .unwrap();
            let other = jobs.iter().find(|job| job.params.prompt == "keep").unwrap();
            self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while cancelled.event(0, StreamEvent::Content("probe".into())) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }
            // A CPU stand-in for a committed model prefix. Cancelling one lane
            // does not prevent its state from being committed or the other lane
            // from invoking its own completion callback.
            cancelled.finish(
                0,
                Ok(GenerateStats {
                    prompt_tokens: 7,
                    cached_tokens: 4,
                    ..Default::default()
                }),
            );
            self.disconnected.send(()).unwrap();
            other.event(0, StreamEvent::Content("second keep".into()));
            other.finish(0, Ok(GenerateStats::default()));
        }
    }

    #[test]
    fn queues_concurrent_sse_and_cancels_one_lane() {
        let (entered, started) = mpsc::channel();
        let (unblock, release) = mpsc::channel();
        let (disconnected, cancelled) = mpsc::channel();
        let addr = start(
            GateBackend {
                entered,
                release,
                disconnected,
            },
            7,
        );
        let mut hold = http(addr, "POST", OPENAI, chat("hold"));
        assert!(headers(&mut hold).starts_with("HTTP/1.1 200"));
        started.recv_timeout(Duration::from_secs(3)).unwrap();

        let mut cancel = http(addr, "POST", OPENAI, chat("cancel"));
        assert!(headers(&mut cancel).starts_with("HTTP/1.1 200"));
        let mut keep = http(addr, "POST", OPENAI, chat("keep"));
        assert!(headers(&mut keep).starts_with("HTTP/1.1 200"));

        let mut rejected = http(addr, "POST", OPENAI, chat("overflow"));
        assert!(headers(&mut rejected).starts_with("HTTP/1.1 429"));
        assert_eq!(
            serde_json::from_reader::<_, Value>(rejected).unwrap()["error"]["type"],
            "rate_limit_error"
        );
        let mut rejected = http(
            addr,
            "POST",
            "/v1/messages",
            json!({
                "model":"batch","max_tokens":5,"messages":[{"role":"user","content":"overflow"}]
            }),
        );
        assert!(headers(&mut rejected).starts_with("HTTP/1.1 429"));
        let error: Value = serde_json::from_reader(rejected).unwrap();
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["type"], "rate_limit_error");

        unblock.send(()).unwrap();
        assert!(frame(&mut cancel).contains("first cancel"));
        assert!(frame(&mut keep).contains("first keep"));
        let mut metrics = http(addr, "GET", "/metrics", Value::Null);
        assert!(headers(&mut metrics).starts_with("HTTP/1.1 200"));
        let mut report = String::new();
        metrics.read_to_string(&mut report).unwrap();
        assert!(report.contains("bare_active_requests 2\n"));

        drop(cancel);
        unblock.send(()).unwrap();
        cancelled.recv_timeout(Duration::from_secs(3)).unwrap();
        let mut rest = String::new();
        keep.read_to_string(&mut rest).unwrap();
        assert!(rest.contains("second keep") && rest.ends_with("data: [DONE]\n\n"));
        let mut metrics = http(addr, "GET", "/metrics", Value::Null);
        headers(&mut metrics);
        report.clear();
        metrics.read_to_string(&mut report).unwrap();
        assert!(report.contains("bare_prefix_cached_tokens_total 4\n"));
    }

    struct Choices;

    #[test]
    fn validating_requests_reserve_queue_space_and_return_it_on_error() {
        struct Validating {
            entered: mpsc::Sender<()>,
            release: Arc<std::sync::Mutex<mpsc::Receiver<()>>>,
        }
        impl InferenceBackend for Validating {
            fn model_id(&self) -> &str { "fixture" }
            fn request_validator(&self) -> crate::RequestValidator {
                let entered = self.entered.clone();
                let release = self.release.clone();
                Arc::new(move |params| {
                    if params.prompt == "validate" {
                        entered.send(()).unwrap();
                        release.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                        return Err("validation failed".into());
                    }
                    Ok(())
                })
            }
            fn generate_stream(&mut self, _: &GenerateParams, _: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
                Ok(GenerateStats::default())
            }
        }
        let (entered, started) = mpsc::channel();
        let (unblock, release) = mpsc::channel();
        let addr = start(Validating { entered, release: Arc::new(std::sync::Mutex::new(release)) }, 4);
        let mut first = http(addr, "POST", OPENAI, chat("validate"));
        let mut second = http(addr, "POST", OPENAI, chat("validate"));
        for _ in 0..2 {
            started.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        let mut overflow = http(addr, "POST", "/v1/completions", json!({"prompt":"overflow"}));
        assert!(headers(&mut overflow).starts_with("HTTP/1.1 429"));
        for _ in 0..2 { unblock.send(()).unwrap(); }
        assert!(headers(&mut first).starts_with("HTTP/1.1 400"));
        assert!(headers(&mut second).starts_with("HTTP/1.1 400"));
        let mut next = http(addr, "POST", OPENAI, chat("next"));
        assert!(headers(&mut next).starts_with("HTTP/1.1 200"));
    }

    impl InferenceBackend for Choices {
        fn model_id(&self) -> &str {
            "single"
        }
        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert_eq!(params.choice_count, 3);
            event(StreamEvent::Content(params.seed.unwrap().to_string()));
            Ok(GenerateStats {
                prompt_tokens: 10,
                cached_tokens: if params.choice_index > 0 { 9 } else { 0 },
                completion_tokens: 2,
                ..Default::default()
            })
        }
    }

    #[test]
    fn returns_three_ordered_choices_and_validates_n_on_both_routes() {
        let addr = start(Choices, 6);
        for (path, mut body) in [
            (OPENAI, chat("seed")),
            ("/v1/completions", json!({"prompt":"seed"})),
        ] {
            body["stream"] = json!(false);
            body["seed"] = json!(u64::MAX);
            body["temperature"] = json!(0.7);
            body["n"] = json!(3);
            let mut response = http(addr, "POST", path, body.clone());
            assert!(headers(&mut response).starts_with("HTTP/1.1 200"));
            let full: Value = serde_json::from_reader(response).unwrap();
            for (i, seed) in [u64::MAX, 0, 1].into_iter().enumerate() {
                let choice = &full["choices"][i];
                assert_eq!(choice["index"], i);
                let text = if path == OPENAI {
                    &choice["message"]["content"]
                } else {
                    &choice["text"]
                };
                assert_eq!(text, &json!(seed.to_string()));
            }
            assert_eq!(
                full["usage"],
                json!({"prompt_tokens":30,"completion_tokens":6,
                "total_tokens":36,"prompt_tokens_details":{"cached_tokens":18}})
            );
            body["temperature"] = json!(0.0);
            let mut response = http(addr, "POST", path, body.clone());
            assert!(headers(&mut response).starts_with("HTTP/1.1 400"));
            body["n"] = json!(9);
            let mut response = http(addr, "POST", path, body);
            assert!(headers(&mut response).starts_with("HTTP/1.1 400"));
        }
    }
}
