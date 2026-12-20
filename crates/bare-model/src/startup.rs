//! Optional startup observer on the loading thread. No global process setting,
//! worker synchronization, or callback in the inference path.
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Plan,
    Shortlist,
    Weights,
    Adapters,
    Dflash,
    Dspark,
    SoloSpec,
    Mtp(usize),
    Graphs,
    Cache,
}

pub struct Projection {
    pub short_id: String,
    pub device_bytes: usize,
}

impl std::fmt::Display for Projection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Muse Glimmer projection adapter: {} (+{} device bytes)",
            self.short_id, self.device_bytes
        )
    }
}

pub enum Event {
    Step(Step),
    Shards(usize, usize),
    Context(usize),
    Experts(&'static str),
    Dense(&'static str),
    Prefill(usize),
    CacheBytes(u64),
    Shortlist(usize),
    Projection(Projection),
    Diagnostic(String),
}

struct Observer {
    report: Box<dyn Fn(Event)>,
    verbose: bool,
    bytes: fn(u64) -> String,
}

thread_local! {
    static CURRENT: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

pub struct Subscription {
    previous: Option<Observer>,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        CURRENT.replace(self.previous.take());
    }
}

pub fn observe(
    verbose: bool,
    bytes: fn(u64) -> String,
    report: impl Fn(Event) + 'static,
) -> Subscription {
    let previous = CURRENT.replace(Some(Observer {
        report: Box::new(report),
        verbose,
        bytes,
    }));
    Subscription { previous }
}

pub fn report(event: Event) {
    CURRENT.with_borrow(|observer| {
        if let Some(observer) = observer {
            (observer.report)(event);
        } else if let Event::Projection(edit) = event {
            eprintln!("{edit}");
        }
    });
}

pub fn step(step: Step) {
    report(Event::Step(step));
}

/// Preserve the original diagnostic outside the observed serve startup.
pub fn diagnostic(
    original: impl FnOnce() -> String,
    verbose: impl FnOnce(fn(u64) -> String) -> String,
) {
    CURRENT.with_borrow(|observer| match observer {
        Some(o) if o.verbose => (o.report)(Event::Diagnostic(verbose(o.bytes))),
        Some(_) => {}
        None => eprintln!("{}", original()),
    });
}
