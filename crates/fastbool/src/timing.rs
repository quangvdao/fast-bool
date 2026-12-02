//! Wall-clock phase timings, for benchmarks.
use std::time::Instant;

/// Named phase durations in milliseconds, in the order recorded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timings {
    /// `(phase, milliseconds)` pairs; a phase may appear more than once.
    pub phases: Vec<(&'static str, f64)>,
}

impl Timings {
    /// Run `f` and add its duration to `phase`.
    pub fn time<T>(&mut self, phase: &'static str, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.phases
            .push((phase, start.elapsed().as_secs_f64() * 1e3));
        out
    }

    /// Total milliseconds recorded under `phase`.
    pub fn get(&self, phase: &str) -> f64 {
        self.phases
            .iter()
            .filter(|(p, _)| *p == phase)
            .fold(0.0, |acc, (_, ms)| acc + ms)
    }

    /// Total milliseconds over every phase.
    pub fn total(&self) -> f64 {
        self.phases.iter().fold(0.0, |acc, (_, ms)| acc + ms)
    }
}
