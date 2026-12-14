# Serve monitor toggle implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Press `m` in interactive `bare serve` to switch to the full live dashboard and back.

**Architecture:** Reuse the serve painter and the monitor's row builder and controls. Feed both views from the existing one-second sample.

**Tech Stack:** Rust, Crossterm, signal-hook, rustix, Linux PTYs.

**Spec:** `docs/superpowers/specs/2026-12-14-serve-monitor-toggle-design.md`

## Global Constraints

Keep v0.9.0 startup and serving as default. No new server APIs or HTTP polling. Preserve standalone and plain modes.

## Review Focus

- Idle server: input remains responsive and history accumulates.
- Repeated switches, narrow terminals and theme changes: no stale rows.
- Ctrl+C, termination and hangup: restore the terminal and preserve shutdown.
- Plain mode and redirected streams: no input takeover.
- Authenticated requests: service remains available and dashboard shows local stats.

### Task 1: Interactive view switch

**Files:** `crates/bare-cli/src/{serve_cli,monitor_cli,main,qwen_cli}.rs`, `crates/bare-cli/tests/monitor.rs`, `crates/bare-cli/Cargo.toml`, `Cargo.lock`, `README.md`.

**Interfaces:** Consume `LiveMonitor::sample(&self, model: &str)`; expose `Dashboard::update`, `Dashboard::handle_key` and `monitor_cli::screen` to the painter.

- [x] Add a Linux PTY regression test to `tests/monitor.rs`: `m` shows `RECENT REQUESTS`; `m`, `q`, Esc restore `listening`; Ctrl+C restores canonical input. Exercise preview, narrow resize, theme and plain mode.
- [x] Run `cargo test -p bare-cli --test monitor` and confirm failure to switch.
- [x] Implement the shared dashboard, keyboard lifecycle and hints. Document the controls in help and README.
- [x] Reproduce Qwen3 and Inkling cache notices overwriting the display in a PTY. Keep routine notices off the shared terminal and preserve redirected stderr.
- [x] Test that a split arrow sequence leaves sampling responsive and pasted text does not delay Ctrl+C.
- [x] Run `cargo test --locked -p bare-cli --test monitor` and serve/monitor unit tests; require zero failures.
- [x] Build `cargo build --release --locked --bin bare`; verify authenticated live requests across switches, redirected output, SIGTERM and terminal loss in a PTY.
- [x] Run `cargo test --workspace --locked -- --test-threads=1` and `git diff --check`; require zero failures.
- [x] Commit `feat(cli): toggle the live monitor from bare serve` and request independent review.
