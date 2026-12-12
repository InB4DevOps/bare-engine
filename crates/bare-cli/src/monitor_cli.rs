use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use bare_server::monitor::{MonitorSnapshot, RecentRequest, RequestStatus, MONITOR_PATH};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Row, Table};
use ratatui::Frame;

use crate::chat_cli::{HttpConnection, DEFAULT_URL};
use crate::parse_str_flag;

const HELP: &str = "\
USAGE
    bare monitor [--url <http://host:port>]

Attach to a running bare server. Defaults to http://127.0.0.1:8080
and uses BARE_API_KEY when set. Use ↑/↓ to browse recent requests and
Tab for extra columns in narrow terminals. Press q, Esc, or Ctrl+C to detach.";
const INTERVAL: Duration = Duration::from_secs(1);
const STALE_AFTER: Duration = Duration::from_secs(3);
const HISTORY: usize = 60;
const BLUE: Color = Color::Rgb(100, 207, 235);
const MUTED: Color = Color::Gray;
const GIB: f64 = (1_u64 << 30) as f64;

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let mut url = DEFAULT_URL.to_owned();
    let mut i = 0;
    while let Some(flag) = args.get(i) {
        match flag.as_str() {
            "--url" => url = parse_str_flag(args, &mut i, flag)?,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(format!("unexpected argument for bare monitor: {flag}")),
        }
        i += 1;
    }
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("bare monitor requires an interactive terminal".into());
    }

    let timeout = Duration::from_secs(2);
    let connection = HttpConnection::new(&url, env::var("BARE_API_KEY").ok(), timeout, timeout)?;
    let (snapshots, received) = mpsc::sync_channel(1);
    let (_stop, stopped) = mpsc::channel::<()>();
    std::thread::Builder::new()
        .name("bare-monitor-poll".into())
        .spawn(move || loop {
            let started = Instant::now();
            let result = fetch_snapshot(&connection);
            if matches!(
                snapshots.try_send(result),
                Err(mpsc::TrySendError::Disconnected(_))
            ) {
                break;
            }
            if !matches!(
                stopped.recv_timeout(INTERVAL.saturating_sub(started.elapsed())),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) {
                break;
            }
        })
        .map_err(|error| error.to_string())?;

    let _restore = RestoreTerminal;
    let mut terminal = ratatui::try_init().map_err(|error| error.to_string())?;
    let mut dashboard = Dashboard::default();
    let mut redraw = true;
    loop {
        if let Ok(result) = received.try_recv() {
            dashboard.update(result);
            redraw = true;
        }
        redraw |= dashboard.expire();
        if redraw {
            terminal
                .draw(|frame| draw(frame, &dashboard, &url))
                .map_err(|error| error.to_string())?;
        }
        redraw = false;
        if event::poll(Duration::from_millis(100)).map_err(|error| error.to_string())? {
            match event::read().map_err(|error| error.to_string())? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc)
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(KeyModifiers::CONTROL))
                    {
                        return Ok(());
                    }
                    redraw = match key.code {
                        KeyCode::Up => dashboard.scroll_recent(-1),
                        KeyCode::Down => dashboard.scroll_recent(1),
                        KeyCode::Tab => {
                            dashboard.more_columns = !dashboard.more_columns;
                            true
                        }
                        _ => false,
                    };
                }
                Event::Resize(..) => redraw = true,
                _ => {}
            }
        }
    }
}

fn fetch_snapshot(connection: &HttpConnection) -> Result<MonitorSnapshot, String> {
    let json = connection.get_json(MONITOR_PATH)?;
    serde_json::from_value(json).map_err(|error| format!("invalid telemetry: {error}"))
}

struct RestoreTerminal;

impl Drop for RestoreTerminal {
    fn drop(&mut self) {
        let _ = ratatui::try_restore();
    }
}

#[derive(Default)]
struct Dashboard {
    snapshot: Option<MonitorSnapshot>,
    history: VecDeque<Sample>,
    last_good: Option<Instant>,
    error: Option<String>,
    recent_offset: usize,
    more_columns: bool,
}

#[derive(Clone, Copy, Default)]
struct Sample {
    at_ms: u64,
    output: Option<f64>,
    prefill: Option<f64>,
    memory: Option<f64>,
    power_watts: Option<f64>,
}

impl Dashboard {
    fn update(&mut self, snapshot: Result<MonitorSnapshot, String>) {
        let snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.error = Some(clean_label(&error));
                return;
            }
        };
        let previous = self.snapshot.as_ref().filter(|previous| {
            self.error.is_none()
                && previous.instance_id == snapshot.instance_id
                && (1..=STALE_AFTER.as_millis() as u64)
                    .contains(&snapshot.sample_ms.saturating_sub(previous.sample_ms))
        });
        if previous.is_none() {
            self.history.clear();
        }
        if self
            .snapshot
            .as_ref()
            .is_some_and(|s| s.instance_id != snapshot.instance_id)
        {
            self.recent_offset = 0;
        }
        self.recent_offset = self
            .recent_offset
            .min(snapshot.recent_requests.len().saturating_sub(1));
        let mut sample = Sample {
            at_ms: snapshot.sample_ms,
            memory: memory_used(&snapshot).map(|(used, total)| used as f64 / total as f64),
            power_watts: snapshot.gpu_power_mw.map(|mw| f64::from(mw) / 1000.0),
            ..Default::default()
        };
        if let Some(previous) = previous {
            let seconds = (snapshot.sample_ms - previous.sample_ms) as f64 / 1000.0;
            sample.output = snapshot
                .output_tokens_total
                .checked_sub(previous.output_tokens_total)
                .map(|tokens| tokens as f64 / seconds);
            sample.prefill = snapshot
                .prefill_tokens_total
                .and_then(|total| total.checked_sub(previous.prefill_tokens_total.unwrap_or(0)))
                .filter(|&tokens| tokens > 0)
                .map(|tokens| tokens as f64 / seconds);
        } else if snapshot.active_requests == 0 {
            sample.output = Some(0.0);
        }
        while self.history.front().is_some_and(|old| {
            self.history.len() >= HISTORY || sample.at_ms.saturating_sub(old.at_ms) > 60_000
        }) {
            self.history.pop_front();
        }
        self.history.push_back(sample);
        self.snapshot = Some(snapshot);
        self.last_good = Some(Instant::now());
        self.error = None;
    }

    fn expire(&mut self) -> bool {
        if self.error.is_none() && self.last_good.is_some_and(|at| at.elapsed() > STALE_AFTER) {
            self.error = Some("waiting for a fresh sample".into());
            return true;
        }
        false
    }

    fn scroll_recent(&mut self, step: isize) -> bool {
        let last = self
            .snapshot
            .as_ref()
            .map_or(0, |s| s.recent_requests.len().saturating_sub(1));
        let offset = self.recent_offset.saturating_add_signed(step).min(last);
        let changed = offset != self.recent_offset;
        self.recent_offset = offset;
        changed
    }
}

fn clean_label(text: &str) -> String {
    text.chars().filter(|ch| !ch.is_control()).collect()
}

fn memory_used(snapshot: &MonitorSnapshot) -> Option<(u64, u64)> {
    let memory = snapshot
        .memory
        .as_ref()
        .filter(|memory| memory.total_bytes > 0)?;
    Some((
        memory.total_bytes.checked_sub(memory.available_bytes)?,
        memory.total_bytes,
    ))
}

fn state(snapshot: Option<&MonitorSnapshot>, sample: Sample) -> (&'static str, Color) {
    match snapshot {
        Some(s) if s.active_requests > 0 && sample.output.is_some_and(|v| v > 0.0) => {
            ("GENERATING", BLUE)
        }
        Some(s) if s.active_requests > 0 && sample.prefill.is_some() => ("READING PROMPT", BLUE),
        Some(s) if s.active_requests > 0 => ("WORKING", BLUE),
        Some(s) if s.queued_requests > 0 => ("QUEUED", Color::Yellow),
        Some(_) => ("IDLE", MUTED),
        None => ("CONNECTING", MUTED),
    }
}

fn draw(frame: &mut Frame<'_>, dashboard: &Dashboard, url: &str) {
    let area = frame.area();
    if area.width < 28 || area.height < 12 {
        frame.render_widget(Paragraph::new("Terminal too small · q detach"), area);
        return;
    }
    let compact = area.width < 66 || area.height < 20;
    let tile_height = if compact { 3 } else { 5 };
    let [header, status, top, bottom, requests, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(2),
        Constraint::Length(tile_height),
        Constraint::Length(tile_height),
        Constraint::Min(2),
        Constraint::Length(1),
    ])
    .areas(area);

    let accent = Style::default().fg(BLUE).add_modifier(Modifier::BOLD);
    let [title, model] =
        Layout::horizontal([Constraint::Length(17), Constraint::Min(0)]).areas(header);
    frame.render_widget(Paragraph::new(" BARE / OVERVIEW").style(accent), title);
    let model_name = dashboard
        .snapshot
        .as_ref()
        .map_or_else(|| clean_label(url), |snapshot| clean_label(&snapshot.model));
    frame.render_widget(Paragraph::new(model_name).right_aligned(), model);

    let snapshot = dashboard
        .snapshot
        .as_ref()
        .filter(|_| dashboard.error.is_none());
    let sample = snapshot
        .and(dashboard.history.back().copied())
        .unwrap_or_default();
    let status_line = if let Some(error) = &dashboard.error {
        let label = if dashboard.snapshot.is_some() {
            "STALE"
        } else {
            "DISCONNECTED"
        };
        Line::from(Span::styled(
            format!(" ● {label} · {error}"),
            Style::default().fg(Color::Yellow),
        ))
    } else {
        let (label, color) = state(snapshot, sample);
        Line::from(Span::styled(
            format!(" ● {label}"),
            Style::default().fg(color),
        ))
    };
    if let Some(snapshot) = snapshot {
        let active = format!("{} active · ", snapshot.active_requests);
        let queued = format!("{} queued", snapshot.queued_requests);
        let [phase, activity] = if area.width < 44 {
            Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).areas(status)
        } else {
            let width = (active.len() + queued.len()) as u16;
            Layout::horizontal([Constraint::Min(0), Constraint::Length(width)]).areas(status)
        };
        let queued_color = if snapshot.queued_requests > 0 {
            Color::Yellow
        } else {
            MUTED
        };
        let activity_text = Line::from(vec![
            Span::styled(active, Style::default().fg(MUTED)),
            Span::styled(queued, Style::default().fg(queued_color)),
        ]);
        frame.render_widget(Paragraph::new(status_line), phase);
        frame.render_widget(Paragraph::new(activity_text).right_aligned(), activity);
    } else {
        frame.render_widget(Paragraph::new(status_line), status);
    }

    let columns = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]);
    let [output, memory] = columns.areas(top);
    let [prefill, power] = columns.areas(bottom);
    let history = if snapshot.is_some() {
        Some(&dashboard.history)
    } else {
        None
    };
    let rate = |value: Option<f64>| value.map_or("—".into(), |v| format!("{v:.1} tok/s"));
    let (used, available) =
        snapshot
            .and_then(memory_used)
            .map_or(("—".into(), String::new()), |(used, total)| {
                (
                    format!("{:.1} / {:.1} GiB", used as f64 / GIB, total as f64 / GIB),
                    format!("{:.1} GiB available", (total - used) as f64 / GIB),
                )
            });
    let fill = sample.memory.map_or(String::new(), |fraction| {
        let blocks = (fraction * 12.0).round() as usize;
        format!(
            "{}{} {:.0}%",
            "█".repeat(blocks),
            "░".repeat(12 - blocks),
            fraction * 100.0
        )
    });
    let output_graph_width = output.width.saturating_sub(3);
    let output_caption = history
        .and_then(|history| visible_samples(history, output_graph_width).next())
        .filter(|first| first.at_ms < sample.at_ms)
        .map_or_else(
            || "Aggregate".to_owned(),
            |first| {
                let seconds = (sample.at_ms - first.at_ms) as f64 / 1000.0;
                format!("Aggregate · {seconds:.0}s shown")
            },
        );
    tile(
        frame,
        output,
        "Live output",
        rate(sample.output),
        &spark(history, |s| s.output, output_graph_width, None),
        &output_caption,
    );
    let memory_caption = if area.width >= 84 && !available.is_empty() {
        let trend = spark(history, |sample| sample.memory, 12, Some(1.0));
        format!("{available}  {trend}")
    } else {
        available
    };
    tile(
        frame,
        memory,
        "Unified memory",
        used,
        &fill,
        &memory_caption,
    );
    tile(
        frame,
        prefill,
        if compact {
            "Prefill"
        } else {
            "Prompt processing"
        },
        rate(sample.prefill),
        &spark(
            history,
            |s| s.prefill,
            prefill.width.saturating_sub(3),
            None,
        ),
        "New prompt tokens",
    );
    let watts = sample
        .power_watts
        .map_or("—".into(), |watts| format!("{watts:.1} W"));
    let graph_width = if compact {
        power.width.saturating_sub(watts.chars().count() as u16 + 4)
    } else {
        power.width.saturating_sub(3)
    };
    // Keep idle power below full scale even before the first busy sample.
    // Extend the chart range for higher readings; this is not a GPU power limit.
    let peak_watts = history
        .into_iter()
        .flatten()
        .filter_map(|s| s.power_watts)
        .fold(50.0, f64::max);
    let scale_watts = (peak_watts / 10.0).ceil() * 10.0;
    let power_graph = spark(history, |s| s.power_watts, graph_width, Some(scale_watts));
    let power_graph = format!("{power_graph:·>width$}", width = usize::from(graph_width));
    if compact {
        let value = Line::from(vec![
            Span::raw(watts),
            Span::styled(format!("  {power_graph}"), Style::default().fg(BLUE)),
        ]);
        tile(frame, power, "GPU power", value, "", "");
    } else {
        tile(
            frame,
            power,
            "GPU power",
            watts,
            &power_graph,
            &format!("History · 0–{scale_watts:.0} W"),
        );
    }

    recent(frame, requests, dashboard);
    let keys = match area.width {
        52.. => " ↑↓ Recent requests   q Detach",
        _ => " ↑↓ Rows  Tab Stats  q Detach",
    };
    frame.render_widget(
        Paragraph::new(keys).style(Style::default().fg(MUTED)),
        footer,
    );
}

fn tile<'a>(
    frame: &mut Frame<'_>,
    area: Rect,
    title: &str,
    value: impl Into<Line<'a>>,
    detail: &str,
    caption: &str,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(Span::styled(
            format!(" {title} "),
            Style::default().fg(BLUE),
        ));
    frame.render_widget(
        Paragraph::new(vec![
            value
                .into()
                .style(Style::default().add_modifier(Modifier::BOLD)),
            Line::styled(detail, Style::default().fg(BLUE)),
            Line::styled(caption, Style::default().fg(MUTED)),
        ])
        .block(block),
        area,
    );
}

fn visible_samples(history: &VecDeque<Sample>, width: u16) -> impl Iterator<Item = &Sample> + Clone {
    history
        .iter()
        .skip(history.len().saturating_sub(usize::from(width)))
}

fn spark(
    history: Option<&VecDeque<Sample>>,
    field: impl Fn(&Sample) -> Option<f64>,
    width: u16,
    max: Option<f64>,
) -> String {
    let Some(history) = history else {
        return String::new();
    };
    let samples = visible_samples(history, width);
    let max = max.unwrap_or_else(|| samples.clone().filter_map(&field).fold(1.0, f64::max));
    let ramp = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    samples
        .map(|sample| field(sample).map_or(' ', |v| ramp[((v / max * 8.0).ceil() as usize).min(8)]))
        .collect()
}

fn recent(frame: &mut Frame<'_>, area: Rect, dashboard: &Dashboard) {
    // At the minimum height, use both lines for the header and a request row.
    let title_height = u16::from(area.height > 2);
    let [title, table] =
        Layout::vertical([Constraint::Length(title_height), Constraint::Min(0)]).areas(area);
    let rows = dashboard
        .snapshot
        .as_ref()
        .map_or(&[][..], |s| s.recent_requests.as_slice());
    let start = dashboard.recent_offset;
    let end = (start + usize::from(table.height.saturating_sub(1))).min(rows.len());
    let mut label = String::from(" Recent requests");
    if start < end && (start > 0 || end < rows.len()) {
        label.push_str(&format!(" · {}–{end}/{}", start + 1, rows.len()));
    }
    if dashboard.error.is_some() && dashboard.snapshot.is_some() {
        label.push_str(" · last seen");
    }
    frame.render_widget(
        Paragraph::new(label).style(Style::default().fg(BLUE)),
        title,
    );
    if rows.is_empty() {
        frame.render_widget(Paragraph::new(" —"), table);
        return;
    }
    let columns: &[(usize, &str, u16)] = match area.width {
        66.. => &[
            (0, "Time UTC", 8),
            (1, "Status", 9),
            (2, "Prompt", 7),
            (3, "Reused", 7),
            (4, "Output", 7),
            (5, "Tok/s", 6),
            (6, "TTFT", 7),
            (7, "Took", 7),
        ],
        52.. => &[
            (0, "Time UTC", 8),
            (1, "State", 6),
            (2, "In", 5),
            (3, "Reuse", 5),
            (4, "Out", 5),
            (5, "Tok/s", 5),
            (6, "TTFT", 6),
            (7, "Took", 5),
        ],
        _ if dashboard.more_columns => &[
            (0, "Time UTC", 8),
            (3, "Reuse", 5),
            (6, "TTFT", 6),
            (7, "Took", 5),
        ],
        _ => &[
            (1, "Status", 7),
            (2, "In", 5),
            (4, "Out", 5),
            (5, "Tok/s", 5),
        ],
    };
    let rows = rows[start..end].iter().map(|row| {
        let (cells, color) = request_cells(row, area.width < 66);
        Row::new(columns.iter().map(|&(i, _, _)| {
            Span::styled(
                cells[i].clone(),
                Style::default().fg(if i == 1 { color } else { Color::Reset }),
            )
        }))
    });
    let header =
        Row::new(columns.iter().map(|&(_, name, _)| name)).style(Style::default().fg(MUTED));
    frame.render_widget(
        Table::new(
            rows,
            columns
                .iter()
                .map(|&(_, _, width)| Constraint::Length(width)),
        )
        .header(header),
        table,
    );
}

fn request_cells(row: &RecentRequest, compact: bool) -> ([String; 8], Color) {
    let (status, color) = match row.status {
        RequestStatus::Done => ("Done", BLUE),
        RequestStatus::Error => ("Error", Color::Red),
        RequestStatus::Cancelled if compact => ("Cancel", Color::Yellow),
        RequestStatus::Cancelled => ("Cancelled", Color::Yellow),
        RequestStatus::Rejected if compact => ("Reject", Color::Yellow),
        RequestStatus::Rejected => ("Rejected", Color::Yellow),
    };
    let t = row.finished_at_ms / 1000;
    let count = |n: Option<usize>| match n {
        Some(v) if compact && v >= 10_000 => format!("{:.1}k", v as f64 / 1000.0),
        Some(v) => v.to_string(),
        None => "—".into(),
    };
    (
        [
            format!("{:02}:{:02}:{:02}", t / 3600 % 24, t / 60 % 60, t % 60),
            status.into(),
            count(row.prompt_tokens),
            count(row.cached_tokens),
            count(row.output_tokens),
            row.decode_tok_s.map_or("—".into(), |v| format!("{v:.1}")),
            row.ttft_ms.map_or("—".into(), duration),
            duration(row.duration_ms as f64),
        ],
        color,
    )
}

pub(crate) fn duration(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.1}s", ms / 1000.0)
    } else {
        format!("{ms:.0}ms")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_server::monitor::UnifiedMemory;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    fn snapshot(instance: &str, sample_ms: u64, output: u64) -> MonitorSnapshot {
        MonitorSnapshot {
            instance_id: instance.into(),
            sample_ms,
            model: "fixture-model".into(),
            output_tokens_total: output,
            prefill_tokens_total: None,
            active_requests: 1,
            queued_requests: 0,
            memory: Some(UnifiedMemory {
                total_bytes: 128 << 30,
                available_bytes: 52 << 30,
            }),
            gpu_power_mw: None,
            recent_requests: vec![RecentRequest {
                finished_at_ms: 52_328_000,
                status: RequestStatus::Done,
                prompt_tokens: Some(4218),
                cached_tokens: Some(3840),
                output_tokens: Some(512),
                decode_tok_s: Some(98.4),
                ttft_ms: Some(180.0),
                duration_ms: 5400,
            }],
        }
    }

    #[test]
    fn keeps_only_the_last_60_seconds_of_graph_data() {
        let mut dashboard = Dashboard::default();
        for i in 0..50 {
            dashboard.update(Ok(snapshot("A", i * 2_000, i * 100)));
        }
        assert_eq!(dashboard.history.len(), 31);
        assert_eq!(dashboard.history.back().unwrap().output, Some(50.0));
    }

    #[test]
    fn output_chart_labels_the_span_that_fits_on_screen() {
        let mut dashboard = Dashboard::default();
        for i in 0..=60 {
            dashboard.update(Ok(snapshot("A", i * 1000, i * 100)));
        }

        for (width, caption) in [(80, "Aggregate · 36s shown"), (140, "Aggregate · 59s shown")] {
            let mut terminal = Terminal::new(TestBackend::new(width, 24)).unwrap();
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            assert!(screen.contains(caption), "{screen}");
        }
    }

    #[test]
    fn never_calculates_a_rate_across_disconnect_or_restart() {
        let mut dashboard = Dashboard::default();
        dashboard.update(Ok(snapshot("A", 500, 300)));
        let mut second = snapshot("A", 1500, 370);
        second.prefill_tokens_total = Some(1024);
        dashboard.update(Ok(second));
        assert_eq!(dashboard.history.back().unwrap().output, Some(70.0));
        assert_eq!(dashboard.history.back().unwrap().prefill, Some(1024.0));

        dashboard.update(Err("closed".into()));
        dashboard.update(Ok(snapshot("A", 2500, 1000)));
        assert_eq!(dashboard.history.back().unwrap().output, None);

        dashboard.update(Ok(snapshot("B", 3000, 1020)));
        assert_eq!(dashboard.history.len(), 1);
        assert_eq!(dashboard.history.back().unwrap().output, None);
    }

    #[test]
    fn overview_shows_live_tiles_and_request_stats_in_a_terminal() {
        let mut dashboard = Dashboard::default();
        dashboard.update(Ok(snapshot("A", 1000, 300)));
        dashboard.update(Ok(snapshot("A", 2000, 482)));
        for (width, height) in [(80, 24), (58, 18)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            for label in [
                "BARE / OVERVIEW",
                "182.0 tok/s",
                "76.0 / 128.0 GiB",
                "Recent requests",
                "4218",
                "3840",
                "180ms",
                "98.4",
            ] {
                assert!(
                    screen.contains(label),
                    "missing {label:?} at {width}x{height}:\n{screen}"
                );
            }
        }
    }

    #[test]
    fn compact_dashboard_shows_a_request_at_twelve_lines() {
        let mut dashboard = Dashboard::default();
        dashboard.update(Ok(snapshot("A", 1000, 100)));
        let mut terminal = Terminal::new(TestBackend::new(28, 12)).unwrap();
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        assert!(screen.contains("4218"), "{screen}");
    }

    #[test]
    fn gpu_power_draws_in_the_bottom_right_and_blanks_when_unavailable() {
        let mut dashboard = Dashboard::default();
        let mut reading = serde_json::to_value(snapshot("A", 1000, 100)).unwrap();
        reading["gpu_power_mw"] = serde_json::json!(36_800);
        reading["queued_requests"] = serde_json::json!(2);
        dashboard.update(Ok(serde_json::from_value(reading.clone()).unwrap()));

        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        assert!(screen.contains("1 active · 2 queued"), "{screen}");
        let mut lines = screen
            .lines()
            .skip_while(|line| !line.contains("GPU power"));
        let tile_titles = lines.next().expect("GPU power tile is rendered");
        assert!(
            tile_titles.find("GPU power").unwrap() > tile_titles.find("Prompt processing").unwrap()
        );
        assert!(lines.next().unwrap().contains("36.8 W"), "{screen}");

        reading["sample_ms"] = serde_json::json!(2000);
        reading.as_object_mut().unwrap().remove("gpu_power_mw");
        dashboard.update(Ok(serde_json::from_value(reading).unwrap()));
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        let missing = screen
            .lines()
            .skip_while(|line| !line.contains("GPU power"))
            .nth(1)
            .unwrap();
        assert!(missing.chars().skip(41).any(|ch| ch == '—'), "{screen}");
        assert!(!screen.contains("36.8 W"), "{screen}");
    }

    #[test]
    fn compact_power_tile_keeps_the_accent_sparkline() {
        let mut dashboard = Dashboard::default();
        let mut reading = snapshot("A", 1000, 100);
        reading.gpu_power_mw = Some(36_800);
        dashboard.update(Ok(reading));

        for width in [58, 80] {
            let mut terminal = Terminal::new(TestBackend::new(width, 18)).unwrap();
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            let value = screen
                .lines()
                .skip_while(|line| !line.contains("GPU power"))
                .nth(1)
                .unwrap();
            assert!(value.contains("36.8 W") && value.contains('▆'), "{screen}");
            assert!(terminal
                .backend()
                .buffer()
                .content()
                .iter()
                .any(|cell| { cell.symbol() == "▆" && cell.fg == Color::Rgb(100, 207, 235) }));
        }
    }

    #[test]
    fn power_history_keeps_idle_low_and_places_new_samples_on_the_right() {
        let mut dashboard = Dashboard::default();
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        for (index, (milliwatts, expected)) in [
            (13_300, "·▃"),
            (13_300, "·▃▃"),
            (37_000, "·▃▃▆"),
            (13_300, "·▃▃▆▃"),
        ]
        .into_iter()
        .enumerate()
        {
            let mut reading = snapshot("A", (index as u64 + 1) * 1000, 0);
            reading.gpu_power_mw = Some(milliwatts);
            dashboard.update(Ok(reading));
            terminal
                .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
                .unwrap();
            let screen = terminal.backend().to_string();
            let graph = screen
                .lines()
                .skip_while(|line| !line.contains("GPU power"))
                .nth(2)
                .unwrap();
            assert!(graph.contains(expected), "{screen}");
            assert!(screen.contains("0–50 W"), "{screen}");
        }
    }

    #[test]
    fn older_rows_and_extra_columns_are_available_in_a_narrow_terminal() {
        let mut dashboard = Dashboard::default();
        let mut sample = snapshot("A", 0, 0);
        let mut rows = vec![sample.recent_requests[0].clone(); 32];
        rows[31].cached_tokens = Some(999);
        sample.recent_requests = rows;
        dashboard.update(Ok(sample));
        for _ in 0..31 {
            assert!(dashboard.scroll_recent(1));
        }
        assert!(!dashboard.scroll_recent(1));
        dashboard.more_columns = true;
        let mut terminal = Terminal::new(TestBackend::new(44, 18)).unwrap();
        terminal
            .draw(|frame| draw(frame, &dashboard, DEFAULT_URL))
            .unwrap();
        let screen = terminal.backend().to_string();
        for text in ["32–32/32", "999", "180ms", "5.4s"] {
            assert!(screen.contains(text), "{screen}");
        }
    }

    #[test]
    fn polls_the_telemetry_endpoint_with_the_api_key() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut request).unwrap(), 0);
            }
            assert!(request.starts_with("GET /telemetry/v1 HTTP/1.1\r\n"));
            assert!(request.contains("\r\nAuthorization: Bearer test-key\r\n"));
            let body = serde_json::to_string(&snapshot("A", 1000, 300)).unwrap();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let connection =
            HttpConnection::new(&url, Some("test-key".into()), INTERVAL, INTERVAL).unwrap();
        let snapshot = fetch_snapshot(&connection).unwrap();
        assert_eq!(snapshot.output_tokens_total, 300);
        assert_eq!(snapshot.recent_requests[0].prompt_tokens, Some(4218));
        server.join().unwrap();
    }
}
