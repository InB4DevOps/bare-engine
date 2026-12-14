# Switch between serve and monitor

## Approaches

The original automatic dashboard replaces v0.9.0's new ready screen and
duplicates its telemetry hook. A separate `bare monitor` requires another
terminal and an authenticated connection. The chosen **m** toggle keeps
the new startup and serving presentation, and brings the full dashboard
into the same terminal on demand.

## Interaction

After startup, an interactive `bare serve` shows `m monitor` in its ready
hints. Press `m` to switch either way. In the monitor, `q` and Esc also
return to serve. Ctrl+C stops the server from either view and restores
the terminal. Keep monitoring controls (arrows, Tab, saved theme toggle),
standalone monitor detach keys and noninteractive/plain output working.

## Implementation choices

Use the existing CLI display thread, `LiveMonitor::sample` and dashboard
rows. Retain the rolling history across switches. Enable input only on
an interactive foreground terminal after readiness; support the existing
model-free preview for testing. Avoid an extra HTTP request, new server
APIs, or changes to backend selection. An unavailable terminal must not
block serving or swallow shutdown signals.
