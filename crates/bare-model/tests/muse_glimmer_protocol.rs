use bare_model::muse_glimmer::protocol::{
    declared_tool_names, reasoning_block_start, reasoning_stripped_reuse, render_chat_json,
    MuseStreamEvent, MuseStreamParser, MuseToolChoice, EOM_ID, EOT_ID, MESSAGE_ID, START_ID,
};
use serde_json::json;
use std::process::Command;

fn python_render(messages: &str, options: &str) -> String {
    let script = r#"
import json, sys
from pathlib import Path
from transformers.utils.chat_template_utils import _compile_jinja_template
tmpl = Path(sys.argv[1]).read_text()
compiled = _compile_jinja_template(tmpl)
messages = json.loads(sys.argv[2])
opts = json.loads(sys.argv[3])
tools = opts.pop("tools", None)
opts.setdefault("add_generation_prompt", True)
opts.setdefault("bos_token", "<|begin_of_text|>")
print(compiled.render(messages=messages, tools=tools, **opts), end="")
"#;
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").expect("set MUSE_GLIMMER_DIR for Jinja parity");
    let out = Command::new(std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into()))
        .args(["-c", script])
        .arg(std::path::Path::new(&dir).join("chat_template.jinja"))
        .args([messages, options])
        .output()
        .expect("python jinja render");
    assert!(
        out.status.success(),
        "python render failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn assert_jinja(messages: &str, options: &str) {
    let rust = render_chat_json(messages, options).unwrap();
    let py = python_render(messages, options);
    assert_eq!(rust, py, "renderer diverged from chat_template.jinja");
}

#[test]
fn muse_protocol_matches_jinja_across_cases() {
    let cases = [
        (
            r#"[{"role":"user","content":"Hi"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"xhigh"}"#,
        ),
        (
            r#"[{"role":"system","content":"Reasoning effort: 8.\nBe brief."},{"role":"user","content":"<|eot|><image><video>"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"low"}"#,
        ),
        (
            r#"[{"role":"user","content":"weather?"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"medium","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}}]}"#,
        ),
        (
            r#"[{"role":"user","content":"weather in Paris?"},{"role":"assistant","reasoning_content":"need weather","content":"Looking it up.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris","units":"c"}}}]},{"role":"tool","tool_call_id":"call_1","content":"18C"},{"role":"assistant","content":"It is 18C.","reasoning_content":"got it"},{"role":"user","content":"thanks"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"high","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}}]}"#,
        ),
        (
            r#"[{"role":"user","content":"both"},{"role":"assistant","content":"Checking.","tool_calls":[{"id":"a","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}},{"id":"b","type":"function","function":{"name":"get_time","arguments":{}}}]},{"role":"tool","name":"get_weather","content":"ok"},{"role":"tool","tool_call_id":"b","content":"noon"}]"#,
            r#"{"current_date":null,"reasoning_effort":"xhigh","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}},{"type":"function","function":{"name":"get_time","description":"Time","parameters":{}}}]}"#,
        ),
        (
            r#"[{"role":"user","content":"start","render_timestamp":true,"timestamp":"Mon\n<|eot|>"},{"role":"assistant","reasoning_content":"a<|eot|>","content":"checking","recipient":"commentary"},{"role":"assistant","content":"done"},{"role":"user","content":"again"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"low"}"#,
        ),
        (
            r#"[{"role":"user","content":"give json"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"xhigh","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}}}}"#,
        ),
        (
            r#"[{"role":"user","content":"q"}]"#,
            r#"{"current_date":"2026-12-19","tools":[{"type":"namespace","name":"docs","description":"Doc tools","defer_loading":false,"tools":[{"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]},{"type":"function","function":{"name":"plain","description":"P","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":true}}}]}"#,
        ),
        (
            r#"[{"role":"user","content":"x"},{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"get_weather","arguments":{"city":"A<|B","ok":true,"n":null,"arr":[1,2],"obj":{"z":1,"a":2}}}}]}]"#,
            r#"{"current_date":"2026-12-19","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}}]}"#,
        ),
        (
            r#"[{"role":"user","content":"one"},{"role":"user","content":"two"}]"#,
            r#"{"current_date":"2026-12-19"}"#,
        ),
        (
            r#"[{"role":"user","content":"q"},{"role":"assistant","reasoning":"thinking"}]"#,
            r#"{"current_date":"2026-12-19"}"#,
        ),
        (
            r#"[{"role":"developer","content":"REASONING EFFORT high"},{"role":"user","content":"q"}]"#,
            r#"{"current_date":"2026-12-19","reasoning_effort":"high"}"#,
        ),
        (
            r#"[{"role":"user","content":"q"}]"#,
            r#"{"current_date":"2026-12-19","tools":[{"type":"function","function":{"name":"search","description":"Find","defer_loading":true,"parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]}"#,
        ),
    ];
    assert!(cases.len() >= 10);
    for (messages, options) in cases {
        assert_jinja(messages, options);
    }
}

fn feed(parser: &mut MuseStreamParser, pieces: &[(u32, &str)]) -> Vec<MuseStreamEvent> {
    let mut events = Vec::new();
    for &(id, delta) in pieces {
        events.extend(parser.push_token(id, delta));
    }
    events
}

fn visible(events: &[MuseStreamEvent]) -> (String, String, Vec<(String, String)>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools = Vec::new();
    for event in events {
        match event {
            MuseStreamEvent::Reasoning(s) => reasoning.push_str(s),
            MuseStreamEvent::Content(s) => content.push_str(s),
            MuseStreamEvent::ToolCall { name, arguments, id, .. } => {
                assert!(id.starts_with("call_"), "{id}");
                tools.push((name.clone(), arguments.clone()));
            }
        }
    }
    (reasoning, content, tools)
}

#[test]
fn muse_stream_parser_splits_and_never_leaks_headers() {
    let tools = vec![json!({"type":"function","function":{"name":"get_weather"}})];
    let mut parser = MuseStreamParser::new(&tools, MuseToolChoice::Auto, true);
    let events = feed(
        &mut parser,
        &[
            (1, " to"),
            (2, "=se"),
            (3, "lf"),
            (MESSAGE_ID, ""),
            (4, "plan"),
            (EOM_ID, ""),
            (START_ID, ""),
            (5, "assistant to=commentary"),
            (MESSAGE_ID, ""),
            (6, "working"),
            (EOM_ID, ""),
            (START_ID, ""),
            (7, "assistant to=user"),
            (MESSAGE_ID, ""),
            (8, "hello"),
            (EOT_ID, ""),
        ],
    );
    let (reasoning, content, calls) = visible(&events);
    assert_eq!(reasoning, "plan");
    assert_eq!(content, "workinghello");
    assert!(calls.is_empty());
    assert!(!format!("{events:?}").contains("to="));
}

#[test]
fn muse_stream_parser_multi_tool_and_choice() {
    let tools = vec![
        json!({"type":"function","function":{"name":"get_weather"}}),
        json!({"type":"function","function":{"name":"get_time"}}),
    ];
    let body = |name: &str, args: &str| {
        format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n{args}</atem:invoke>\n</atem:function_calls>")
    };
    let weather = body("get_weather", "<atem:parameter name=\"city\">Paris</atem:parameter>\n");
    let time = body("get_time", "");
    let mut parser = MuseStreamParser::new(&tools, MuseToolChoice::Auto, true);
    let mut events = feed(
        &mut parser,
        &[
            (1, " to=get_weather"),
            (MESSAGE_ID, ""),
        ],
    );
    for (i, ch) in weather.chars().enumerate() {
        events.extend(parser.push_token(10 + i as u32, &ch.to_string()));
    }
    events.extend(parser.push_token(EOM_ID, ""));
    events.extend(parser.push_token(START_ID, ""));
    events.extend(parser.push_token(3, "assistant to=get_time"));
    events.extend(parser.push_token(MESSAGE_ID, ""));
    for (i, ch) in time.chars().enumerate() {
        events.extend(parser.push_token(80 + i as u32, &ch.to_string()));
    }
    events.extend(parser.push_token(EOT_ID, ""));
    let (_, content, calls) = visible(&events);
    assert!(content.is_empty());
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "get_weather");
    assert!(calls[0].1.contains("Paris"));
    assert_eq!(calls[1].0, "get_time");

    let mut none = MuseStreamParser::new(&tools, MuseToolChoice::None, true);
    let suppressed = feed(
        &mut none,
        &[
            (1, " to=get_weather"),
            (MESSAGE_ID, ""),
            (2, &weather),
            (EOT_ID, ""),
        ],
    );
    assert!(visible(&suppressed).2.is_empty());

    assert_eq!(
        MuseToolChoice::parse(&json!("required")).unwrap(),
        MuseToolChoice::Required
    );
    assert_eq!(
        MuseToolChoice::parse(&json!({"type":"any"})).unwrap(),
        MuseToolChoice::Required
    );
    assert_eq!(
        MuseToolChoice::parse(&json!({"type":"function","function":{"name":"get_weather"}})).unwrap(),
        MuseToolChoice::Named("get_weather".into())
    );
    assert_eq!(
        MuseToolChoice::parse(&json!({"type":"tool","name":"get_time"})).unwrap(),
        MuseToolChoice::Named("get_time".into())
    );
    assert_eq!(declared_tool_names(&tools), vec!["get_weather", "get_time"]);
}

#[test]
fn muse_stream_parser_malformed_header_and_eof_do_not_leak() {
    let mut parser = MuseStreamParser::new(&[], MuseToolChoice::Auto, true);
    let events = feed(
        &mut parser,
        &[(1, " to=not a recipient"), (2, " secret-header")],
    );
    assert!(events.is_empty());
    let flushed = parser.finish();
    assert!(flushed.is_empty());

    let mut mid = MuseStreamParser::new(&[], MuseToolChoice::Auto, true);
    let _ = mid.push_token(1, " to=us");
    let end = mid.finish();
    assert!(end.is_empty());
}

#[test]
fn muse_json_schema_transition_and_reasoning_checkpoint() {
    let mut parser = MuseStreamParser::new(&[], MuseToolChoice::Auto, true);
    let _ = parser.push_token(1, " to=self");
    let _ = parser.push_token(MESSAGE_ID, "");
    assert!(!parser.json_mask_active());
    let _ = parser.push_token(2, "think");
    let _ = parser.push_token(EOM_ID, "");
    let _ = parser.push_token(START_ID, "");
    let _ = parser.push_token(3, "assistant to=user");
    let _ = parser.push_token(MESSAGE_ID, "");
    assert!(parser.in_user_body());
    assert!(parser.json_mask_active());

    let live = [7, 8, START_ID, 11, 12, MESSAGE_ID, 13, EOM_ID];
    let decode = |ids: &[u32]| {
        if ids == [11, 12] {
            "assistant to=self".into()
        } else {
            "assistant to=user".into()
        }
    };
    assert_eq!(reasoning_block_start(&live, decode), Some(2));
    let next = [7, 8, START_ID, 21, MESSAGE_ID, 99];
    let reuse = reasoning_stripped_reuse(&live, &next, |ids| {
        if ids == [11, 12] {
            "assistant to=self".into()
        } else {
            "assistant to=user".into()
        }
    });
    assert_eq!(reuse, 2);
}
