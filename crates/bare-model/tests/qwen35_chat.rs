use bare_model::{parse_reasoning_effort_str, tokenizer::Qwen35ChatTemplate, BareTokenizer};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Case {
    effort: String,
    messages: Vec<Value>,
    ids: Vec<u32>,
}

#[test]
fn rejects_nontext_even_if_the_part_has_a_text_field() {
    for role in ["system", "developer", "user", "assistant"] {
        let msg = serde_json::json!({"role":role,"content":[{"type":"text","text":"caption","image_url":"image.png"}]});
        assert!(Qwen35ChatTemplate::validate(&[msg], 0.).is_err());
    }
}

#[test]
fn tool_history_checks_call_ids_arguments_and_text_results() {
    let history = [
        json!({"role":"assistant","tool_calls":[{"id":"a","type":"function",
            "function":{"name":"read","arguments":"{\"line\":2}"}}]}),
        json!({"role":"tool","tool_call_id":"a","content":"ok"}),
    ];
    assert!(Qwen35ChatTemplate::validate(&history, 0.).is_ok());
    for (index, path, bad) in [
        (0, "/tool_calls/0/function/arguments", json!("[]")),
        (0, "/tool_calls/0/function/arguments", json!("bad")),
        (0, "/tool_calls/0/function/name", json!("read>\n")),
        (1, "/tool_call_id", json!("unknown")),
        (1, "/content", json!([{"type":"image","text":"caption"}])),
    ] {
        let mut messages = history.clone();
        *messages[index].pointer_mut(path).unwrap() = bad;
        assert!(
            Qwen35ChatTemplate::validate(&messages, 0.).is_err(),
            "{path}"
        );
    }
    assert!(Qwen35ChatTemplate::validate(&history[1..], 0.).is_err());
    assert!(Qwen35ChatTemplate::validate(&history[..1], 0.).is_err());
}

#[test]
#[ignore = "needs pinned chat_template.jinja (BARE_QWEN35_MODEL)"]
fn tool_prompt_pairs_parallel_results_and_preserves_reasoning() {
    let dir = std::path::PathBuf::from(std::env::var_os("BARE_QWEN35_MODEL").unwrap());
    let template = Qwen35ChatTemplate::load(&dir).unwrap();
    let messages = [
        json!({"role":"user","content":"read both"}),
        json!({"role":"assistant","content":null,"reasoning_content":"checking","tool_calls":[
            {"id":"a","type":"function","function":{"name":"read","arguments":"{\"path\":\"a&b\"}"}},
            {"id":"b","type":"function","function":{"name":"read","arguments":{"line":2}}}
        ]}),
        json!({"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"second"}],"is_error":true}),
        json!({"role":"tool","tool_call_id":"a","content":"first"}),
    ];
    let text = template.render(&messages, 0.).unwrap();
    let read = json!({"type":"function","function":{"name":"read","parameters":{"type":"object"}}});
    let enabled = template
        .render_with_tools(&messages, 0., std::slice::from_ref(&read))
        .unwrap();
    assert!(enabled.contains("<tools>\n") && enabled.contains("\"name\":\"read\""));
    assert!(!text.contains("<tools>"));
    assert!(template
        .render_with_tools(&messages, 0., &[read.clone(), read])
        .is_err());
    assert!(template
        .render_with_tools(&messages, 0., &[json!({"type":"bad"})])
        .is_err());
    assert!(text.contains("<think>\nchecking\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\na&b\n</parameter>"));
    assert!(text.contains("<parameter=line>\n2\n</parameter>"));
    assert!(text.contains("<|im_start|>user\n<tool_response>\nfirst\n</tool_response>\n<tool_response>\nError: second\n</tool_response><|im_end|>"), "{text}");
}

#[test]
#[ignore = "needs pinned tokenizer.json and chat_template.jinja (BARE_QWEN35_MODEL)"]
fn matches_hf_generation_prompt_ids() {
    let dir = std::path::PathBuf::from(std::env::var_os("BARE_QWEN35_MODEL").unwrap());
    let tokenizer = BareTokenizer::from_dir(&dir).unwrap();
    let template = Qwen35ChatTemplate::load(&dir).unwrap();
    for case in serde_json::from_str::<Vec<Case>>(include_str!("qwen35_chat_ids.json")).unwrap() {
        let effort = parse_reasoning_effort_str(&case.effort).unwrap();
        let text = template.render(&case.messages, effort).unwrap();
        assert_eq!(
            tokenizer.encode(&text, false).unwrap(),
            case.ids,
            "{}",
            case.effort
        );
    }
}
