use bare_model::{parse_reasoning_effort_str, tokenizer::Qwen35ChatTemplate, BareTokenizer};
use serde::Deserialize;
use serde_json::Value;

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
