use bare_model::ModelKind;
use bare_model::qwen4::Qwen4Tokenizer;

#[test]
#[ignore = "requires pinned Qwen4 tokenizer files; set BARE_QWEN4_DIR"]
fn qwen4_matches_reference_prompt_ids() {
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let tokenizer = Qwen4Tokenizer::from_dir(std::path::Path::new(&dir)).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("fixtures/qwen4/prompts.json")).unwrap();
    for c in cases {
        let got = match c["messages"].as_array() {
            Some(msgs) => tokenizer.encode_chat(msgs, if c["effort"] == "off" { 0.0 } else { 0.9 }).unwrap(),
            None => tokenizer.encode_raw(c["raw"].as_str().unwrap()),
        };
        assert_eq!(serde_json::json!(got), c["input_ids"]);
    }
}

#[test]
fn qwen4_multimodal_config_selects_its_own_text_backend() {
    let kind = ModelKind::detect_json(
        r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#,
    )
    .expect("Qwen4 outer config");
    assert_ne!(kind, ModelKind::Qwen3Moe);
}
