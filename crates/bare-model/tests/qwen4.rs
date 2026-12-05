use bare_model::ModelKind;

#[test]
fn qwen4_multimodal_config_selects_its_own_text_backend() {
    let kind = ModelKind::detect_json(
        r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#,
    )
    .expect("Qwen4 outer config");
    assert_ne!(kind, ModelKind::Qwen3Moe);
}
