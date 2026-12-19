# Muse Glimmer 1.5 NVFP4 text inference

Run `meta-models/Muse-Glimmer-1.5-30B-NVFP4` in BARE on GB10. Extend the
existing `MuseGlimmer` registration and use the same local directory and Hub
flows as other models. The first target is text generation: raw prompts,
text chat, benchmarking, and single-lane HTTP serving. Unsupported modalities,
tools and drafters must fail clearly. Do not silently use a different backend.

## Approaches

Use the official mixed-precision ModelOpt package, as selected. BF16 would
simplify the loader but use about 60 GB for weights instead of 17.4 GB and
would not exercise the requested model. Expanding everything to BF16 at
load time would also lose the memory benefit and miss the MLP input scales.
Keep weights packed; reuse BARE's NVFP4 linears where the math matches.

## Behavior

Validate the checkpoint before allocation. Read nested or standalone text
configuration, generation stops and ModelOpt declarations. The text model
has 52 layers, hidden width 6656, intermediate width 19968, 32 query and
2 KV heads of width 128, vocabulary 202048. Use the per-layer arrays for
local RoPE (2048-token window) and full attention without RoPE. Keep KV
in BF16, as specified by the serving package. Use calibrated static MLP
input scales; embeddings, attention and the LM head use W4A16_NVFP4.
Ignore vision weights when allocating the device arena.

Match Meta's text template with escaped input and distinguish assistant
recipients in responses. Honor both end tokens, 200001 and 200008.
Use BARE's sampler, MemoryGuard and resident-prefix contract. Test actual
numerics against independent references and record the extent of parity
verified on hardware. Preserve existing EXACT checks.

References: the checkpoint's `config.json`, `hf_quant_config.json`,
`qat_quantization_spec.json`, `generation_config.json`, `chat_template.jinja`,
Transformers `modeling_muse_glimmer.py`, and `CONTRIBUTING.md` Path B.
