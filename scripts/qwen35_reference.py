"""Capture the independent text checkpoint oracle. Output files are little-endian FP32.

Run on GB10 under `flock /tmp/bare-gpu.lock` with the pinned runtime recorded
in the manifest. Example (Bash, a host with working NVIDIA CDI):

    HUB=$HOME/.cache/huggingface/hub
    ROOT=$HUB/models--unsloth--Qwen3.8-27B-NVFP4
    shared=()
    if test -d "$HUB/blobs"; then shared=(-v "$HUB/blobs:/blobs:ro"); fi
    REV=f0b7c9e722f5565102fff8481c99e4d86ae099c7
    OUT=/tmp/opencode/qwen35-oracle
    IMAGE=docker.io/vllm/vllm-openai@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1
    # To reproduce the frozen capture on a fresh machine, restore its tuning JSONs.
    mkdir -p "$OUT/cache"
    cp -R scripts/qwen35-tuning/. "$OUT/cache/"
    flock /tmp/bare-gpu.lock podman run --rm --network=none --device nvidia.com/gpu=all \\
      --shm-size=2g -v "$ROOT:/snapshot:ro" "${shared[@]}" -v "$PWD/scripts:/scripts:ro" -v "$OUT:/out" \\
      -e XDG_CACHE_HOME=/out/cache -e TRITON_CACHE_DIR=/out/cache/triton-locked \\
      -e TRITON_CACHE_AUTOTUNING=1 -e OMP_NUM_THREADS=4 --entrypoint python3 "$IMAGE" \\
      /scripts/qwen35_reference.py /snapshot/snapshots/$REV /out/new

The output directory must not exist. `.f32` files are raw row-major arrays:
eight rows after the tokens at `positions`, with vocabulary columns for logits
and 5120 columns for the post-residual hidden states. `teacher_ids[j]` is scored
at `positions[j]` and consumed *after* that row has been saved.
Keep the FlashInfer and Triton tuning JSONs with the oracle: a new timing
search may choose different reduction kernels even on the same GPU.
"""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast


REVISION = "f0b7c9e722f5565102fff8481c99e4d86ae099c7"
SOURCE = {
    "model.safetensors": "c473512c70eace07e2256fe9fd76596ac03e3295bee7d54cfb72676416afcc05",
    "config.json": "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c",
    "model.safetensors.index.json": "429430e1b9e65b2cb98eff8cd10a06e70a09cee89c48487a3914684aeb6df57f",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa",
    "chat_template.jinja": "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
}
VOCAB = 248_320
STEPS = 8
LAYERS = (0, 3, 55, 56)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fixtures(snapshot):
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(snapshot / "tokenizer.json"))
    tokenizer.chat_template = (snapshot / "chat_template.jinja").read_text()
    messages = [{"role": "user", "content": "Name one planet in the solar system."}]
    texts = {
        "rust": "fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()",
        "prose": "After the rain, the little garden behind the library",
        "raw_ids": None,
    }
    for mode in ("on", "off"):
        texts[f"thinking_{mode}"] = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=mode == "on"
        )
    targets = {
        "rust": ".map(|x| x * x).sum()\n}",
        "prose": " was filled with the sound of birds singing in the trees.",
        "raw_ids": None,
        "thinking_on": "The user is asking for one planet in the solar system.",
        "thinking_off": "Earth is one of the planets in the solar system.",
    }
    cases = {}
    for name, text in texts.items():
        ids = tokenizer.encode(text, add_special_tokens=False) if text else [42]
        teacher = (tokenizer.encode(targets[name], add_special_tokens=False) if text
                   else [314, 26, 2718, 7, 42, 13, 577, 10])[:STEPS]
        assert len(teacher) == STEPS
        cases[name] = dict(prompt=text, input_ids=ids, teacher_ids=teacher,
                           positions=list(range(len(ids)-1, len(ids)-1+STEPS)))
        if name.startswith("thinking"):
            cases[name]["messages"] = messages
            cases[name]["enable_thinking"] = name == "thinking_on"
    return cases


def nll(rows, ids):
    rows = rows.astype(np.float64)
    maximum = rows.max(axis=1)
    return maximum + np.log(np.exp(rows - maximum[:, None]).sum(axis=1)) - rows[np.arange(STEPS), ids]


def variation(rows, other, ids):
    """Bounds are per case; top-1 regret compares scores in the canonical row."""
    diff = np.abs(rows - other)
    top = rows.argmax(axis=1)
    alt = other.argmax(axis=1)
    return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean(dtype=np.float64)),
                mean_nll_abs=float(np.abs(nll(rows, ids) - nll(other, ids)).mean()),
                near_tie=float((rows.max(axis=1) - rows[np.arange(STEPS), alt]).max()),
                top1_matches=int((top == alt).sum()))


def audit_model(model, snapshot):
    """Verify what vLLM actually loaded, rather than trusting its launch flags."""
    from safetensors import safe_open
    lm = model.language_model
    head = lm.lm_head
    assert head.scheme.__class__.__name__ == "CompressedTensorsW8A8Fp8"
    assert head.weight.dtype == torch.float8_e4m3fn and not head.scheme.is_static_input_scheme
    scales = {}
    with safe_open(snapshot / "model.safetensors", framework="pt") as f:
        expected = f.get_tensor("lm_head.weight_scale").flatten().float()
        assert torch.equal(expected, head.weight_scale.cpu().flatten().float())
        weight = f.get_slice("lm_head.weight")
        for start in range(0, VOCAB, 4096):
            stop = min(start + 4096, VOCAB)
            actual = head.weight[:, start:stop].T.cpu().contiguous().view(torch.uint8)
            assert torch.equal(actual, weight[start:stop].view(torch.uint8)), "wrong FP8 LM head"
        for i, layer in enumerate(lm.model.layers):
            scheme = layer.mlp.down_proj.scheme.__class__.__name__
            assert scheme == ("CompressedTensorsW4A4Fp4" if i < 56 else "CompressedTensorsW8A8Fp8")
            if layer.layer_type == "full_attention":
                attention = layer.self_attn.attn
                assert attention.kv_cache_dtype in ("fp8", "fp8_e4m3")
                scales[i] = {}
                for kind in ("k", "v"):
                    key = f"model.language_model.layers.{i}.self_attn.{kind}_scale"
                    calibrated = f.get_tensor(key).item()
                    assert getattr(attention, f"_{kind}_scale").item() == calibrated, key
                    assert getattr(attention, f"_{kind}_scale_float") == calibrated, key
                    scales[i][kind] = calibrated
    assert len(scales) == 16
    return scales


def sampled_residual(branch, residual, starts, lane):
    # In vLLM 0.29's nonspeculative runner the head receives
    # hidden_states[query_start_loc[1:] - 1]. Use that same packed token.
    row = int(starts[lane + 1]) - 1
    assert 0 <= starts[lane] <= row < branch.shape[0]
    return branch[row] + residual[row]


@torch.inference_mode()
def capture(llm, case, batch, teacher, hidden=False, serial=False):
    """Each batch consists of equally long identical requests (no reordering ambiguity).

    Copy the actual head output *before* selecting the known next token. Only
    the sampler sees forced scores. Subsequent invocations are real KV decodes.
    """
    from vllm import SamplingParams
    saved = []
    activations = {i: [] for i in LAYERS}
    # This capture deliberately uses the in-process, single-worker executor.
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    model = runner.model
    lane = 0
    # A one-token fresh prompt can take vLLM's recurrent *decode* path, which
    # reads both states before writing. Set the mathematical initial condition
    # explicitly between independent requests, never between their tokens.
    for layer in model.language_model.model.layers:
        if layer.layer_type == "linear_attention":
            conv, state = layer.linear_attn.kv_cache
            assert state.dtype == torch.float32
            conv.zero_()
            state.zero_()
    compute = model.compute_logits
    hooks = []
    prefix = case["input_ids"]
    forced_prefix = prefix[1:] if serial else []
    steps = len(forced_prefix) + STEPS

    def logits(*args, **kwargs):
        scores = compute(*args, **kwargs)
        assert scores.shape == (batch, VOCAB)
        step = len(saved)
        saved.append(scores[lane].detach().float().cpu().numpy().copy())
        if step < len(forced_prefix) or teacher:
            forced = torch.full_like(scores, -float("inf"))
            token = (forced_prefix[step] if step < len(forced_prefix)
                     else case["teacher_ids"][step-len(forced_prefix)])
            forced[:, token] = 0
            return forced
        return scores

    def layer_hook(i):
        def hook(module, inputs, outputs):
            branch, residual = outputs
            sample = sampled_residual(branch, residual, runner.query_start_loc.np, lane)
            activations[i].append(sample.float().cpu().numpy().copy())
        return hook

    try:
        model.compute_logits = logits
        if hidden:
            for i in LAYERS:
                hooks.append(model.language_model.model.layers[i].register_forward_hook(layer_hook(i)))
        requests = [{"prompt_token_ids": prefix[:1] if serial else prefix} for _ in range(batch)]
        params = SamplingParams(temperature=0, max_tokens=steps, ignore_eos=True, detokenize=False)
        result = llm.generate(requests, params, use_tqdm=False)
    finally:
        model.compute_logits = compute
        for hook in hooks:
            hook.remove()
    assert len(saved) == steps
    rows = np.stack(saved[-STEPS:]).astype("<f4")
    assert rows.shape == (STEPS, VOCAB) and np.isfinite(rows).all()
    emitted = list(result[lane].outputs[0].token_ids)
    assert emitted[:-STEPS] == forced_prefix
    ids = emitted[-STEPS:]
    assert ids == (case["teacher_ids"] if teacher else rows.argmax(axis=1).tolist())
    return rows, ids, {i: values[-STEPS:] for i, values in activations.items()}


def main():
    if not __debug__:
        raise RuntimeError("run without python -O so checkpoint checks are enabled")
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_USE_V2_MODEL_RUNNER="0", VLLM_USE_FLASHINFER_SAMPLER="0")
    from vllm import LLM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert args.snapshot.name == REVISION
    assert version("vllm") == "0.29.0"
    for name, digest in SOURCE.items():
        assert sha256(args.snapshot / name) == digest, f"wrong source file: {name}"
    cases = fixtures(args.snapshot)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(skip_tokenizer_init=True, enforce_eager=True, max_model_len=256,
                    max_num_seqs=2, max_num_batched_tokens=256, enable_prefix_caching=False,
                    gpu_memory_utilization=0.45, kv_cache_memory_bytes=2 * 1024**3,
                    kv_cache_dtype="fp8", seed=123,
                    limit_mm_per_prompt={"image": 0, "video": 0}, async_scheduling=False)
    llm = LLM(model=str(args.snapshot), **settings)
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    scales = audit_model(model, args.snapshot)
    bounds = dict.fromkeys(["max_abs", "mean_abs", "mean_nll_abs", "near_tie"], 0.)
    for name, case in cases.items():
        case["runs"] = {}
        for label, batch in [("single", 1), ("repeat", 1), ("batch2", 2), ("serial", 1)]:
            print(f"capturing {name} {label}", flush=True)
            rows, _, hidden = capture(llm, case, batch, teacher=True, hidden=True, serial=label == "serial")
            greedy_rows, greedy, _ = capture(llm, case, batch, teacher=False, serial=label == "serial")
            assert np.array_equal(rows[0], greedy_rows[0]), f"{name}.{label}: inconsistent fresh state"
            greedy_path = args.output / f"{name}.{label}.greedy.f32"
            greedy_rows.tofile(greedy_path)
            path = args.output / f"{name}.{label}.f32"
            rows.tofile(path)
            if label == "single":
                reference, reference_greedy = rows, greedy_rows
                reference_hidden = {i: np.stack(v) for i, v in hidden.items()}
                case.update(logits_file=path.name, sha256=sha256(path), greedy_ids=greedy)
                case["teacher_top1_candidates"] = [[int(token)] for token in rows.argmax(axis=1)]
                case["tolerances"] = dict.fromkeys(bounds, 0.)
                case["hidden"] = {}
                for i, values in hidden.items():
                    array = np.stack(values).astype("<f4")
                    assert array.shape == (STEPS, 5120) and np.isfinite(array).all()
                    file = args.output / f"{name}.layer{i}.f32"
                    array.tofile(file)
                    case["hidden"][i] = dict(file=file.name, sha256=sha256(file))
            if label == "repeat":
                assert np.array_equal(reference, rows), f"{name}: repeated teacher logits differ"
                assert np.array_equal(reference_greedy, greedy_rows), f"{name}: repeated greedy logits differ"
            for candidates, token in zip(case["teacher_top1_candidates"], rows.argmax(axis=1)):
                if token not in candidates:
                    candidates.append(int(token))
            metrics = variation(reference, rows, case["teacher_ids"])
            # At the first divergent greedy token the prefixes still match.
            # Beyond that token these trajectories no longer measure reference noise.
            for step, (canonical, observed) in enumerate(zip(case["greedy_ids"], greedy)):
                if observed != canonical:
                    drift = float(reference_greedy[step, canonical] - reference_greedy[step, observed])
                    metrics["near_tie"] = max(metrics["near_tie"], drift)
                    break
            case["runs"][label] = dict(logits_file=path.name, sha256=sha256(path),
                                       greedy_ids=greedy, greedy_file=greedy_path.name,
                                       greedy_sha256=sha256(greedy_path), batch=batch, **metrics)
            for i, values in hidden.items():
                diff = np.abs(reference_hidden[i] - np.stack(values))
                assert np.isfinite(diff).all()
                for key, value in (("max_abs", diff.max()), ("mean_abs", diff.mean(dtype=np.float64))):
                    h = case["hidden"][i]
                    h[key] = max(h.get(key, 0.), float(value))
            for key in bounds:
                case["tolerances"][key] = max(case["tolerances"][key], metrics[key])
                bounds[key] = max(bounds[key], metrics[key])
    manifest = dict(revision=REVISION, repo="unsloth/Qwen3.8-27B-NVFP4", source_sha256=SOURCE,
                    image="vllm/vllm-openai@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1",
                    vocab_size=VOCAB, runtime="vllm 0.29.0", settings=settings, versions={
                        k: version(k) for k in ("vllm", "torch", "transformers", "tokenizers",
                                                "safetensors", "compressed-tensors", "flashinfer-python")
                    }, python=platform.python_version(), gpu=torch.cuda.get_device_name(),
                    cuda=torch.version.cuda, layout="row-major little-endian FP32",
                    quantization="compressed-tensors W4A4 group-16 NVFP4 MLP 0-55; W8A8 dynamic-token/channel FP8 attention, MLP 56-63 and untied LM head",
                    kv="static_fp8_e4m3fn_per_layer", kv_scales=scales, cases=cases,
                    tolerances=bounds, comparison=(
                        "Per case, max_abs, mean_abs and mean absolute next-token NLL error "
                        "must all be <= that case's measured bounds. Teacher top-1 must be an "
                        "observed winner at that exact position AND within near_tie of the "
                        "canonical winner, scored on the canonical row. For greedy sequences "
                        "every emitted prefix, including the full eight IDs, must match a "
                        "recorded greedy run through that position. At a divergence from the "
                        "canonical trajectory require the observed alternate to be within "
                        "near_tie on the canonical row for that prefix. No suffix splicing. "
                        "Report strict agreement and first divergence separately."))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
