# Qwen3.8 request prefix reuse

Reduce repeated prefill in `serve` and local `chat`. Report the actual skipped
token count to both HTTP protocols and the monitor. Keep `bench` cold.

## Approaches

Live continuation alone is cheap but misses when a client re-renders generated
text. Independent sequence slots duplicate long attention KV. Use both live
continuation and bounded checkpoints along one resident sequence instead.
Branches can resume up to a saved common boundary. An unrelated prompt evicts
the old sequence.

## State and limits

Match token IDs exactly. Reuse only consumed inputs from a successful request.
Save recurrent matrices, convolution histories, logits, the MTP boundary row
and DFlash2 ring where applicable; earlier target and MTP KV rows stay in
place. Save at 2048-token prefill boundaries and prompt ends. With two or more
slots, also save before the final newline of a thinking chat prompt. Discard newer
checkpoints on rewind. Resolve pending verifier state before extending live KV.
Reset counters every request. Incompatible draft state or interrupted work
must fall back to a safe prefill.

`--prefix-slots 0` disables reuse, auto reserves up to four checkpoints
within the memory budget; explicit counts must fit. Verify real skipped work,
greedy token parity and time to first token on GB10.
