#!/usr/bin/env bash
# BARE v0.9 benchmark window: dedicated servers, then standalone runs, then restore the service.
set -u
B=$HOME/.local/bin/bare
FIX=$HOME/bare-gif/bare-utf8fix
M=/home/decapostos/Qwen4-35B-A3B
D=$HOME/bare-bench-v0.9
mkdir -p "$D"; cd "$D"
exec > >(tee -a "$D/log.txt") 2>&1
CODE="Write a generic LRU cache in Rust with get, put and capacity eviction, using a HashMap and a VecDeque. Answer with code only."
REASON="Prove that the square root of 2 is irrational, then prove that there are infinitely many primes. Show each step."
PROSE="Write a technical essay about how unified memory changes LLM inference on small desktop machines."
COPY="$(cat "$D/copy_prompt.txt")"
JSONP="Return 8 European cities with their country, population and a one-sentence description."

stop_tmux() {
  tmux send-keys -t bb C-c 2>/dev/null
  for i in $(seq 1 30); do tmux has-session -t bb 2>/dev/null && pgrep -f "serve $M" >/dev/null || break; sleep 1; done
  tmux kill-session -t bb 2>/dev/null; sleep 2
}
restore() {
  echo "== restore $(date +%T)"
  stop_tmux
  $B service start
  echo "service health: $(curl -s -o /dev/null -w %{http_code} -m 3 http://127.0.0.1:8080/health)"
  echo "== done $(date +%T)"
}
trap restore EXIT
serve() {  # serve <binary> <args...>
  local bin=$1; shift
  tmux new-session -d -s bb -x 110 -y 34 "$bin serve $M $* --port 8080"
  for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
  echo "server ready after ${i}s: $bin $*"
}
bench() {  # bench <name> <args...>
  local name=$1; shift
  echo "== $name $(date +%T)"
  $B bench --url http://127.0.0.1:8080 --model "$M" --no-color --json-out "$D/$name.json" "$@" 2>&1 | grep -E "Decode|decode|Prefill|accept|Iter|#|SKIP|rror" | tail -12
}

echo "== start $(date +%T)"
$B service stop
sleep 2

# 1. DFlash2 server, base model, no LoRA
serve "$B" --drafter dflash2 --fp8-dense
bench suite --iters 3
bench copy_edit --prompt "$COPY" --tokens 384 --iters 3 --reasoning-effort off
bench code --prompt "$CODE" --tokens 256 --iters 3 --reasoning-effort off
bench reasoning --prompt "$REASON" --tokens 384 --iters 3 --reasoning-effort high
bench prose --prompt "$PROSE" --tokens 256 --iters 3 --reasoning-effort off
bench ctx --ctx 2k,8k,32k,128k --tokens 32 --iters 3
stop_tmux

# 2. live check of the UTF-8 fix build
serve "$FIX" --drafter dflash2 --fp8-dense
echo "== utf8 check"
for i in 1 2 3; do
  curl -sN -m 60 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"'"$M"'","stream":true,"max_tokens":60,"temperature":0,"messages":[{"role":"user","content":"Reply with exactly this text: up to √n and 6k±1, déjà vu 🙂 日本語"}]}' \
    > "$D/utf8_$i.sse"
  python3 - "$D/utf8_$i.sse" <<'PY'
import json, sys
text = ""
for line in open(sys.argv[1], encoding="utf-8"):
    if line.startswith("data: ") and "[DONE]" not in line:
        delta = json.loads(line[6:])["choices"][0]["delta"]
        text += delta.get("content") or ""
print("content:", repr(text), "| U+FFFD:", "�" in text)
PY
done
stop_tmux

# 3. standalone runs: no-drafter baseline, JSON schema, lossless check
echo "== plain $(date +%T)"
$B bench "$M" --fp8-dense --chat --reasoning-effort off --prompt "$CODE" --tokens 256 --iters 3 --json --no-color 2>&1 | grep -E "BARE_BENCH_JSON|rror" | tee "$D/plain.jsonl" | cut -c1-400
echo "== json_schema $(date +%T)"
$B bench "$M" --drafter dflash2 --fp8-dense --chat --reasoning-effort off --json-schema "$D/schema.json" --prompt "$JSONP" --tokens 256 --iters 3 --json --no-color 2>&1 | grep -E "BARE_BENCH_JSON|rror" | tee "$D/json_schema.jsonl" | cut -c1-400
echo "== verify $(date +%T)"
$B bench "$M" --drafter dflash2 --fp8-dense --chat --reasoning-effort off --prompt "$CODE" --tokens 256 --iters 1 --verify-baseline --json --no-color 2>&1 | grep -iE "BARE_BENCH_JSON|verif|match|lossless|rror" | tee "$D/verify.txt" | cut -c1-400
