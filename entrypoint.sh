#!/usr/bin/env bash
#
# Costruisce la riga di comando di `vllm serve` dai valori in .env.
# Montato dentro il container: modificarlo NON richiede ricostruire immagini.
set -euo pipefail

log()  { printf '\033[1;36m[qwen38]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[qwen38]\033[0m %s\n' "$*" >&2; }

MODEL="${MODEL:-/models/Qwen3.8-27B-MTP-NVFP4}"
ALIAS="${ALIAS:-qwen3.8-27b}"
PORT=8000

[ -d "$MODEL" ] || { warn "modello non trovato in $MODEL"; exit 1; }

log "modello:   $MODEL ($(du -sh "$MODEL" 2>/dev/null | cut -f1))"
log "vllm:      $(vllm --version 2>/dev/null || echo 'versione ignota')"

ARGS=(
    serve "$MODEL"
    --served-model-name "$ALIAS"
    --host 0.0.0.0 --port "$PORT"
    --max-model-len "${MAX_MODEL_LEN:-131072}"
    --max-num-seqs "${MAX_NUM_SEQS:-16}"
    --gpu-memory-utilization "${GPU_MEM_UTIL:-0.92}"
)

# --- KV cache -----------------------------------------------------------------
if [ -n "${KV_CACHE_DTYPE:-}" ]; then
    ARGS+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
    log "kv cache:  $KV_CACHE_DTYPE"
fi

# --- speculative decoding (testa MTP dentro il checkpoint) --------------------
if [ -n "${SPEC_CONFIG:-}" ]; then
    ARGS+=(--speculative-config "$SPEC_CONFIG")
    log "MTP:       $SPEC_CONFIG"
else
    log "MTP:       disattivato (SPEC_CONFIG vuoto)"
fi

# --- template di chat ---------------------------------------------------------
# Vuoto = usa quello dentro il checkpoint.
if [ -n "${CHAT_TEMPLATE:-}" ]; then
    if [ -f "$CHAT_TEMPLATE" ]; then
        ARGS+=(--chat-template "$CHAT_TEMPLATE")
        log "template:  $CHAT_TEMPLATE"
    else
        warn "template $CHAT_TEMPLATE non trovato: uso quello del checkpoint"
    fi
fi

# --- reasoning e tool calling -------------------------------------------------
[ -n "${REASONING_PARSER:-}" ] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
if [ -n "${TOOL_CALL_PARSER:-}" ]; then
    ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
fi

# --- backend dei GEMM (FP4 nativo vs fallback) --------------------------------
if [ -n "${LINEAR_BACKEND:-}" ]; then
    ARGS+=(--linear-backend "$LINEAR_BACKEND")
    log "GEMM:      $LINEAR_BACKEND"
fi

# --- rete ---------------------------------------------------------------------
if [ -n "${API_KEY:-}" ]; then
    ARGS+=(--api-key "$API_KEY")
    log "auth:      API key attiva"
else
    warn "nessuna API key: l'endpoint e' aperto a chiunque raggiunga questa"
    warn "macchina in rete. Imposta API_KEY nel file .env per chiuderlo."
fi

# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && ARGS+=(${EXTRA_ARGS})

log "comando finale:"
printf '  vllm'; printf ' %q' "${ARGS[@]}"; printf '\n\n'

exec vllm "${ARGS[@]}"
