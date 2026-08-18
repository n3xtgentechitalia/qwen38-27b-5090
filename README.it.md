# Qwen3.8-27B NVFP4 su RTX 5090

[![ci](https://github.com/n3xtgentech/qwen38-27b-5090/actions/workflows/ci.yml/badge.svg)](https://github.com/n3xtgentech/qwen38-27b-5090/actions/workflows/ci.yml)
[![licenza: MIT](https://img.shields.io/badge/licenza-MIT-blue.svg)](LICENSE)

Container **vLLM su CUDA 13** tarato per servire **Qwen3.8-27B in NVFP4** — il solo
formato che usa i tensor core FP4 di Blackwell — come endpoint OpenAI-compatibile.

**130 tok/s a stream singolo, 791 tok/s aggregati a 16 richieste contemporanee**,
con 131k di contesto e speculative decoding dalla testa MTP dentro il checkpoint. È
la configurazione più veloce misurata fra le quattro di questa famiglia, e il
riferimento con cui si confrontano le due AMD.

🇬🇧 [English version](README.md)

## Cos'è

`docker-compose.yml` gestisce il passaggio GPU, `.env` contiene tutte le manopole,
`entrypoint.sh` le trasforma in una riga `vllm serve`. Niente è cotto
nell'immagine, quindi ritarare è un riavvio, non una ricostruzione.

```bash
git clone https://github.com/n3xtgentech/qwen38-27b-5090
cd qwen38-27b-5090
cp .env.example .env      # poi leggilo: i commenti SONO la documentazione
make download             # ~20,6 GB, ripartibile
make pull && make up
make health
```

Servono un driver NVIDIA con supporto CUDA 13, il NVIDIA Container Toolkit e Docker.

## Stato: l'hardware di riferimento non è più nella macchina

La RTX 5090 è stata sostituita da una Radeon AI PRO R9700 il 18 agosto 2026, quindi
questa configurazione non gira più da nessuna parte dove si possa rimisurare. È
pubblicata perché:

- **Le misure sono il punto di riferimento** dei due repo AMD. Tutta la loro tesi —
  che il 4 bit costa calcolo su RDNA4 e nulla su Blackwell — è calibrata sui numeri
  che stanno qui.
- **La configurazione era completa e funzionante**, non abbandonata a metà taratura.
  Ogni numero qui sotto è stato preso su un server sano il 17 agosto 2026.
- **Dovrebbe funzionare invariata su qualunque Blackwell da 32 GB**, perché niente
  al suo interno dipende dalla macchina specifica oltre alla dimensione della VRAM.

In pratica: le segnalazioni su questo repo non sono riproducibili qui. I due repo
AMD sono mantenuti attivamente, questo è conservato.

## Perché questo checkpoint

`sakamakismile/Qwen3.8-27B-MTP-NVFP4` (20,6 GB): NVFP4 W4A4 group-16, prodotto con
llm-compressor, **testa MTP conservata in bf16**.

NVFP4 conta perché non è solo un contenitore a 4 bit. Su Blackwell è un *formato
nativo dei tensor core*: i pesi vengono consumati a 4 bit senza passaggio di
dequantizzazione. È esattamente quello che RDNA4 non può fare, ed è il motivo per
cui lo stesso modello in INT4 su una R9700 fa 36,7 tok/s contro i 130 di qui — un
divario di 3,5× che nessuna quantità di lavoro sui kernel dal lato AMD ha colmato.

`compressed-tensors` viene rilevato dal checkpoint, quindi **non passare
`--quantization`**: farlo scavalca il rilevamento e può selezionare un kernel non
nativo, in silenzio.

## Il flag che conta: `--linear-backend`

`vllm serve --help=KernelConfig` elenca `flashinfer_b12x` come *"FlashInfer b12x
CuteDSL NVFP4 GEMM (SM120+)"*, il path FP4 nativo per la 5090 consumer.

Misurato il 17 ago 2026, a server caldo:

| `LINEAR_BACKEND` | Kernel scelto | 1 stream | 4 richieste |
|---|---|---|---|
| `flashinfer_b12x` | `FlashInferB12xNvFp4LinearKernel` | 130,2 tok/s | 461,4 tok/s |
| `auto` | `FlashInferCutlassNvFp4LinearKernel` | 125,4 tok/s | 451,1 tok/s |

Quindi: **`auto` non ricade su Marlin** su questa build — sceglie un altro kernel
NVFP4 *nativo* e rende uguale entro il rumore. Il fallback W4A16 dell'issue vLLM
#47749 qui non si verifica. `LINEAR_BACKEND=flashinfer_b12x` serve a fissare il
kernel quando l'immagine si aggiorna, non a recuperare prestazioni.

**Trappola nel misurare:** la prima passata dopo l'avvio paga l'autotuning dei
kernel FlashInfer. A freddo lo stesso `auto` dava 75 tok/s e TTFT 1,18 s, contro
125 tok/s e 0,12 s a caldo. Scaldare sempre prima di credere a un confronto:
`make bench` lo fa.

## Prestazioni misurate

`scripts/bench.py`, prompt con nonce unico (nessun prefix cache),
`reasoning_effort=medium`, MTP con `num_speculative_tokens=3`. JSON grezzi in
[`results/`](results/), metodologia in [docs/benchmarks.md](docs/benchmarks.md).

Prompt da ~512 token:

| Concorrenza | Aggregato | Per utente | TTFT p50 | TTFT p95 | Accett. MTP |
|---|---|---|---|---|---|
| 1 | 130,2 tok/s | 130,3 | 0,12 s | 0,12 s | 72,5% |
| 2 | 248,7 | 127,2 | 0,20 s | 0,21 s | 77,2% |
| 4 | 461,4 | 118,2 | 0,25 s | 0,25 s | 76,9% |
| 8 | 757,2 | 102,8 | 0,36 s | 0,38 s | 74,4% |
| 16 | **791,0** | 72,7 | 0,47 s | 2,44 s | 74,4% |

Prompt da ~8k token:

| Concorrenza | Aggregato | Per utente | TTFT p50 | Accett. MTP |
|---|---|---|---|---|
| 1 | 85,3 tok/s | 85,3 | 0,64 s | 55,1% |
| 2 | 134,2 | 74,3 | 1,01 s | 69,5% |
| 4 | 218,0 | 58,8 | 1,32 s | 79,9% |

Il tetto aggregato è **~790 tok/s**, tre volte i ~250 del setup llama.cpp sulla
stessa GPU. Il prefill dedotto dal TTFT su prompt 8k è ~12.800 tok/s (llama.cpp:
~2.500). Con un SLA «≥15 tok/s per utente e TTFT p95 ≤ 3 s» questa macchina regge
**16 utenti** con prompt corti e **4** con prompt da 8k, contro 8 e 1-2 di prima.

## Il bilancio VRAM

32.607 MiB disponibili.

| Componente | Dimensione |
|---|---|
| Pesi NVFP4 | 20,6 GB |
| Testa MTP (bf16, condivide embedding e `lm_head` col target) | 0,79 GB |
| KV cache, fp8 | → **174.312 token** |
| CUDA graph, attivazioni, encoder cache | il resto |

La KV in fp8 costa 32 KiB per token: solo 16 dei 64 layer sono full-attention, gli
altri 48 sono Gated DeltaNet con stato ricorrente a dimensione fissa.

`MAX_MODEL_LEN` è un **tetto per richiesta, non una prenotazione**: vLLM gestisce la
KV come pool paginato condiviso, quindi la divisione `ctx/slot` di llama.cpp non si
applica. Il modello è nativamente 262144, estendibile a ~1M con YaRN (non
configurato). 131072 è scelto perché la KV a 262k costerebbe ~8 GiB, lasciando un
margine scomodo accanto a 20,6 GB di pesi.

## Installazione

```bash
make download   # checkpoint NVFP4, ~20,6 GB, ripartibile
make pull       # immagine vLLM con CUDA 13, ~23 GB
make up
make health && make smoke
```

Avvio misurato in **1m41s** con cache di compilazione calda contro **3m13s** a
freddo (`torch.compile` scende da 56 s a 4 s, l'init del motore da ~124 s a 24 s).
La cache è indicizzata anche sul backend GEMM, quindi cambiare `LINEAR_BACKEND`
costa una ricompilazione.

## Configurazione

```dotenv
MAX_MODEL_LEN=131072            # tetto per richiesta; il nativo è 262144
MAX_NUM_SEQS=16                 # qui costa poco: nessuno stato ricorrente per slot
GPU_MEM_UTIL=0.92
LINEAR_BACKEND=flashinfer_b12x  # fissa il GEMM NVFP4 nativo
```

Nota il contrasto con i gemelli AMD, dove ogni slot costa ~144 MiB di stato
DeltaNet e 16 slot sono inaccessibili. Qui 16 slot sono gratis, ed è la ragione per
cui il throughput aggregato è così più alto.

`CHAT_TEMPLATE` punta a `chat_template_compat.jinja`, il template del checkpoint con
**una sola** aggiunta: accetta `reasoning_effort` `high` (→ `xhigh`) e `none`
(→ `low`). L'originale solleva un'eccezione — che vLLM restituisce come **HTTP
500** — su qualunque valore fuori da `xhigh|medium|low`, e i client con la scala di
Anthropic/OpenAI mandano `high`. Claude Code, che parla con `/v1/messages`, era
bloccato esattamente su questo.

`API_KEY` è vuota (nessuna autenticazione) e `BIND_ADDR` è `0.0.0.0`. Rivedi
entrambi prima di esporre l'endpoint: [SECURITY.md](SECURITY.md).

## MTP: perché batte DFlash, e cosa ti costa

L'accettazione misurata è **72-77%** con prompt corti, contro il 18-31% del drafter
DFlash del [setup llama.cpp](https://github.com/n3xtgentech/muse-glimmer-5090) sulla
stessa GPU. Per posizione, sul primo campione raccolto: 76,6% alla posizione 0, 62%
alla 1, 47,6% alla 2 — il decadimento è atteso, perché una posizione è accettabile
solo se lo sono tutte le precedenti.

La ragione è strutturale. La testa MTP è *dentro* il modello e condivide embedding e
`lm_head` col target (lo dicono i log all'avvio). Non è un secondo modello come
DFlash, quindi non costa VRAM oltre agli 0,79 GB dei suoi pesi.

Quattro avvisi che vLLM stampa all'avvio, tutti veri e tutti da sapere:

- **`min_p` e `logit_bias` vengono rifiutati con HTTP 400** quando lo speculative
  decoding è attivo — verificato: *«not yet supported with speculative decoding»*.
  Non vengono ignorati in silenzio, quindi un client che li manda vede errori che
  non c'entrano col suo prompt. `make smoke` lo verifica esplicitamente.
- `num_speculative_tokens > 1` fa più forward sullo stesso layer MTP e *può*
  abbassare l'accettazione. 3 è il valore consigliato dal checkpoint e regge.
- `max_num_scheduled_tokens` viene forzato a 2048 dalla configurazione MTP. Alzare
  `--max-num-batched-tokens` è la leva se il prefill su prompt lunghi diventa il
  collo di bottiglia (non provato).
- I CUDA graph passano a `PIECEWISE` invece di `FULL_AND_PIECEWISE`: il backend
  FlashInfer non supporta i graph completi insieme allo spec-decode.

## Test

```bash
make lint              # shellcheck, yamllint, docker compose config
make test              # test unitari: senza GPU, senza pesi, senza CUDA
make test-integration  # contro un endpoint in esecuzione
python3 tests/_harness.py   # self-check con la sola libreria standard
```

La suite unitaria esegue davvero `entrypoint.sh` contro un finto `vllm` messo su
`PATH` e verifica gli argomenti che avrebbe eseguito. Verifica anche che
`LINEAR_BACKEND` non possa essere impostato a un kernel che dequantizza senza far
fallire il test: è il solo modo silenzioso di perdere tutto il senso di un
checkpoint NVFP4.

## Struttura del repository

| Percorso | Ruolo |
|---|---|
| `docker-compose.yml` | servizio, passaggio GPU NVIDIA, volumi, healthcheck |
| `.env.example` | tutte le leve, commentate |
| `entrypoint.sh` | costruzione della riga `vllm serve` |
| `chat_template_compat.jinja` | template con l'alias `reasoning_effort` per Claude Code |
| `scripts/download-model.sh` | scarica il checkpoint |
| `scripts/bench.py` | banco di concorrenza, stesse colonne dei repo gemelli |
| `scripts/smoke-test.sh` | verifica funzionale di un endpoint attivo |
| `results/` | misure grezze dietro ogni numero della documentazione |

## Repository correlati

- [`qwen38-27b-r9700`](https://github.com/n3xtgentech/qwen38-27b-r9700) — lo stesso modello in INT4 su RDNA4: 36,7 tok/s dopo due ottimizzazioni, un divario di 3,5×
- [`qwen36-moe-r9700`](https://github.com/n3xtgentech/qwen36-moe-r9700) — un MoE sulla scheda AMD, che porta quel divario a 1,8×
- [`muse-glimmer-5090`](https://github.com/n3xtgentech/muse-glimmer-5090) — llama.cpp su questa stessa GPU: ~250 tok/s aggregati, con vision

## Licenza

MIT — vedi [LICENSE](LICENSE).

Alessio Giustini <info@n3xtgentech.it> — Next Gen Technologies Italia,
[www.n3xtgentech.it](https://www.n3xtgentech.it)
