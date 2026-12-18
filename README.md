# llm-gateway

自架 LLM 服務入口：聊天與決策。對外網址 `https://llm.create360.ai`（Cloudflare Tunnel），
目前部署在 gb10，設定在 [`deploy/gb10/`](deploy/gb10/)；內網呼叫端請打 `http://10.9.0.37:8890`。

## Public API

- Chat: POST https://llm.create360.ai/v1/chat/completions（OpenAI 格式，支援 `stream`）
- Decision: POST https://llm.create360.ai/v1/decision（舊路徑 `/v1/systemone` 保留）
- Swagger／ReDoc／OpenAPI（決策端點）: `/docs`、`/redoc`、`/openapi.json`
- Health: https://llm.create360.ai/health

決策端點由 `clef-flash-api/` 的 facade 提供：背後可以是 Clef-Flash 決策模型，或一般生成式模型
（讀第一個 token 的機率）。以下是原本 Clef-Flash 部署（`clef.create360.ai`，已停用）的說明，
決策的請求與回應格式不變。

Inference requires an API key, sent as `Authorization: Bearer <key>` or
`X-API-Key: <key>`. Requests without a valid key get `401`. The health and
documentation paths are public. There is no web frontend; `/docs` and `/redoc`
are the generated API references.

## Deployment

```text
client --HTTPS--> host nginx (TLS, API key) --> 127.0.0.1:18100 clef-flash-api
                                                   |
                                                   v
                                         clef-flash-service (llama.cpp, GPU)
                                         127.0.0.1:18080
```

Both containers run from `compose.yaml`; both ports are published on host
loopback only, so nginx is the only public path. See
[docs/DEPLOY.md](docs/DEPLOY.md) for first-time setup, the nginx vhost
template, model checksums, upgrades and rollback.

- Models: default `Cloudflare_clef-flash-Q4_K_M.gguf` with
  `mmproj-Cloudflare_clef-flash-f16.gguf` (`bartowski/Cloudflare_clef-flash-GGUF`,
  checksums in `deploy/models/clef-flash.sha256`); optional generative backend
  `gemma-4-E4B-it-Q4_K_M.gguf` with `mmproj-F16.gguf`
  (`unsloth/gemma-4-E4B-it-GGUF`, checksums in `deploy/models/gemma-4-e4b.sha256`,
  enabled via `compose.gemma.yaml`).
- Backend image: `ghcr.io/ggml-org/llama.cpp`, pinned by digest in
  `compose.yaml`.
- Facade image: built from `clef-flash-api/` (`local/clef-flash-api:<tag>`).
- Health watchdog: `deploy/watchdog/`. Load benchmark: `bench/`.
- Operations notes and measurements: `docs/OPTIMIZATION.md`.

## Backends

The facade supports two backends selected by `CLEF_BACKEND`:

- `decision` (default, `compose.yaml`): forwards `/v1/systemone` directly to
  `clef-flash` on `llama.cpp`, evaluating all questions in one forward pass.
- `generative` (`compose.yaml` + `compose.gemma.yaml`, e.g. Gemma 4 E4B):
  translates each question into a `max_tokens=1` `/v1/chat/completions` call
  with `top_logprobs` and maps token log-probabilities back into the exact same
  `/v1/systemone` response schema.

Behavioral differences under `generative`:

- Probabilities come from exact-matching first-token `top_logprobs` against
  unambiguous labels (`A`–`T` for `choice`, `0`–`9` for `score`, `yes`/`no`
  for `noul`) and are not calibrated like a decision head. When matched
  probability coverage falls below `CLEF_GENERATIVE_MIN_COVERAGE` (default
  `0.5`), the facade returns HTTP `502` (`unusable_model_output`) instead of a
  uniform fallback.
- `confidence` is `max(probabilities)` rather than a decision-head confidence.
- Option order can influence answers; `CLEF_GENERATIVE_ORDER_AVERAGE=1` averages
  forward and reversed option order for `choice` and `score` (`noul` unchanged).
- Multi-question requests issue one upstream call per question concurrently
  (bounded by `CLEF_GENERATIVE_MAX_PARALLEL_CALLS=4` per request and
  `CLEF_GENERATIVE_MAX_UPSTREAM_CALLS=8` process-wide, sharing the
  `images + STATE` prefix for prompt caching), so they are slower than
  single-pass decision inference and `usage.input_tokens` sums all calls.
- `CLEF_GENERATIVE_MAX_OPTIONS` defaults to `20` (max `26`; `decision` mode
  supports up to `255` choice options) and returns HTTP `400`
  (`too_many_options`). `CLEF_GENERATIVE_MAX_QUESTIONS` defaults to `32` and
  returns HTTP `400` (`too_many_questions`).

See [docs/DEPLOY.md](docs/DEPLOY.md) for switching and rollback steps.

## API contract

`POST /v1/systemone` accepts a JSON object with `state` and a non-empty
`questions` map. The question types are `choice`, `noul`, and `score`.

```json
{
  "model": "clef-flash",
  "state": {
    "invoice": {
      "vendor": "Acme",
      "total": 1250,
      "currency": "USD",
      "status": "overdue"
    }
  },
  "questions": {
    "status": {
      "type": "choice",
      "instructions": "What is the invoice status?",
      "criteria": {
        "paid": "Invoice is paid.",
        "overdue": "Invoice is past due.",
        "draft": "Invoice was not sent."
      }
    },
    "urgent": {
      "type": "noul",
      "instructions": "Does this require action today?"
    },
    "priority": {
      "type": "score",
      "instructions": "How urgent is this invoice?",
      "criteria": ["Routine", "Soon", "Today"]
    }
  }
}
```

The response contains `model`, `answers`, and `usage`. Choice answers include
`choice`, `probabilities`, and `confidence`. Noul answers include the
probability of true. Score answers include a probability-weighted score,
legend, probabilities, and confidence.

## Runtime limits

The model server uses 16,384 total context tokens across two parallel slots,
with 4,096-token logical and physical batches. The complete rendered request,
including state, instructions, criteria, and image tokens, must fit within one
4,096-token physical batch. The API does not split oversized requests.

## Repository notes

Model weights, `.env` and secret files stay outside Git. After a deployment or
model change, check the public health endpoint, a keyed `/v1/systemone`
request, and the golden answers (`bench/clef_bench.py golden diff`).
