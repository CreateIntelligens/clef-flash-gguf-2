# Clef-Flash Decision API

This service exposes the Cloudflare Clef-Flash model through a stable API facade and interactive API documentation. The model backend is llama.cpp; this facade publishes only the health and System One decision routes.

Public endpoint: https://clef.create360.ai. Check its OpenAPI document after
changing a contract.

## Documentation and endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/docs` | Swagger UI with Try it out |
| `GET` | `/redoc` | ReDoc reference |
| `GET` | `/openapi.json` | OpenAPI 3.1 JSON document |
| `GET` | `/health` | API and model readiness |
| `POST` | `/v1/systemone` | Typed decision inference |

The OpenAPI server URL is relative (`/`) so the same document works behind a hostname or reverse proxy.

Primary live documentation: https://clef.create360.ai/openapi.json

## Request

`POST /v1/systemone` accepts JSON with a `state` and a non-empty `questions` map. `model` defaults to `clef-flash`. A question type is `noul`, `choice`, or `score`:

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
    "large": {
      "type": "noul",
      "instructions": "Is the total above 1000 USD?"
    },
    "priority": {
      "type": "score",
      "instructions": "How urgent is this invoice?",
      "criteria": ["Can wait", "This week", "Today"]
    }
  }
}
```

For image input, pass one or more `data:image/...;base64,...` values in `images`. This installation includes the multimodal projector. The server is configured with a 16,384-token total context across two parallel slots (8,192 tokens per slot) and 4,096-token logical and physical batches.

## Prompt token limit

Clef evaluates all questions jointly in one forward pass. The complete rendered prompt—including `state`, every question's instructions and criteria, and image tokens—must fit within the 4,096-token physical batch. The API does not split oversized requests automatically. Leave room for model-template and multimodal overhead; a large state plus many detailed options can exceed the limit before reaching 4,096 visible text tokens.

## Response

The response contains model, answers keyed by the submitted question IDs, and
usage. A noul answer includes the probability of true. A choice answer includes
the selected option, probabilities, and confidence. A score answer includes the
probability-weighted score, legend, probabilities, and confidence. Each legend
value preserves its original string, object, or array criterion.

Example structured score answer:

```json
{
  "type": "score",
  "score": 1.8,
  "legend": {"0": "Can wait", "1": {"level": "soon", "description": "This week"}, "2": ["Today"]},
  "probabilities": {"0": 0.1, "1": 0.0, "2": 0.9},
  "confidence": 0.8
}
```

## Errors

| Status | Meaning |
| --- | --- |
| 400 | The request was rejected (for example, invalid UTF-8 characters such as lone surrogates, input beyond the physical batch or model context size, or too many options/questions in generative mode). |
| 422 | The request body failed API validation. |
| 500 | Backend inference or unexpected facade failure. |
| 501 | The model does not support the requested input. |
| 502 | The model backend returned an invalid response or unusable output (`unusable_model_output` when generative option logprob coverage is below `CLEF_GENERATIVE_MIN_COVERAGE`). |
| 503 | The model backend is unavailable or the inference queue is full. |
| 504 | The model backend timed out. |

## Environment variables

| Variable | Description |
| --- | --- |
| `LLAMA_SERVER_URL` | Upstream `llama.cpp` server base URL. |
| `CLEF_BACKEND` | Backend mode: `decision` (default, proxies `/v1/systemone`) or `generative` (translates questions to `/v1/chat/completions` with `top_logprobs`). |
| `CLEF_MODEL_TAG` | `model` tag reported to InfluxDB telemetry (default `clef-flash`; HTTP response `model` stays `clef-flash`). |
| `CLEF_GENERATIVE_TOP_N` | `top_logprobs` requested in `generative` mode (default `20`). |
| `CLEF_GENERATIVE_ORDER_AVERAGE` | Set to `1` in `generative` mode to run forward and reversed option orders for `choice` and `score` and average probabilities (`noul` unaffected; default `0`). |
| `CLEF_GENERATIVE_MAX_OPTIONS` | Maximum `choice` options or `score` levels allowed in `generative` mode before returning `400` `too_many_options` (default `20`, max `26`; `decision` mode allows up to `255` choice options). |
| `CLEF_GENERATIVE_MIN_COVERAGE` | Minimum matched option probability sum in `top_logprobs` before returning `502` `unusable_model_output` (default `0.5`). |
| `CLEF_GENERATIVE_MAX_PARALLEL_CALLS` | Maximum concurrent upstream calls per `/v1/systemone` request in `generative` mode (default `4`). |
| `CLEF_GENERATIVE_MAX_UPSTREAM_CALLS` | Maximum concurrent upstream calls across the whole facade process in `generative` mode (default `8`). |
| `CLEF_GENERATIVE_MAX_QUESTIONS` | Maximum questions per `/v1/systemone` request in `generative` mode before returning `400` `too_many_questions` (default `32`). |
| `REQUEST_TIMEOUT_SECONDS` | Per-request upstream timeout in seconds (default `300`). |
| `MAX_CONCURRENT_INFERENCE` | Maximum concurrent upstream inference requests (default `64`). |
| `INFERENCE_QUEUE_TIMEOUT` | Maximum seconds to wait for an inference slot before returning `503` (default `10.0`). |
| `INFLUX_URL` | InfluxDB v2 write endpoint URL. Unset or blank disables telemetry. |
| `INFLUX_TOKEN` | InfluxDB write token. Ignored when `INFLUX_TOKEN_FILE` is set. |
| `INFLUX_TOKEN_FILE` | Path to a UTF-8 file containing the InfluxDB write token (leading/trailing whitespace stripped). Takes precedence over `INFLUX_TOKEN`. |
| `HOST_NAME` | `host` tag reported in InfluxDB telemetry. Defaults to the system/container hostname when unset or blank. |
| `METRICS_TOKEN` | Shared secret for `GET /metrics` via the `X-Clef-Metrics-Token` header. Ignored when `METRICS_TOKEN_FILE` is set. |
| `METRICS_TOKEN_FILE` | Path to a UTF-8 file containing the metrics token (whitespace stripped). Takes precedence over `METRICS_TOKEN`. |

## Backends (`decision` vs `generative`)

- `decision` (default): forwards `POST /v1/systemone` directly to `llama.cpp` running `clef-flash`, scoring all questions in a single forward pass.
- `generative`: translates each question in `POST /v1/systemone` into a concurrent `POST /v1/chat/completions` call (`max_tokens: 1`, `temperature: 0`, `logprobs: true`, `chat_template_kwargs: {enable_thinking: false}`) with a shared `images -> STATE` user prefix for prompt caching, returning the same `/v1/systemone` response fields.

Differences to note when running `generative` (for example Gemma 4 E4B):

- Probabilities are normalized from exact first-token `top_logprobs` matches against unambiguous labels (`A`–`T` for `choice`, `0`–`9` for `score`, `yes`/`no` for `noul`) and are not calibrated. If total matched probability coverage is below `CLEF_GENERATIVE_MIN_COVERAGE` (default `0.5`), the facade returns HTTP `502` (`unusable_model_output`) instead of falling back to a uniform distribution.
- `confidence` is `max(probabilities)` rather than a decision-head confidence score.
- Option order can affect answers (`CLEF_GENERATIVE_ORDER_AVERAGE=1` averages forward and reversed orders for `choice` and `score`, doubling upstream calls for those types).
- Each question makes its own upstream call (one `inference_semaphore` slot per `/v1/systemone` request, fan-out bounded by `CLEF_GENERATIVE_MAX_PARALLEL_CALLS=4` per request and `CLEF_GENERATIVE_MAX_UPSTREAM_CALLS=8` process-wide), so multi-question requests are slower and `usage.input_tokens` is the sum of `prompt_tokens` across calls.
- Option counts above `CLEF_GENERATIVE_MAX_OPTIONS` (default `20`, max `26`; `decision` mode allows up to `255` choice options) return `400` (`too_many_options`). Question counts above `CLEF_GENERATIVE_MAX_QUESTIONS` (default `32`) return `400` (`too_many_questions`).

## Observability and probes

- `GET /metrics` exposes Prometheus text format metrics (`clef_requests_total`, `clef_inflight_requests`, `clef_waiting_requests`, `clef_upstream_latency_seconds`, `clef_telemetry_errors_total`, and `clef_probe_requests_total`). It is hidden from `/openapi.json` and returns `404` unless a metrics token is configured and matched by `X-Clef-Metrics-Token`.
- Requests to `POST /v1/systemone` with header `X-Clef-Probe: 1` run inference normally, add `probe=true` to InfluxDB telemetry tags, and increment `clef_probe_requests_total` instead of `clef_requests_total`.

## Deployment

The image is built from this directory (`Dockerfile`, `builder` -> `runner`,
base pinned by digest, dependencies pinned by `constraints.txt`) and run by the
repository's `compose.yaml`; see `docs/DEPLOY.md`.

The container listens on 8000, published on host loopback only. The host nginx
enforces the API key and overwrites `X-Forwarded-For` with the real peer, so
uvicorn trusts forwarded headers from any hop. The public hostname redirects
HTTP to HTTPS; its ACME HTTP-01 token path is served from the mounted challenge
webroot during certificate issuance.

Browser CORS allows all origins for `GET`, `POST`, and `OPTIONS`; credentialed
browser requests and cookies are disabled.
