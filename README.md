# Clef-Flash Decision API

This repository documents the primary production Decision API. The public API
is exposed through the external hostname `https://clef.create360.ai`.

The production containers run on a private host; clients use only the public
hostname.

## Public API

- Swagger: https://clef.create360.ai/docs
- ReDoc: https://clef.create360.ai/redoc
- OpenAPI: https://clef.create360.ai/openapi.json
- Health: https://clef.create360.ai/health
- Inference: POST https://clef.create360.ai/v1/systemone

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

- Model: `Cloudflare_clef-flash-Q4_K_M.gguf` with
  `mmproj-Cloudflare_clef-flash-f16.gguf`, from
  `bartowski/Cloudflare_clef-flash-GGUF`; checksums in `deploy/models.sha256`.
- Backend image: `ghcr.io/ggml-org/llama.cpp`, pinned by digest in
  `compose.yaml`.
- Facade image: built from `clef-flash-api/` (`local/clef-flash-api:<tag>`).
- Health watchdog: `deploy/watchdog/`. Load benchmark: `bench/`.
- Operations notes and measurements: `docs/OPTIMIZATION.md`.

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
