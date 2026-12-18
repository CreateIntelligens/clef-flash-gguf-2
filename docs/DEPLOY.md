# Deploying Clef-Flash

Two containers from `compose.yaml` (project name `clef-flash`):

| Service | Container | Published on | Image |
| --- | --- | --- | --- |
| `llama` | `clef-flash-service` | `127.0.0.1:18080` | `ghcr.io/ggml-org/llama.cpp`, pinned by digest |
| `api` | `clef-flash-api` | `127.0.0.1:18100` | `local/clef-flash-api:<CLEF_API_TAG>`, built from `clef-flash-api/` |

The host nginx is the only public entry: it terminates TLS, enforces the API
key and proxies to `127.0.0.1:18100`. There is no nginx container and no
frontend.

## First-time setup

1. Models. Download with `python3 install.py --models-dir <dir>` (source
   `bartowski/Cloudflare_clef-flash-GGUF`), then check them against the
   per-model checksum list in `deploy/models/`:

   ```sh
   deploy/verify-models.sh <dir>              # defaults to clef-flash
   deploy/verify-models.sh <dir> gemma-4-e4b  # for Gemma 4 E4B
   ```

2. `.env`. Copy `.env.example` to `.env` next to `compose.yaml` and set
   `CLEF_MODEL_DIR`, `CLEF_HOST_NAME`, `INFLUX_URL` and `CLEF_SECRETS_DIR`.
   Keep the secrets directory outside the repository and outside any
   worktree:

   ```sh
   install -d -m 0700 ~/.config/clef-flash/secrets
   # write influx_token and metrics_token there, then:
   chmod 0644 ~/.config/clef-flash/secrets/*   # the container runs as uid 10001
   ```

3. GPU. The `llama` service requests the GPU through CDI
   (`nvidia.com/gpu=all`). Check `nvidia-ctk cdi list` lists it.

4. Build, then start. Build on its own first; do not stack builds.

   ```sh
   docker compose build api
   docker compose up -d
   ```

   The model load takes from tens of seconds (files in page cache) to about
   5 minutes (cold disk). The facade answers `503` until llama is ready.

## nginx vhost

`deploy/nginx/clef-api.conf.template` renders to
`/etc/nginx/conf.d/clef-api.conf`; `deploy/nginx/00-map-hash.conf` must be
installed too (the key strings exceed the default map bucket size, and the
directive has to load before any `map`).

The API key itself is never in the template. It lives in root-only files:

```text
/etc/nginx/clef-secrets/clef-api-key   the key
/etc/nginx/clef-secrets/bearer.map     "Bearer <key>" 1;
/etc/nginx/clef-secrets/header.map     "<key>" 1;
```

Render, compare, install:

```sh
export CLEF_TLS_CERT=<fullchain.pem> CLEF_TLS_KEY=<privkey.pem>
deploy/nginx/render.sh            # print
deploy/nginx/render.sh --check    # diff against the installed vhost
deploy/nginx/render.sh --install  # back up, install, nginx -t, reload
```

Hand callers the key without printing it, for example
`{ printf 'CLEF_API_KEY='; sudo cat /etc/nginx/clef-secrets/clef-api-key; } >> <their .env>`.

## After every deployment

- `ss -ltn` shows 18080 and 18100 on `127.0.0.1` only.
- `curl https://<host>/health` is 200; `POST /v1/systemone` without a key is
  401 and with the key is 200.
- Golden answers unchanged:

  ```sh
  bench/clef_bench.py golden record --target http://127.0.0.1:18080 \
    --payloads <payloads.jsonl> --limit 50 --output golden-new.json
  bench/clef_bench.py golden diff golden-before.json golden-new.json
  ```

- The watchdog reports `state=ok` (`deploy/watchdog/`).

## Changing llama parameters or the model

Set `CLEF_CTX_SIZE`, `CLEF_PARALLEL`, `CLEF_BATCH_SIZE`, `CLEF_UBATCH_SIZE`,
`CLEF_MODEL_FILE` or `CLEF_MMPROJ_FILE` in `.env`, then
`docker compose up -d llama`. Per-slot context is `CLEF_CTX_SIZE / CLEF_PARALLEL`;
keep it at or above the largest request you accept. Record a golden diff
before and after.

## Switching backends (clef-flash <-> Gemma 4 E4B)

`compose.yaml` defaults to `clef-flash` (`CLEF_BACKEND=decision`). To run Gemma 4 E4B (`CLEF_BACKEND=generative`) behind the same `/v1/systemone` client contract without changing callers, layer `compose.gemma.yaml`.

### Switch to Gemma 4 E4B

1. Verify the Gemma GGUF files (`unsloth/gemma-4-E4B-it-GGUF`, checksums in `deploy/models/gemma-4-e4b.sha256`):

   ```sh
   deploy/verify-models.sh /home/human/models/gemma-4-e4b-it-unsloth gemma-4-e4b
   ```

2. Update `.env` to enable `compose.gemma.yaml` and point at the Gemma weights (see `.env.example` Preset B):

   ```dotenv
   COMPOSE_FILE=compose.yaml:compose.gemma.yaml
   CLEF_MODEL_DIR=/home/human/models/gemma-4-e4b-it-unsloth
   CLEF_MODEL_FILE=gemma-4-E4B-it-Q4_K_M.gguf
   CLEF_MMPROJ_FILE=mmproj-F16.gguf
   CLEF_CTX_SIZE=16384
   CLEF_PARALLEL=2
   CLEF_MODEL_TAG=gemma-4-e4b
   CLEF_GENERATIVE_ORDER_AVERAGE=0
   ```

3. Confirm the watchdog uses `CLEF_LLAMA_PROBE=auto` (the default; it detects `/v1/systemone` 404 and switches to `chat` + `logprobs` automatically and persists the mode in `state.json`). If you previously pinned `CLEF_LLAMA_PROBE=systemone` in a systemd drop-in, change it to `auto` or `chat` and run `sudo systemctl daemon-reload`.

4. Build the facade image on a new `CLEF_API_TAG` if needed (`docker compose build api`), then apply:

   ```sh
   docker compose up -d
   ```

5. Verify `/health`, a keyed `POST /v1/systemone`, watchdog `state=ok`, and record golden / sweep benchmarks against the facade (`http://127.0.0.1:18100 --probe`) rather than `18080`.

### Rollback to clef-flash

1. Remove `COMPOSE_FILE` from `.env`, restore `CLEF_MODEL_DIR` and the clef-flash model settings (and clear `CLEF_MODEL_TAG` if overridden).
2. If you pinned `CLEF_LLAMA_PROBE=chat` in a watchdog systemd drop-in, switch it back to `auto` or `systemone` and run `sudo systemctl daemon-reload`.
3. Apply with `docker compose up -d` and verify `/health`, `/v1/systemone`, golden answers, and watchdog `state=ok`.

### Contract differences (`decision` vs `generative`)

The response `model` reports `CLEF_MODEL_TAG` (for example `"gemma-4-e4b"`); the request `model` field accepts any value and is ignored. Other response field sets remain identical (`choice` has `{type, choice, probabilities, confidence}`, `noul` has `{type, noul}`, `score` has `{type, score, legend, probabilities, confidence}`, `usage` has `{input_tokens, output_tokens: 0}`), but callers should be aware of behavioral differences:

- Uncalibrated token probabilities & 502 on unusable output: probabilities are derived by exact-matching first-token `top_logprobs` against unambiguous labels (`A`–`T` for `choice`, `0`–`9` for `score`, `yes`/`no` for `noul`) and normalizing, rather than from a calibrated decision head. If total matched probability coverage is below `CLEF_GENERATIVE_MIN_COVERAGE` (default `0.5`, e.g. empty logprobs or refusal), the facade returns HTTP `502` (`unusable_model_output`) instead of a uniform fallback.
- Confidence definition: `confidence` is `max(probabilities.values())` (highest option probability), not clef-flash's native decision-head confidence.
- Option order sensitivity: generative models can shift answers when option order changes. Setting `CLEF_GENERATIVE_ORDER_AVERAGE=1` averages forward and reversed option order for `choice` and `score` (`noul` is unaffected), at 2x the upstream calls for those question types.
- Per-question upstream calls, fan-out limits, and latency: `decision` evaluates all questions in one forward pass, whereas `generative` sends one `/v1/chat/completions` call per question concurrently (bounded by `CLEF_GENERATIVE_MAX_PARALLEL_CALLS`, default `4` per request, and `CLEF_GENERATIVE_MAX_UPSTREAM_CALLS`, default `8` process-wide; sharing the `images + STATE` prefix for prompt cache reuse). Multi-question requests are slower and `usage.input_tokens` is the sum of `prompt_tokens` across all calls.
- Option and question count limits: `CLEF_GENERATIVE_MAX_OPTIONS` defaults to `20` (max `26`, using single letters `A`–`Z`; `decision` mode allows up to `255` choice options), returning HTTP `400` (`too_many_options`) when exceeded. `CLEF_GENERATIVE_MAX_QUESTIONS` defaults to `32`, returning HTTP `400` (`too_many_questions`) when exceeded.

## Rollback

- Facade: set `CLEF_API_TAG` back to the previous tag and
  `docker compose up -d api`. Never rebuild over an existing tag.
- llama image: restore the previous digest in `compose.yaml`.
- nginx: `render.sh --install` keeps `clef-api.conf.bak-<timestamp>`; copy it
  back and `nginx -t && systemctl reload nginx`.
