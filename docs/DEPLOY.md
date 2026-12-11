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
   `bartowski/Cloudflare_clef-flash-GGUF`), then check them:

   ```sh
   deploy/verify-models.sh <dir>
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

## Rollback

- Facade: set `CLEF_API_TAG` back to the previous tag and
  `docker compose up -d api`. Never rebuild over an existing tag.
- llama image: restore the previous digest in `compose.yaml`.
- nginx: `render.sh --install` keeps `clef-api.conf.bak-<timestamp>`; copy it
  back and `nginx -t && systemctl reload nginx`.
