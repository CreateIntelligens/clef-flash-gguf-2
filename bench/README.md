# Clef-Flash Inference Benchmark Tool

Repeatable load-testing and golden-response comparison CLI for `POST /v1/systemone` (both direct `llama.cpp` server and the FastAPI facade).

Requires Python 3.12+ and `httpx` (no other third-party runtime dependencies).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install httpx==0.28.1 pytest
```

## Subcommands

### 1. `gen` — Generate unique payloads (JSONL)

Generates deterministic, unique `SystemOneRequest` JSONL payloads with varied business text (invoices, support tickets, orders, logistics), low prefix similarity (to avoid inflating throughput via prompt caching), 1–6 questions per payload covering `choice`, `noul`, and `score`, and sampled input-token targets shaped to match observed traffic (`p50≈327`, `p90≈566`, `p99≈918`, upper tail up to ~3,550).

```sh
.venv/bin/python bench/clef_bench.py gen \
  --count 1000 \
  --seed 42 \
  --token-scale 0.52 \
  --output bench-payloads.jsonl
```

About `--token-scale` (default `0.52`): each payload's sampled target token count is multiplied by `--token-scale` before converting to character length (`chars / 4`). The default `0.52` was calibrated empirically against the real `llama.cpp` Clef-Flash deployment (where unscaled `chars / 4` underestimated actual `usage.input_tokens` by roughly 2× due to prompt template and tokenizer overhead). When switching models, prompt templates, or tokenizers, re-calibrate `--token-scale` by running `golden record` and inspecting the reported `usage.input_tokens` (`actual_input_tokens_p50/p90/p99`) in the output.

### 2. `sweep` — Closed-loop concurrency sweep

Runs fixed-duration closed-loop load at each concurrency level (default `1,2,4,8,16`, `60s` per level) and reports throughput (`req/s`, `input tokens/s`), latency (`p50`/`p95`/`p99`), error rate, and actual `usage.input_tokens` percentiles.

```sh
.venv/bin/python bench/clef_bench.py sweep \
  --target http://127.0.0.1:18080 \
  --payloads bench-payloads.jsonl \
  --concurrency 1,2,4,8,16 \
  --duration 60 \
  --output results/sweep-baseline.json
```

When targeting the API facade instead of `llama.cpp` directly, pass `--probe` to include `X-Clef-Probe: 1` (or `--header "Name: Value"` for custom headers).

### 3. `open` — Open-loop Poisson or burst-profile load

Dispatches requests asynchronously on a fixed arrival schedule without blocking on prior responses (avoiding coordinated omission).

Constant Poisson arrival rate (`R` req/s for `T` seconds):

```sh
.venv/bin/python bench/clef_bench.py open \
  --target http://127.0.0.1:18080 \
  --payloads bench-payloads.jsonl \
  --rate 2.0 \
  --duration 120 \
  --output results/open-2rps.json
```

Empirical production burst profile (arrivals per second sampled from `p50=2`, `p90=6`, `p99=8`, `max=21`):

```sh
.venv/bin/python bench/clef_bench.py open \
  --target http://127.0.0.1:18080 \
  --payloads bench-payloads.jsonl \
  --burst-profile \
  --duration 120 \
  --output results/open-burst.json
```

### 4. `golden record` and `golden diff` — Output consistency verification

Record sequential responses for a fixed payload set (default first 50 payloads) against configuration A and configuration B, then compare choice selections, `noul` probabilities, `score` values, and per-option probability distributions:

```sh
.venv/bin/python bench/clef_bench.py golden record \
  --target http://127.0.0.1:18080 \
  --payloads bench-payloads.jsonl \
  --limit 50 \
  --output results/golden-a.json

.venv/bin/python bench/clef_bench.py golden record \
  --target http://127.0.0.1:18080 \
  --payloads bench-payloads.jsonl \
  --limit 50 \
  --output results/golden-b.json

.venv/bin/python bench/clef_bench.py golden diff \
  results/golden-a.json \
  results/golden-b.json \
  --threshold 0.05 \
  --output results/golden-diff.json
```

Fine-grained thresholds can be overridden independently with `--noul-threshold`, `--score-threshold`, and `--prob-threshold`. If `-o` / `--output` is omitted for `golden diff`, the diff JSON is written to `file_a`'s directory (not the current working directory). Exit code is `0` when all questions pass and `1` when any item exceeds threshold.

### Benchmarking the generative backend (Gemma)

When the facade runs with `CLEF_BACKEND=generative` (for example Gemma 4 E4B via `compose.gemma.yaml`), the underlying `llama.cpp` server does not expose `/v1/systemone`. Target the API facade on `http://127.0.0.1:18100` instead of `18080`, and pass `--probe` so requests send `X-Clef-Probe: 1` (tagging telemetry `probe=true` and separating counts into `clef_probe_requests_total`):

```sh
.venv/bin/python bench/clef_bench.py golden record \
  --target http://127.0.0.1:18100 \
  --probe \
  --payloads bench-payloads.jsonl \
  --limit 50 \
  --output results/golden-gemma.json

.venv/bin/python bench/clef_bench.py sweep \
  --target http://127.0.0.1:18100 \
  --probe \
  --payloads bench-payloads.jsonl \
  --concurrency 1,2,4,8 \
  --duration 60 \
  --output results/sweep-gemma.json
```

Re-calibrate `--token-scale` when generating payloads for a different model or tokenizer by checking `actual_input_tokens_p50/p90/p99` from `golden record`.

## Safety limits (always enabled)

All load-generating commands (`sweep`, `open`, `golden record`) enforce mandatory safety ceilings that can be tuned but cannot be disabled:

| Limit | Flag | Default | Behavior |
| --- | --- | --- | --- |
| Total wall-clock duration | `--max-duration` | `600` s | Stops run once total elapsed time reaches the cap (`> 0`). |
| Total request count | `--max-requests` | `20000` | Hard cap on requests dispatched across the run (`>= 1`). |
| Rolling error rate abort | `--max-error-rate` / `--abort-window` / `--abort-min-samples` | `0.20` / `30` s / `5` | Immediately aborts when rolling error rate exceeds threshold and marks `aborted: true` with reason in the report. |
| Rolling p95 latency abort | `--max-p95` / `--abort-window` | `10.0` s / `30` s | Immediately aborts when rolling p95 latency exceeds threshold. |
| GPU free VRAM guard | `--gpu-guard` / `--gpu-min-free-mib` / `--gpu-check-interval` | on / `1024` MiB / `2.0` s | Runs `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits` before start and every interval. Aborts immediately if any GPU drops below threshold, or if `nvidia-smi` is missing or fails. |
| Per-request HTTP timeout | `--request-timeout` | `30.0` s | Caps every single HTTP request (`> 0`). |
| Signal handling | `Ctrl+C` (`SIGINT` / `SIGTERM`) | always on | Cancels in-flight work cleanly, writes completed partial results to the output JSON, prints the summary table, and exits `130`. |

Exit codes for load commands: `0` completed normally, `2` stopped by a safety abort or invalid arguments, `130` interrupted by `SIGINT`/`SIGTERM`.

## Tests

All tests use mocked transports or an ephemeral local `127.0.0.1` asyncio server and mocked `nvidia-smi` — never touching real inference endpoints:

```sh
.venv/bin/python -m pytest -q bench
```
