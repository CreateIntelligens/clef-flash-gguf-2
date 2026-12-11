from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import random
import signal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from bench import clef_bench as cb


def _fake_systemone_response(
    payload: dict[str, Any],
    *,
    delta_noul: float = 0.0,
    delta_score: float = 0.0,
    delta_prob: float = 0.0,
    flip_choice: bool = False,
) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for qid, q in payload["questions"].items():
        qtype = q["type"]
        if qtype == "choice":
            opts = list(q["criteria"].keys())
            primary = opts[1] if (flip_choice and len(opts) > 1) else opts[0]
            probs: dict[str, float] = {}
            if len(opts) == 1:
                probs[opts[0]] = 1.0
            else:
                p0 = min(1.0, max(0.0, 0.80 - delta_prob))
                rest = (1.0 - p0) / (len(opts) - 1)
                for idx, opt in enumerate(opts):
                    probs[opt] = round(p0 if idx == 0 else rest, 6)
            answers[qid] = {
                "type": "choice",
                "choice": primary,
                "probabilities": probs,
                "confidence": 0.75,
            }
        elif qtype == "noul":
            answers[qid] = {
                "type": "noul",
                "noul": round(min(1.0, max(0.0, 0.40 + delta_noul)), 6),
            }
        elif qtype == "score":
            levels = q["criteria"]
            n = len(levels)
            probs = {str(i): round(1.0 / n, 6) for i in range(n)}
            if n >= 2 and delta_prob:
                probs["0"] = round(max(0.0, probs["0"] - delta_prob), 6)
                probs["1"] = round(min(1.0, probs["1"] + delta_prob), 6)
            answers[qid] = {
                "type": "score",
                "score": round(1.20 + delta_score, 6),
                "legend": {str(i): v for i, v in enumerate(levels)},
                "probabilities": probs,
                "confidence": 0.65,
            }
    return {
        "model": "clef-flash",
        "answers": answers,
        "usage": {
            "input_tokens": cb.estimate_payload_tokens(payload) + 12,
            "output_tokens": 0,
        },
    }


async def _healthy_gpu() -> list[tuple[int, int]]:
    return [(9000, 16384)]


class _FakeSubprocess:
    def __init__(self, returncode: int, stdout: bytes, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True


def test_gen_unique_reproducible_and_distribution() -> None:
    payloads_a = cb.generate_payloads(count=600, seed=42)
    payloads_b = cb.generate_payloads(count=600, seed=42)
    payloads_c = cb.generate_payloads(count=50, seed=99)

    assert payloads_a == payloads_b
    assert payloads_a[:50] != payloads_c

    hashes = [cb.payload_sha256(p) for p in payloads_a]
    assert len(set(hashes)) == 600

    est_tokens = [cb.estimate_payload_tokens(p) for p in payloads_a]
    p50 = cb.percentile(est_tokens, 50)
    p90 = cb.percentile(est_tokens, 90)
    p99 = cb.percentile(est_tokens, 99)
    # Default token_scale=0.52 scales target [327, 566, 918] down to chars/4 ~ [170, 294, 477].
    assert 135 <= p50 <= 215, f"unexpected scaled p50={p50}"
    assert 240 <= p90 <= 370, f"unexpected scaled p90={p90}"
    assert 370 <= p99 <= 600, f"unexpected scaled p99={p99}"
    assert max(est_tokens) <= 2100

    type_counts = {"choice": 0, "noul": 0, "score": 0}
    for p in payloads_a:
        assert p["model"] == "clef-flash"
        assert isinstance(p["state"], str) and len(p["state"]) >= 60
        qs = p["questions"]
        assert 1 <= len(qs) <= 6
        seen_in_payload = set()
        for q in qs.values():
            qtype = q["type"]
            type_counts[qtype] += 1
            seen_in_payload.add(qtype)
            if qtype == "choice":
                assert isinstance(q["criteria"], dict) and len(q["criteria"]) >= 1
            elif qtype == "score":
                assert isinstance(q["criteria"], list) and 2 <= len(q["criteria"]) <= 10
        if len(qs) >= 3:
            assert seen_in_payload == {"choice", "noul", "score"}

    assert all(count > 100 for count in type_counts.values())

    # Verify low prefix similarity on state strings
    lcp_ratios = []
    for i in range(len(payloads_a) - 1):
        sa, sb = payloads_a[i]["state"], payloads_a[i + 1]["state"]
        lim = min(len(sa), len(sb))
        k = 0
        while k < lim and sa[k] == sb[k]:
            k += 1
        lcp_ratios.append(k / max(len(sa), len(sb)))
    assert (sum(lcp_ratios) / len(lcp_ratios)) < 0.05


def test_gen_cli_roundtrip_jsonl(tmp_path: Path) -> None:
    out_file = tmp_path / "payloads.jsonl"
    rc = cb.main(["gen", "-n", "25", "--seed", "7", "-o", str(out_file)])
    assert rc == 0
    loaded = cb.load_payloads_jsonl(out_file)
    assert len(loaded) == 25
    assert len({cb.payload_sha256(p) for p in loaded}) == 25


def test_gen_token_scale_adjusts_length_and_validates(tmp_path: Path) -> None:
    unscaled = cb.generate_payloads(count=400, seed=42, token_scale=1.0)
    scaled = cb.generate_payloads(count=400, seed=42, token_scale=0.52)

    est_unscaled = [cb.estimate_payload_tokens(p) for p in unscaled]
    est_scaled = [cb.estimate_payload_tokens(p) for p in scaled]

    p50_u = cb.percentile(est_unscaled, 50)
    p90_u = cb.percentile(est_unscaled, 90)
    p99_u = cb.percentile(est_unscaled, 99)
    assert 270 <= p50_u <= 390
    assert 480 <= p90_u <= 670
    assert 750 <= p99_u <= 1150

    p50_s = cb.percentile(est_scaled, 50)
    p90_s = cb.percentile(est_scaled, 90)
    ratio = p50_s / p50_u
    assert 0.45 <= ratio <= 0.60, f"unexpected scale ratio={ratio}"
    assert p90_s < p90_u * 0.65

    out_custom = tmp_path / "scaled.jsonl"
    assert cb.main(["gen", "-n", "20", "--seed", "42", "--token-scale", "0.4", "-o", str(out_custom)]) == 0
    custom_est = [cb.estimate_payload_tokens(p) for p in cb.load_payloads_jsonl(out_custom)]
    assert cb.percentile(custom_est, 50) < p50_s

    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cb.generate_payloads(count=5, seed=1, token_scale=bad)
    assert cb.main(["gen", "-n", "5", "--token-scale", "0", "-o", str(tmp_path / "bad.jsonl")]) == 2


def test_golden_diff_default_output_uses_file_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    work_dir = tmp_path / "other_cwd"
    dir_a.mkdir()
    dir_b.mkdir()
    work_dir.mkdir()

    rec = {
        "mode": "golden_record",
        "target": "http://mock.invalid",
        "records": [
            {
                "index": 0,
                "payload_sha256": "hash-0",
                "ok": True,
                "status_code": 200,
                "error": None,
                "response": {
                    "model": "clef-flash",
                    "answers": {"urgent": {"type": "noul", "noul": 0.4}},
                    "usage": {"input_tokens": 320, "output_tokens": 0},
                },
            }
        ],
    }
    file_a = dir_a / "golden-a.json"
    file_b = dir_b / "golden-b.json"
    file_a.write_text(json.dumps(rec), encoding="utf-8")
    file_b.write_text(json.dumps(rec), encoding="utf-8")

    monkeypatch.chdir(work_dir)
    rc = cb.main(["golden", "diff", str(file_a), str(file_b)])
    assert rc == 0

    assert list(work_dir.glob("golden-diff-*.json")) == []
    assert list(dir_b.glob("golden-diff-*.json")) == []
    created = list(dir_a.glob("golden-diff-*.json"))
    assert len(created) == 1
    diff_data = json.loads(created[0].read_text(encoding="utf-8"))
    assert diff_data["summary"]["passed"] is True


def test_burst_profile_distribution() -> None:
    rng = random.Random(123)
    samples = [cb.sample_burst_count(rng) for _ in range(10_000)]
    assert cb.percentile(samples, 50) == 2.0
    assert cb.percentile(samples, 90) == 6.0
    assert cb.percentile(samples, 99) == 8.0
    assert max(samples) == 21


def test_summarize_stage_math() -> None:
    records = [
        cb.RequestRecord(1, "c=2", 0, 0.0, 0.10, 200, True, 300, 290),
        cb.RequestRecord(2, "c=2", 1, 0.1, 0.20, 200, True, 500, 490),
        cb.RequestRecord(3, "c=2", 2, 0.2, 0.30, 200, True, 700, 690),
        cb.RequestRecord(4, "c=2", 3, 0.3, 0.40, 500, False, 0, 350, error="HTTP_500"),
    ]
    st = cb.summarize_stage("c=2", records, elapsed_s=2.0)
    assert st["total_requests"] == 4
    assert st["ok_requests"] == 3
    assert st["error_requests"] == 1
    assert st["error_rate"] == pytest.approx(0.25)
    assert st["req_per_s"] == pytest.approx(2.0)
    assert st["ok_req_per_s"] == pytest.approx(1.5)
    assert st["total_input_tokens"] == 1500
    assert st["input_tokens_per_s"] == pytest.approx(750.0)
    assert st["latency_p50_s"] == pytest.approx(0.25)
    assert st["latency_p95_s"] == pytest.approx(0.385)
    assert st["latency_p99_s"] == pytest.approx(0.397)
    assert st["actual_input_tokens_p50"] == pytest.approx(500.0)


def test_sweep_closed_loop_with_mock_transport() -> None:
    payloads = cb.generate_payloads(count=30, seed=11)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/systemone"
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.005)
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(max_duration_s=10.0, max_requests=500, gpu_check_interval_s=0.5)
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[1, 2],
            duration_per_level_s=0.12,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is False
    assert len(report["stages"]) == 2
    assert report["stages"][0]["concurrency"] == 1
    assert report["stages"][1]["concurrency"] == 2
    for st in report["stages"]:
        assert st["total_requests"] >= 1
        assert st["error_rate"] == 0.0
        assert st["req_per_s"] > 0
        assert st["input_tokens_per_s"] > 0
        assert st["actual_input_tokens_p50"] > 0

    table = cb.format_load_summary_table(report)
    assert "c=1" in table and "c=2" in table and "STATUS: COMPLETED" in table
    # Ensure report is strictly JSON-serializable (no NaN/Inf)
    json.dumps(report, allow_nan=False)


def test_sweep_against_local_asyncio_http_server() -> None:
    payloads = cb.generate_payloads(count=15, seed=19)
    seen_probe_headers: list[str] = []

    async def scenario() -> dict[str, Any]:
        async def handle_client(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                while True:
                    head = await reader.readuntil(b"\r\n\r\n")
                    lines = head.decode("latin-1").split("\r\n")
                    content_length = 0
                    probe_val = ""
                    for line in lines[1:]:
                        if ":" in line:
                            k, v = line.split(":", 1)
                            kl = k.strip().lower()
                            if kl == "content-length":
                                content_length = int(v.strip())
                            elif kl == "x-clef-probe":
                                probe_val = v.strip()
                    seen_probe_headers.append(probe_val)
                    body_bytes = await reader.readexactly(content_length) if content_length else b"{}"
                    req_obj = json.loads(body_bytes.decode("utf-8"))
                    resp_bytes = json.dumps(_fake_systemone_response(req_obj)).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(resp_bytes)}\r\n".encode("ascii")
                        + b"Connection: close\r\n\r\n"
                        + resp_bytes
                    )
                    await writer.drain()
                    break
            except (asyncio.IncompleteReadError, ConnectionResetError):
                pass
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            cfg = cb.SafetyConfig(max_duration_s=10.0, max_requests=200)
            return await cb.run_sweep(
                target=f"http://127.0.0.1:{port}",
                payloads=payloads,
                concurrencies=[2],
                duration_per_level_s=0.15,
                safety_config=cfg,
                headers={"X-Clef-Probe": "1"},
                gpu_checker=_healthy_gpu,
            )

    report = asyncio.run(scenario())
    assert report["aborted"] is False
    assert report["stages"][0]["ok_requests"] >= 2
    assert seen_probe_headers and all(h == "1" for h in seen_probe_headers)


def test_open_loop_does_not_block_on_slow_responses() -> None:
    payloads = cb.generate_payloads(count=50, seed=3)

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.15)
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(slow_handler)
    cfg = cb.SafetyConfig(max_duration_s=10.0, max_requests=500, max_p95_s=5.0)
    report = asyncio.run(
        cb.run_open(
            target="http://mock.invalid",
            payloads=payloads,
            duration_s=0.25,
            rate_rps=40.0,
            seed=42,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is False
    st = report["stages"][0]
    assert st["ok_requests"] >= 4
    # Must launch multiple requests concurrently without waiting for the 0.15s responses.
    assert st["max_inflight_observed"] >= 3


def test_open_loop_burst_profile_mode() -> None:
    payloads = cb.generate_payloads(count=40, seed=5)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(max_duration_s=10.0, max_requests=200)
    report = asyncio.run(
        cb.run_open(
            target="http://mock.invalid",
            payloads=payloads,
            duration_s=0.35,
            burst_profile=True,
            seed=42,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is False
    assert report["stages"][0]["stage"] == "burst_profile"
    assert report["config"]["burst_profile"] is True
    assert "burst_profile" in cb.format_load_summary_table(report)


def test_safety_limits_cannot_be_disabled() -> None:
    invalid_kwargs = [
        {"max_duration_s": 0},
        {"max_duration_s": -1},
        {"max_requests": 0},
        {"max_error_rate": 0.0},
        {"max_error_rate": 1.5},
        {"max_p95_s": 0.0},
        {"gpu_min_free_mib": 0},
        {"gpu_check_interval_s": 0.0},
        {"request_timeout_s": 0.0},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            cb.SafetyConfig(**kwargs).validate()

    parser = cb.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["sweep", "--no-gpu-guard"])


def test_abort_on_high_error_rate() -> None:
    payloads = cb.generate_payloads(count=20, seed=1)

    async def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "backend failure"})

    transport = httpx.MockTransport(failing_handler)
    cfg = cb.SafetyConfig(
        max_duration_s=10.0,
        max_requests=1000,
        max_error_rate=0.20,
        abort_min_samples=5,
        abort_window_s=30.0,
    )
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[1],
            duration_per_level_s=5.0,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is True
    assert report["abort_reason"] is not None
    assert "error_rate_exceeded" in report["abort_reason"]
    assert report["total_elapsed_s"] < 2.0
    assert len(report["requests"]) >= 5


def test_abort_on_high_p95_latency() -> None:
    payloads = cb.generate_payloads(count=10, seed=2)

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.08)
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(slow_handler)
    cfg = cb.SafetyConfig(
        max_duration_s=10.0,
        max_requests=500,
        max_p95_s=0.03,
        abort_window_s=30.0,
    )
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[1],
            duration_per_level_s=5.0,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is True
    assert report["abort_reason"] is not None
    assert "p95_latency_exceeded" in report["abort_reason"]
    assert report["total_elapsed_s"] < 2.0


def test_max_requests_cap_enforced_without_cancelling_reserved() -> None:
    payloads = cb.generate_payloads(count=20, seed=4)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(max_duration_s=10.0, max_requests=6)
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[2],
            duration_per_level_s=5.0,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is True
    assert "max_requests_reached" in (report["abort_reason"] or "")
    assert len(report["requests"]) == 6
    assert all(r["ok"] for r in report["requests"])


def test_max_duration_cap_enforced() -> None:
    payloads = cb.generate_payloads(count=20, seed=8)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.05)
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(max_duration_s=0.22, max_requests=5000, max_p95_s=5.0)
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[1],
            duration_per_level_s=5.0,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is True
    assert "max_duration_reached" in (report["abort_reason"] or "")
    assert report["total_elapsed_s"] < 1.5


def test_gpu_guard_aborts_before_load_when_vram_low() -> None:
    payloads = cb.generate_payloads(count=10, seed=6)
    http_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={})

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeSubprocess:
        assert args[0] == "nvidia-smi"
        return _FakeSubprocess(0, b"15600, 16384\n")

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(gpu_min_free_mib=1024)
    stderr_buf = io.StringIO()
    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec), contextlib.redirect_stderr(stderr_buf):
        report = asyncio.run(
            cb.run_sweep(
                target="http://mock.invalid",
                payloads=payloads,
                concurrencies=[1],
                duration_per_level_s=1.0,
                safety_config=cfg,
                transport=transport,
            )
        )
    assert http_calls == 0
    assert report["aborted"] is True
    assert "gpu_guard" in (report["abort_reason"] or "")
    assert "784 MiB" in (report["abort_reason"] or "")
    assert "SAFETY ABORT" in stderr_buf.getvalue()


def test_gpu_guard_aborts_when_nvidia_smi_missing_or_fails() -> None:
    payloads = cb.generate_payloads(count=5, seed=9)
    http_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(gpu_min_free_mib=1024)

    # Case 1: nvidia-smi binary does not exist
    stderr_missing = io.StringIO()
    with (
        patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError("no nvidia-smi")),
        contextlib.redirect_stderr(stderr_missing),
    ):
        report_missing = asyncio.run(
            cb.run_sweep(
                target="http://mock.invalid",
                payloads=payloads,
                concurrencies=[1],
                duration_per_level_s=1.0,
                safety_config=cfg,
                transport=transport,
            )
        )
    assert http_calls == 0
    assert report_missing["aborted"] is True
    assert "nvidia-smi not found" in (report_missing["abort_reason"] or "")
    assert "nvidia-smi not found" in stderr_missing.getvalue()

    # Case 2: nvidia-smi exits with non-zero code
    async def fail_exec(*args: Any, **kwargs: Any) -> _FakeSubprocess:
        return _FakeSubprocess(1, b"", b"NVIDIA-SMI has failed")

    stderr_fail = io.StringIO()
    with patch("asyncio.create_subprocess_exec", side_effect=fail_exec), contextlib.redirect_stderr(stderr_fail):
        report_fail = asyncio.run(
            cb.run_sweep(
                target="http://mock.invalid",
                payloads=payloads,
                concurrencies=[1],
                duration_per_level_s=1.0,
                safety_config=cfg,
                transport=transport,
            )
        )
    assert http_calls == 0
    assert report_fail["aborted"] is True
    assert "nvidia-smi failed" in (report_fail["abort_reason"] or "")


def test_gpu_guard_aborts_mid_run_when_vram_drops() -> None:
    payloads = cb.generate_payloads(count=20, seed=10)
    readings = iter([(9000, 16384), (15800, 16384)])

    async def flaky_gpu() -> list[tuple[int, int]]:
        try:
            return [next(readings)]
        except StopIteration:
            return [(15800, 16384)]

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=_fake_systemone_response(body))

    transport = httpx.MockTransport(handler)
    cfg = cb.SafetyConfig(
        max_duration_s=10.0,
        gpu_min_free_mib=1024,
        gpu_check_interval_s=0.05,
    )
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[1],
            duration_per_level_s=5.0,
            safety_config=cfg,
            transport=transport,
            gpu_checker=flaky_gpu,
        )
    )
    assert report["aborted"] is True
    assert "gpu_guard" in (report["abort_reason"] or "")
    assert "584 MiB" in (report["abort_reason"] or "")
    assert len(report["requests"]) >= 1
    assert report["gpu_guard"]["checks"] >= 2


def test_golden_record_and_diff_pass_within_threshold() -> None:
    payloads = cb.generate_payloads(count=6, seed=21)

    async def handler_a(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_fake_systemone_response(body))

    async def handler_b(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=_fake_systemone_response(body, delta_noul=0.01, delta_score=0.02, delta_prob=0.02),
        )

    cfg = cb.SafetyConfig(max_duration_s=10.0)
    rec_a = asyncio.run(
        cb.run_golden_record(
            target="http://a.invalid",
            payloads=payloads,
            limit=5,
            safety_config=cfg,
            transport=httpx.MockTransport(handler_a),
            gpu_checker=_healthy_gpu,
        )
    )
    rec_b = asyncio.run(
        cb.run_golden_record(
            target="http://b.invalid",
            payloads=payloads,
            limit=5,
            safety_config=cfg,
            transport=httpx.MockTransport(handler_b),
            gpu_checker=_healthy_gpu,
        )
    )
    assert rec_a["aborted"] is False and len(rec_a["records"]) == 5
    assert rec_b["aborted"] is False and len(rec_b["records"]) == 5

    diff = cb.diff_golden_records(rec_a, rec_b, noul_threshold=0.05, score_threshold=0.05, prob_threshold=0.05)
    assert diff["summary"]["passed"] is True
    assert diff["summary"]["exceeded_count"] == 0
    assert diff["summary"]["choice_match_rate"] == 1.0
    assert diff["summary"]["noul_max_diff"] == pytest.approx(0.01)
    assert diff["summary"]["score_max_diff"] == pytest.approx(0.02)
    assert diff["summary"]["prob_max_diff"] == pytest.approx(0.02)
    assert "STATUS: PASS" in cb.format_golden_diff_summary(diff)


def test_golden_diff_detects_choice_noul_score_and_prob_exceedances(tmp_path: Path) -> None:
    def mk_record(target: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        return {"mode": "golden_record", "target": target, "records": entries}

    def mk_entry(idx: int, answers: dict[str, Any]) -> dict[str, Any]:
        return {
            "index": idx,
            "payload_sha256": f"hash-{idx}",
            "ok": True,
            "status_code": 200,
            "error": None,
            "response": {"model": "clef-flash", "answers": answers, "usage": {"input_tokens": 300, "output_tokens": 0}},
        }

    rec_a = mk_record(
        "http://a.invalid",
        [
            mk_entry(0, {"route": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.90, "support": 0.10}}}),
            mk_entry(1, {"urgent": {"type": "noul", "noul": 0.30}}),
            mk_entry(2, {"level": {"type": "score", "score": 1.00, "probabilities": {"0": 0.20, "1": 0.80}}}),
            mk_entry(3, {"route": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.85, "support": 0.15}}}),
            mk_entry(4, {"urgent": {"type": "noul", "noul": 0.50}}),
        ],
    )
    rec_b = mk_record(
        "http://b.invalid",
        [
            # 0: choice flips + prob diff 0.40
            mk_entry(0, {"route": {"type": "choice", "choice": "support", "probabilities": {"billing": 0.50, "support": 0.50}}}),
            # 1: noul diff 0.09 > 0.05
            mk_entry(1, {"urgent": {"type": "noul", "noul": 0.39}}),
            # 2: score diff 0.12 > 0.05 (probs within threshold)
            mk_entry(2, {"level": {"type": "score", "score": 1.12, "probabilities": {"0": 0.22, "1": 0.78}}}),
            # 3: choice matches, but prob diff 0.08 > 0.05
            mk_entry(3, {"route": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.77, "support": 0.23}}}),
            # 4: within threshold (0.02 <= 0.05)
            mk_entry(4, {"urgent": {"type": "noul", "noul": 0.52}}),
        ],
    )

    diff = cb.diff_golden_records(rec_a, rec_b, noul_threshold=0.05, score_threshold=0.05, prob_threshold=0.05)
    s = diff["summary"]
    assert s["passed"] is False
    assert s["payloads_compared"] == 5
    assert s["questions_compared"] == 5
    assert s["choice_total"] == 2
    assert s["choice_mismatches"] == 1
    assert s["choice_match_rate"] == pytest.approx(0.5)
    assert s["noul_max_diff"] == pytest.approx(0.09)
    assert s["score_max_diff"] == pytest.approx(0.12)
    assert s["prob_max_diff"] == pytest.approx(0.40)
    assert s["exceeded_count"] == 4
    exceeded_ids = [(e["payload_index"], e["question_id"]) for e in diff["exceeded"]]
    assert exceeded_ids == [(0, "route"), (1, "urgent"), (2, "level"), (3, "route")]

    # Test CLI golden diff exit code (1 when exceeded, 0 when relaxed threshold only fails choice -> 1)
    file_a = tmp_path / "a.json"
    file_b = tmp_path / "b.json"
    out_diff = tmp_path / "diff.json"
    file_a.write_text(json.dumps(rec_a), encoding="utf-8")
    file_b.write_text(json.dumps(rec_b), encoding="utf-8")
    rc = cb.main(["golden", "diff", str(file_a), str(file_b), "--threshold", "0.05", "-o", str(out_diff)])
    assert rc == 1
    written = json.loads(out_diff.read_text(encoding="utf-8"))
    assert written["summary"]["exceeded_count"] == 4

    # Identical records pass with exit code 0
    out_same = tmp_path / "diff-same.json"
    rc_same = cb.main(["golden", "diff", str(file_a), str(file_a), "-o", str(out_same)])
    assert rc_same == 0
    assert json.loads(out_same.read_text(encoding="utf-8"))["summary"]["passed"] is True


def test_request_timeout_recorded_as_error_and_triggers_abort() -> None:
    payloads = cb.generate_payloads(count=10, seed=31)

    async def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream timed out")

    transport = httpx.MockTransport(timeout_handler)
    cfg = cb.SafetyConfig(
        max_duration_s=10.0,
        max_requests=100,
        max_error_rate=0.20,
        abort_min_samples=3,
        request_timeout_s=0.5,
    )
    report = asyncio.run(
        cb.run_sweep(
            target="http://mock.invalid",
            payloads=payloads,
            concurrencies=[1],
            duration_per_level_s=5.0,
            safety_config=cfg,
            transport=transport,
            gpu_checker=_healthy_gpu,
        )
    )
    assert report["aborted"] is True
    assert "error_rate_exceeded" in (report["abort_reason"] or "")
    assert len(report["requests"]) >= 3
    assert all(r["error"] == "ReadTimeout" and not r["ok"] for r in report["requests"])


def test_sigint_graceful_shutdown_writes_partial_results(tmp_path: Path) -> None:
    payloads_file = tmp_path / "p.jsonl"
    out_file = tmp_path / "partial.json"
    cb.write_payloads_jsonl(payloads_file, cb.generate_payloads(count=20, seed=13))

    count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        body = json.loads(request.content.decode("utf-8"))
        if count == 3:
            # Schedule SIGINT while the 3rd request completes
            os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=_fake_systemone_response(body))

    real_make_client = cb._make_http_client

    def mock_client(target: str, timeout_s: float, max_conn: int, transport: Any = None) -> httpx.AsyncClient:
        return real_make_client(target, timeout_s, max_conn, transport=httpx.MockTransport(handler))

    with (
        patch.object(cb, "_make_http_client", side_effect=mock_client),
        patch.object(cb, "query_gpu_memory", side_effect=_healthy_gpu),
    ):
        rc = cb.main(
            [
                "sweep",
                "--target",
                "http://mock.invalid",
                "--payloads",
                str(payloads_file),
                "--concurrency",
                "1",
                "--duration",
                "10",
                "--output",
                str(out_file),
            ]
        )

    assert rc == 130
    assert out_file.exists()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["interrupted"] is True
    assert written["aborted"] is True
    assert written["abort_reason"] == "interrupted_by_user"
    assert len(written["requests"]) >= 2
