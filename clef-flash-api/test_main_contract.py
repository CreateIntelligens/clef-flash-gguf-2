import asyncio
import contextlib
import io
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

import main as api


STRUCTURED = {
    "model": "clef-flash",
    "state": {"invoice": {"status": "paid", "total": 1250}},
    "questions": {
        "status": {
            "type": "choice",
            "instructions": {"question": "Payment status?"},
            "criteria": {"paid": {"description": "Paid"}, "unpaid": None},
        },
        "large": {"type": "noul", "instructions": ["Total above 1000?"]},
        "amount": {
            "type": "score",
            "instructions": {"question": "Amount level?"},
            "criteria": ["Low", {"description": "Medium"}, ["High"]],
        },
    },
}

RESULT = {
    "model": "backend-model",
    "answers": {
        "status": {"type": "choice", "choice": "paid", "probabilities": {"paid": 0.9, "unpaid": 0.1}, "confidence": 0.8},
        "large": {"type": "noul", "noul": 0.9},
        "amount": {
            "type": "score",
            "score": 1.7,
            "legend": {"0": "Low", "1": {"description": "Medium"}, "2": ["High"]},
            "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8},
            "confidence": 0.7,
        },
    },
    "usage": {"input_tokens": 100, "output_tokens": 0},
}


class MainContractTests(unittest.TestCase):
    def test_health_uses_isolated_health_client(self):
        with TestClient(api.app) as client:
            health_get = AsyncMock(return_value=httpx.Response(200, json={"status": "ok"}))
            infer_get = AsyncMock()
            with patch.object(api.app.state.health_http, "get", health_get), patch.object(api.app.state.http, "get", infer_get):
                resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})
        health_get.assert_awaited_once()
        infer_get.assert_not_called()

    def test_systemone_success_and_async_telemetry(self):
        with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry:
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                with patch.object(api.app.state.http, "post", post_mock):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["model"], "clef-flash")
        telemetry.assert_awaited_once()
        self.assertIsNotNone(telemetry.call_args.kwargs["telemetry_client"])
        self.assertEqual(telemetry.call_args.kwargs["status_code"], 200)

    def test_physical_batch_overflow_maps_500_to_400(self):
        err_payload = {
            "error": {
                "message": "input (4570 tokens) is too large to process. increase the physical batch size (current batch size: 4096)"
            }
        }
        with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry:
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=httpx.Response(500, json=err_payload))
                with patch.object(api.app.state.http, "post", post_mock):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
        self.assertEqual(resp.status_code, 400, resp.text)
        telemetry.assert_awaited_once()
        self.assertEqual(telemetry.call_args.kwargs["status_code"], 400)
        self.assertEqual(telemetry.call_args.kwargs["error_type"], "BatchSizeExceeded")

    def test_queue_full_returns_503_with_retry_after(self):
        with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry, patch.object(api, "INFERENCE_QUEUE_TIMEOUT", 0.01):
            with TestClient(api.app) as client:
                api.app.state.inference_semaphore = asyncio.Semaphore(0)
                post_mock = AsyncMock()
                with patch.object(api.app.state.http, "post", post_mock):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
        self.assertEqual(resp.status_code, 503, resp.text)
        self.assertEqual(resp.headers.get("retry-after"), "2")
        post_mock.assert_not_called()
        telemetry.assert_awaited_once()
        self.assertEqual(telemetry.call_args.kwargs["error_type"], "InferenceQueueFull")

    def test_influx_tag_escaping(self):
        self.assertEqual(api._escape_influx_tag("host=a, b\\c"), "host_a__b_c")

    def test_lone_surrogate_returns_400_and_records_telemetry(self):
        raw_body = (
            '{"model":"clef-flash","state":"prefix \\ud83d suffix",'
            '"questions":{"large":{"type":"noul","instructions":"ok?"}}}'
        ).encode("utf-8")
        with patch.dict(os.environ, {"METRICS_TOKEN": "test-metrics-secret"}, clear=False):
            with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry:
                with TestClient(api.app) as client:
                    post_mock = AsyncMock()
                    with patch.object(api.app.state.http, "post", post_mock):
                        resp = client.post(
                            "/v1/systemone",
                            content=raw_body,
                            headers={"Content-Type": "application/json"},
                        )
                    metrics_resp = client.get(
                        "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                    )
        self.assertEqual(resp.status_code, 400, resp.text)
        body = resp.json()
        self.assertEqual(body["detail"]["code"], "invalid_request_encoding")
        self.assertTrue(body["detail"]["message"])
        post_mock.assert_not_called()
        telemetry.assert_awaited_once()
        self.assertEqual(telemetry.call_args.kwargs["status_code"], 400)
        self.assertEqual(telemetry.call_args.kwargs["error_type"], "InvalidRequestEncoding")
        self.assertIn('clef_requests_total{route="/v1/systemone",status="400"} 1', metrics_resp.text)

    def test_lone_surrogate_in_nested_key_or_extra_field_returns_400(self):
        cases = [
            '{"model":"clef-flash","state":{"bad\\udc00key":"v"},"questions":{"q":{"type":"noul"}}}',
            '{"model":"clef-flash","state":"ok","questions":{"q":{"type":"noul","instructions":["a","\\ud83d"]}}}',
            '{"model":"clef-flash","state":"ok","questions":{"q":{"type":"noul"}},"extra":"\\ud83d"}',
        ]
        for raw_json in cases:
            with self.subTest(raw_json=raw_json):
                with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry:
                    with TestClient(api.app) as client:
                        post_mock = AsyncMock()
                        with patch.object(api.app.state.http, "post", post_mock):
                            resp = client.post(
                                "/v1/systemone",
                                content=raw_json.encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                            )
                self.assertEqual(resp.status_code, 400, resp.text)
                self.assertEqual(resp.json()["detail"]["code"], "invalid_request_encoding")
                post_mock.assert_not_called()
                telemetry.assert_awaited_once()
                self.assertEqual(telemetry.call_args.kwargs["error_type"], "InvalidRequestEncoding")

    def test_unexpected_exception_in_systemone_returns_500_with_telemetry(self):
        with patch.dict(os.environ, {"METRICS_TOKEN": "test-metrics-secret"}, clear=False):
            with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry:
                with TestClient(api.app) as client:
                    post_mock = AsyncMock(side_effect=RuntimeError("unexpected boom"))
                    stderr_buf = io.StringIO()
                    with patch.object(api.app.state.http, "post", post_mock), contextlib.redirect_stderr(stderr_buf):
                        resp = client.post("/v1/systemone", json=STRUCTURED)
                    metrics_resp = client.get(
                        "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                    )
        self.assertEqual(resp.status_code, 500, resp.text)
        self.assertEqual(resp.json()["detail"]["code"], "internal_error")
        telemetry.assert_awaited_once()
        self.assertEqual(telemetry.call_args.kwargs["status_code"], 500)
        self.assertEqual(telemetry.call_args.kwargs["error_type"], "RuntimeError")
        self.assertIn('clef_requests_total{route="/v1/systemone",status="500"} 1', metrics_resp.text)
        self.assertIn("clef_inflight_requests 0", metrics_resp.text)
        self.assertIn("clef_waiting_requests 0", metrics_resp.text)
        self.assertIn("RuntimeError('unexpected boom')", stderr_buf.getvalue())

    def test_unexpected_exception_after_upstream_records_500_once(self):
        bad_upstream = httpx.Response(200, content=b'{"answers":{},"usage":{"input_tokens":NaN}}')
        with patch.object(api, "record_telemetry", new_callable=AsyncMock) as telemetry:
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=bad_upstream)
                stderr_buf = io.StringIO()
                with patch.object(api.app.state.http, "post", post_mock), contextlib.redirect_stderr(stderr_buf):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
        self.assertEqual(resp.status_code, 500, resp.text)
        telemetry.assert_awaited_once()
        self.assertEqual(telemetry.call_args.kwargs["status_code"], 500)
        self.assertEqual(telemetry.call_args.kwargs["error_type"], "ValueError")

    def test_telemetry_error_logs_exception_class_and_repr_and_counts_metric(self):
        env = {
            "INFLUX_URL": "http://influx.invalid/api/v2/write",
            "INFLUX_TOKEN": "mock-influx-token",
            "HOST_NAME": "mock-host",
            "METRICS_TOKEN": "test-metrics-secret",
        }
        with patch.dict(os.environ, env, clear=False):
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                tel_mock = AsyncMock(side_effect=httpx.ReadTimeout(""))
                stderr_buf = io.StringIO()
                with (
                    patch.object(api.app.state.http, "post", post_mock),
                    patch.object(api.app.state.telemetry_http, "post", tel_mock),
                    contextlib.redirect_stderr(stderr_buf),
                ):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
                metrics_resp = client.get(
                    "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                )
        self.assertEqual(resp.status_code, 200)
        tel_mock.assert_awaited_once()
        err_log = stderr_buf.getvalue()
        self.assertIn("Telemetry error: ReadTimeout('')", err_log)
        self.assertIn('clef_telemetry_errors_total{type="ReadTimeout"} 1', metrics_resp.text)

    def test_telemetry_http_error_response_logs_and_counts_metric(self):
        env = {
            "INFLUX_URL": "http://influx.invalid/api/v2/write",
            "INFLUX_TOKEN": "mock-influx-token",
            "METRICS_TOKEN": "test-metrics-secret",
        }
        with patch.dict(os.environ, env, clear=False):
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                tel_mock = AsyncMock(return_value=httpx.Response(503, text="unavailable"))
                stderr_buf = io.StringIO()
                with (
                    patch.object(api.app.state.http, "post", post_mock),
                    patch.object(api.app.state.telemetry_http, "post", tel_mock),
                    contextlib.redirect_stderr(stderr_buf),
                ):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
                metrics_resp = client.get(
                    "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Telemetry error: HTTP 503", stderr_buf.getvalue())
        self.assertIn('clef_telemetry_errors_total{type="HTTP_503"} 1', metrics_resp.text)

    def test_influx_url_unset_or_blank_disables_telemetry(self):
        for blank_url in ("", "   "):
            with self.subTest(influx_url=blank_url):
                env = {
                    "INFLUX_URL": blank_url,
                    "INFLUX_TOKEN": "mock-influx-token",
                    "INFLUX_TOKEN_FILE": "",
                }
                with patch.dict(os.environ, env, clear=False):
                    with TestClient(api.app) as client:
                        post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                        tel_mock = AsyncMock(return_value=httpx.Response(204))
                        with (
                            patch.object(api.app.state.http, "post", post_mock),
                            patch.object(api.app.state.telemetry_http, "post", tel_mock),
                        ):
                            resp = client.post("/v1/systemone", json=STRUCTURED)
                self.assertEqual(resp.status_code, 200)
                tel_mock.assert_not_called()

    def test_influx_token_file_takes_precedence_and_strips_whitespace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            token_path = Path(tmpdir) / "influx.token"
            token_path.write_text("  token-from-file \n\t", encoding="utf-8")
            env = {
                "INFLUX_URL": "http://influx.invalid/api/v2/write",
                "INFLUX_TOKEN": "token-from-env",
                "INFLUX_TOKEN_FILE": str(token_path),
                "HOST_NAME": "node-test",
            }
            with patch.dict(os.environ, env, clear=False):
                with TestClient(api.app) as client:
                    post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                    tel_mock = AsyncMock(return_value=httpx.Response(204))
                    with (
                        patch.object(api.app.state.http, "post", post_mock),
                        patch.object(api.app.state.telemetry_http, "post", tel_mock),
                    ):
                        resp = client.post("/v1/systemone", json=STRUCTURED)
        self.assertEqual(resp.status_code, 200)
        tel_mock.assert_awaited_once()
        self.assertEqual(tel_mock.call_args.args[0], "http://influx.invalid/api/v2/write")
        self.assertEqual(tel_mock.call_args.kwargs["headers"]["Authorization"], "Token token-from-file")
        payload_line = tel_mock.call_args.kwargs["content"].decode("utf-8")
        self.assertIn("host=node-test", payload_line)
        self.assertNotIn("probe=", payload_line)

    def test_influx_token_file_missing_does_not_fallback_to_env(self):
        env = {
            "INFLUX_URL": "http://influx.invalid/api/v2/write",
            "INFLUX_TOKEN": "token-from-env",
            "INFLUX_TOKEN_FILE": "/nonexistent/path/influx.token",
        }
        stderr_buf = io.StringIO()
        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stderr(stderr_buf):
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                tel_mock = AsyncMock(return_value=httpx.Response(204))
                with (
                    patch.object(api.app.state.http, "post", post_mock),
                    patch.object(api.app.state.telemetry_http, "post", tel_mock),
                ):
                    resp = client.post("/v1/systemone", json=STRUCTURED)
        self.assertEqual(resp.status_code, 200)
        tel_mock.assert_not_called()
        self.assertIn("INFLUX_TOKEN_FILE", stderr_buf.getvalue())

    def test_no_api_server_import_or_hardcoded_private_ips_in_main(self):
        source = (Path(__file__).resolve().parent / "main.py").read_text(encoding="utf-8")
        self.assertNotIn("api_server", source)
        self.assertIsNone(re.search(r"\b10\.\d+\.\d+\.\d+\b", source))

    def test_metrics_auth_404_when_unset_missing_or_wrong_token(self):
        with patch.dict(os.environ, {"METRICS_TOKEN": "", "METRICS_TOKEN_FILE": ""}, clear=False):
            with TestClient(api.app) as client:
                self.assertEqual(client.get("/metrics").status_code, 404)
                self.assertEqual(
                    client.get("/metrics", headers={"X-Clef-Metrics-Token": "anything"}).status_code,
                    404,
                )

        with patch.dict(
            os.environ,
            {"METRICS_TOKEN": "expected-metrics-secret", "METRICS_TOKEN_FILE": ""},
            clear=False,
        ):
            with TestClient(api.app) as client:
                self.assertEqual(client.get("/metrics").status_code, 404)
                self.assertEqual(
                    client.get("/metrics", headers={"X-Clef-Metrics-Token": "wrong-secret"}).status_code,
                    404,
                )
                ok = client.get(
                    "/metrics", headers={"X-Clef-Metrics-Token": "expected-metrics-secret"}
                )
                self.assertEqual(ok.status_code, 200)
                self.assertTrue(ok.headers["content-type"].startswith("text/plain"))

    def test_metrics_token_file_takes_precedence_and_exposes_all_required_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            token_path = Path(tmpdir) / "metrics.token"
            token_path.write_text("  metrics-file-secret\n", encoding="utf-8")
            env = {
                "METRICS_TOKEN": "metrics-env-secret",
                "METRICS_TOKEN_FILE": str(token_path),
                "INFLUX_URL": "http://influx.invalid/api/v2/write",
                "INFLUX_TOKEN": "mock-influx-token",
                "INFLUX_TOKEN_FILE": "",
            }
            with patch.dict(os.environ, env, clear=False):
                with TestClient(api.app) as client:
                    # Env token must be rejected when file token is set
                    self.assertEqual(
                        client.get(
                            "/metrics", headers={"X-Clef-Metrics-Token": "metrics-env-secret"}
                        ).status_code,
                        404,
                    )
                    health_get = AsyncMock(return_value=httpx.Response(200, json={"status": "ok"}))
                    post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                    tel_mock = AsyncMock(side_effect=httpx.ConnectError("down"))
                    stderr_buf = io.StringIO()
                    with (
                        patch.object(api.app.state.health_http, "get", health_get),
                        patch.object(api.app.state.http, "post", post_mock),
                        patch.object(api.app.state.telemetry_http, "post", tel_mock),
                        contextlib.redirect_stderr(stderr_buf),
                    ):
                        self.assertEqual(client.get("/health").status_code, 200)
                        self.assertEqual(client.post("/v1/systemone", json=STRUCTURED).status_code, 200)
                        self.assertEqual(
                            client.post(
                                "/v1/systemone",
                                json=STRUCTURED,
                                headers={"X-Clef-Probe": "1"},
                            ).status_code,
                            200,
                        )
                    resp = client.get(
                        "/metrics", headers={"X-Clef-Metrics-Token": "metrics-file-secret"}
                    )
        self.assertEqual(resp.status_code, 200)
        text = resp.text
        self.assertIn('clef_requests_total{route="/health",status="200"} 1', text)
        self.assertIn('clef_requests_total{route="/v1/systemone",status="200"} 1', text)
        self.assertIn("clef_inflight_requests 0", text)
        self.assertIn("clef_waiting_requests 0", text)
        self.assertIn("# TYPE clef_upstream_latency_seconds histogram", text)
        self.assertIn('clef_upstream_latency_seconds_bucket{le="+Inf"} 2', text)
        self.assertIn("clef_upstream_latency_seconds_count 2", text)
        self.assertIn("clef_upstream_latency_seconds_sum ", text)
        self.assertIn('clef_telemetry_errors_total{type="ConnectError"} 2', text)
        self.assertIn('clef_probe_requests_total{status="200"} 1', text)

    def test_metrics_not_in_openapi_schema(self):
        with TestClient(api.app) as client:
            resp = client.get("/openapi.json")
        self.assertEqual(resp.status_code, 200)
        paths = resp.json()["paths"]
        self.assertNotIn("/metrics", paths)
        self.assertIn("/health", paths)
        self.assertIn("/v1/systemone", paths)

    def test_probe_header_runs_inference_tags_telemetry_and_splits_metrics(self):
        env = {
            "INFLUX_URL": "http://influx.invalid/api/v2/write",
            "INFLUX_TOKEN": "mock-influx-token",
            "INFLUX_TOKEN_FILE": "",
            "HOST_NAME": "node-probe",
            "METRICS_TOKEN": "test-metrics-secret",
            "METRICS_TOKEN_FILE": "",
        }
        with patch.dict(os.environ, env, clear=False):
            with TestClient(api.app) as client:
                post_mock = AsyncMock(return_value=httpx.Response(200, json=RESULT))
                tel_mock = AsyncMock(return_value=httpx.Response(204))
                with (
                    patch.object(api.app.state.http, "post", post_mock),
                    patch.object(api.app.state.telemetry_http, "post", tel_mock),
                ):
                    normal_resp = client.post("/v1/systemone", json=STRUCTURED)
                    non_probe_resp = client.post(
                        "/v1/systemone", json=STRUCTURED, headers={"X-Clef-Probe": "0"}
                    )
                    probe_resp = client.post(
                        "/v1/systemone", json=STRUCTURED, headers={"X-Clef-Probe": "1"}
                    )
                metrics_resp = client.get(
                    "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                )
        self.assertEqual(normal_resp.status_code, 200)
        self.assertEqual(non_probe_resp.status_code, 200)
        self.assertEqual(probe_resp.status_code, 200)
        self.assertEqual(probe_resp.json()["model"], "clef-flash")
        self.assertEqual(probe_resp.json()["answers"], RESULT["answers"])
        self.assertEqual(post_mock.await_count, 3)
        self.assertEqual(tel_mock.await_count, 3)

        lines = [call.kwargs["content"].decode("utf-8") for call in tel_mock.call_args_list]
        self.assertNotIn("probe=", lines[0])
        self.assertNotIn("probe=", lines[1])
        self.assertIn(",probe=true", lines[2])

        self.assertIn('clef_requests_total{route="/v1/systemone",status="200"} 2', metrics_resp.text)
        self.assertIn('clef_probe_requests_total{status="200"} 1', metrics_resp.text)

    def test_inflight_and_waiting_gauges_during_concurrency(self):
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()

            async def slow_post(*args, **kwargs):
                started.set()
                await release.wait()
                return httpx.Response(200, json=RESULT)

            with patch.dict(
                os.environ,
                {"METRICS_TOKEN": "test-metrics-secret", "METRICS_TOKEN_FILE": "", "INFLUX_URL": ""},
                clear=False,
            ):
                async with api.lifespan(api.app):
                    api.app.state.inference_semaphore = asyncio.Semaphore(1)
                    transport = httpx.ASGITransport(app=api.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        with patch.object(api.app.state.http, "post", side_effect=slow_post):
                            req1 = asyncio.create_task(client.post("/v1/systemone", json=STRUCTURED))
                            await started.wait()
                            req2 = asyncio.create_task(client.post("/v1/systemone", json=STRUCTURED))
                            # Let req2 enter semaphore.acquire()
                            for _ in range(10):
                                if api.app.state.metrics.waiting_requests == 1:
                                    break
                                await asyncio.sleep(0.01)

                            mid_metrics = await client.get(
                                "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                            )
                            self.assertEqual(mid_metrics.status_code, 200)
                            self.assertIn("clef_inflight_requests 1", mid_metrics.text)
                            self.assertIn("clef_waiting_requests 1", mid_metrics.text)

                            release.set()
                            r1, r2 = await asyncio.gather(req1, req2)
                            self.assertEqual(r1.status_code, 200)
                            self.assertEqual(r2.status_code, 200)

                            end_metrics = await client.get(
                                "/metrics", headers={"X-Clef-Metrics-Token": "test-metrics-secret"}
                            )
                            self.assertIn("clef_inflight_requests 0", end_metrics.text)
                            self.assertIn("clef_waiting_requests 0", end_metrics.text)
                            self.assertIn("clef_upstream_latency_seconds_count 2", end_metrics.text)

        asyncio.run(scenario())

    def test_histogram_buckets_are_cumulative(self):
        reg = api.MetricsRegistry(buckets=(0.1, 0.5, 1.0))
        reg.observe_upstream_latency(0.05)
        reg.observe_upstream_latency(0.5)
        reg.observe_upstream_latency(2.0)
        rendered = reg.render_prometheus()
        self.assertIn('clef_upstream_latency_seconds_bucket{le="0.1"} 1', rendered)
        self.assertIn('clef_upstream_latency_seconds_bucket{le="0.5"} 2', rendered)
        self.assertIn('clef_upstream_latency_seconds_bucket{le="1.0"} 2', rendered)
        self.assertIn('clef_upstream_latency_seconds_bucket{le="+Inf"} 3', rendered)
        self.assertIn("clef_upstream_latency_seconds_sum 2.550000", rendered)
        self.assertIn("clef_upstream_latency_seconds_count 3", rendered)


    def test_validation_error_with_lone_surrogate_returns_422_not_500(self):
        raw_body = (
            '{"model":"wrong\\ud83d","state":"ok","questions":{"q":{"type":"noul"}}}'
        ).encode("utf-8")
        with TestClient(api.app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/v1/systemone",
                content=raw_body,
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(resp.status_code, 422, resp.text)
        self.assertEqual(resp.json()["error"]["code"], "validation_error")


if __name__ == "__main__":
    unittest.main()
