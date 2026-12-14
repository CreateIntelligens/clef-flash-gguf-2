from dataclasses import replace
from datetime import UTC, datetime
import fcntl
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import pytest

import clef_flash_watchdog as watchdog

LLAMA_ID = "a" * 64
API_ID = "b" * 64
SUCCESS = watchdog.Probe(
    200,
    json.dumps(
        {
            "model": "clef-flash",
            "answers": {
                "route": {
                    "type": "choice",
                    "choice": "billing",
                    "probabilities": {"billing": 0.9, "technical": 0.05, "support": 0.05},
                    "confidence": 0.9,
                },
                "urgent": {"type": "noul", "noul": 0.7},
            },
            "usage": {"input_tokens": 60, "output_tokens": 0},
        }
    ).encode(),
    10.25,
)
CHAT_SUCCESS = watchdog.Probe(
    200,
    json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "ok",
                                "logprob": -0.05,
                                "top_logprobs": [{"token": "ok", "logprob": -0.05}],
                            }
                        ]
                    },
                }
            ]
        }
    ).encode(),
    12.0,
)
OFFLINE = watchdog.Probe(None, b"", 5_000.0)
LOADING = watchdog.Probe(503, b'{"error":{"message":"Loading model"}}', 3.5)
API_ERROR = watchdog.Probe(500, b'{"error":"inference failed"}', 9.0)
SLOTS = watchdog.Probe(200, b'[{"is_processing":true},{"is_processing":false}]', 1.0)


@pytest.fixture(autouse=True)
def prevent_external_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected real HTTP or subprocess access")

    monkeypatch.setattr(watchdog, "build_opener", forbidden)
    monkeypatch.setattr(watchdog.subprocess, "run", forbidden)


class Sandbox:
    def __init__(self, directory, monkeypatch):
        self.config = watchdog.Config(state_dir=directory)
        self.now = 1_800_000_000
        self.llama = SUCCESS
        self.llama_inference = SUCCESS
        self.llama_chat = CHAT_SUCCESS
        self.api = SUCCESS
        self.slots = SLOTS
        self.started = {"clef-flash-service": self.now - 1800, "clef-flash-api": self.now - 1800}
        self.ids = {"clef-flash-service": LLAMA_ID, "clef-flash-api": API_ID}
        self.health = {}
        self.restart_error = None
        self.calls = []
        self.probes = []
        self.restarts = []
        self.gpu_rows = ""
        self.files = {}
        real_read = Path.read_text

        def read(path, *args, **kwargs):
            if str(path).startswith(("/proc/", "/sys/")):
                if str(path) not in self.files:
                    raise FileNotFoundError(path)
                return self.files[str(path)]
            return real_read(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read)
        monkeypatch.setattr(watchdog, "time", SimpleNamespace(time=lambda: self.now))
        monkeypatch.setattr(watchdog, "http_probe", self.http_probe)
        monkeypatch.setattr(watchdog.subprocess, "run", self.subprocess_run)

    @property
    def state_path(self):
        return self.config.state_dir / "state.json"

    @property
    def state(self):
        return watchdog.State.load(self.state_path)

    @property
    def metrics(self):
        return (self.config.state_dir / "metrics.influx").read_text()

    def http_probe(self, url, timeout, payload=None):
        self.probes.append((url, timeout, payload))
        return {
            f"{self.config.llama_url}/health": self.llama,
            f"{self.config.llama_url}/v1/systemone": self.llama_inference,
            f"{self.config.llama_url}/v1/chat/completions": self.llama_chat,
            f"{self.config.api_url}/v1/systemone": self.api,
            f"{self.config.llama_url}/slots": self.slots,
        }[url]

    def subprocess_run(self, args, **kwargs):
        self.calls.append((args, kwargs))
        assert isinstance(args, list) and kwargs["timeout"] > 0
        assert kwargs["shell"] is False and kwargs["check"] is True
        stdout = ""
        if args[:2] == ["docker", "inspect"]:
            name = args[-1]
            if name not in self.ids:
                raise subprocess.CalledProcessError(1, args)
            started = datetime.fromtimestamp(self.started[name], UTC).isoformat()
            stdout = json.dumps(
                {"id": self.ids[name], "started_at": started, "status": "running",
                 "health": self.health.get(name)}
            )
        elif args[:2] == ["docker", "restart"]:
            assert self.state.live.total > 0
            assert self.state.live.times
            self.restarts.append(args[-1])
            if self.restart_error:
                raise self.restart_error
        elif args[0] == "nvidia-smi":
            assert args[1:] == [
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ]
            stdout = self.gpu_rows
        else:
            pytest.fail(f"unexpected subprocess {args}")
        return subprocess.CompletedProcess(args, 0, stdout=stdout)

    def tick(self, count=1, seconds=60):
        for _ in range(count):
            watchdog.run_round(self.config)
            self.now += seconds


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Sandbox(tmp_path, monkeypatch)


def test_replays_december_host_outage(rig, capsys):
    rig.config = replace(rig.config, dry_run=False)
    rig.started["clef-flash-service"] = rig.now - 30
    rig.started["clef-flash-api"] = rig.now - 5
    rig.llama = rig.llama_inference = rig.api = OFFLINE
    rig.tick()
    assert rig.state.recent_states == ["grace"]
    rig.llama, rig.api = LOADING, API_ERROR
    rig.tick(6)
    assert rig.state.recent_states == ["grace"] + ["loading"] * 6
    assert rig.state.consecutive_failures == 0
    rig.llama = rig.llama_inference = rig.api = SUCCESS
    rig.tick()
    assert rig.state.recent_states[-1] == "ok"
    assert rig.state.live.total == 0
    assert rig.restarts == []
    assert len(capsys.readouterr().out.splitlines()) == 8


def test_llama_failure_restarts_api_only_after_fresh_llama_is_healthy(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama = OFFLINE
    rig.tick(2)
    assert rig.restarts == []
    rig.tick()
    assert rig.restarts == [LLAMA_ID]
    assert rig.state.recovery is not None

    # A successful health response from the old instance cannot finish recovery.
    rig.llama = SUCCESS
    rig.probes.clear()
    rig.tick()
    assert rig.restarts == [LLAMA_ID]
    rig.started["clef-flash-service"] = rig.now
    rig.llama = LOADING
    rig.tick(6)
    assert rig.restarts == [LLAMA_ID]
    rig.llama = SUCCESS
    rig.tick()
    assert rig.restarts == [LLAMA_ID, API_ID]
    assert rig.state.recovery is None
    assert rig.state.live.total == 1
    assert all(not url.endswith("/v1/systemone") for url, _, _ in rig.probes)
    assert "llama_inference_ms=" not in rig.metrics
    assert "llama_inference_ok=" not in rig.metrics

    rig.tick()
    assert any(url.endswith("/v1/systemone") for url, _, _ in rig.probes)


def test_dry_run_records_restart_plan_without_executing_it(rig, capsys):
    rig.llama = OFFLINE
    rig.tick(3)
    assert rig.restarts == []
    assert rig.state.simulated.total == 1
    assert rig.state.live.total == 0
    assert "would_restart=clef-flash-service,clef-flash-api" in capsys.readouterr().out
    assert "would_restart=1i" in rig.metrics
    assert rig.state.recovery is None


def test_api_failure_restarts_only_api_when_llama_inference_succeeds(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.api = watchdog.Probe(200, b'{"usage":{}}', 7.0)
    rig.tick(2)
    assert rig.restarts == []
    rig.tick()
    assert rig.state.recent_states == ["api_fail"] * 3
    assert rig.restarts == [API_ID]
    assert rig.state.recovery is None


def test_healthy_llama_with_failed_direct_inference_restarts_both(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama_inference = watchdog.Probe(200, b'{"usage":{}}', 7.0)
    rig.tick(2)
    assert rig.restarts == []
    rig.tick()
    assert rig.state.recent_states == ["llama_fail"] * 3
    assert rig.restarts == [LLAMA_ID]
    assert "llama_inference_ok=false" in rig.metrics

    rig.started["clef-flash-service"] = rig.now
    rig.tick()
    assert rig.restarts == [LLAMA_ID, API_ID]


def test_stuck_loading_starts_counting_as_llama_failure(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama = rig.llama_inference = rig.api = LOADING
    started_loading = rig.now
    rig.tick()
    rig.now = started_loading + 1199
    rig.tick(seconds=1)
    assert rig.state.recent_states[-2:] == ["loading", "loading"]
    assert rig.state.consecutive_failures == 0
    assert rig.state.loading_since == started_loading
    assert rig.restarts == []
    rig.tick(2)
    assert rig.state.recent_states[-2:] == ["llama_fail", "llama_fail"]
    assert rig.state.consecutive_failures == 2
    assert rig.restarts == []
    rig.tick()
    assert rig.state.consecutive_failures == 3
    assert rig.restarts == [LLAMA_ID]

    rig.started["clef-flash-service"] = rig.now
    rig.tick()
    assert rig.state.loading_since > started_loading
    assert rig.state.recent_states[-1] == "loading"


def test_loading_clear_requires_a_new_full_window(rig):
    rig.config = replace(rig.config, max_loading=120)
    rig.llama = LOADING
    rig.tick(2)
    rig.llama = SUCCESS
    rig.tick()
    assert rig.state.loading_since is None
    rig.llama = LOADING
    rig.tick()
    assert rig.state.recent_states[-1] == "loading"
    assert rig.state.consecutive_failures == 0


def test_api_only_loading_message_does_not_escalate_to_llama(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.api = watchdog.Probe(503, b'{"detail":"upstream model is loading"}', 9.0)
    rig.tick(3)
    assert rig.state.recent_states == ["api_fail"] * 3
    assert rig.restarts == [API_ID]


def test_api_loading_resets_failures_but_queue_full_does_not(rig):
    rig.api = watchdog.Probe(503, b'{"detail":{"code":"inference_queue_full"}}', 9.0)
    rig.tick(2)
    assert rig.state.consecutive_failures == 2
    rig.llama_inference = OFFLINE
    rig.api = watchdog.Probe(503, b'{"detail":"upstream model is loading"}', 9.0)
    rig.tick()
    assert rig.state.recent_states[-1] == "loading"
    assert rig.state.consecutive_failures == 0
    assert rig.state.loading_since is not None
    assert rig.state.simulated.total == 0


def test_cooldown_and_rolling_limit(rig, capsys):
    rig.llama = OFFLINE
    rig.tick(3)
    first = rig.state.simulated.times[0]
    rig.now = first + 899
    rig.tick()
    assert rig.state.simulated.total == 1
    assert "action=cooldown" in capsys.readouterr().out
    rig.now = first + 900
    rig.tick()
    rig.now = first + 1800
    rig.tick()
    rig.now = first + 2700
    rig.tick()
    output = capsys.readouterr().out.splitlines()
    assert output[-1].startswith("CRIT ")
    assert "action=restart_limit" in output[-1]
    assert "crit=1i" in rig.metrics and "would_restart=0i" in rig.metrics
    assert rig.state.simulated.total == 3

    rig.now = first + watchdog.DAY
    rig.tick()
    assert rig.state.simulated.total == 4
    assert len(rig.state.simulated.times) == 3
    assert rig.restarts == []


def test_pending_recovery_times_out_without_restarting_api(rig, capsys):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama = OFFLINE
    rig.restart_error = subprocess.TimeoutExpired(["docker", "restart"], 10)
    rig.tick(3)
    deadline = rig.state.recovery.deadline
    rig.now = deadline - 1
    rig.tick()
    assert rig.state.recovery is not None
    rig.now = deadline
    rig.tick()
    assert rig.state.recovery is None
    assert rig.restarts == [LLAMA_ID]
    assert "action=llama_recovery_timeout" in capsys.readouterr().out
    assert rig.state.live.total == 1


def test_docker_healthcheck_must_pass_when_present(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama = OFFLINE
    rig.tick(3)
    rig.started["clef-flash-service"] = rig.now
    rig.llama = SUCCESS
    rig.health["clef-flash-service"] = "starting"
    rig.tick()
    assert rig.restarts == [LLAMA_ID]
    rig.health["clef-flash-service"] = "healthy"
    rig.tick()
    assert rig.restarts == [LLAMA_ID, API_ID]


@pytest.mark.parametrize("replace_api", [False, True])
def test_api_changes_during_wait_cancel_pending_restart(rig, capsys, replace_api):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama = OFFLINE
    rig.tick(3)
    rig.llama = SUCCESS
    rig.started["clef-flash-service"] = rig.now
    if replace_api:
        rig.ids["clef-flash-api"] = "c" * 64
    else:
        rig.started["clef-flash-api"] = rig.now
    rig.tick()
    assert rig.state.recovery is None
    assert rig.restarts == [LLAMA_ID]
    assert "action=recovery_superseded" in capsys.readouterr().out


def test_inspect_failure_blocks_restart_without_spending_quota(rig, capsys):
    rig.config = replace(rig.config, dry_run=False)
    rig.llama = OFFLINE
    del rig.ids["clef-flash-api"]
    rig.tick(3)
    assert rig.state.consecutive_failures == 3
    assert rig.state.live.total == 0
    assert rig.restarts == []
    assert "action=inspect_unavailable" in capsys.readouterr().out


def test_changing_to_live_resets_streak_and_uses_separate_quota(rig):
    rig.llama = OFFLINE
    rig.tick(3)
    rig.config = replace(rig.config, dry_run=False)
    rig.tick()
    assert rig.state.consecutive_failures == 1
    assert rig.restarts == []
    rig.tick(2)
    assert rig.restarts == [LLAMA_ID]
    assert rig.state.live.total == rig.state.simulated.total == 1


@pytest.mark.parametrize("corrupt", ["{broken", "[]", '{"consecutive_failures":4}', "null"])
def test_bad_state_recovers(rig, corrupt):
    rig.state_path.write_text(corrupt)
    rig.llama = OFFLINE
    rig.tick()
    assert rig.state.recent_states == ["llama_fail"]
    assert rig.state.consecutive_failures == 1
    assert rig.state.live.total == 0
    assert rig.restarts == []


def test_old_state_keeps_restart_history_but_resets_old_streak(rig):
    rig.state_path.write_text(json.dumps({
        "dry_run": False,
        "consecutive_failures": 2,
        "recent_states": ["api_fail", "api_fail"],
        "inference_failed_with_healthy_llama": True,
        "live": {"times": [rig.now - 1000], "total": 4},
        "simulated": {"times": [], "total": 1},
        "recovery": None,
    }))
    assert rig.state.live.total == 4
    assert rig.state.simulated.total == 1
    assert rig.state.consecutive_failures == 0
    rig.config = replace(rig.config, dry_run=False)
    rig.api = API_ERROR
    rig.tick()
    assert rig.state.consecutive_failures == 1
    assert rig.restarts == []
    assert "inference_failed_with_healthy_llama" not in rig.state_path.read_text()


def test_line_protocol_and_runtime_attribution(rig):
    rig.gpu_rows = "10, 120\n11, 34\n12, 5\n13, 42\n14, 9\n"
    rig.files.update({
        f"/sys/fs/cgroup/system.slice/docker-{LLAMA_ID}.scope/memory.stat":
            "anon 8192\nfile 4194304\n",
        "/proc/10/cgroup": f"0::/system.slice/docker-{LLAMA_ID}.scope\n",
        "/proc/11/cgroup": f"0::/docker/{API_ID}\n",
        "/proc/12/cgroup": f"0::/system.slice/docker-{LLAMA_ID}.scope\n",
        "/proc/13/cgroup": "0::/user.slice/something\n",
    })
    rig.tick()
    points = {}
    names_and_tags = r'clef_(?:watchdog|runtime)(?:,[a-z_]+=[^, ]+)+'
    field = r'[a-z0-9_]+=(?:"(?:[^"\\]|\\.)*"|[0-9]+i|[0-9]+\.[0-9]+|true|false)'
    for line in rig.metrics.splitlines():
        match = re.fullmatch(fr"({names_and_tags}) ({field}(?:,{field})*) ([0-9]+)", line)
        assert match, line
        series, fields, timestamp = match.groups()
        assert int(timestamp) == (rig.now - 60) * 10**9
        points[series] = dict(part.split("=", 1) for part in fields.split(","))
    assert points["clef_watchdog,dry_run=true"]["llama_probe_ms"] == "10.25"
    assert points["clef_watchdog,dry_run=true"]["llama_inference_ms"] == "10.25"
    assert points["clef_watchdog,dry_run=true"]["llama_inference_ok"] == "true"
    assert points["clef_watchdog,dry_run=true"]["state"] == '"ok"'
    assert points["clef_runtime,dry_run=true"] == {
        "slots_busy": "1i", "slots_total": "2i", "other_vram_mib": "42i",
    }
    assert points["clef_runtime,dry_run=true,container=clef-flash-service"] == {
        "health": '"running"', "uptime_seconds": "1800i",
        "anon_bytes": "8192i", "vram_mib": "125i",
    }
    assert points["clef_runtime,dry_run=true,container=clef-flash-api"]["vram_mib"] == "34i"
    assert "anon_bytes" not in points["clef_runtime,dry_run=true,container=clef-flash-api"]
    assert rig.state_path.stat().st_mode & 0o777 == 0o600
    assert (rig.config.state_dir / "metrics.influx").stat().st_mode & 0o777 == 0o644


def test_probe_paths_timeouts_and_payload(rig):
    rig.tick()
    assert rig.probes == [
        (f"{rig.config.llama_url}/health", 5, None),
        (f"{rig.config.llama_url}/v1/systemone", 10, json.dumps(watchdog.SMOKE_PAYLOAD).encode()),
        (f"{rig.config.api_url}/v1/systemone", 15, json.dumps(watchdog.SMOKE_PAYLOAD).encode()),
        (f"{rig.config.llama_url}/slots", 3, None),
    ]
    assert rig.calls
    assert all(kwargs["timeout"] == 3 for _, kwargs in rig.calls)

    rig.config = replace(rig.config, dry_run=False, failure_threshold=1)
    rig.llama = OFFLINE
    rig.calls.clear()
    rig.probes.clear()
    rig.tick()
    assert rig.restarts == [LLAMA_ID]
    budget = sum(timeout for _, timeout, _ in rig.probes)
    budget += sum(kwargs["timeout"] for _, kwargs in rig.calls)
    unit = Path(__file__).with_name("clef-flash-watchdog.service").read_text()
    unit_timeout = int(re.search(r"^TimeoutStartSec=(\d+)$", unit, re.MULTILINE)[1])
    assert budget <= unit_timeout - 3


def test_http_transport_sends_probe_headers_and_handles_short_body(monkeypatch):
    calls = []

    class Response:
        code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            raise IncompleteRead(b'{"answers":')

    class Opener:
        def open(self, request, timeout):
            calls.append((request.get_method(), request.header_items(), request.data, timeout))
            return Response()

    monkeypatch.setattr(watchdog, "build_opener", lambda *handlers: Opener())
    probe = watchdog.http_probe("http://localhost/check", 15, b"{}")
    assert probe.status is None
    assert calls == [("POST", [("Content-type", "application/json"), ("X-clef-probe", "1")],
                      b"{}", 15)]


def test_overlapping_run_skips_probes(rig, monkeypatch, capsys):
    monkeypatch.setenv("CLEF_STATE_DIR", str(rig.config.state_dir))
    with (rig.config.state_dir / "watchdog.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watchdog.main()
    assert rig.calls == rig.probes == []
    assert "action=skip_locked" in capsys.readouterr().out


def test_chat_probe_mode_success(rig, capsys):
    rig.config = replace(rig.config, llama_probe="chat")
    rig.llama_chat = CHAT_SUCCESS
    rig.tick()
    assert "state=ok" in capsys.readouterr().out
    assert "llama_inference_ok=true" in rig.metrics
    assert rig.probes[1][0] == f"{rig.config.llama_url}/v1/chat/completions"
    sent = json.loads(rig.probes[1][2])
    assert sent["max_tokens"] == 1
    assert sent["logprobs"] is True
    assert sent["top_logprobs"] == 5
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["messages"][0]["role"] == "user"
    assert rig.probes[2][0] == f"{rig.config.api_url}/v1/systemone"


def test_chat_probe_mode_loading(rig, capsys):
    rig.config = replace(rig.config, dry_run=False, failure_threshold=1, llama_probe="chat")
    rig.llama_chat = watchdog.Probe(503, b'{"error":{"message":"Loading model"}}', 5.0)
    rig.api = watchdog.Probe(503, b'{"error":{"message":"Loading model"}}', 6.0)
    rig.tick()
    assert "state=loading" in capsys.readouterr().out
    assert rig.restarts == []
    assert rig.state.consecutive_failures == 0


def test_chat_probe_mode_failure_triggers_llama_restart(rig, capsys):
    rig.config = replace(rig.config, dry_run=False, failure_threshold=1, llama_probe="chat")
    # Empty choices list must fail chat probe
    rig.llama_chat = watchdog.Probe(200, b'{"choices":[]}', 10.0)
    rig.tick()
    out = capsys.readouterr().out
    assert "state=llama_fail" in out
    assert "llama_inference_ok=false" in rig.metrics
    assert rig.restarts == [LLAMA_ID]


def test_chat_probe_without_logprobs_fails(rig, capsys):
    rig.config = replace(rig.config, llama_probe="chat")
    rig.llama_chat = watchdog.Probe(
        200, b'{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}', 9.0
    )
    rig.tick()
    assert "state=llama_fail" in capsys.readouterr().out
    assert "llama_inference_ok=false" in rig.metrics

    # Empty top_logprobs list must also fail
    rig.llama_chat = watchdog.Probe(
        200,
        b'{"choices":[{"logprobs":{"content":[{"token":"ok","logprob":-0.1,"top_logprobs":[]}]}}]}',
        9.0,
    )
    rig.tick()
    assert "state=llama_fail" in capsys.readouterr().out


def test_chat_probe_mode_http_error_fails(rig, capsys):
    rig.config = replace(rig.config, llama_probe="chat")
    rig.llama_chat = watchdog.Probe(404, b'{"error":"not found"}', 8.0)
    rig.tick()
    assert "state=llama_fail" in capsys.readouterr().out
    assert "llama_inference_ok=false" in rig.metrics


def test_auto_probe_mode_detects_gemma_404_and_persists_chat_mode(rig, capsys):
    assert rig.config.llama_probe == "auto"
    rig.llama_inference = watchdog.Probe(404, b'{"error":{"code":404,"message":"File Not Found"}}', 2.0)
    rig.llama_chat = CHAT_SUCCESS

    # Round 1: tries /v1/systemone -> 404 -> falls back to /v1/chat/completions -> ok & persists
    rig.tick()
    assert "state=ok" in capsys.readouterr().out
    assert "llama_inference_ok=true" in rig.metrics
    assert rig.state.llama_probe == "chat"
    assert [url for url, _, _ in rig.probes[:4]] == [
        f"{rig.config.llama_url}/health",
        f"{rig.config.llama_url}/v1/systemone",
        f"{rig.config.llama_url}/v1/chat/completions",
        f"{rig.config.api_url}/v1/systemone",
    ]

    # Round 2: uses persisted chat mode directly without calling /v1/systemone
    rig.probes.clear()
    rig.tick()
    assert "state=ok" in capsys.readouterr().out
    assert [url for url, _, _ in rig.probes[:3]] == [
        f"{rig.config.llama_url}/health",
        f"{rig.config.llama_url}/v1/chat/completions",
        f"{rig.config.api_url}/v1/systemone",
    ]


@pytest.mark.parametrize(
    "bad_body",
    [
        b'{"answers":{}}',
        b'{"answers":{"route":{"choice":"unknown_team"},"urgent":{"noul":0.5}}}',
        b'{"answers":{"route":{"choice":"billing"},"urgent":{"noul":1.5}}}',
        b'{"answers":{"route":{"choice":"billing"},"urgent":{"noul":-0.1}}}',
        b'{"answers":{"route":{"choice":"billing"},"urgent":{"noul":true}}}',
        b'{"answers":{"route":{"choice":"billing"},"urgent":{"noul":"0.5"}}}',
    ],
)
def test_api_probe_rejects_invalid_answer_structure(rig, capsys, bad_body):
    rig.api = watchdog.Probe(200, bad_body, 8.0)
    rig.tick()
    assert "state=api_fail" in capsys.readouterr().out


def test_config_from_env_llama_probe(monkeypatch):
    monkeypatch.delenv("CLEF_LLAMA_PROBE", raising=False)
    assert watchdog.Config.from_env().llama_probe == "auto"
    monkeypatch.setenv("CLEF_LLAMA_PROBE", "systemone")
    assert watchdog.Config.from_env().llama_probe == "systemone"
    monkeypatch.setenv("CLEF_LLAMA_PROBE", "chat")
    assert watchdog.Config.from_env().llama_probe == "chat"
    monkeypatch.setenv("CLEF_LLAMA_PROBE", "invalid")
    with pytest.raises(ValueError, match="CLEF_LLAMA_PROBE"):
        watchdog.Config.from_env()
