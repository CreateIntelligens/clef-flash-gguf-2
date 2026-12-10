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
SUCCESS = watchdog.Probe(200, b'{"answers":{}}', 10.25)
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
    rig.llama = rig.api = OFFLINE
    rig.tick()
    assert rig.state.recent_states == ["grace"]
    rig.llama, rig.api = LOADING, API_ERROR
    rig.tick(6)
    assert rig.state.recent_states == ["grace"] + ["loading"] * 6
    assert rig.state.consecutive_failures == 0
    rig.llama = rig.api = SUCCESS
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


def test_healthy_llama_with_failed_inference_restarts_both(rig):
    rig.config = replace(rig.config, dry_run=False)
    rig.api = watchdog.Probe(200, b'{"usage":{}}', 7.0)
    rig.tick(3)
    assert rig.state.recent_states == ["api_fail"] * 3
    assert rig.state.inference_failed_with_healthy_llama
    assert rig.restarts == [LLAMA_ID]

    rig.started["clef-flash-service"] = rig.now
    rig.tick()
    assert rig.restarts == [LLAMA_ID, API_ID]


def test_api_loading_resets_failures_but_queue_full_does_not(rig):
    rig.api = watchdog.Probe(503, b'{"detail":{"code":"inference_queue_full"}}', 9.0)
    rig.tick(2)
    assert rig.state.consecutive_failures == 2
    rig.api = watchdog.Probe(503, b'{"detail":"upstream model is loading"}', 9.0)
    rig.tick()
    assert rig.state.recent_states[-1] == "loading"
    assert rig.state.consecutive_failures == 0
    assert not rig.state.inference_failed_with_healthy_llama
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
        (f"{rig.config.api_url}/v1/systemone", 15, json.dumps(watchdog.SMOKE_PAYLOAD).encode()),
        (f"{rig.config.llama_url}/slots", 3, None),
    ]
    assert rig.calls
    assert all(kwargs["timeout"] == 3 for _, kwargs in rig.calls)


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
