#!/usr/bin/env python3
"""Run one Clef probe and advance any pending recovery."""
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime
import fcntl
from http.client import HTTPException
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import signal
from socket import INADDR_LOOPBACK
import subprocess
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)

DAY = 86400
RECOVERY_TIMEOUT = 600
RECENT_ROUNDS = 16
STATES = {"ok", "loading", "grace", "llama_fail", "api_fail"}
LLAMA_PROBES = {"auto", "systemone", "chat"}
DETECTED_LLAMA_PROBES = {"systemone", "chat"}
IPV4_LOOPBACK = ipaddress.IPv4Address(INADDR_LOOPBACK)
CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
CONTAINER_CGROUP = re.compile(r"/(?:docker-([0-9a-f]{64})\.scope|docker/([0-9a-f]{64}))(?=/|$)")
INSPECT_FORMAT = (
    '{"id":{{json .Id}},"started_at":{{json .State.StartedAt}},'
    '"status":{{json .State.Status}},"health":'
    '{{if .State.Health}}{{json .State.Health.Status}}{{else}}null{{end}}}'
)
SMOKE_PAYLOAD = {
    "model": "clef-flash",
    "state": "Invoice INV-1042 is overdue and the customer asks which team should verify payment.",
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "Payments and invoices",
                "technical": "Software faults",
                "support": "General support",
            },
        },
        "urgent": {
            "type": "noul",
            "instructions": "Does this require action today?",
        },
    },
}
SMOKE_ROUTE_KEYS = frozenset(SMOKE_PAYLOAD["questions"]["route"]["criteria"].keys())
CHAT_SMOKE_PAYLOAD = {
    "model": "clef-flash",
    "messages": [{"role": "user", "content": "Reply ok."}],
    "max_tokens": 1,
    "temperature": 0,
    "logprobs": True,
    "top_logprobs": 5,
    "chat_template_kwargs": {"enable_thinking": False},
}


@dataclass(frozen=True)
class Config:
    llama_url: str = f"http://{IPV4_LOOPBACK}:18080"
    api_url: str = f"http://{IPV4_LOOPBACK}:18100"
    state_dir: Path = Path("/var/lib/clef-flash-watchdog")
    llama_name: str = "clef-flash-service"
    api_name: str = "clef-flash-api"
    dry_run: bool = True
    failure_threshold: int = 3
    cooldown: int = 900
    restart_limit: int = 3
    grace: int = 900
    max_loading: int = 1200
    llama_probe: str = "auto"

    @classmethod
    def from_env(cls):
        def number(key, default, minimum=0):
            value = int(os.environ.get(key, default))
            if value < minimum:
                raise ValueError(f"{key} must be >= {minimum}")
            return value

        def url(key, default):
            value = os.environ.get(key, default).rstrip("/")
            # The unit can name localhost without embedding a numeric address.
            port = default.rsplit(":", 1)[-1]
            return default if value == f"http://localhost:{port}" else value

        dry_run = os.environ.get("CLEF_WATCHDOG_DRY_RUN", "1")
        if dry_run not in {"0", "1"}:
            raise ValueError("CLEF_WATCHDOG_DRY_RUN must be 0 or 1")
        llama_probe = os.environ.get("CLEF_LLAMA_PROBE", cls.llama_probe).strip() or cls.llama_probe
        if llama_probe not in LLAMA_PROBES:
            raise ValueError("CLEF_LLAMA_PROBE must be auto, systemone, or chat")
        llama = os.environ.get("CLEF_LLAMA_CONTAINER", cls.llama_name)
        api = os.environ.get("CLEF_API_CONTAINER", cls.api_name)
        if llama == api or any(
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in (llama, api)
        ):
            raise ValueError("container names must be valid and distinct")
        return cls(
            llama_url=url("CLEF_LLAMA_URL", cls.llama_url),
            api_url=url("CLEF_API_URL", cls.api_url),
            state_dir=Path(os.environ.get("CLEF_STATE_DIR", cls.state_dir)),
            llama_name=llama,
            api_name=api,
            dry_run=dry_run == "1",
            failure_threshold=number("CLEF_FAILURE_THRESHOLD", cls.failure_threshold, 1),
            cooldown=number("CLEF_RESTART_COOLDOWN_SECONDS", cls.cooldown),
            restart_limit=number("CLEF_RESTART_LIMIT_24H", cls.restart_limit, 1),
            grace=number("CLEF_STARTUP_GRACE_SECONDS", cls.grace),
            max_loading=number("CLEF_MAX_LOADING_SECONDS", cls.max_loading, 1),
            llama_probe=llama_probe,
        )


@dataclass(frozen=True)
class Probe:
    status: int | None
    body: bytes
    latency_ms: float

    @property
    def loading(self):
        body = self.body.lower()
        return self.status == 503 and (
            b"loading model" in body
            or b"model is loading" in body
            or b"model_loading" in body
            or b"upstream is loading" in body
        )

    @property
    def inference_ok(self):
        if self.status != 200:
            return False
        try:
            result = json.loads(self.body)
        except ValueError:
            return False
        if not isinstance(result, dict):
            return False
        answers = result.get("answers")
        if not isinstance(answers, dict):
            return False
        route = answers.get("route")
        urgent = answers.get("urgent")
        if not isinstance(route, dict) or not isinstance(urgent, dict):
            return False
        if route.get("choice") not in SMOKE_ROUTE_KEYS:
            return False
        noul = urgent.get("noul")
        if isinstance(noul, bool) or not isinstance(noul, (int, float)):
            return False
        return math.isfinite(noul) and 0.0 <= float(noul) <= 1.0

    @property
    def chat_ok(self):
        if self.status != 200:
            return False
        try:
            result = json.loads(self.body)
        except ValueError:
            return False
        if not isinstance(result, dict):
            return False
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return False
        logprobs = choices[0].get("logprobs")
        if not isinstance(logprobs, dict):
            return False
        content = logprobs.get("content")
        if not isinstance(content, list) or not content or not isinstance(content[0], dict):
            return False
        top_logprobs = content[0].get("top_logprobs")
        return isinstance(top_logprobs, list) and len(top_logprobs) > 0


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@contextmanager
def wall_timeout(seconds):
    # urllib's socket timeout alone allows a slow response to extend a round.
    def expired(signum, frame):
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def http_probe(url, timeout, payload=None):
    started = time.monotonic()
    status, body = None, b""
    try:
        headers = {"Content-Type": "application/json", "X-Clef-Probe": "1"} if payload else {}
        request = Request(url, data=payload, headers=headers)
        opener = build_opener(ProxyHandler({}), NoRedirects())
        with wall_timeout(timeout):
            try:
                response = opener.open(request, timeout=timeout)
            except HTTPError as exc:
                response = exc
            with response:
                body = response.read(256 * 1024 + 1)
                if len(body) <= 256 * 1024:
                    status = response.code
    except (OSError, URLError, HTTPException, ValueError):
        pass
    return Probe(status, body, (time.monotonic() - started) * 1000)


def command(args, timeout):
    return subprocess.run(
        args, capture_output=True, text=True, errors="replace",
        timeout=timeout, check=True, shell=False,
    ).stdout


@dataclass(frozen=True)
class Container:
    id: str
    started_at: float
    status: str
    health: str | None


def time_value(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_id(value):
    return isinstance(value, str) and bool(CONTAINER_ID.fullmatch(value))


def inspect_container(name):
    try:
        data = json.loads(command(["docker", "inspect", "--type", "container",
                                   "--format", INSPECT_FORMAT, name], timeout=3))
        started = datetime.fromisoformat(data["started_at"])
        if (
            not valid_id(data["id"]) or started.tzinfo is None
            or not isinstance(data["status"], str)
            or (data["health"] is not None and not isinstance(data["health"], str))
        ):
            return None
        return Container(data["id"], started.timestamp(), data["status"], data["health"])
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return None


@dataclass
class Recovery:
    deadline: float
    llama_id: str
    llama_started: float
    api_id: str
    api_started: float

    def valid(self):
        return (
            valid_id(self.llama_id) and valid_id(self.api_id)
            and all(time_value(value) for value in
                    (self.deadline, self.llama_started, self.api_started))
        )


@dataclass
class RestartHistory:
    times: list = field(default_factory=list)
    total: int = 0

    def valid(self):
        return (
            isinstance(self.times, list)
            and all(time_value(value) for value in self.times)
            and type(self.total) is int and self.total >= len(self.times)
        )

    def prune(self, now):
        # Keep future timestamps if the host clock goes backwards.
        self.times = [stamp for stamp in self.times if now - stamp < DAY]

    def record(self, now):
        self.times.append(now)
        self.total += 1


@dataclass
class State:
    dry_run: bool | None = None
    consecutive_failures: int = 0
    recent_states: list = field(default_factory=list)
    loading_since: float | None = None
    live: RestartHistory = field(default_factory=RestartHistory)
    simulated: RestartHistory = field(default_factory=RestartHistory)
    recovery: Recovery | None = None
    llama_probe: str | None = None

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return cls()
            if "inference_failed_with_healthy_llama" in data:
                del data["inference_failed_with_healthy_llama"]
                # Older rounds did not distinguish direct model and API failures.
                data["consecutive_failures"] = 0
            data["live"] = RestartHistory(**data["live"])
            data["simulated"] = RestartHistory(**data["simulated"])
            if data["recovery"] is not None:
                data["recovery"] = Recovery(**data["recovery"])
            state = cls(**data)
            if not state.valid():
                return cls()
            return state
        except (FileNotFoundError, ValueError, TypeError, KeyError, OverflowError):
            return cls()

    def valid(self):
        return (
            (self.dry_run is None or type(self.dry_run) is bool)
            and type(self.consecutive_failures) is int and self.consecutive_failures >= 0
            and isinstance(self.recent_states, list)
            and all(isinstance(value, str) and value in STATES for value in self.recent_states)
            and (self.loading_since is None or time_value(self.loading_since))
            and self.live.valid() and self.simulated.valid()
            and (self.recovery is None or self.recovery.valid())
            and (
                self.llama_probe is None
                or (isinstance(self.llama_probe, str) and self.llama_probe in DETECTED_LLAMA_PROBES)
            )
        )

    def apply_loading_limit(self, result, now, max_loading, llama):
        if result != "loading":
            self.loading_since = None
            return result
        # A fresh llama process has its own loading window.
        if self.loading_since is None or (llama and llama.started_at > self.loading_since):
            self.loading_since = now
        return "llama_fail" if now - self.loading_since >= max_loading else "loading"

    def record(self, state):
        self.recent_states = (self.recent_states + [state])[-RECENT_ROUNDS:]
        if state in {"llama_fail", "api_fail"}:
            self.consecutive_failures += 1
        else:
            self.consecutive_failures = 0


def atomic_write(path, content, mode):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    # The restart reservation has to survive a crash as well as a clean exit.
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save_state(path, state):
    atomic_write(path, json.dumps(asdict(state)) + "\n", 0o600)


def classify(llama_probe, llama_inference, api_probe, containers, now, grace, llama_probe_mode="systemone"):
    llama_inf_ok = (
        llama_inference.chat_ok if llama_probe_mode == "chat" else llama_inference.inference_ok
    )
    llama_ok = llama_probe.status == 200 and llama_inf_ok
    if llama_ok and api_probe.inference_ok:
        return "ok"
    if llama_probe.loading or llama_inference.loading or (not llama_ok and api_probe.loading):
        return "loading"
    if any(container and now - container.started_at < grace for container in containers):
        return "grace"
    return "api_fail" if llama_ok else "llama_fail"


def restart(container):
    try:
        command(["docker", "restart", "--time", "5", container.id], timeout=10)
        return "requested"
    except subprocess.TimeoutExpired:
        return "timeout"
    except (OSError, subprocess.SubprocessError):
        return "error"


def start_recovery(config, state, path, history, result, llama, api, now):
    if len(history.times) >= config.restart_limit:
        return "restart_limit", False
    if history.times and now - max(history.times) < config.cooldown:
        return "cooldown", False
    if llama is None or api is None:
        return "inspect_unavailable", False

    restart_llama = result == "llama_fail"
    history.record(now)
    if config.dry_run:
        target = f"{config.llama_name},{config.api_name}" if restart_llama else config.api_name
        return f"would_restart={target}", True

    target = llama if restart_llama else api
    name = config.llama_name if restart_llama else config.api_name
    if restart_llama:
        state.recovery = Recovery(now + RECOVERY_TIMEOUT, llama.id, llama.started_at,
                                  api.id, api.started_at)
    save_state(path, state)
    return f"restart={name}:{restart(target)}", False


def continue_recovery(state, path, llama_probe, llama, api, now, api_name):
    pending = state.recovery
    action = "waiting_for_llama"
    if now >= pending.deadline:
        action = "llama_recovery_timeout"
    elif (llama and llama.id != pending.llama_id) or (
        api and (api.id != pending.api_id or api.started_at != pending.api_started)
    ):
        action = "recovery_superseded"
    elif (
        llama and api and llama.started_at > pending.llama_started
        and llama.status == "running" and llama.health in (None, "healthy")
        and llama_probe.status == 200
    ):
        state.recovery = None
        save_state(path, state)
        return f"restart={api_name}:{restart(api)}"
    else:
        return action
    state.recovery = None
    return action


def slot_metrics(url):
    probe = http_probe(f"{url}/slots", timeout=3)
    if probe.status == 200:
        try:
            slots = json.loads(probe.body)
            if isinstance(slots, list):
                busy = [slot["is_processing"] for slot in slots]
                if all(type(value) is bool for value in busy):
                    return {"slots_busy": sum(busy), "slots_total": len(slots)}
        except (ValueError, TypeError, KeyError):
            pass
    return {}


def anon_bytes(container_id):
    path = Path(f"/sys/fs/cgroup/system.slice/docker-{container_id}.scope/memory.stat")
    try:
        for line in path.read_text().splitlines():
            if line.startswith("anon "):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def gpu_memory(containers):
    try:
        rows = command(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if any(container is None for container in containers):
        return {}
    totals = {container.id: 0 for container in containers}
    totals["other"] = 0
    for row in csv.reader(rows.splitlines()):
        try:
            pid, used_mib = map(int, row)
            cgroup = Path(f"/proc/{pid}/cgroup").read_text()
        except (OSError, ValueError):
            continue
        match = next((match for line in cgroup.splitlines()
                      if (match := CONTAINER_CGROUP.search(line))), None)
        container_id = (match[1] or match[2]) if match else None
        key = container_id if container_id in totals else "other"
        totals[key] += used_mib
    return totals


def line_protocol(measurement, tags, fields, timestamp):
    def escape(value, special):
        value = value.replace("\\", "\\\\").replace("\r", " ").replace("\n", " ")
        for char in special:
            value = value.replace(char, "\\" + char)
        return value

    def field_value(value):
        if type(value) is bool:
            return str(value).lower()
        if type(value) is int:
            return f"{value}i"
        if type(value) is str:
            return '"' + escape(value, '"') + '"'
        return str(value)

    tag_text = "".join(f",{key}={escape(value, ',= ')}" for key, value in tags.items())
    field_text = ",".join(f"{key}={field_value(value)}" for key, value in fields.items()
                          if value is not None)
    return f"{measurement}{tag_text} {field_text} {timestamp}\n"


def write_metrics(config, fields, containers, now):
    tags = {"dry_run": str(config.dry_run).lower()}
    timestamp = int(now * 1_000_000_000)
    lines = [line_protocol("clef_watchdog", tags, fields, timestamp)]
    runtime = slot_metrics(config.llama_url)
    gpu = gpu_memory(containers)
    if gpu:
        runtime["other_vram_mib"] = gpu["other"]
    if runtime:
        lines.append(line_protocol("clef_runtime", tags, runtime, timestamp))
    for name, container in zip((config.llama_name, config.api_name), containers):
        if container:
            fields = {
                "health": container.health or container.status,
                "uptime_seconds": max(0, int(now - container.started_at))
                if container.status == "running" else None,
                "anon_bytes": anon_bytes(container.id),
                "vram_mib": gpu.get(container.id),
            }
            lines.append(line_protocol("clef_runtime", {**tags, "container": name},
                                       fields, timestamp))
    atomic_write(config.state_dir / "metrics.influx", "".join(lines), 0o644)


def run_round(config):
    path = config.state_dir / "state.json"
    state = State.load(path)
    if state.dry_run != config.dry_run:
        state.dry_run = config.dry_run
        state.consecutive_failures = 0
        state.recovery = None
    history = state.simulated if config.dry_run else state.live
    llama_probe = http_probe(f"{config.llama_url}/health", timeout=5)
    llama_inference = api_probe = None
    effective_probe_mode = (
        state.llama_probe or "systemone" if config.llama_probe == "auto" else config.llama_probe
    )
    if state.recovery is None:
        api_payload = json.dumps(SMOKE_PAYLOAD).encode()
        chat_payload = json.dumps(CHAT_SMOKE_PAYLOAD).encode()
        if config.llama_probe == "auto":
            if effective_probe_mode == "chat":
                llama_inference = http_probe(
                    f"{config.llama_url}/v1/chat/completions",
                    timeout=10,
                    payload=chat_payload,
                )
                if llama_inference.status in (404, 501):
                    llama_inference = http_probe(
                        f"{config.llama_url}/v1/systemone",
                        timeout=10,
                        payload=api_payload,
                    )
                    effective_probe_mode = "systemone"
                    if llama_inference.inference_ok:
                        state.llama_probe = "systemone"
                elif llama_inference.chat_ok:
                    state.llama_probe = "chat"
            else:
                llama_inference = http_probe(
                    f"{config.llama_url}/v1/systemone",
                    timeout=10,
                    payload=api_payload,
                )
                if llama_inference.status == 404:
                    llama_inference = http_probe(
                        f"{config.llama_url}/v1/chat/completions",
                        timeout=10,
                        payload=chat_payload,
                    )
                    effective_probe_mode = "chat"
                    state.llama_probe = "chat"
                elif llama_inference.inference_ok:
                    state.llama_probe = "systemone"
        elif config.llama_probe == "chat":
            llama_inference = http_probe(
                f"{config.llama_url}/v1/chat/completions",
                timeout=10,
                payload=chat_payload,
            )
        else:
            llama_inference = http_probe(
                f"{config.llama_url}/v1/systemone",
                timeout=10,
                payload=api_payload,
            )
        api_probe = http_probe(f"{config.api_url}/v1/systemone", timeout=15, payload=api_payload)
    llama, api = (inspect_container(name) for name in (config.llama_name, config.api_name))
    now = time.time()
    state.live.prune(now)
    state.simulated.prune(now)
    action, would_restart = "none", False
    if state.recovery is not None:
        result = "loading" if llama_probe.loading else "grace"
    else:
        result = classify(
            llama_probe,
            llama_inference,
            api_probe,
            (llama, api),
            now,
            config.grace,
            llama_probe_mode=effective_probe_mode,
        )
    result = state.apply_loading_limit(result, now, config.max_loading, llama)
    state.record(result)
    if state.recovery is not None:
        action = continue_recovery(state, path, llama_probe, llama, api, now, config.api_name)
    elif state.consecutive_failures >= config.failure_threshold:
        action, would_restart = start_recovery(
            config, state, path, history, result, llama, api, now,
        )
    crit = len(history.times) >= config.restart_limit
    llama_ms = round(llama_probe.latency_ms, 2)
    llama_inference_ms = round(llama_inference.latency_ms, 2) if llama_inference else None
    llama_inference_ok = None
    if llama_inference is not None:
        llama_inference_ok = (
            llama_inference.chat_ok
            if effective_probe_mode == "chat"
            else llama_inference.inference_ok
        )
    api_ms = round(api_probe.latency_ms, 2) if api_probe else None
    print(f"{'CRIT ' if crit else ''}state={result} llama_ms={llama_ms} "
          f"llama_inference_ms={llama_inference_ms if llama_inference_ms is not None else 'skipped'} "
          f"api_ms={api_ms if api_ms is not None else 'skipped'} "
          f"consecutive_failures={state.consecutive_failures} action={action} "
          f"dry_run={int(config.dry_run)}", flush=True)
    save_state(path, state)
    fields = {
        "state": result,
        "llama_probe_ms": llama_ms,
        "llama_inference_ms": llama_inference_ms,
        "llama_inference_ok": llama_inference_ok,
        "api_probe_ms": api_ms,
        "consecutive_failures": state.consecutive_failures,
        "restarts_total": history.total,
        "restarts_24h": len(history.times),
        "dry_run": config.dry_run,
        "crit": int(crit),
        "would_restart": int(would_restart),
    }
    write_metrics(config, fields, (llama, api), now)


def main():
    config = Config.from_env()
    config.state_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    lock_fd = os.open(config.state_dir / "watchdog.lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(lock_fd, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("action=skip_locked", flush=True)
            return
        run_round(config)


if __name__ == "__main__":
    main()
