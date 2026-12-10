#!/usr/bin/env python3
"""Repeatable load benchmark and golden diff tool for Clef-Flash /v1/systemone."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

import httpx

DEFAULT_TARGET = "http://127.0.0.1:18080"
DEFAULT_CONCURRENCY = "1,2,4,8,16"
DEFAULT_SWEEP_DURATION = 60.0
DEFAULT_OPEN_RATE = 2.0
DEFAULT_OPEN_DURATION = 60.0
DEFAULT_MAX_DURATION = 600.0
DEFAULT_MAX_REQUESTS = 20_000
DEFAULT_ABORT_WINDOW = 30.0
DEFAULT_MAX_ERROR_RATE = 0.20
DEFAULT_MAX_P95 = 10.0
DEFAULT_ABORT_MIN_SAMPLES = 5
DEFAULT_GPU_MIN_FREE_MIB = 1024
DEFAULT_GPU_CHECK_INTERVAL = 2.0
DEFAULT_REQUEST_TIMEOUT = 30.0
DEFAULT_DIFF_THRESHOLD = 0.05
DEFAULT_GOLDEN_LIMIT = 50
DEFAULT_TOKEN_SCALE = 0.52

# Empirical production arrivals-per-second distribution (active seconds):
# p50=2, p90=6, p99=8, max=21.
BURST_ARRIVALS_PMF: tuple[tuple[int, float], ...] = (
    (1, 0.26),
    (2, 0.28),
    (3, 0.14),
    (4, 0.11),
    (5, 0.08),
    (6, 0.06),
    (7, 0.03),
    (8, 0.032),
    (9, 0.0020),
    (11, 0.0020),
    (14, 0.0015),
    (18, 0.0013),
    (21, 0.0012),
)

_COMPANIES = (
    "Northwind", "Helios", "Cinder", "Kestrel", "Vanguard", "Boreal", "Solstice",
    "Meridian", "Cobalt", "Alder", "Juniper", "Trellis", "Quarry", "Harborline",
    "Loomworks", "Stratos", "Veridian", "Redwood", "Beacon", "Pinnacle", "Aurelia",
    "Monarch", "Granite", "Cascade", "Silverleaf", "Orchard", "Ironwood", "Bluefin",
)
_SUFFIXES = (
    "Logistics", "Supply Co.", "Manufacturing", "Systems", "Retail Group",
    "Distribution", "Services", "Industries", "Trading", "Freight", "Foods",
    "Components", "Holdings", "Partners", "Solutions",
)
_CITIES = (
    "Taipei", "Taichung", "Kaohsiung", "Osaka", "Tokyo", "Singapore", "Seoul",
    "Seattle", "Austin", "Chicago", "Rotterdam", "Hamburg", "Zurich", "Toronto",
    "Melbourne", "Dublin", "Boston", "Denver", "Frankfurt", "Vancouver",
)
_CURRENCIES = ("USD", "EUR", "TWD", "JPY", "SGD", "GBP", "CAD")
_PRODUCTS = (
    "industrial sensor module", "thermal label printer", "rackmount UPS unit",
    "stainless valve assembly", "optical barcode scanner", "lithium backup pack",
    "precision servo actuator", "modular conveyor belt", "cold-chain data logger",
    "braided hydraulic hose", "programmable relay board", "cleanroom filter cartridge",
    "compact air compressor", "shielded ethernet harness", "calibrated load cell",
    "pneumatic manifold kit", "reinforced shipping crate", "rugged handheld terminal",
)
_CHANNELS = ("email", "web portal", "phone escalation", "live chat", "API webhook", "account rep")
_CARRIERS = ("PacificAir", "MetroParcel", "EuroLine", "TransOcean", "SwiftRoad", "DirectHub")
_STATUS_NOTES = (
    "awaiting supervisor sign-off",
    "flagged by automated reconciliation",
    "customer requested expedited follow-up",
    "partial shipment already received at dock",
    "credit hold triggered by billing cycle",
    "customs inspection extended by one business day",
    "replacement unit reserved in regional depot",
    "tax exemption certificate still pending upload",
    "second delivery attempt scheduled before noon",
    "duplicate reference detected during batch import",
    "contract discount tier verified against master agreement",
    "warehouse reported minor outer carton abrasion",
)
_AGENTS = (
    "M. Lin", "K. Sato", "R. Patel", "E. Chen", "D. Brooks", "S. Kim",
    "H. Weber", "T. Alvarez", "J. Novak", "A. Okafor", "L. Rossi", "N. Tran",
)

_QUESTION_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "choice": [
        {
            "id_base": "route_team",
            "instructions": "Which operations team should handle this record next?",
            "criteria": {
                "billing": "Payment, invoice discrepancy, refund, or credit terms issue.",
                "fulfillment": "Inventory allocation, warehouse pick/pack, or shipment routing.",
                "support": "General customer inquiry, product defect, or account assistance.",
                "compliance": "Customs documentation, tax certificate, or audit review.",
            },
        },
        {
            "id_base": "risk_category",
            "instructions": "Classify the primary operational risk described in the state.",
            "criteria": {
                "financial": "Overdue balance, chargeback, or billing mismatch.",
                "delivery": "Transit delay, damaged parcel, or missed SLA window.",
                "fraud": "Suspicious identity, duplicate claim, or unauthorized change.",
                "none": "Routine activity with no elevated risk.",
            },
        },
        {
            "id_base": "next_action",
            "instructions": "Select the most appropriate immediate workflow action.",
            "criteria": {
                "approve": "Proceed automatically without manual intervention.",
                "verify": "Request supporting documents or confirmation from the counterparty.",
                "escalate": "Assign to a senior specialist or manager for review.",
                "hold": "Pause processing until the blocking discrepancy clears.",
            },
        },
        {
            "id_base": "channel_disposition",
            "instructions": "Determine the resolution stage of this business case.",
            "criteria": {
                "open": "Newly reported or waiting on initial triage.",
                "in_progress": "Actively being worked on with pending dependencies.",
                "blocked": "Cannot advance due to external hold or missing approval.",
                "closed": "Completed and reconciled with no remaining actions.",
            },
        },
    ],
    "noul": [
        {
            "id_base": "needs_escalation",
            "instructions": "Does this case require manager escalation within 24 hours?",
        },
        {
            "id_base": "sla_breach_risk",
            "instructions": "Is there an active risk of breaching the agreed customer SLA?",
        },
        {
            "id_base": "high_value_txn",
            "instructions": "Does this record involve a high-value financial exposure or dispute?",
        },
        {
            "id_base": "manual_audit",
            "instructions": "Should finance or operations perform a manual verification before closing?",
        },
        {
            "id_base": "customer_waiting",
            "instructions": "Is the customer currently blocked waiting for a reply or replacement?",
        },
    ],
    "score": [
        {
            "id_base": "urgency_level",
            "instructions": "Rate the urgency of responding to this record.",
            "criteria": ["Low - routine queue", "Moderate - within 48h", "High - same day", "Critical - immediate"],
        },
        {
            "id_base": "impact_severity",
            "instructions": "Score the operational or revenue impact if unresolved.",
            "criteria": ["Negligible", "Minor", "Significant", "Severe"],
        },
        {
            "id_base": "data_completeness",
            "instructions": "How complete is the provided evidence for an automated decision?",
            "criteria": ["Insufficient", "Partial", "Complete"],
        },
        {
            "id_base": "churn_risk",
            "instructions": "Estimate the customer dissatisfaction or churn risk.",
            "criteria": ["Very low", "Low", "Elevated", "High", "Critical"],
        },
    ],
}


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    clamped = min(100.0, max(0.0, pct))
    rank = (clamped / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    frac = rank - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * frac)


def estimate_payload_tokens(payload: dict[str, Any]) -> int:
    """Rough token estimate using char_count / 4."""
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return max(1, len(encoded) // 4)


def payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sample_target_tokens(rng: random.Random, min_tokens: int, max_tokens: int) -> int:
    """Sample target input tokens matching production p50=327, p90=566, p99=918, max~3700."""
    # Log-normal with mu=ln(327), sigma=0.438 matches p50=327, p90=573, p99=907,
    # with a tiny upper tail (0.3%) reaching up to ~3500 tokens like production outliers.
    if rng.random() < 0.003:
        raw = rng.uniform(1100.0, min(float(max_tokens), 3550.0))
    else:
        raw = rng.lognormvariate(math.log(327.0), 0.438)
    return int(max(min_tokens, min(max_tokens, round(raw))))


def _sample_questions(rng: random.Random, target_tokens: int) -> dict[str, dict[str, Any]]:
    """Build 1..6 questions spanning choice, noul, and score."""
    if target_tokens < 210:
        count = rng.randint(1, 2)
    elif target_tokens < 300:
        count = rng.randint(1, 4)
    else:
        count = rng.randint(2, 6)

    q_types = ["choice", "noul", "score"]
    chosen_types: list[str]
    if count >= 3:
        chosen_types = list(q_types)
        rng.shuffle(chosen_types)
        while len(chosen_types) < count:
            chosen_types.append(rng.choice(q_types))
        rng.shuffle(chosen_types)
    else:
        chosen_types = rng.sample(q_types, k=count)

    questions: dict[str, dict[str, Any]] = {}
    used_templates: set[tuple[str, int]] = set()
    for idx, q_type in enumerate(chosen_types):
        pool = _QUESTION_TEMPLATES[q_type]
        candidates = [i for i in range(len(pool)) if (q_type, i) not in used_templates]
        tmpl_idx = rng.choice(candidates) if candidates else rng.randrange(len(pool))
        used_templates.add((q_type, tmpl_idx))
        tmpl = pool[tmpl_idx]
        qid = tmpl["id_base"]
        if qid in questions:
            qid = f"{qid}_{idx + 1}"
        q_obj: dict[str, Any] = {
            "type": q_type,
            "instructions": tmpl["instructions"],
        }
        if "criteria" in tmpl:
            q_obj["criteria"] = tmpl["criteria"]
        questions[qid] = q_obj
    return questions


def _random_company(rng: random.Random) -> str:
    return f"{rng.choice(_COMPANIES)} {rng.choice(_SUFFIXES)}"


def _random_code(rng: random.Random, prefix: str) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    token = "".join(rng.choice(alphabet) for _ in range(7))
    return f"{prefix}-{token}-{rng.randint(100, 999)}"


def _build_domain_opening(rng: random.Random, domain: str, seq_idx: int) -> str:
    """Create a high-entropy opening sentence so prefix similarity stays low."""
    tag = _random_code(rng, domain[:3].upper())
    day = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    hour = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}Z"
    company = _random_company(rng)
    city = rng.choice(_CITIES)
    currency = rng.choice(_CURRENCIES)
    amount = round(rng.uniform(45.0, 48500.0), 2)
    agent = rng.choice(_AGENTS)

    if domain == "invoice":
        return (
            f"{tag} ({day} {hour}): Accounts ledger entry for {company} in {city}; "
            f"billed {currency} {amount:,.2f} across net-{rng.choice((15, 30, 45, 60))} terms, "
            f"reviewed by {agent}, status {rng.choice(_STATUS_NOTES)}."
        )
    if domain == "support":
        return (
            f"{tag} [{hour} {day}]: Customer case via {rng.choice(_CHANNELS)} from {company} ({city}) "
            f"regarding {rng.choice(_PRODUCTS)}; reference #{seq_idx + rng.randint(1000, 99999)}, "
            f"assigned to {agent}, {rng.choice(_STATUS_NOTES)}."
        )
    if domain == "order":
        qty = rng.randint(1, 240)
        return (
            f"{tag} | {city} desk {day}: Purchase order for {qty}x {rng.choice(_PRODUCTS)} "
            f"placed by {company} totaling {currency} {amount:,.2f}; "
            f"coordinator {agent} noted {rng.choice(_STATUS_NOTES)}."
        )
    # logistics
    dest = rng.choice(_CITIES)
    weight = round(rng.uniform(0.8, 820.0), 1)
    return (
        f"{tag} / {rng.choice(_CARRIERS)} manifest {day} {hour}: Consignment {weight} kg "
        f"from {city} to {dest} for {company} carrying {rng.choice(_PRODUCTS)}; "
        f"dispatcher {agent} logged {rng.choice(_STATUS_NOTES)}."
    )


def _build_detail_clause(rng: random.Random, domain: str, step: int) -> str:
    ref = _random_code(rng, "REF")
    city = rng.choice(_CITIES)
    product = rng.choice(_PRODUCTS)
    amount = round(rng.uniform(12.0, 9500.0), 2)
    currency = rng.choice(_CURRENCIES)
    note = rng.choice(_STATUS_NOTES)
    agent = rng.choice(_AGENTS)

    if domain == "invoice":
        return (
            f"Line {step} ({ref}): {product} charge {currency} {amount:,.2f}, "
            f"cost center {city}-{rng.randint(10, 99)}, auditor {agent} remarked {note}."
        )
    if domain == "support":
        return (
            f"Update {step} ({ref} via {rng.choice(_CHANNELS)}): {agent} in {city} confirmed "
            f"batch {rng.randint(100, 999)} of {product}; impact estimate {currency} {amount:,.2f}, {note}."
        )
    if domain == "order":
        return (
            f"Allocation {step} ({ref}): {rng.randint(1, 60)} units of {product} staged at {city} hub "
            f"valued at {currency} {amount:,.2f}; {agent} recorded {note}."
        )
    return (
        f"Scan {step} ({ref} @ {city}): {rng.choice(_CARRIERS)} checkpoint cleared {product} "
        f"parcel #{rng.randint(1, 40)} ({round(rng.uniform(0.5, 95.0), 1)} kg), {agent} noted {note}."
    )


def generate_payloads(
    count: int,
    seed: int = 42,
    min_tokens: int = 120,
    max_tokens: int = 3600,
    token_scale: float = DEFAULT_TOKEN_SCALE,
) -> list[dict[str, Any]]:
    """Generate `count` unique SystemOneRequest payloads with realistic token lengths and low LCP."""
    if count < 1:
        raise ValueError("count must be >= 1")
    if min_tokens < 40 or max_tokens < min_tokens:
        raise ValueError("invalid min_tokens/max_tokens range")
    if not math.isfinite(token_scale) or token_scale <= 0:
        raise ValueError("token_scale must be a finite number > 0")

    rng = random.Random(seed)
    domains = ("invoice", "support", "order", "logistics")
    payloads: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    attempt = 0
    while len(payloads) < count:
        attempt += 1
        idx = len(payloads)
        target_tokens = _sample_target_tokens(rng, min_tokens, max_tokens)
        questions = _sample_questions(rng, target_tokens)

        skeleton = {"model": "clef-flash", "state": "", "questions": questions}
        base_chars = len(json.dumps(skeleton, ensure_ascii=False, separators=(",", ":")))
        target_chars = max(1, round(target_tokens * token_scale * 4))

        # If target_tokens is small and questions alone exceed budget, drop duplicate types first.
        while len(questions) > 1 and base_chars + 100 > target_chars:
            type_freq: dict[str, int] = {}
            for q in questions.values():
                type_freq[q["type"]] = type_freq.get(q["type"], 0) + 1
            dup_keys = [k for k, q in questions.items() if type_freq[q["type"]] > 1]
            drop_key = dup_keys[-1] if dup_keys else next(reversed(questions))
            questions.pop(drop_key)
            skeleton = {"model": "clef-flash", "state": "", "questions": questions}
            base_chars = len(json.dumps(skeleton, ensure_ascii=False, separators=(",", ":")))

        desired_state_chars = max(90, target_chars - base_chars)
        domain = domains[(idx + rng.randrange(len(domains))) % len(domains)]
        parts = [_build_domain_opening(rng, domain, idx + attempt)]
        total_len = len(parts[0])
        step = 1
        while total_len < desired_state_chars:
            clause = _build_detail_clause(rng, domain, step)
            parts.append(clause)
            total_len += len(clause) + 1
            step += 1

        state_text = " ".join(parts)
        if len(state_text) > desired_state_chars + 24:
            cut = state_text[:desired_state_chars].rsplit(" ", 1)[0].rstrip(",;:")
            if len(cut) >= 60:
                state_text = cut + "."
            else:
                state_text = state_text[:desired_state_chars]

        payload: dict[str, Any] = {
            "model": "clef-flash",
            "state": state_text,
            "questions": questions,
        }
        digest = payload_sha256(payload)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        payloads.append(payload)

    return payloads


def load_payloads_jsonl(path: Path) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict) or "questions" not in obj or "state" not in obj:
                raise ValueError(f"Invalid payload shape at {path}:{line_no}")
            payloads.append(obj)
    if not payloads:
        raise ValueError(f"No payloads found in {path}")
    return payloads


def write_payloads_jsonl(path: Path, payloads: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in payloads:
            fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def sample_burst_count(rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for count, prob in BURST_ARRIVALS_PMF:
        acc += prob
        if r <= acc:
            return count
    return BURST_ARRIVALS_PMF[-1][0]


async def query_gpu_memory(timeout_s: float = 5.0) -> list[tuple[int, int]]:
    """Run nvidia-smi and return list of (used_mib, total_mib) per GPU."""
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.communicate()
        raise RuntimeError(f"nvidia-smi timed out after {timeout_s}s") from exc

    if proc.returncode != 0:
        err_msg = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"nvidia-smi exited with code {proc.returncode}: {err_msg}")

    readings: list[tuple[int, int]] = []
    for raw_line in stdout_b.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            raise RuntimeError(f"Unexpected nvidia-smi line: {line!r}")
        used_mib = int(float(parts[0]))
        total_mib = int(float(parts[1]))
        readings.append((used_mib, total_mib))

    if not readings:
        raise RuntimeError("nvidia-smi returned no GPU entries")
    return readings


@dataclass
class SafetyConfig:
    max_duration_s: float = DEFAULT_MAX_DURATION
    max_requests: int = DEFAULT_MAX_REQUESTS
    abort_window_s: float = DEFAULT_ABORT_WINDOW
    max_error_rate: float = DEFAULT_MAX_ERROR_RATE
    max_p95_s: float = DEFAULT_MAX_P95
    abort_min_samples: int = DEFAULT_ABORT_MIN_SAMPLES
    gpu_min_free_mib: int = DEFAULT_GPU_MIN_FREE_MIB
    gpu_check_interval_s: float = DEFAULT_GPU_CHECK_INTERVAL
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT

    def validate(self) -> None:
        if not math.isfinite(self.max_duration_s) or self.max_duration_s <= 0:
            raise ValueError("--max-duration must be a finite number > 0 (cannot be disabled)")
        if self.max_requests < 1:
            raise ValueError("--max-requests must be >= 1 (cannot be disabled)")
        if not math.isfinite(self.abort_window_s) or self.abort_window_s <= 0:
            raise ValueError("--abort-window must be > 0")
        if not math.isfinite(self.max_error_rate) or not (0.0 < self.max_error_rate <= 1.0):
            raise ValueError("--max-error-rate must be in (0, 1] (cannot be disabled)")
        if not math.isfinite(self.max_p95_s) or self.max_p95_s <= 0:
            raise ValueError("--max-p95 must be > 0 (cannot be disabled)")
        if self.abort_min_samples < 1:
            raise ValueError("--abort-min-samples must be >= 1")
        if self.gpu_min_free_mib < 1:
            raise ValueError("--gpu-min-free-mib must be >= 1 (gpu-guard cannot be disabled)")
        if not math.isfinite(self.gpu_check_interval_s) or self.gpu_check_interval_s <= 0:
            raise ValueError("--gpu-check-interval must be > 0")
        if not math.isfinite(self.request_timeout_s) or self.request_timeout_s <= 0:
            raise ValueError("--request-timeout must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_duration_s": self.max_duration_s,
            "max_requests": self.max_requests,
            "abort_window_s": self.abort_window_s,
            "max_error_rate": self.max_error_rate,
            "max_p95_s": self.max_p95_s,
            "abort_min_samples": self.abort_min_samples,
            "gpu_guard": True,
            "gpu_min_free_mib": self.gpu_min_free_mib,
            "gpu_check_interval_s": self.gpu_check_interval_s,
            "request_timeout_s": self.request_timeout_s,
        }


class SafetyController:
    """Enforces mandatory runtime safety ceilings, rolling abort checks, GPU guard, and SIGINT."""

    def __init__(
        self,
        config: SafetyConfig,
        gpu_checker: Callable[[], Awaitable[list[tuple[int, int]]]] | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._gpu_checker = gpu_checker or query_gpu_memory
        self.started_at = time.monotonic()
        self.dispatched_requests = 0
        self.max_requests_hit = False
        self.stop_event = asyncio.Event()
        self.aborted = False
        self.abort_reason: str | None = None
        self.interrupted = False
        self._window: deque[tuple[float, bool, float]] = deque()
        self.gpu_checks = 0
        self.gpu_min_free_mib_observed: int | None = None
        self.gpu_max_used_mib_observed: int | None = None
        self._deadline_handle: asyncio.TimerHandle | None = None

    def start_deadline_timer(self) -> None:
        loop = asyncio.get_running_loop()
        self._deadline_handle = loop.call_later(
            self.remaining_duration_s,
            self.trigger_abort,
            f"max_duration_reached ({self.config.max_duration_s:.1f}s)",
        )

    def cancel_deadline_timer(self) -> None:
        if self._deadline_handle is not None:
            self._deadline_handle.cancel()
            self._deadline_handle = None

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    @property
    def remaining_duration_s(self) -> float:
        return max(0.0, self.config.max_duration_s - self.elapsed_s)

    def check_duration(self) -> bool:
        if self.stop_event.is_set():
            return False
        if self.elapsed_s >= self.config.max_duration_s:
            self.trigger_abort(f"max_duration_reached ({self.config.max_duration_s:.1f}s)")
            return False
        return True

    def should_stop(self) -> bool:
        if not self.check_duration():
            return True
        if self.max_requests_hit:
            return True
        return False

    def try_reserve_request(self) -> bool:
        if not self.check_duration():
            return False
        if self.dispatched_requests >= self.config.max_requests:
            if not self.max_requests_hit:
                self.max_requests_hit = True
                print(
                    f"[SAFETY LIMIT] max_requests_reached ({self.config.max_requests}); "
                    "no new requests will be dispatched.",
                    file=sys.stderr,
                )
            return False
        self.dispatched_requests += 1
        return True

    def finalize_limits(self) -> None:
        if self.max_requests_hit and not self.aborted:
            self.aborted = True
            self.abort_reason = f"max_requests_reached ({self.config.max_requests})"

    def trigger_abort(self, reason: str) -> None:
        if not self.aborted:
            self.aborted = True
            self.abort_reason = reason
            print(f"[SAFETY ABORT] {reason}", file=sys.stderr)
        self.stop_event.set()

    def trigger_interrupt(self) -> None:
        self.interrupted = True
        if not self.aborted:
            self.aborted = True
            self.abort_reason = "interrupted_by_user"
            print("[INTERRUPTED] Ctrl+C received; finishing gracefully and writing partial results.", file=sys.stderr)
        self.stop_event.set()

    def record_result(self, *, is_error: bool, latency_s: float) -> None:
        now = time.monotonic()
        self._window.append((now, is_error, latency_s))
        cutoff = now - self.config.abort_window_s
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

        latencies = [item[2] for item in self._window]
        p95 = percentile(latencies, 95.0)
        if latencies and p95 > self.config.max_p95_s:
            self.trigger_abort(
                f"p95_latency_exceeded ({p95:.3f}s > {self.config.max_p95_s:.3f}s over last {self.config.abort_window_s:.0f}s)"
            )
            return

        if len(self._window) >= self.config.abort_min_samples:
            error_count = sum(1 for item in self._window if item[1])
            err_rate = error_count / len(self._window)
            if err_rate > self.config.max_error_rate:
                self.trigger_abort(
                    f"error_rate_exceeded ({err_rate * 100:.1f}% > {self.config.max_error_rate * 100:.1f}% "
                    f"over last {self.config.abort_window_s:.0f}s, {error_count}/{len(self._window)})"
                )

    async def check_gpu_once(self) -> bool:
        try:
            readings = await self._gpu_checker()
        except FileNotFoundError:
            self.trigger_abort("gpu_guard: nvidia-smi not found")
            return False
        except Exception as exc:
            self.trigger_abort(f"gpu_guard: nvidia-smi failed ({type(exc).__name__}: {exc})")
            return False

        self.gpu_checks += 1
        for gpu_idx, (used_mib, total_mib) in enumerate(readings):
            free_mib = total_mib - used_mib
            if self.gpu_min_free_mib_observed is None or free_mib < self.gpu_min_free_mib_observed:
                self.gpu_min_free_mib_observed = free_mib
            if self.gpu_max_used_mib_observed is None or used_mib > self.gpu_max_used_mib_observed:
                self.gpu_max_used_mib_observed = used_mib
            if free_mib < self.config.gpu_min_free_mib:
                self.trigger_abort(
                    f"gpu_guard: GPU {gpu_idx} free VRAM {free_mib} MiB < {self.config.gpu_min_free_mib} MiB "
                    f"(used={used_mib} MiB, total={total_mib} MiB)"
                )
                return False
        return True

    async def gpu_monitor_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self.stop_event.wait(),
                    timeout=self.config.gpu_check_interval_s,
                )
                break
            except asyncio.TimeoutError:
                pass
            if not self.check_duration():
                break
            if not await self.check_gpu_once():
                break

    def gpu_summary(self) -> dict[str, Any]:
        return {
            "checks": self.gpu_checks,
            "min_free_mib_observed": self.gpu_min_free_mib_observed,
            "max_used_mib_observed": self.gpu_max_used_mib_observed,
            "min_free_mib_threshold": self.config.gpu_min_free_mib,
        }


def _install_signal_handlers(safety: SafetyController) -> Callable[[], None]:
    loop = asyncio.get_running_loop()
    installed: list[int] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, safety.trigger_interrupt)
            installed.append(sig)
        except (NotImplementedError, RuntimeError):
            pass

    def cleanup() -> None:
        for sig in installed:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError):
                pass

    return cleanup


@dataclass
class RequestRecord:
    seq: int
    stage: str
    payload_index: int
    started_offset_s: float
    latency_s: float
    status_code: int | None
    ok: bool
    input_tokens: int
    estimated_input_tokens: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "stage": self.stage,
            "payload_index": self.payload_index,
            "started_offset_s": round(self.started_offset_s, 6),
            "latency_s": round(self.latency_s, 6),
            "status_code": self.status_code,
            "ok": self.ok,
            "input_tokens": self.input_tokens,
            "estimated_input_tokens": self.estimated_input_tokens,
            "error": self.error,
        }


def summarize_stage(
    label: str,
    records: Sequence[RequestRecord],
    elapsed_s: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    safe_elapsed = max(1e-9, elapsed_s)
    total = len(records)
    ok_records = [r for r in records if r.ok]
    ok_count = len(ok_records)
    err_count = total - ok_count
    latencies = [r.latency_s for r in records]
    ok_tokens = [r.input_tokens for r in ok_records if r.input_tokens > 0]
    total_input_tokens = sum(r.input_tokens for r in ok_records)

    summary: dict[str, Any] = {
        "stage": label,
        "elapsed_s": round(elapsed_s, 4),
        "total_requests": total,
        "ok_requests": ok_count,
        "error_requests": err_count,
        "error_rate": round(err_count / total, 6) if total else 0.0,
        "req_per_s": round(total / safe_elapsed, 4) if total else 0.0,
        "ok_req_per_s": round(ok_count / safe_elapsed, 4) if ok_count else 0.0,
        "total_input_tokens": total_input_tokens,
        "input_tokens_per_s": round(total_input_tokens / safe_elapsed, 2) if total_input_tokens else 0.0,
        "latency_p50_s": round(percentile(latencies, 50.0), 6),
        "latency_p95_s": round(percentile(latencies, 95.0), 6),
        "latency_p99_s": round(percentile(latencies, 99.0), 6),
        "latency_mean_s": round(sum(latencies) / total, 6) if total else 0.0,
        "latency_max_s": round(max(latencies), 6) if latencies else 0.0,
        "actual_input_tokens_p50": round(percentile(ok_tokens, 50.0), 1) if ok_tokens else 0.0,
        "actual_input_tokens_p90": round(percentile(ok_tokens, 90.0), 1) if ok_tokens else 0.0,
        "actual_input_tokens_p99": round(percentile(ok_tokens, 99.0), 1) if ok_tokens else 0.0,
    }
    if extra:
        summary.update(extra)
    return summary


async def _send_systemone(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    *,
    seq: int,
    stage: str,
    payload_index: int,
    run_start: float,
    est_tokens: int,
    extra_headers: dict[str, str] | None = None,
) -> tuple[RequestRecord, dict[str, Any] | None]:
    req_start = time.monotonic()
    offset = req_start - run_start
    status_code: int | None = None
    ok = False
    input_tokens = 0
    error: str | None = None
    parsed_body: dict[str, Any] | None = None

    try:
        resp = await client.post("/v1/systemone", json=payload, headers=extra_headers)
        status_code = resp.status_code
        try:
            body = resp.json()
        except ValueError:
            body = None
        if 200 <= resp.status_code < 300 and isinstance(body, dict) and isinstance(body.get("answers"), dict):
            ok = True
            parsed_body = body
            usage = body.get("usage")
            if isinstance(usage, dict):
                raw_tokens = usage.get("input_tokens", 0)
                if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool):
                    input_tokens = raw_tokens
        else:
            error = f"HTTP_{resp.status_code}" if resp.status_code >= 400 else "InvalidJSONResponse"
    except httpx.TimeoutException as exc:
        error = f"{type(exc).__name__}"
    except httpx.HTTPError as exc:
        error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__

    latency_s = max(0.0, time.monotonic() - req_start)
    record = RequestRecord(
        seq=seq,
        stage=stage,
        payload_index=payload_index,
        started_offset_s=offset,
        latency_s=latency_s,
        status_code=status_code,
        ok=ok,
        input_tokens=input_tokens,
        estimated_input_tokens=est_tokens,
        error=error,
    )
    return record, parsed_body


def _make_http_client(
    target: str,
    request_timeout_s: float,
    max_connections: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    timeout = httpx.Timeout(
        request_timeout_s,
        connect=min(5.0, request_timeout_s),
        pool=request_timeout_s,
    )
    limits = httpx.Limits(
        max_connections=max(32, max_connections),
        max_keepalive_connections=max(16, min(max_connections, 128)),
    )
    kwargs: dict[str, Any] = {
        "base_url": target.rstrip("/"),
        "timeout": timeout,
        "limits": limits,
        "follow_redirects": False,
    }
    if transport is not None:
        kwargs["transport"] = transport
    return httpx.AsyncClient(**kwargs)


async def run_sweep(
    *,
    target: str,
    payloads: Sequence[dict[str, Any]],
    concurrencies: Sequence[int],
    duration_per_level_s: float,
    safety_config: SafetyConfig,
    headers: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    gpu_checker: Callable[[], Awaitable[list[tuple[int, int]]]] | None = None,
) -> dict[str, Any]:
    if not payloads:
        raise ValueError("payloads must not be empty")
    if not concurrencies or any(c < 1 for c in concurrencies):
        raise ValueError("concurrencies must contain positive integers")
    if duration_per_level_s <= 0:
        raise ValueError("duration_per_level_s must be > 0")

    safety = SafetyController(safety_config, gpu_checker=gpu_checker)
    cleanup_signals = _install_signal_handlers(safety)
    started_utc = datetime.now(timezone.utc).isoformat()
    est_tokens_list = [estimate_payload_tokens(p) for p in payloads]

    stages: list[dict[str, Any]] = []
    all_records: list[RequestRecord] = []
    seq_counter = 0
    payload_cursor = 0

    try:
        if not await safety.check_gpu_once():
            return _build_load_report(
                mode="sweep",
                target=target,
                started_utc=started_utc,
                config={
                    "concurrencies": list(concurrencies),
                    "duration_per_level_s": duration_per_level_s,
                    "payload_count": len(payloads),
                    "safety": safety_config.to_dict(),
                },
                safety=safety,
                stages=stages,
                records=all_records,
            )

        safety.start_deadline_timer()
        monitor_task = asyncio.create_task(safety.gpu_monitor_loop())
        max_conn = max(concurrencies) * 2
        try:
            async with _make_http_client(
                target, safety_config.request_timeout_s, max_conn, transport=transport
            ) as client:
                for conc in concurrencies:
                    if safety.should_stop():
                        break
                    stage_label = f"c={conc}"
                    stage_records: list[RequestRecord] = []
                    stage_start = time.monotonic()
                    stage_deadline = min(
                        stage_start + duration_per_level_s,
                        safety.started_at + safety_config.max_duration_s,
                    )

                    async def worker() -> None:
                        nonlocal seq_counter, payload_cursor
                        while not safety.should_stop():
                            if time.monotonic() >= stage_deadline:
                                break
                            if not safety.try_reserve_request():
                                break
                            seq_counter += 1
                            my_seq = seq_counter
                            p_idx = payload_cursor % len(payloads)
                            payload_cursor += 1
                            rec, _ = await _send_systemone(
                                client,
                                payloads[p_idx],
                                seq=my_seq,
                                stage=stage_label,
                                payload_index=p_idx,
                                run_start=safety.started_at,
                                est_tokens=est_tokens_list[p_idx],
                                extra_headers=headers,
                            )
                            stage_records.append(rec)
                            all_records.append(rec)
                            safety.record_result(is_error=not rec.ok, latency_s=rec.latency_s)

                    workers = [asyncio.create_task(worker()) for _ in range(conc)]
                    stop_waiter = asyncio.create_task(safety.stop_event.wait())
                    workers_gather = asyncio.gather(*workers, return_exceptions=True)

                    done, _ = await asyncio.wait(
                        {stop_waiter, workers_gather},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if stop_waiter in done and not workers_gather.done():
                        for w in workers:
                            w.cancel()
                        await asyncio.gather(*workers, return_exceptions=True)
                    else:
                        stop_waiter.cancel()
                        with _suppress_cancelled():
                            await stop_waiter

                    stage_elapsed = max(0.0, time.monotonic() - stage_start)
                    stages.append(
                        summarize_stage(
                            stage_label,
                            stage_records,
                            stage_elapsed,
                            extra={"concurrency": conc},
                        )
                    )
                    if safety.should_stop():
                        break
        finally:
            safety.finalize_limits()
            safety.cancel_deadline_timer()
            safety.stop_event.set()
            monitor_task.cancel()
            with _suppress_cancelled():
                await monitor_task
    finally:
        cleanup_signals()

    return _build_load_report(
        mode="sweep",
        target=target,
        started_utc=started_utc,
        config={
            "concurrencies": list(concurrencies),
            "duration_per_level_s": duration_per_level_s,
            "payload_count": len(payloads),
            "safety": safety_config.to_dict(),
        },
        safety=safety,
        stages=stages,
        records=all_records,
    )


async def run_open(
    *,
    target: str,
    payloads: Sequence[dict[str, Any]],
    duration_s: float,
    rate_rps: float = DEFAULT_OPEN_RATE,
    burst_profile: bool = False,
    seed: int = 42,
    safety_config: SafetyConfig,
    headers: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    gpu_checker: Callable[[], Awaitable[list[tuple[int, int]]]] | None = None,
) -> dict[str, Any]:
    if not payloads:
        raise ValueError("payloads must not be empty")
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0")
    if not burst_profile and rate_rps <= 0:
        raise ValueError("rate_rps must be > 0")

    safety = SafetyController(safety_config, gpu_checker=gpu_checker)
    cleanup_signals = _install_signal_handlers(safety)
    started_utc = datetime.now(timezone.utc).isoformat()
    est_tokens_list = [estimate_payload_tokens(p) for p in payloads]
    rng = random.Random(seed)

    # Pre-generate arrival offsets in [0, duration_s) so open-loop pacing never drifts.
    arrival_offsets: list[float] = []
    if burst_profile:
        whole_seconds = math.ceil(duration_s)
        for sec in range(whole_seconds):
            k = sample_burst_count(rng)
            offsets = sorted(sec + rng.random() for _ in range(k))
            for off in offsets:
                if off < duration_s:
                    arrival_offsets.append(off)
    else:
        t = 0.0
        while True:
            t += rng.expovariate(rate_rps)
            if t >= duration_s:
                break
            arrival_offsets.append(t)

    all_records: list[RequestRecord] = []
    stages: list[dict[str, Any]] = []
    stage_label = "burst_profile" if burst_profile else f"poisson_{rate_rps:g}rps"

    try:
        if not await safety.check_gpu_once():
            return _build_load_report(
                mode="open",
                target=target,
                started_utc=started_utc,
                config={
                    "duration_s": duration_s,
                    "rate_rps": None if burst_profile else rate_rps,
                    "burst_profile": burst_profile,
                    "seed": seed,
                    "payload_count": len(payloads),
                    "safety": safety_config.to_dict(),
                },
                safety=safety,
                stages=stages,
                records=all_records,
            )

        safety.start_deadline_timer()
        monitor_task = asyncio.create_task(safety.gpu_monitor_loop())
        inflight_now = 0
        max_inflight = 0
        in_flight_tasks: set[asyncio.Task[None]] = set()
        run_start = time.monotonic()

        try:
            async with _make_http_client(
                target, safety_config.request_timeout_s, 256, transport=transport
            ) as client:
                async def dispatch_one(seq: int, p_idx: int) -> None:
                    nonlocal inflight_now, max_inflight
                    inflight_now += 1
                    if inflight_now > max_inflight:
                        max_inflight = inflight_now
                    try:
                        rec, _ = await _send_systemone(
                            client,
                            payloads[p_idx],
                            seq=seq,
                            stage=stage_label,
                            payload_index=p_idx,
                            run_start=safety.started_at,
                            est_tokens=est_tokens_list[p_idx],
                            extra_headers=headers,
                        )
                        all_records.append(rec)
                        safety.record_result(is_error=not rec.ok, latency_s=rec.latency_s)
                    finally:
                        inflight_now -= 1

                for idx, offset_s in enumerate(arrival_offsets):
                    if safety.should_stop():
                        break
                    wait_s = (run_start + offset_s) - time.monotonic()
                    if wait_s > 0:
                        try:
                            await asyncio.wait_for(
                                safety.stop_event.wait(),
                                timeout=min(wait_s, safety.remaining_duration_s),
                            )
                            break
                        except asyncio.TimeoutError:
                            pass
                    if safety.should_stop():
                        break
                    if not safety.try_reserve_request():
                        break
                    p_idx = idx % len(payloads)
                    task = asyncio.create_task(dispatch_one(idx + 1, p_idx))
                    in_flight_tasks.add(task)
                    task.add_done_callback(in_flight_tasks.discard)

                # Wait for remaining in-flight tasks unless hard-aborted or duration cap hit.
                if in_flight_tasks:
                    if safety.stop_event.is_set():
                        for t in list(in_flight_tasks):
                            t.cancel()
                        await asyncio.gather(*list(in_flight_tasks), return_exceptions=True)
                    else:
                        pending_gather = asyncio.gather(*list(in_flight_tasks), return_exceptions=True)
                        stop_waiter = asyncio.create_task(safety.stop_event.wait())
                        done, _ = await asyncio.wait(
                            {pending_gather, stop_waiter},
                            timeout=safety.remaining_duration_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not pending_gather.done():
                            if not safety.aborted and safety.remaining_duration_s <= 0:
                                safety.trigger_abort(
                                    f"max_duration_reached ({safety_config.max_duration_s:.1f}s)"
                                )
                            for t in list(in_flight_tasks):
                                t.cancel()
                            await asyncio.gather(*list(in_flight_tasks), return_exceptions=True)
                        stop_waiter.cancel()
                        with _suppress_cancelled():
                            await stop_waiter

            elapsed = max(0.0, time.monotonic() - run_start)
            stages.append(
                summarize_stage(
                    stage_label,
                    all_records,
                    elapsed,
                    extra={
                        "scheduled_requests": len(arrival_offsets),
                        "max_inflight_observed": max_inflight,
                    },
                )
            )
        finally:
            safety.finalize_limits()
            safety.cancel_deadline_timer()
            safety.stop_event.set()
            monitor_task.cancel()
            with _suppress_cancelled():
                await monitor_task
    finally:
        cleanup_signals()

    return _build_load_report(
        mode="open",
        target=target,
        started_utc=started_utc,
        config={
            "duration_s": duration_s,
            "rate_rps": None if burst_profile else rate_rps,
            "burst_profile": burst_profile,
            "seed": seed,
            "payload_count": len(payloads),
            "safety": safety_config.to_dict(),
        },
        safety=safety,
        stages=stages,
        records=all_records,
    )


async def run_golden_record(
    *,
    target: str,
    payloads: Sequence[dict[str, Any]],
    limit: int = DEFAULT_GOLDEN_LIMIT,
    safety_config: SafetyConfig,
    headers: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    gpu_checker: Callable[[], Awaitable[list[tuple[int, int]]]] | None = None,
) -> dict[str, Any]:
    if not payloads:
        raise ValueError("payloads must not be empty")
    if limit < 0:
        raise ValueError("limit must be >= 0")
    selected = list(payloads[:limit]) if limit > 0 else list(payloads)

    safety = SafetyController(safety_config, gpu_checker=gpu_checker)
    cleanup_signals = _install_signal_handlers(safety)
    started_utc = datetime.now(timezone.utc).isoformat()
    est_tokens_list = [estimate_payload_tokens(p) for p in selected]

    req_records: list[RequestRecord] = []
    golden_entries: list[dict[str, Any]] = []
    run_start = time.monotonic()

    try:
        if not await safety.check_gpu_once():
            return {
                "mode": "golden_record",
                "timestamp_utc": started_utc,
                "target": target,
                "config": {
                    "limit": limit,
                    "selected_count": len(selected),
                    "safety": safety_config.to_dict(),
                },
                "aborted": safety.aborted,
                "abort_reason": safety.abort_reason,
                "interrupted": safety.interrupted,
                "gpu_guard": safety.gpu_summary(),
                "summary": summarize_stage("golden_record", req_records, 0.0),
                "records": golden_entries,
            }

        safety.start_deadline_timer()
        monitor_task = asyncio.create_task(safety.gpu_monitor_loop())
        try:
            async with _make_http_client(
                target, safety_config.request_timeout_s, 16, transport=transport
            ) as client:
                for idx, payload in enumerate(selected):
                    if safety.should_stop():
                        break
                    if not safety.try_reserve_request():
                        break
                    send_task = asyncio.create_task(
                        _send_systemone(
                            client,
                            payload,
                            seq=idx + 1,
                            stage="golden_record",
                            payload_index=idx,
                            run_start=safety.started_at,
                            est_tokens=est_tokens_list[idx],
                            extra_headers=headers,
                        )
                    )
                    stop_waiter = asyncio.create_task(safety.stop_event.wait())
                    done, _ = await asyncio.wait(
                        {send_task, stop_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if stop_waiter in done and not send_task.done():
                        send_task.cancel()
                        with _suppress_cancelled():
                            await send_task
                        break
                    stop_waiter.cancel()
                    with _suppress_cancelled():
                        await stop_waiter

                    rec, body = send_task.result()
                    req_records.append(rec)
                    safety.record_result(is_error=not rec.ok, latency_s=rec.latency_s)
                    golden_entries.append(
                        {
                            "index": idx,
                            "payload_sha256": payload_sha256(payload),
                            "latency_s": round(rec.latency_s, 6),
                            "status_code": rec.status_code,
                            "ok": rec.ok,
                            "error": rec.error,
                            "input_tokens": rec.input_tokens,
                            "estimated_input_tokens": rec.estimated_input_tokens,
                            "response": body,
                        }
                    )
        finally:
            safety.finalize_limits()
            safety.cancel_deadline_timer()
            safety.stop_event.set()
            monitor_task.cancel()
            with _suppress_cancelled():
                await monitor_task
    finally:
        cleanup_signals()

    elapsed = max(0.0, time.monotonic() - run_start)
    return {
        "mode": "golden_record",
        "timestamp_utc": started_utc,
        "target": target,
        "config": {
            "limit": limit,
            "selected_count": len(selected),
            "safety": safety_config.to_dict(),
        },
        "aborted": safety.aborted,
        "abort_reason": safety.abort_reason,
        "interrupted": safety.interrupted,
        "gpu_guard": safety.gpu_summary(),
        "summary": summarize_stage("golden_record", req_records, elapsed),
        "records": golden_entries,
    }


def _max_prob_diff(probs_a: Any, probs_b: Any) -> float:
    if probs_a is None and probs_b is None:
        return 0.0
    if not isinstance(probs_a, dict) or not isinstance(probs_b, dict):
        return float("inf")
    keys = set(probs_a.keys()) | set(probs_b.keys())
    if not keys:
        return 0.0
    return max(abs(float(probs_a.get(k, 0.0)) - float(probs_b.get(k, 0.0))) for k in keys)


def diff_golden_records(
    record_a: dict[str, Any],
    record_b: dict[str, Any],
    *,
    noul_threshold: float = DEFAULT_DIFF_THRESHOLD,
    score_threshold: float = DEFAULT_DIFF_THRESHOLD,
    prob_threshold: float = DEFAULT_DIFF_THRESHOLD,
    label_a: str = "A",
    label_b: str = "B",
) -> dict[str, Any]:
    """Compare two golden record JSON objects across choice, noul, score, and probabilities."""
    entries_a = {item["index"]: item for item in record_a.get("records", [])}
    entries_b = {item["index"]: item for item in record_b.get("records", [])}
    all_indices = sorted(set(entries_a.keys()) | set(entries_b.keys()))

    payload_hash_mismatches = 0
    missing_records = 0
    error_records = 0
    questions_compared = 0
    choice_total = 0
    choice_mismatches = 0
    noul_diffs: list[float] = []
    score_diffs: list[float] = []
    prob_diffs: list[float] = []
    exceeded: list[dict[str, Any]] = []

    for idx in all_indices:
        a = entries_a.get(idx)
        b = entries_b.get(idx)
        if a is None or b is None:
            missing_records += 1
            exceeded.append(
                {
                    "payload_index": idx,
                    "question_id": "*",
                    "type": "record",
                    "reasons": [f"missing_in_{'A' if a is None else 'B'}"],
                }
            )
            continue

        if a.get("payload_sha256") != b.get("payload_sha256"):
            payload_hash_mismatches += 1
            exceeded.append(
                {
                    "payload_index": idx,
                    "question_id": "*",
                    "type": "record",
                    "reasons": ["payload_sha256_mismatch"],
                }
            )

        if not a.get("ok") or not b.get("ok"):
            error_records += 1
            exceeded.append(
                {
                    "payload_index": idx,
                    "question_id": "*",
                    "type": "record",
                    "reasons": [
                        f"request_failed (A={a.get('status_code')}/{a.get('error')}, "
                        f"B={b.get('status_code')}/{b.get('error')})"
                    ],
                }
            )
            continue

        answers_a = (a.get("response") or {}).get("answers") or {}
        answers_b = (b.get("response") or {}).get("answers") or {}
        qids = sorted(set(answers_a.keys()) | set(answers_b.keys()))

        for qid in qids:
            questions_compared += 1
            ans_a = answers_a.get(qid)
            ans_b = answers_b.get(qid)
            if not isinstance(ans_a, dict) or not isinstance(ans_b, dict):
                exceeded.append(
                    {
                        "payload_index": idx,
                        "question_id": qid,
                        "type": "missing",
                        "reasons": [f"answer_missing_in_{'A' if not isinstance(ans_a, dict) else 'B'}"],
                    }
                )
                continue

            type_a = ans_a.get("type")
            type_b = ans_b.get("type")
            if type_a != type_b:
                exceeded.append(
                    {
                        "payload_index": idx,
                        "question_id": qid,
                        "type": f"{type_a}!={type_b}",
                        "reasons": ["answer_type_mismatch"],
                    }
                )
                continue

            reasons: list[str] = []
            detail: dict[str, Any] = {
                "payload_index": idx,
                "question_id": qid,
                "type": type_a,
            }

            if type_a == "choice":
                choice_total += 1
                ca = ans_a.get("choice")
                cb = ans_b.get("choice")
                p_diff = _max_prob_diff(ans_a.get("probabilities"), ans_b.get("probabilities"))
                if math.isfinite(p_diff):
                    prob_diffs.append(p_diff)
                detail["choice_a"] = ca
                detail["choice_b"] = cb
                detail["max_prob_diff"] = round(p_diff, 6) if math.isfinite(p_diff) else None
                if ca != cb:
                    choice_mismatches += 1
                    reasons.append(f"choice_mismatch ({ca!r} != {cb!r})")
                if p_diff > prob_threshold:
                    reasons.append(f"prob_diff={p_diff:.4f}>{prob_threshold}")

            elif type_a == "noul":
                va = float(ans_a["noul"])
                vb = float(ans_b["noul"])
                n_diff = abs(va - vb)
                noul_diffs.append(n_diff)
                detail["noul_a"] = va
                detail["noul_b"] = vb
                detail["noul_diff"] = round(n_diff, 6)
                if n_diff > noul_threshold:
                    reasons.append(f"noul_diff={n_diff:.4f}>{noul_threshold}")

            elif type_a == "score":
                sa = float(ans_a["score"])
                sb = float(ans_b["score"])
                s_diff = abs(sa - sb)
                score_diffs.append(s_diff)
                p_diff = _max_prob_diff(ans_a.get("probabilities"), ans_b.get("probabilities"))
                if math.isfinite(p_diff):
                    prob_diffs.append(p_diff)
                detail["score_a"] = sa
                detail["score_b"] = sb
                detail["score_diff"] = round(s_diff, 6)
                detail["max_prob_diff"] = round(p_diff, 6) if math.isfinite(p_diff) else None
                if s_diff > score_threshold:
                    reasons.append(f"score_diff={s_diff:.4f}>{score_threshold}")
                if p_diff > prob_threshold:
                    reasons.append(f"prob_diff={p_diff:.4f}>{prob_threshold}")
            else:
                reasons.append(f"unknown_answer_type ({type_a!r})")

            if reasons:
                detail["reasons"] = reasons
                exceeded.append(detail)

    return {
        "mode": "golden_diff",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target": {
            "a": record_a.get("target"),
            "b": record_b.get("target"),
        },
        "config": {
            "file_a": label_a,
            "file_b": label_b,
            "noul_threshold": noul_threshold,
            "score_threshold": score_threshold,
            "prob_threshold": prob_threshold,
        },
        "summary": {
            "payloads_compared": len(all_indices),
            "missing_records": missing_records,
            "payload_hash_mismatches": payload_hash_mismatches,
            "error_records": error_records,
            "questions_compared": questions_compared,
            "choice_total": choice_total,
            "choice_mismatches": choice_mismatches,
            "choice_match_rate": round((choice_total - choice_mismatches) / choice_total, 6)
            if choice_total
            else 1.0,
            "noul_count": len(noul_diffs),
            "noul_max_diff": round(max(noul_diffs), 6) if noul_diffs else 0.0,
            "noul_mean_diff": round(sum(noul_diffs) / len(noul_diffs), 6) if noul_diffs else 0.0,
            "score_count": len(score_diffs),
            "score_max_diff": round(max(score_diffs), 6) if score_diffs else 0.0,
            "score_mean_diff": round(sum(score_diffs) / len(score_diffs), 6) if score_diffs else 0.0,
            "prob_max_diff": round(max(prob_diffs), 6) if prob_diffs else 0.0,
            "prob_mean_diff": round(sum(prob_diffs) / len(prob_diffs), 6) if prob_diffs else 0.0,
            "exceeded_count": len(exceeded),
            "passed": len(exceeded) == 0,
        },
        "exceeded": exceeded,
    }


def _build_load_report(
    *,
    mode: str,
    target: str,
    started_utc: str,
    config: dict[str, Any],
    safety: SafetyController,
    stages: list[dict[str, Any]],
    records: list[RequestRecord],
) -> dict[str, Any]:
    return {
        "mode": mode,
        "timestamp_utc": started_utc,
        "target": target,
        "config": config,
        "aborted": safety.aborted,
        "abort_reason": safety.abort_reason,
        "interrupted": safety.interrupted,
        "total_elapsed_s": round(safety.elapsed_s, 4),
        "gpu_guard": safety.gpu_summary(),
        "stages": stages,
        "requests": [r.to_dict() for r in records],
    }


class _suppress_cancelled:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: type[BaseException] | None, *_: Any) -> bool:
        return exc_type is asyncio.CancelledError


def format_load_summary_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"Mode: {report['mode']} | Target: {report['target']} | Time: {report['timestamp_utc']}"
    )
    if report.get("aborted"):
        lines.append(f"STATUS: ABORTED ({report.get('abort_reason')})")
    else:
        lines.append("STATUS: COMPLETED")

    gpu = report.get("gpu_guard") or {}
    lines.append(
        f"GPU Guard: checks={gpu.get('checks', 0)}, "
        f"min_free_mib={gpu.get('min_free_mib_observed')}, "
        f"max_used_mib={gpu.get('max_used_mib_observed')}, "
        f"threshold={gpu.get('min_free_mib_threshold')} MiB"
    )
    lines.append("")

    headers = (
        "Stage", "Reqs", "Err%", "Req/s", "InTok/s",
        "p50(s)", "p95(s)", "p99(s)", "InTok p50/p90/p99",
    )
    rows: list[tuple[str, ...]] = []
    for st in report.get("stages", []):
        tok_dist = (
            f"{st['actual_input_tokens_p50']:.0f}/"
            f"{st['actual_input_tokens_p90']:.0f}/"
            f"{st['actual_input_tokens_p99']:.0f}"
        )
        rows.append(
            (
                str(st["stage"]),
                str(st["total_requests"]),
                f"{st['error_rate'] * 100:.1f}%",
                f"{st['req_per_s']:.2f}",
                f"{st['input_tokens_per_s']:.1f}",
                f"{st['latency_p50_s']:.3f}",
                f"{st['latency_p95_s']:.3f}",
                f"{st['latency_p99_s']:.3f}",
                tok_dist,
            )
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(vals: Sequence[str]) -> str:
        return "  ".join(v.ljust(widths[i]) if i == 0 else v.rjust(widths[i]) for i, v in enumerate(vals))

    lines.append(fmt_row(headers))
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append(fmt_row(row))
    if not rows:
        lines.append("(no stages completed)")
    return "\n".join(lines)


def format_golden_record_summary(report: dict[str, Any]) -> str:
    st = report["summary"]
    lines = [
        f"Mode: golden_record | Target: {report['target']} | Time: {report['timestamp_utc']}",
        f"STATUS: {'ABORTED (' + str(report.get('abort_reason')) + ')' if report.get('aborted') else 'COMPLETED'}",
        f"Recorded: {st['total_requests']} (ok={st['ok_requests']}, err={st['error_requests']}, "
        f"err_rate={st['error_rate'] * 100:.1f}%)",
        f"Latency: p50={st['latency_p50_s']:.3f}s p95={st['latency_p95_s']:.3f}s p99={st['latency_p99_s']:.3f}s",
        f"Actual input_tokens: p50={st['actual_input_tokens_p50']:.0f} "
        f"p90={st['actual_input_tokens_p90']:.0f} p99={st['actual_input_tokens_p99']:.0f}",
    ]
    return "\n".join(lines)


def format_golden_diff_summary(report: dict[str, Any]) -> str:
    s = report["summary"]
    cfg = report["config"]
    status_text = "PASS" if s["passed"] else f"DIFF_EXCEEDED ({s['exceeded_count']} items)"
    lines = [
        f"Mode: golden_diff | A: {cfg['file_a']} | B: {cfg['file_b']}",
        f"Thresholds: noul>{cfg['noul_threshold']} score>{cfg['score_threshold']} prob>{cfg['prob_threshold']}",
        f"STATUS: {status_text}",
        "",
        f"Payloads compared: {s['payloads_compared']} (missing={s['missing_records']}, "
        f"hash_mismatch={s['payload_hash_mismatches']}, errors={s['error_records']})",
        f"Questions compared: {s['questions_compared']}",
        f"Choice match: {s['choice_total'] - s['choice_mismatches']}/{s['choice_total']} "
        f"({s['choice_match_rate'] * 100:.2f}%)",
        f"Noul diff:  max={s['noul_max_diff']:.4f}  mean={s['noul_mean_diff']:.4f}  (n={s['noul_count']})",
        f"Score diff: max={s['score_max_diff']:.4f}  mean={s['score_mean_diff']:.4f}  (n={s['score_count']})",
        f"Prob diff:  max={s['prob_max_diff']:.4f}  mean={s['prob_mean_diff']:.4f}",
    ]
    exceeded = report.get("exceeded", [])
    if exceeded:
        lines.append("")
        lines.append("Exceeded items:")
        for item in exceeded:
            lines.append(
                f"  payload[{item['payload_index']}] {item['question_id']} ({item['type']}): "
                f"{'; '.join(item.get('reasons', []))}"
            )
    return "\n".join(lines)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _default_output_path(prefix: str, directory: Path | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{prefix}-{stamp}.json"
    return (directory / filename) if directory is not None else Path(filename)


def _parse_headers(raw_headers: Sequence[str] | None, probe: bool) -> dict[str, str]:
    headers: dict[str, str] = {}
    if probe:
        headers["X-Clef-Probe"] = "1"
    for item in raw_headers or ():
        if ":" not in item:
            raise ValueError(f"Invalid --header value {item!r}; expected 'Name: Value'")
        key, val = item.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty header name in {item!r}")
        headers[key] = val.strip()
    return headers


def _add_load_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help=f"Target base URL (default: {DEFAULT_TARGET}).",
    )
    parser.add_argument(
        "--payloads",
        type=Path,
        default=None,
        help="Path to JSONL payloads generated by `gen`. If omitted, generates payloads in memory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for arrival pacing and fallback payload generation (default: 42).",
    )
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        help="Extra HTTP header as 'Name: Value' (repeatable).",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Send X-Clef-Probe: 1 header (useful when targeting the API facade).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output JSON report path (default: timestamped file in current directory).",
    )
    # Mandatory safety limits (tunable, cannot be disabled)
    parser.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_DURATION,
        help=f"Total runtime cap in seconds, > 0 (default: {DEFAULT_MAX_DURATION}).",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=DEFAULT_MAX_REQUESTS,
        help=f"Total request cap across the run, >= 1 (default: {DEFAULT_MAX_REQUESTS}).",
    )
    parser.add_argument(
        "--abort-window",
        type=float,
        default=DEFAULT_ABORT_WINDOW,
        help=f"Rolling abort evaluation window in seconds, > 0 (default: {DEFAULT_ABORT_WINDOW}).",
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=DEFAULT_MAX_ERROR_RATE,
        help=f"Abort if rolling error rate exceeds this ratio in (0, 1] (default: {DEFAULT_MAX_ERROR_RATE}).",
    )
    parser.add_argument(
        "--max-p95",
        type=float,
        default=DEFAULT_MAX_P95,
        help=f"Abort if rolling p95 latency exceeds this many seconds, > 0 (default: {DEFAULT_MAX_P95}).",
    )
    parser.add_argument(
        "--abort-min-samples",
        type=int,
        default=DEFAULT_ABORT_MIN_SAMPLES,
        help=f"Minimum samples in rolling window before checking error rate, >= 1 (default: {DEFAULT_ABORT_MIN_SAMPLES}).",
    )
    parser.add_argument(
        "--gpu-guard",
        action="store_true",
        default=True,
        help="GPU free-VRAM monitor (always enabled; aborts on < --gpu-min-free-mib or nvidia-smi failure).",
    )
    parser.add_argument(
        "--gpu-min-free-mib",
        type=int,
        default=DEFAULT_GPU_MIN_FREE_MIB,
        help=f"Minimum free GPU VRAM in MiB before aborting, >= 1 (default: {DEFAULT_GPU_MIN_FREE_MIB}).",
    )
    parser.add_argument(
        "--gpu-check-interval",
        type=float,
        default=DEFAULT_GPU_CHECK_INTERVAL,
        help=f"GPU guard polling interval in seconds, > 0 (default: {DEFAULT_GPU_CHECK_INTERVAL}).",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=f"Per-request HTTP timeout in seconds, > 0 (default: {DEFAULT_REQUEST_TIMEOUT}).",
    )


def _safety_config_from_args(args: argparse.Namespace) -> SafetyConfig:
    cfg = SafetyConfig(
        max_duration_s=args.max_duration,
        max_requests=args.max_requests,
        abort_window_s=args.abort_window,
        max_error_rate=args.max_error_rate,
        max_p95_s=args.max_p95,
        abort_min_samples=args.abort_min_samples,
        gpu_min_free_mib=args.gpu_min_free_mib,
        gpu_check_interval_s=args.gpu_check_interval,
        request_timeout_s=args.request_timeout,
    )
    cfg.validate()
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clef_bench.py",
        description="Safe load benchmarking and golden diff tool for Clef-Flash /v1/systemone.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # gen
    p_gen = sub.add_parser("gen", help="Generate unique SystemOneRequest payloads as JSONL.")
    p_gen.add_argument("-n", "--count", type=int, default=500, help="Number of unique payloads (default: 500).")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_gen.add_argument("-o", "--output", type=Path, default=Path("payloads.jsonl"), help="Output JSONL path.")
    p_gen.add_argument("--min-tokens", type=int, default=120, help="Minimum target input tokens before scaling (default: 120).")
    p_gen.add_argument("--max-tokens", type=int, default=3600, help="Maximum target input tokens before scaling (default: 3600).")
    p_gen.add_argument(
        "--token-scale",
        type=float,
        default=DEFAULT_TOKEN_SCALE,
        help=(
            f"Multiplier applied to sampled target tokens before chars/4 sizing "
            f"(default: {DEFAULT_TOKEN_SCALE}, calibrated against llama.cpp usage.input_tokens)."
        ),
    )

    # sweep
    p_sweep = sub.add_parser("sweep", help="Closed-loop concurrency sweep benchmark.")
    _add_load_common_args(p_sweep)
    p_sweep.add_argument(
        "--concurrency",
        default=DEFAULT_CONCURRENCY,
        help=f"Comma-separated concurrency levels (default: {DEFAULT_CONCURRENCY}).",
    )
    p_sweep.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_SWEEP_DURATION,
        help=f"Seconds to run each concurrency level (default: {DEFAULT_SWEEP_DURATION}).",
    )

    # open
    p_open = sub.add_parser("open", help="Open-loop Poisson or burst-profile benchmark.")
    _add_load_common_args(p_open)
    p_open.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_OPEN_RATE,
        help=f"Poisson arrival rate in req/s (default: {DEFAULT_OPEN_RATE}; ignored with --burst-profile).",
    )
    p_open.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_OPEN_DURATION,
        help=f"Dispatch duration in seconds (default: {DEFAULT_OPEN_DURATION}).",
    )
    p_open.add_argument(
        "--burst-profile",
        action="store_true",
        help="Sample arrivals per second from the measured production burst distribution (p50=2, p90=6, p99=8, max=21).",
    )

    # golden
    p_golden = sub.add_parser("golden", help="Record and diff golden responses.")
    golden_sub = p_golden.add_subparsers(dest="golden_command", required=True)

    p_grec = golden_sub.add_parser("record", help="Sequentially send fixed payloads and record responses.")
    _add_load_common_args(p_grec)
    p_grec.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_GOLDEN_LIMIT,
        help=f"Maximum number of payloads to send (default: {DEFAULT_GOLDEN_LIMIT}; 0 = all).",
    )

    p_gdiff = golden_sub.add_parser("diff", help="Compare two golden record JSON files.")
    p_gdiff.add_argument("file_a", type=Path, help="First golden record JSON file.")
    p_gdiff.add_argument("file_b", type=Path, help="Second golden record JSON file.")
    p_gdiff.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_DIFF_THRESHOLD,
        help=f"Default diff threshold for noul, score, and probabilities (default: {DEFAULT_DIFF_THRESHOLD}).",
    )
    p_gdiff.add_argument("--noul-threshold", type=float, default=None, help="Override noul diff threshold.")
    p_gdiff.add_argument("--score-threshold", type=float, default=None, help="Override score diff threshold.")
    p_gdiff.add_argument("--prob-threshold", type=float, default=None, help="Override probability diff threshold.")
    p_gdiff.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON report path (default: golden-diff-*.json in file_a's directory).",
    )

    return parser


def _parse_concurrency_list(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        val = int(stripped)
        if val < 1:
            raise ValueError(f"Concurrency must be >= 1, got {val}")
        values.append(val)
    if not values:
        raise ValueError("At least one concurrency level is required")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "gen":
            payloads = generate_payloads(
                count=args.count,
                seed=args.seed,
                min_tokens=args.min_tokens,
                max_tokens=args.max_tokens,
                token_scale=args.token_scale,
            )
            write_payloads_jsonl(args.output, payloads)
            est = [estimate_payload_tokens(p) for p in payloads]
            q_counts = {"choice": 0, "noul": 0, "score": 0}
            for p in payloads:
                for q in p["questions"].values():
                    q_counts[q["type"]] += 1
            print(
                f"Generated {len(payloads)} unique payloads (token_scale={args.token_scale}) -> {args.output}\n"
                f"Raw chars/4 estimate: min={min(est)} p50={percentile(est, 50):.0f} "
                f"p90={percentile(est, 90):.0f} p99={percentile(est, 99):.0f} max={max(est)}\n"
                f"Question totals: choice={q_counts['choice']} noul={q_counts['noul']} score={q_counts['score']}"
            )
            return 0

        if args.command == "sweep":
            safety_cfg = _safety_config_from_args(args)
            concurrencies = _parse_concurrency_list(args.concurrency)
            headers = _parse_headers(args.header, args.probe)
            payloads = (
                load_payloads_jsonl(args.payloads)
                if args.payloads is not None
                else generate_payloads(count=500, seed=args.seed)
            )
            report = asyncio.run(
                run_sweep(
                    target=args.target,
                    payloads=payloads,
                    concurrencies=concurrencies,
                    duration_per_level_s=args.duration,
                    safety_config=safety_cfg,
                    headers=headers,
                )
            )
            out_path = args.output or _default_output_path("bench-sweep")
            _write_json(out_path, report)
            print(format_load_summary_table(report))
            print(f"\nReport written to: {out_path}")
            return 130 if report.get("interrupted") else (2 if report.get("aborted") else 0)

        if args.command == "open":
            safety_cfg = _safety_config_from_args(args)
            headers = _parse_headers(args.header, args.probe)
            payloads = (
                load_payloads_jsonl(args.payloads)
                if args.payloads is not None
                else generate_payloads(count=500, seed=args.seed)
            )
            report = asyncio.run(
                run_open(
                    target=args.target,
                    payloads=payloads,
                    duration_s=args.duration,
                    rate_rps=args.rate,
                    burst_profile=args.burst_profile,
                    seed=args.seed,
                    safety_config=safety_cfg,
                    headers=headers,
                )
            )
            out_path = args.output or _default_output_path("bench-open")
            _write_json(out_path, report)
            print(format_load_summary_table(report))
            print(f"\nReport written to: {out_path}")
            return 130 if report.get("interrupted") else (2 if report.get("aborted") else 0)

        if args.command == "golden":
            if args.golden_command == "record":
                safety_cfg = _safety_config_from_args(args)
                headers = _parse_headers(args.header, args.probe)
                payloads = (
                    load_payloads_jsonl(args.payloads)
                    if args.payloads is not None
                    else generate_payloads(
                        count=max(1, args.limit or DEFAULT_GOLDEN_LIMIT), seed=args.seed
                    )
                )
                report = asyncio.run(
                    run_golden_record(
                        target=args.target,
                        payloads=payloads,
                        limit=args.limit,
                        safety_config=safety_cfg,
                        headers=headers,
                    )
                )
                out_path = args.output or _default_output_path("golden-record")
                _write_json(out_path, report)
                print(format_golden_record_summary(report))
                print(f"\nRecord written to: {out_path}")
                return 130 if report.get("interrupted") else (2 if report.get("aborted") else 0)

            if args.golden_command == "diff":
                rec_a = json.loads(args.file_a.read_text(encoding="utf-8"))
                rec_b = json.loads(args.file_b.read_text(encoding="utf-8"))
                noul_th = args.threshold if args.noul_threshold is None else args.noul_threshold
                score_th = args.threshold if args.score_threshold is None else args.score_threshold
                prob_th = args.threshold if args.prob_threshold is None else args.prob_threshold
                report = diff_golden_records(
                    rec_a,
                    rec_b,
                    noul_threshold=noul_th,
                    score_threshold=score_th,
                    prob_threshold=prob_th,
                    label_a=str(args.file_a),
                    label_b=str(args.file_b),
                )
                out_path = args.output or _default_output_path("golden-diff", directory=args.file_a.parent)
                _write_json(out_path, report)
                print(format_golden_diff_summary(report))
                print(f"\nDiff written to: {out_path}")
                return 0 if report["summary"]["passed"] else 1

        parser.error(f"Unknown command: {args.command}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
