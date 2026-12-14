# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-operation telemetry for MooncakeStoreConnector.

Records one row per Mooncake RPC (``save_exists``, ``save_put``, ``load_get``,
``lookup_exists``) with duration, key/byte counts, status, and failed-key
count. Exposed to the logger via ``KVConnectorLogging`` and to Prometheus
via ``MooncakeStorePromMetrics``.
"""

import threading
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from prometheus_client import Gauge

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank = max(
        0, min(len(sorted_values) - 1, int(percentile * len(sorted_values) - 1e-12))
    )
    return sorted_values[rank]


@dataclass
class MooncakeStoreConnectorStats(KVConnectorStats):
    """Serializable Mooncake store communication telemetry."""

    def __post_init__(self):
        if not self.data:
            self.reset()

    def reset(self):
        self.data: dict[str, list[dict[str, int | float | str]]] = {}

    def is_empty(self) -> bool:
        return not self.data

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if other.is_empty():
            return self
        for operation, records in other.data.items():
            self.data.setdefault(operation, []).extend(records)
        return self

    def reduce(self) -> dict[str, int | float]:
        reduced: dict[str, int | float] = {}
        for operation, records in sorted(self.data.items()):
            if not records:
                continue
            if operation == "resources":
                for resource in {key for record in records for key in record}:
                    reduced[f"{resource}_worker_max"] = max(
                        int(record.get(resource, 0)) for record in records
                    )
                continue
            if operation == "lookup_diag":
                for record in records:
                    kind = record["kind"]
                    if kind in ("admit", "worker", "event"):
                        reason = record.get("reason", record.get("event"))
                        key = f"lookup_{kind}_{reason}"
                        reduced[key] = reduced.get(key, 0) + 1
                    elif kind == "lost":
                        key = "lookup_dropped_events"
                        reduced[key] = reduced.get(key, 0) + int(record["value"])
                continue
            durations = [float(record["duration_seconds"]) for record in records]
            reduced[f"{operation}_count"] = len(records)
            reduced[f"{operation}_avg_ms"] = round(fmean(durations) * 1e3, 3)
            reduced[f"{operation}_p90_ms"] = round(
                _nearest_rank_percentile(durations, 0.9) * 1e3, 3
            )
            reduced[f"{operation}_total_keys"] = sum(
                int(record["num_keys"]) for record in records
            )
            reduced[f"{operation}_total_bytes"] = sum(
                int(record["num_bytes"]) for record in records
            )
            reduced[f"{operation}_failed_keys"] = sum(
                int(record["num_failed_keys"]) for record in records
            )
            reduced[f"{operation}_error_count"] = sum(
                1 for record in records if record["status"] == "error"
            )
        return reduced

    def record_operation(
        self,
        operation: str,
        duration_seconds: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        self.data.setdefault(operation, []).append(
            {
                "duration_seconds": duration_seconds,
                "num_keys": num_keys,
                "num_bytes": num_bytes,
                "status": status,
                "num_failed_keys": num_failed_keys,
            }
        )


class LookupTelemetry:
    """Small per-process buffer. No request identifiers cross the stats boundary."""

    def __init__(self):
        self._lock = threading.Lock()
        self._rows = []
        self._lost = 0

    def add(self, kind, **values):
        with self._lock:
            if len(self._rows) < 4096:
                self._rows.append(dict(kind=kind, **values))
            else:
                self._lost += 1

    def drain(self):
        with self._lock:
            rows, self._rows = self._rows, []
            lost, self._lost = self._lost, 0
        if lost:
            rows.append(dict(kind="lost", value=lost))
        return rows


class MooncakeStorePromMetrics(KVConnectorPromMetrics):
    """Prometheus metrics for Mooncake store communication."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        metric_labelnames = labelnames + ["operation", "status"]
        self._metric_cache: dict[tuple[int, str, str], dict[str, PromMetric]] = {}
        self._resource_gauge: Gauge | None = None

        self._histogram_operation_time = self._histogram_cls(
            name="vllm:mooncake_store_operation_time_seconds",
            documentation="Histogram of Mooncake store communication time.",
            buckets=[
                1e-3,
                5e-3,
                1e-2,
                5e-2,
                1e-1,
                2e-1,
                3e-1,
                4e-1,
                5e-1,
                7.5e-1,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
            ],
            labelnames=metric_labelnames,
        )
        self._counter_operation_calls = self._counter_cls(
            name="vllm:mooncake_store_operation_total",
            documentation="Number of Mooncake store communication operations.",
            labelnames=metric_labelnames,
        )
        self._counter_operation_keys = self._counter_cls(
            name="vllm:mooncake_store_operation_keys_total",
            documentation="Number of Mooncake store keys touched by operations.",
            labelnames=metric_labelnames,
        )
        self._counter_operation_bytes = self._counter_cls(
            name="vllm:mooncake_store_operation_bytes_total",
            documentation="Number of bytes transferred by Mooncake store operations.",
            labelnames=metric_labelnames,
        )
        self._counter_failed_keys = self._counter_cls(
            name="vllm:mooncake_store_operation_failed_keys_total",
            documentation="Number of Mooncake store keys that failed in operations.",
            labelnames=metric_labelnames,
        )

        # Only register on first diagnostic payload (Prefill only).
        self._diag: dict[str, PromMetric] = {}

    def _init_lookup_diag(self):
        def metric(cls, suffix, help_text, *extra, **kwargs):
            return cls(
                name="vllm:mooncake_lookup_" + suffix,
                documentation=help_text,
                labelnames=self._labelnames + list(extra),
                **kwargs,
            )

        count, hist = self._counter_cls, self._histogram_cls
        self._diag = {
            "admit": metric(
                count,
                "admissions_total",
                "First P allocation per request, before async GET.",
                "reason",
                "size",
            ),
            "tokens": metric(
                count,
                "remainder_tokens_total",
                "Aligned suffix outside L1 and planned L2 at first allocation.",
                "reason",
                "size",
            ),
            "event": metric(
                count,
                "client_events_total",
                "Client lifecycle events, including retries.",
                "event",
            ),
            "worker": metric(
                count,
                "worker_stops_total",
                "Worker lookups by stop condition, including discarded attempts.",
                "reason",
            ),
            "left": metric(
                count,
                "worker_remaining_tokens_total",
                "Unconfirmed aligned suffix at worker stop.",
                "reason",
            ),
            "error": metric(
                count,
                "item_errors_total",
                "Non-boolean Store replies in the first incomplete chunk.",
            ),
            "later": metric(
                count,
                "present_after_gap_tokens_total",
                "Tokens in complete chunks after a gap in the same batch.",
                "reason",
            ),
            "gap": metric(
                hist,
                "first_gap_missing_components",
                "Zero-valued components at the first gap without item errors.",
                buckets=[1, 2, 3, 4, 5, 6, 7, 8],
            ),
            "time": metric(
                hist,
                "seconds",
                "Timing of lookup stages, in seconds.",
                "stage",
                buckets=[
                    0.0005,
                    0.001,
                    0.005,
                    0.01,
                    0.025,
                    0.05,
                    0.1,
                    0.2,
                    0.4,
                    0.8,
                    1,
                    1.5,
                    2,
                    5,
                ],
            ),
            "depth": metric(
                hist,
                "pending_at_submit",
                "Outstanding slots before submit or rejection, excluding polls.",
                buckets=[0, 1, 2, 4, 8, 16, 24, 28, 31, 32],
            ),
            "slots": metric(
                self._gauge_cls,
                "slots",
                "Last scheduler sample of outstanding lookup work.",
                "state",
                multiprocess_mode="mostrecent",
            ),
            "lost": metric(
                count,
                "dropped_events_total",
                "Diagnostic records dropped at the emitter buffer limit.",
            ),
        }
        for labels in self.per_engine_labelvalues.values():
            self._diag["lost"].labels(*labels)
            self._diag["error"].labels(*labels)
            for event in (
                "submitted",
                "sent",
                "replied",
                "queue_full",
                "full_with_ready",
                "wait_timeout",
                "cooldown",
                "ipc_error",
                "ipc_timeout",
                "discarded_ready",
                "detached",
                "cancelled",
                "invalid",
                "closed",
            ):
                self._diag["event"].labels(*labels, event)
            for reason in ("gap", "item_error"):
                self._diag["later"].labels(*labels, reason)
            for size in ("lt100k", "ge100k"):
                for reason in (
                    "queue_full",
                    "cooldown",
                    "wait_timeout",
                    "ipc_timeout",
                    "ipc_error",
                    "no_hit",
                    "load",
                    "ineligible",
                    "short",
                    "no_increment",
                    "below_window",
                    "skip_read",
                    "invalid",
                    "unaligned",
                    "not_selected",
                    "closed",
                ):
                    for key in ("admit", "tokens"):
                        self._diag[key].labels(*labels, reason, size)
            for reason in ("budget", "item_error", "exception", "gap", "complete"):
                self._diag["worker"].labels(*labels, reason)
                self._diag["left"].labels(*labels, reason)

    def _observe_lookup_diag(self, records, engine_idx):
        if not self._diag:
            self._init_lookup_diag()
        labels = self.per_engine_labelvalues[engine_idx]

        def get(key, *extra):
            return self._diag[key].labels(*labels, *extra)

        for row in records:
            kind = row["kind"]
            if kind == "admit":
                pair = row["reason"], row["size"]
                get("admit", *pair).inc()
                get("tokens", *pair).inc(row["left"])
            elif kind == "worker":
                get("worker", row["reason"]).inc()
                get("left", row["reason"]).inc(row["left"])
                if "later" in row:
                    get("later", row["reason"]).inc(row["later"])
                if row.get("missing", 0):
                    get("gap").observe(row["missing"])
            elif kind == "event":
                get("event", row["event"]).inc()
            elif kind == "slots":
                for state in ("pending", "ready", "inflight"):
                    get("slots", state).set(row[state])
            elif kind == "time":
                get("time", row["stage"]).observe(row["value"])
            elif kind == "depth":
                get("depth").observe(row["value"])
            elif kind in ("lost", "error"):
                get(kind).inc(row["value"])

    def _get_metrics(
        self,
        engine_idx: int,
        operation: str,
        status: str,
    ) -> dict[str, PromMetric]:
        cache_key = (engine_idx, operation, status)
        if cache_key not in self._metric_cache:
            label_values = self.per_engine_labelvalues[engine_idx] + [operation, status]
            self._metric_cache[cache_key] = {
                "time": self._histogram_operation_time.labels(*label_values),
                "calls": self._counter_operation_calls.labels(*label_values),
                "keys": self._counter_operation_keys.labels(*label_values),
                "bytes": self._counter_operation_bytes.labels(*label_values),
                "failed_keys": self._counter_failed_keys.labels(*label_values),
            }
        return self._metric_cache[cache_key]

    def observe(self, transfer_stats_data: dict[str, Any] | None, engine_idx: int = 0):
        if not transfer_stats_data:
            return
        for operation, records in transfer_stats_data.items():
            assert isinstance(records, list)
            if operation == "lookup_diag":
                self._observe_lookup_diag(records, engine_idx)
                continue
            if operation == "resources":
                if self._resource_gauge is None:
                    self._resource_gauge = self._gauge_cls(
                        name="vllm:mooncake_store_resources",
                        documentation="Store queue and pins per engine.",
                        multiprocess_mode="mostrecent",
                        labelnames=self._labelnames + ["resource"],
                    )
                for resource in (
                    "pending_jobs",
                    "pending_bytes",
                    "unhealthy_workers",
                    "pinned_jobs",
                    "pinned_blocks",
                    "pinned_bytes",
                ):
                    self._resource_gauge.labels(
                        *self.per_engine_labelvalues[engine_idx], resource
                    ).set(sum(int(record.get(resource, 0)) for record in records))
                continue
            for record in records:
                assert isinstance(record, dict)
                status = str(record["status"])
                metrics = self._get_metrics(engine_idx, operation, status)
                metrics["time"].observe(float(record["duration_seconds"]))
                metrics["calls"].inc()
                metrics["keys"].inc(int(record["num_keys"]))
                metrics["bytes"].inc(int(record["num_bytes"]))
                metrics["failed_keys"].inc(int(record["num_failed_keys"]))
