"""Two-thread scheduling: FIFO window batches, event priority only within a batch."""

import json
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from threading import Lock, Thread

from integrations.stream_agent.core import batch_review_groups, group_candidates
from integrations.video_window_policy import (
    MAX_MERGES_PER_BATCH,
    MAX_PROCESSING_SECONDS,
    MAX_SOURCE_WINDOWS,
)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


class WindowPipeline:
    """Discovery runs in the caller; one consumer independently verifies immutable tasks.

    State is local and durable. Pending work is retained, not discarded when the
    verifier is slower or its configured execution budget has been reached.
    """

    def __init__(
        self,
        folder,
        cards,
        verify,
        max_verifications=10,
        merge_pending=False,
        merge_limit=MAX_PROCESSING_SECONDS,
    ):
        self.folder, self.cards, self.verify = Path(folder), cards, verify
        if max_verifications < 0:
            raise ValueError("Negative verification budget")
        self.max_verifications = max_verifications
        if not 1 <= merge_limit <= MAX_PROCESSING_SECONDS:
            raise ValueError("Merged windows must fit the 22-second tool contract")
        self.merge_pending, self.merge_limit = merge_pending, merge_limit
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock, self.fifo = Lock(), Queue()
        index = self.folder / "discovery-index.json"
        self.records = json.loads(index.read_text())["windows"] if index.exists() else []
        queue = self.folder / "queue.json"
        self.tasks = json.loads(queue.read_text()) if queue.exists() else []
        self.events = (
            json.loads((self.folder / "scheduling.json").read_text())
            if (self.folder / "scheduling.json").exists()
            else []
        )
        self.worker_error = None
        self.sequence = max((t.get("execution_sequence", 0) for t in self.tasks), default=0)

    def event(self, kind, **fields):
        # Caller holds lock. Both wall time and process-monotonic time are retained.
        self.events.append(
            {
                "sequence": len(self.events) + 1,
                "kind": kind,
                "at": datetime.now(timezone.utc).isoformat(),
                "monotonic": time.monotonic(),
                **fields,
            }
        )
        atomic_json(self.folder / "scheduling.json", self.events)

    def persist(self):
        atomic_json(self.folder / "queue.json", self.tasks)
        atomic_json(
            self.folder / "discovery-index.json",
            {"windows": self.records, "candidates": [c for r in self.records for c in r["candidates"]]},
        )
        atomic_json(
            self.folder / "pipeline-status.json",
            {
                "scheduling": "window_fifo_priority_within_window",
                "scan_windows": len(self.records),
                "queued": sum(t["status"] in ("queued", "reserved") for t in self.tasks),
                "running": sum(t["status"] == "running" for t in self.tasks),
                "completed": sum(
                    t["status"] not in ("queued", "reserved", "running", "deferred_budget")
                    for t in self.tasks
                ),
                "merged_windows": sum(e["kind"] == "pending_windows_merged" for e in self.events),
                "deferred_budget": sum(t["status"] == "deferred_budget" for t in self.tasks),
            },
        )

    def emit(self, record):
        window = record["window"]
        if not 0 < window["end"] - window["start"] <= MAX_PROCESSING_SECONDS:
            raise ValueError("Discovery window exceeds the 22-second processing contract")
        if self.records and window["available_at"] < self.records[-1]["window"]["available_at"]:
            raise ValueError("Discovery must arrive in video-time order")
        if any(r["window"]["id"] == window["id"] for r in self.records):
            return
        for c in record["candidates"]:
            if (
                c["window_ref"] != window["id"]
                or c["start"] != window["start"]
                or c["end"] != window["end"]
                or c["available_at"] != window["available_at"]
            ):
                raise ValueError("Candidate does not belong to the current immutable window")
        tasks = batch_review_groups(group_candidates(record["candidates"]))
        by_id = {c["reference"]["id"]: c for c in self.cards}
        for task in tasks:
            if task["event_ref"] != by_id[task["event_ref"]["id"]]["reference"]:
                raise ValueError("Unknown event-card version")
        tasks.sort(
            key=lambda t: (
                by_id[t["event_ref"]["id"]]["content"]["priority"] or "未分级",
                t["event_ref"]["id"],
            )
        )
        with self.lock:
            previous = self.records[-1]["window"] if self.records else None
            root, merged = window["id"], None
            if self.merge_pending and tasks and previous and previous["scene_id"] == window["scene_id"]:
                possible = [
                    t for t in self.tasks if previous["id"] in t.get("source_window_refs", [t["batch_ref"]])
                ]
                if possible:
                    target = [t for t in self.tasks if t["batch_ref"] == possible[0]["batch_ref"]]
                    if (
                        all(t["status"] == "queued" and not t.get("execution_sequence") for t in target)
                        and len(target[0].get("source_window_refs", [target[0]["batch_ref"]]))
                        < MAX_SOURCE_WINDOWS
                        and all(t.get("merge_revision", 0) < MAX_MERGES_PER_BATCH for t in target)
                        and window["start"] <= target[0]["end"]
                        and window["end"] - target[0]["start"] <= self.merge_limit
                        and {t["event_ref"]["id"] for t in target} & {t["event_ref"]["id"] for t in tasks}
                    ):
                        root = target[0]["batch_ref"]
                        before = {"start": target[0]["start"], "end": target[0]["end"]}
                        refs = list(
                            dict.fromkeys([*target[0].get("source_window_refs", [root]), window["id"]])
                        )
                        for incoming in tasks:
                            existing = next(
                                (t for t in target if t["event_ref"] == incoming["event_ref"]), None
                            )
                            if existing:
                                existing["candidate_refs"].extend(incoming["candidate_refs"])
                                existing["review_group_refs"].extend(incoming["review_group_refs"])
                            else:
                                incoming.update(
                                    batch_ref=root,
                                    batch_sequence=target[0]["batch_sequence"],
                                    priority=by_id[incoming["event_ref"]["id"]]["content"]["priority"],
                                )
                                target.append(incoming)
                                self.tasks.append(incoming)
                        target.sort(key=lambda t: (t["priority"] or "未分级", t["event_ref"]["id"]))
                        for rank, t in enumerate(target, 1):
                            t.update(
                                start=before["start"],
                                end=window["end"],
                                available_at=window["available_at"],
                                source_window_refs=list(refs),
                                within_batch_rank=rank,
                                merge_revision=t.get("merge_revision", 0) + 1,
                            )
                        tasks = target
                        merged = {
                            "batch_ref": root,
                            "window_refs": refs,
                            "before": before,
                            "after": {"start": before["start"], "end": window["end"]},
                            "task_refs": [t["id"] for t in target],
                            "merge_limit_seconds": self.merge_limit,
                            "max_merges_per_batch": MAX_MERGES_PER_BATCH,
                            "rule": "two consecutive overlapping windows, same scene, shared event card, all tasks unstarted; at most one merge",
                        }
            self.records.append(deepcopy(record))
            if merged is None:
                for rank, task in enumerate(tasks, 1):
                    task.update(
                        batch_ref=root,
                        batch_sequence=len(self.records),
                        source_window_refs=[window["id"]],
                        priority=by_id[task["event_ref"]["id"]]["content"]["priority"],
                        within_batch_rank=rank,
                    )
                self.tasks.extend(tasks)
            self.event(
                "window_discovered",
                window_ref=window["id"],
                start=window["start"],
                end=window["end"],
                task_refs=[t["id"] for t in tasks],
                observation_status=record["status"],
            )
            if merged:
                self.event("pending_windows_merged", **merged)
            self.persist()
        if tasks and not merged:
            self.fifo.put(root)

    def consume(self):
        try:
            while True:
                batch_ref = self.fifo.get()
                if batch_ref is None:
                    return
                with self.lock:
                    batch = sorted(
                        [t for t in self.tasks if t["batch_ref"] == batch_ref],
                        key=lambda t: (t["priority"] or "未分级", t["event_ref"]["id"]),
                    )
                    # Reserve the entire window before its first task starts. Producers
                    # cannot extend another task in this batch during verification.
                    for t in batch:
                        if t["status"] in ("queued", "reserved", "running"):
                            t["status"] = "reserved"
                    self.persist()
                for task in batch:
                    identifier = task["id"]
                    with self.lock:
                        task = next(t for t in self.tasks if t["id"] == identifier)
                        result_path = self.folder / "jobs" / identifier / "result.json"
                        if result_path.exists():
                            saved = json.loads(result_path.read_text())
                            task["status"] = saved["queue_status"]
                            self.persist()
                            continue
                        started = sum(t.get("execution_sequence", 0) > 0 for t in self.tasks)
                        if not task.get("execution_sequence") and started >= self.max_verifications:
                            task["status"] = "deferred_budget"
                            self.event(
                                "verification_deferred", task_ref=identifier, reason="execution budget"
                            )
                            self.persist()
                            continue
                        self.sequence += 1
                        task.update(
                            status="running",
                            execution_sequence=self.sequence,
                            verification_started_at=datetime.now(timezone.utc).isoformat(),
                        )
                        self.event(
                            "verification_started",
                            task_ref=identifier,
                            batch_ref=task["batch_ref"],
                            execution_sequence=self.sequence,
                        )
                        self.persist()
                        frozen = deepcopy(task)
                    try:
                        result, status = self.verify(frozen)
                    except Exception as exc:
                        result, status = (
                            {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:700]},
                            "error",
                        )
                    with self.lock:
                        atomic_json(result_path, {**result, "queue_status": status})
                        task.update(
                            status=status, verification_finished_at=datetime.now(timezone.utc).isoformat()
                        )
                        self.event("verification_finished", task_ref=identifier, status=status)
                        self.persist()
        except BaseException as exc:
            self.worker_error = exc

    def run(self, schedule, discover):
        worker = Thread(target=self.consume, name="window-verifier")
        worker.start()
        # Restore pending batches in their original order; never rebuild completed task identities.
        for batch_ref in dict.fromkeys(
            t["batch_ref"] for t in sorted(self.tasks, key=lambda t: t["batch_sequence"])
        ):
            self.fifo.put(batch_ref)
        seen = {r["window"]["id"] for r in self.records}
        error = None
        try:
            for window in schedule:
                if self.worker_error:
                    raise RuntimeError("Verification worker failed") from self.worker_error
                if window["id"] not in seen:
                    with self.lock:
                        self.event(
                            "discovery_started",
                            window_ref=window["id"],
                            start=window["start"],
                            end=window["end"],
                        )
                    self.emit(discover(window))
        except BaseException as exc:
            error = exc
        finally:
            with self.lock:
                self.event("discovery_stopped", status="error" if error else "completed")
            self.fifo.put(None)
            worker.join()
        if self.worker_error:
            raise RuntimeError(
                "Verification worker failed; pending tasks remain on disk"
            ) from self.worker_error
        if error:
            raise error
        return deepcopy(self.tasks)
