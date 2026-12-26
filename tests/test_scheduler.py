import json
from copy import deepcopy
from threading import Event

import pytest

from integrations.stream_agent.core import load_cards
from integrations.stream_agent.scheduler import WindowPipeline


def observation(number, events):
    cards = {c["content"]["key"]: c for c in load_cards()["cards"]}
    window = {
        "id": f"w{number}",
        "scene_id": 0,
        "start": number * 4,
        "end": number * 4 + 8,
        "available_at": number * 4 + 8,
    }
    return {
        "status": "completed",
        "window": window,
        "observations": [],
        "frames": [],
        "candidates": [
            {
                "id": f"w{number}-{i}",
                "event_ref": cards[e]["reference"],
                "event_id": cards[e]["reference"]["id"],
                "window_ref": window["id"],
                "scene_id": 0,
                "start": window["start"],
                "end": window["end"],
                "available_at": window["end"],
                "bbox": [0.1 + i * 0.1, 0.1, 0.4 + i * 0.1, 0.7],
            }
            for i, e in enumerate(events)
        ],
    }


def test_producer_continues_while_verifier_is_blocked_and_priority_is_window_local(tmp_path):
    records = [observation(0, ["helmet", "parking", "parking"]), observation(1, ["fight"])]
    started, discovery_continued = Event(), Event()
    calls = []

    def verify(task):
        calls.append((task["batch_ref"], task["event_ref"]["id"].rsplit(".", 1)[-1]))
        if len(calls) == 1:
            started.set()
            assert discovery_continued.wait(3), "Discovery was incorrectly blocked by verification"
        return {"status": "completed", "final": {"state": "clear"}}, "not_supported"

    def discover(window):
        if window["id"] == "w1":
            assert started.wait(3), "Verification only started after discovery finished"
            discovery_continued.set()
        return deepcopy(next(r for r in records if r["window"]["id"] == window["id"]))

    pipeline = WindowPipeline(tmp_path, load_cards()["cards"], verify)
    tasks = pipeline.run([r["window"] for r in records], discover)
    assert calls == [("w0", "parking"), ("w0", "helmet"), ("w1", "fight")]
    assert tasks[0]["candidate_refs"] == ["w0-1", "w0-2"]
    assert [(t["start"], t["end"]) for t in tasks] == [(0, 8), (0, 8), (4, 12)]
    events = pipeline.events
    before = next(e["sequence"] for e in events if e["kind"] == "verification_started")
    after = next(
        e["sequence"] for e in events if e["kind"] == "window_discovered" and e["window_ref"] == "w1"
    )
    assert before < after
    # Restore the exact same task identities, without another model/tool execution.
    restored = WindowPipeline(
        tmp_path, load_cards()["cards"], lambda t: pytest.fail("completed task repeated")
    )
    assert [
        t["id"]
        for t in restored.run([r["window"] for r in records], lambda w: pytest.fail("window repeated"))
    ] == [t["id"] for t in tasks]


def test_budget_deferred_and_failed_windows_remain_visible(tmp_path):
    records = [
        observation(0, ["parking", "helmet"]),
        {**observation(1, []), "status": "error", "needs_revisit": True},
    ]
    pipeline = WindowPipeline(
        tmp_path,
        load_cards()["cards"],
        lambda t: (_ for _ in ()).throw(ValueError("model failure")),
        max_verifications=1,
    )
    tasks = pipeline.run([r["window"] for r in records], lambda w: deepcopy(records[int(w["id"][1:])]))
    assert [t["status"] for t in tasks] == ["error", "deferred_budget"]
    assert pipeline.records[1]["needs_revisit"]
    saved = json.loads((tmp_path / "jobs" / tasks[0]["id"] / "result.json").read_text())
    assert saved["queue_status"] == "error"


def test_only_pending_neighbor_windows_merge_with_real_candidate_links(tmp_path):
    records = [
        observation(0, ["parking"]),
        observation(1, ["helmet", "parking"]),
        observation(2, ["helmet", "parking"]),
        observation(3, ["helmet"]),
    ]
    started, release = Event(), Event()
    verified = []

    def verify(task):
        verified.append(deepcopy(task))
        if len(verified) == 1:
            started.set()
            assert release.wait(3)
        return {"status": "completed", "final": {"state": "uncertain"}}, "needs_review"

    def discover(w):
        if w["id"] == "w1":
            assert started.wait(3)
        if w["id"] == "w3":
            release.set()
        return deepcopy(next(r for r in records if r["window"]["id"] == w["id"]))

    pipeline = WindowPipeline(tmp_path, load_cards()["cards"], verify, merge_pending=True)
    tasks = pipeline.run([r["window"] for r in records], discover)
    assert len(tasks) == 4
    assert [(t["start"], t["end"]) for t in verified] == [(0, 8), (4, 16), (4, 16), (12, 20)]
    merged = [e for e in pipeline.events if e["kind"] == "pending_windows_merged"]
    assert len(merged) == 1 and merged[0]["window_refs"] == ["w1", "w2"]
    assert verified[1]["event_ref"]["id"].endswith("parking")
    assert verified[1]["candidate_refs"] == ["w1-1", "w2-1"]
    assert verified[2]["candidate_refs"] == ["w1-0", "w2-0"]
    assert all(t["end"] - t["start"] <= 12 for t in verified)


def test_whole_active_batch_is_immutable_and_merging_cannot_cross_scenes(tmp_path):
    records = [observation(0, ["parking", "helmet"]), observation(1, ["helmet"]), observation(2, ["helmet"])]
    records[2]["window"]["scene_id"] = 1
    for c in records[2]["candidates"]:
        c["scene_id"] = 1
    started, release = Event(), Event()
    verified = []

    def verify(t):
        verified.append(deepcopy(t))
        if len(verified) == 1:
            started.set()
            assert release.wait(3)
        return {"status": "completed", "final": {"state": "clear"}}, "not_supported"

    def discover(w):
        if w["id"] == "w1":
            assert started.wait(3)
        if w["id"] == "w2":
            release.set()
        return deepcopy(next(r for r in records if r["window"]["id"] == w["id"]))

    p = WindowPipeline(tmp_path, load_cards()["cards"], verify, merge_pending=True)
    p.run([r["window"] for r in records], discover)
    assert [(t["start"], t["end"]) for t in verified] == [(0, 8), (0, 8), (4, 12), (8, 16)]
    assert not any(e["kind"] == "pending_windows_merged" for e in p.events)


@pytest.mark.parametrize("width,stride", [(12, 10), (8, 4)])
def test_merge_once_even_when_three_short_windows_would_fit_22_seconds(tmp_path, width, stride):
    pipeline = WindowPipeline(
        tmp_path, load_cards()["cards"], lambda t: pytest.fail("No verification expected"), merge_pending=True
    )
    for number in range(3):
        record = observation(number, ["parking"])
        window = record["window"]
        window.update(
            start=number * stride, end=number * stride + width, available_at=number * stride + width
        )
        for candidate in record["candidates"]:
            candidate.update(start=window["start"], end=window["end"], available_at=window["available_at"])
        pipeline.emit(record)
    assert [(t["start"], t["end"]) for t in pipeline.tasks] == [
        (0, width + stride),
        (2 * stride, 2 * stride + width),
    ]
    assert pipeline.tasks[0]["source_window_refs"] == ["w0", "w1"]
    assert pipeline.tasks[0]["merge_revision"] == 1
    assert pipeline.tasks[1]["source_window_refs"] == ["w2"]
    assert len([e for e in pipeline.events if e["kind"] == "pending_windows_merged"]) == 1


def test_merge_limit_cannot_exceed_processing_contract(tmp_path):
    with pytest.raises(ValueError):
        WindowPipeline(tmp_path, load_cards()["cards"], lambda t: None, merge_limit=23)


def test_overlapping_pair_cannot_exceed_22_seconds(tmp_path):
    pipeline = WindowPipeline(tmp_path, load_cards()["cards"], lambda t: None, merge_pending=True)
    for number in range(2):
        record = observation(number, ["parking"])
        record["window"].update(start=number * 11, end=number * 11 + 12, available_at=number * 11 + 12)
        for candidate in record["candidates"]:
            candidate.update(start=number * 11, end=number * 11 + 12, available_at=number * 11 + 12)
        pipeline.emit(record)
    assert len(pipeline.tasks) == 2
    assert not any(e["kind"] == "pending_windows_merged" for e in pipeline.events)
    invalid = observation(2, ["parking"])
    invalid["window"].update(start=22, end=45, available_at=45)
    with pytest.raises(ValueError, match="22-second"):
        pipeline.emit(invalid)
