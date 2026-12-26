import json

import cv2
import numpy as np
import pytest

from edge.__main__ import local_probe
from edge.qwen import parse_json, trigger
from edge.verify import Evidence, verify
from edge.vision import indices, save_image
from integrations.open_screening.rule_matching import route
from integrations.stream_agent.core import load_cards, windows
from tests.mock_qwen import endpoint


def test_probe(tmp_path):
    def respond(think, text, images):
        return {"colors": ["red" if i[0, 0, 2] > 200 else "blue" for i in images]}

    with endpoint(respond) as q:
        local_probe(q, tmp_path)


def test_all_cards_batched_and_unknown_retained():
    cards = load_cards()["cards"]
    assert len(cards) == 170
    for domain, n in [("公安", 73), ("城管", 97)]:
        report, selected = route(cards, domain, {}, max_cards=8)
        assert report["selected_count"] == len(selected) == n
        assert [ref for b in report["discovery_batches"] for ref in b["card_refs"]] == [
            c["reference"] for c in selected
        ]
        assert all(1 <= len(b["card_refs"]) <= 8 for b in report["discovery_batches"])


def test_only_validated_negative_excludes():
    cards = load_cards()["cards"]
    for state, validated, expected in [
        ("absent", False, True),
        ("unknown", True, True),
        ("absent", True, False),
    ]:
        obs = {"objects": {"person": {"state": state, "negative_coverage_validated": validated}}}
        _, selected = route(cards, "公安", obs)
        assert any(c["content"]["key"] == "helmet" for c in selected) == expected


def test_trigger_alias_primitive_and_invalid_reply(tmp_path):
    frames = [dict(frameRef="w:0", path="a.jpg", sourceSeconds=0)]
    save_image(tmp_path / "a.jpg", np.zeros((20, 20, 3), np.uint8))
    replies = iter(
        [
            {"observations": [], "primitives": [], "candidates": [{"event_id": "bad"}]},
            {
                "observations": [],
                "candidates": [],
                "primitives": [
                    {"kind": "riding_person", "subject": "骑行者", "bbox": [0, 0, 1, 1], "frame_refs": ["F1"]}
                ],
            },
        ]
    )

    def respond(think, text, images):
        assert not think and len(images) == 1
        return next(replies)

    with endpoint(respond) as q:
        r = trigger(q, next(windows(12)), frames, tmp_path, load_cards()["cards"][:1], tmp_path / "batch")
        assert r["candidates"][0]["origin"] == "primitive_activation"
        assert r["candidates"][0]["frame_refs"] == ["w:0"]


@pytest.fixture
def video(tmp_path):
    source = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(30):
        image = np.full((120, 160, 3), i * 5, np.uint8)
        cv2.rectangle(image, (10 + i, 20), (60 + i, 90), (0, 0, 240), -1)
        writer.write(image)
    writer.release()
    return source


class FakeDetector:
    name = "bdd"
    side = 320
    spec = {"labels": ["car"]}

    def __call__(self, image):
        return np.array([[80.0, 120.0, 100.0, 140.0, 0.95]], np.float32).T


class FakeSR:
    side = 128

    def __call__(self, image):
        return cv2.resize(image, (512, 512)).transpose(2, 0, 1)


def test_verify_all_tools_and_reference_checks(tmp_path, video):
    c = load_cards()["cards"][1]
    job = {**next(windows(3)), "event_ref": c["reference"]}
    replies = iter(
        [
            {"tool": "detect_objects", "arguments": {}},
            {"tool": "track_objects", "arguments": {}},
            {"tool": "crop_region", "arguments": {"frame": "F1", "track_id": 1}},
            {"tool": "enhance_contrast", "arguments": {"frame": "F2"}},
            {"tool": "super_resolve", "arguments": {"frame": "F2", "bbox": [0.2, 0.1, 0.8, 0.7]}},
            {"state": "anomaly", "reason": "test", "evidence": ["X1"], "uncertainties": []},
            {"state": "uncertain", "reason": "test", "evidence": ["F1"], "uncertainties": ["缺少信息"]},
        ]
    )

    def respond(think, text, images):
        assert think and images
        return next(replies)

    with endpoint(respond) as q:
        result, state = verify(
            q, video, job, 10, {"bdd": FakeDetector(), "sr": FakeSR()}, tmp_path / "job", c
        )
    assert state == "needs_review"
    assert len(result["tool_calls"]) == 5
    assert result["evidence"][0]["sourceFrameIndex"] == 0
    assert "未知图片" in json.loads((tmp_path / "job/round-6.json").read_text())["prompt"]


def test_no_fabricated_track_or_bad_region(video, tmp_path):
    e = Evidence(video, next(windows(3)), 10, {}, tmp_path / "job")
    with pytest.raises(ValueError):
        e.run("crop_region", {"frame": "F1", "track_id": 4})
    with pytest.raises(ValueError):
        e.run("crop_region", {"frame": "F1", "bbox": [0.6, 0, 0.3, 1]})
    with pytest.raises(ValueError):
        e.run("track_objects", {})
    with pytest.raises(ValueError):
        e.run("enhance_contrast", {"frame": "F99"})
    with pytest.raises(ValueError):
        e.run("read_file", {})


def test_reject_nonfinite_and_invalid_json():
    for raw in ('{"number":NaN}', "[]", "broken"):
        with pytest.raises(ValueError):
            parse_json(raw)
    assert parse_json('<think>...</think>{"a": 2}') == {"a": 2}


def test_final_window_in_range():
    w = list(windows(21.25))
    seq, keys = indices(w[-1], 20)
    assert len(w) == 2 and seq[-1] < 425 and keys[-1] == seq[-1]


def test_changed_catalog_and_completed_batch(tmp_path):
    registry = load_cards()
    registry["cards"].pop()
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="卡库摘要"):
        load_cards(path)
    window = next(windows(12))
    output = tmp_path / "existing"
    cards = registry["cards"][:1]
    frames = [dict(frameRef="w:0", path="a.jpg", sourceSeconds=0)]
    save_image(tmp_path / "a.jpg", np.zeros((20, 20, 3), np.uint8))
    with endpoint(lambda *_: dict(observations=[], primitives=[], candidates=[])) as q:
        first = trigger(q, window, frames, tmp_path, cards, output)
    assert first == trigger(None, window, frames, tmp_path, cards, output)
    with pytest.raises(ValueError, match="批次"):
        trigger(None, window, frames, tmp_path, registry["cards"][1:2], output)
