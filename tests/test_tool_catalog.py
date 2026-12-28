"""End-to-end coverage of original definitions, board bindings and model-facing calls."""

import hashlib
import json
import shutil

import cv2
import numpy as np
import pytest
from jsonschema import ValidationError

from edge.models import NAMES as GRAPHS
from edge.models import super_resolve
from edge.tool_catalog import (
    CATALOG,
    DIRECTORY,
    VISION,
    prompt_text,
    read_catalog,
    screening_bindings,
)
from edge.verify import Evidence, verify
from integrations.open_screening.capabilities import digest, load
from integrations.stream_agent.core import load_cards, windows
from tests.test_edge import FakeDetector, FakeSR
from tests.test_edge import video as video


@pytest.fixture
def tools(tmp_path, video):
    return Evidence(
        video, {"start": 0.5, "end": 2.9}, 10, {"bdd": FakeDetector(), "sr": FakeSR()}, tmp_path / "job"
    )


def test_archive_retains_every_tool_and_parameter(tools):
    originals = DIRECTORY / "upstream"
    for path, sha in [
        ("harness_contracts.json", "bdcd212cc6bdfc40a89296c6f46d92ebf9ce5f64973cb17f6e393b23b87a8e4f"),
        ("harness_descriptions.json", "065e4ff7b094757f95b76ead12458cf10c9d4784064afb45545acd90e875a2ee"),
    ]:
        assert hashlib.sha256((originals / path).read_bytes()).hexdigest() == sha
    src = json.loads((originals / "harness_contracts.json").read_text())["tools"]
    desc = json.loads((originals / "harness_descriptions.json").read_text())["descriptions"]
    old = json.loads((originals / "runtime_catalog.json").read_text())
    entries = tools.rpc("tools/list")["tools"]
    assert len(entries) == 5
    for group in (src, old["tools"], old["adapter"], entries):
        assert {i["name"] for i in group} == set(desc) == set(CATALOG)
    for orig in src + old["tools"]:
        name = orig["name"]
        item = CATALOG[name]
        assert orig["description"] == desc[name]
        assert set(orig["inputSchema"]["properties"]) <= set(item["inputSchema"]["properties"])
    text = prompt_text(entries)
    for item in entries:
        name = item["name"]
        assert item["reference"]["contentHash"] == digest(CATALOG[name])
        assert item["annotations"]["readOnlyHint"]
        for key in ("description", "when", "prerequisites", "returns", "limitations"):
            assert item[key] and item[key] in text
        for prop in item["inputSchema"]["properties"].values():
            assert prop["description"] in text
        reply = tools.rpc("tools/call", {"name": name, "arguments": item["example"]["arguments"]})
        assert reply["structuredContent"]["tool_ref"] == item["reference"]
        assert reply["content"]
    assert "cuda:" not in text and "/data/" not in text


def test_catalog_fail_closed(tmp_path):
    dest = tmp_path / "tools"
    shutil.copytree(DIRECTORY, dest)
    path = dest / "track_objects.json"
    item = json.loads(path.read_text())
    item["description"] = ""
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="说明"):
        read_catalog(dest)
    path.unlink()
    with pytest.raises(ValueError, match="清单"):
        read_catalog(dest)


def test_visual_tool_mapping_keeps_all_option_references():
    assert set(GRAPHS) <= set(VISION["components"])
    mapped = screening_bindings()
    assert {k: len(v) for k, v in mapped.items()} == {"objects": 55, "scenes": 19, "behaviors": 25}
    for dim, options in load()["content"]["dimensions"].items():
        for key, raw in options.items():
            actual = mapped[dim][key]
            assert all(actual[k] == v for k, v in raw.items())
            assert "Mask2Former" not in actual["binding"]
            assert "YOLO-World开放" not in actual["binding"]
    assert "SegFormer-B0" in mapped["scenes"]["road"]["binding"]
    assert "Mask2Former" in screening_bindings(True)["scenes"]["road"]["binding"]


def test_detection_batches_and_tracking(tools):
    args = {
        "video": "current",
        "start": 0.2,
        "end": 2,
        "classes": ["car"],
        "fps": 5,
        "conf": 0.4,
        "annotate_fps": 2,
        "max_annotated": 2,
        "include_empty_previews": False,
        "detection_id": "cars",
    }
    det = tools.call("detect_objects", args)
    assert len(det) == 2 and all(7 <= i["sourceFrameIndex"] < 25 for i in det)
    assert det[0]["objects"][0][0] == "car"
    assert det[0]["objects"][0][2] == 0.95
    with pytest.raises(ValueError, match="已存在"):
        tools.call("detect_objects", args)
    assert not tools.call("detect_objects", dict(args, classes=["person"], detection_id="people"))
    assert tools.history[-1]["object_count"] == 0
    tools.call("track_objects", {"detection_id": "cars"})
    track = tools.history[-1]["tracks"][0]
    assert track["first"] >= 0.2 and track["last"] < 2 and track["count"] >= 2 and track["max_area"] > 0
    request = {"mode": "track", "track_id": track["track_id"], "detection_id": "cars", "expand": 1.6}
    crops = tools.call("crop_region", {**request, "max_frames": 3})
    assert len(crops) == 3 and crops[0]["bbox"][0] == 0
    assert len(tools.call("super_resolve", request)) == 2
    with pytest.raises(ValueError, match="跟踪"):
        tools.call("crop_region", dict(request, detection_id="people"))
    with pytest.raises(ValueError, match="已有"):
        tools.call("track_objects", {"detection_id": "other_task"})


def test_times_full_frame_and_enhancement(tools):
    single = tools.call("crop_region", dict(mode="full", time=0.5, start=0.3, end=0.8))[0]
    assert single["sourceFrameIndex"] == 10 and single["windowSeconds"] == 0.5
    assert single["sourceSeconds"] == 1.0 and single["bbox"] == [0, 0, 1, 1]
    assert tools.receipts[single["sourceFrame"]]["sourceFrameIndex"] == 10
    crops = tools.call(
        "enhance_contrast",
        dict(
            mode="bbox",
            bbox=[0.1, 0.2, 0.4, 0.7],
            start=0,
            end=1,
            fps=4,
            max_frames=2,
            clip_limit=3,
            tile_grid=4,
            max_side=256,
        ),
    )
    assert len(crops) == 2
    assert set(crops[0]["before"]) == set(crops[0]["after"]) == {"brightness", "contrast", "edges"}
    sr = tools.call("super_resolve", dict(mode="full", device="cpu", time=0.8, max_input_side=200))[0]
    assert sr["input_size"] == [160, 120]
    assert cv2.imread(str(tools.folder / sr["path"])).shape[:2] == (480, 640)
    with pytest.raises(ValueError, match="后端"):
        tools.run("super_resolve", {"frame": "F1", "mode": "full", "device": "rknn"})


def test_tiled_sr_has_no_missing_strips():
    image = np.full((219, 269, 3), [37, 98, 165], np.uint8)
    out = super_resolve(FakeSR(), image, 300)
    assert out.shape == (219 * 4, 269 * 4, 3) and (out == image[0, 0]).all()


@pytest.mark.parametrize(
    "name,args",
    [
        ("detect_objects", {"video": "/other/video.mp4"}),
        ("detect_objects", {"detection_id": "../other"}),
        ("detect_objects", {"classes": ["unknown"]}),
        ("detect_objects", {"fps": 1, "annotate_fps": 4}),
        ("detect_objects", {"conf": float("nan")}),
        ("detect_objects", {"start": 0}),
        ("detect_objects", {"start": 0, "end": 3}),
        ("crop_region", {"mode": "bbox", "frame": "F1"}),
        ("crop_region", {"frame": "F1", "mode": "full", "time": 0.2}),
        ("crop_region", {"mode": "full", "time": 2.4}),
        ("super_resolve", {"frame": "F1", "mode": "full", "device": "cuda:0"}),
        ("super_resolve", {"track_id": 1, "bbox": [0.1, 0.2, 0.4, 0.5]}),
        ("enhance_contrast", {"mode": "track", "track_id": 1, "time": 0.5}),
        ("enhance_contrast", {"tile_grid": 0}),
    ],
)
def test_reject_bad_arguments_before_evidence(tools, name, args):
    with pytest.raises((ValueError, ValidationError)):
        tools.rpc("tools/call", dict(name=name, arguments=args))
    assert len(tools.receipts) == 6 and not tools.history


def test_prompt_matches_list_and_hidden_images_cannot_be_cited(tmp_path, video):
    card = load_cards()["cards"][0]
    folder = tmp_path / "job"

    class Client:
        def ask(self, text, images, thinking, log):
            assert thinking and len(images) <= 6
            for t in CATALOG.values():
                assert t["description"] in text and t["limitations"] in text
            if log.name == "round-0.json":
                return {"tool": "crop_region", "arguments": {"mode": "full", "fps": 5, "max_frames": 12}}
            history = json.loads((folder / "tools.json").read_text())
            hidden = set(history[0]["refs"]) - set(history[0]["shown"])
            assert len(hidden) == 6
            if log.name == "round-1.json":
                return dict(state="anomaly", reason="test", evidence=[hidden.pop()], uncertainties=[])
            assert "未知图片" in text
            return dict(state="uncertain", reason="test", evidence=["F1"], uncertainties=[])

    result, state = verify(
        Client(), video, {**next(windows(3)), "event_ref": card["reference"]}, 10, {}, folder, card
    )
    assert state == "needs_review" and result["evidence"][0]["ref"] == "F1"
