"""Single-slot loopback VLM, with strict parsing and traceable frame IDs."""

import base64
import json
import re
import time
from http.client import HTTPConnection
from pathlib import Path
from threading import Lock

import cv2
from jsonschema import ValidationError

from integrations.stream_agent.core import parse_discovery
from integrations.stream_agent.scheduler import atomic_json


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def parse_json(raw):
    raw = re.sub(r"^\s*<think>.*?</think>", "", raw, flags=re.S).strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1][:-3].strip()

    def reject(value):
        raise ValueError(f"非法数值 {value}")

    value = json.loads(raw, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("需要 JSON 对象")
    return value


def image_part(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("缺少证据图")
    h, w = image.shape[:2]
    factor = 384 / max(h, w)
    image = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))))
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("图片编码失败")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf).decode()},
    }


class Qwen:
    def __init__(self, port=8080, timeout=240):
        self.port = port
        self.timeout = timeout
        self.slot = Lock()

    def ask(self, prompt, images, thinking, log):
        content = [image_part(img) for img in images] + [{"type": "text", "text": prompt}]
        budget = 2048 if thinking else 1536
        request = {
            "model": "Qwen3.5-4B",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "stream": False,
            "max_tokens": budget,
            "n_predict": budget,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        record = {
            "model": request["model"],
            "thinking": thinking,
            "prompt": prompt,
            "images": [Path(p).name for p in images],
        }
        with self.slot:
            start = time.monotonic()
            conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    compact(request).encode(),
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                raw = response.read()
                if response.status != 200:
                    raise RuntimeError(f"本地 Qwen HTTP {response.status} {raw[:240]!r}")
                payload = json.loads(raw)
                choice = payload["choices"][0]
                answer = choice["message"]["content"]
                record.update(answer=answer, usage=payload.get("usage"), finish=choice.get("finish_reason"))
                if (
                    choice.get("finish_reason") not in ("stop", None)
                    or not isinstance(answer, str)
                    or not answer
                ):
                    raise ValueError("本地模型截断或缺少有效回复")
                return parse_json(answer)
            except Exception as e:
                record["error"] = str(e)[:500]
                raise
            finally:
                conn.close()
                record["seconds"] = round(time.monotonic() - start, 3)
                atomic_json(log, record)


DISCOVERY = """你负责发现视频中值得进一步核验的线索。图片按时间顺序排列，坐标为整帧归一化的[x1,y1,x2,y2]。只按所列事件卡和画面判断，禁止猜测身份、许可或意图。可多选或为空。只输出一个JSON对象。
格式 {"observations":["可见事实"],"primitives":[],"candidates":[]}。
candidates的每项必须包含 event_id(卡号字符串)、reason、subject、bbox、frame_refs(如["F1"])、strength("suggestive"或"needs_closer_look")。
primitives每项必须包含 kind、subject、bbox、frame_refs。仅对卡中列出的原语，看到骑行者(riding_person)、停放车辆(parked_vehicle)、人员接触(person_contact)或不规则路面(pavement_irregularity)就列出，原语不代表异常。不得输出结论。
"""


def trigger(client, window, frames, folder, cards, output):
    mapping = {str(i): c for i, c in enumerate(cards, 1)}
    aliases = {f"F{i}": f for i, f in enumerate(frames, 1)}
    rules = []
    for alias, c in mapping.items():
        info = c["content"]
        rules.append(
            {
                "event_id": alias,
                "name": info["name"],
                "hint": info["discovery_hint"],
                "exclude": info.get("exclusions"),
                "primitive": info.get("activation_primitive"),
                "context": info["screening_v3"]["supplementary_conditions"],
            }
        )
    prompt = DISCOVERY + compact(
        {"frames": {k: round(f["sourceSeconds"], 3) for k, f in aliases.items()}, "cards": rules}
    )
    images = [folder / f["path"] for f in frames]
    refs = {"window": window, "cards": {k: c["reference"] for k, c in mapping.items()}, "frames": aliases}
    saved = output / "triggers.json"
    if saved.exists():
        if json.loads((output / "refs.json").read_text()) != refs:
            raise ValueError("已完成批次与本次输入不一致")
        return json.loads(saved.read_text())
    atomic_json(output / "refs.json", refs)
    correction = ""
    for attempt in range(2):
        try:
            result = client.ask(prompt + correction, images, False, output / f"request-{attempt}.json")
            for c in result["candidates"]:
                c["event_id"] = mapping[str(c["event_id"])]["reference"]["id"]
            for c in result["candidates"] + result["primitives"]:
                c["frame_refs"] = [aliases[k]["frameRef"] for k in c["frame_refs"]]
            parsed = parse_discovery(compact(result), window, [f["frameRef"] for f in frames], cards)
            atomic_json(output / "triggers.json", parsed)
            return parsed
        except (ValueError, KeyError, TypeError, ValidationError) as exc:
            if attempt:
                raise
            correction = "\n上次输出结构、编号或引用有误，请完整重答。" + str(exc)[:140]
