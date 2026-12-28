"""Executable contracts for this board. Upstream contracts are retained for comparison."""

import json
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from integrations.open_screening.capabilities import digest, load

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "config/tools"
NAMES = ("detect_objects", "track_objects", "crop_region", "enhance_contrast", "super_resolve")


def read_catalog(directory=DIRECTORY):
    if {p.stem for p in directory.glob("*.json")} != set(NAMES):
        raise ValueError("板端工具清单与执行器不一致")
    items = {}
    for name in NAMES:
        item = json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))
        if item["name"] != name or item["example"]["tool"] != name:
            raise ValueError(f"工具名称不匹配 {name}")
        schema = item["inputSchema"]
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(item["example"]["arguments"])
        if (
            schema.get("additionalProperties") is not False
            or not all(
                item.get(k) for k in ("description", "when", "prerequisites", "returns", "limitations")
            )
            or not all(p.get("description") for p in schema["properties"].values())
        ):
            raise ValueError(f"缺少工具说明或约束 {name}")
        items[name] = item
    return items


CATALOG = read_catalog()
VISION = json.loads((ROOT / "config/vision_tools.json").read_text(encoding="utf-8"))
VALIDATORS = {name: Draft202012Validator(t["inputSchema"]) for name, t in CATALOG.items()}


def reference(item):
    return {
        "id": "videoeventagent.tools." + item["name"],
        "version": item["version"],
        "contentHash": digest(item),
    }


def tools_list():
    return {"tools": [dict(deepcopy(item), reference=reference(item)) for item in CATALOG.values()]}


def screening_bindings(mask2former=False):
    # Preserve the versioned option definitions referenced by every card. Resolve board names separately.
    aliases = VISION["bindingAliases"]
    result = {}
    for dim, options in load()["content"]["dimensions"].items():
        result[dim] = {}
        for key, option in options.items():
            label = option["tool_binding"]
            for old, new in aliases.items():
                if old != "Mask2Former" or not mask2former:
                    label = label.replace(old, new)
            result[dim][key] = {**option, "binding": label}
    return result


def prompt_text(items):
    """Render the live definitions once per task. Share repeated parameter descriptions."""
    lines, params = [], {}
    for item in items:
        args = []
        for key, prop in item["inputSchema"]["properties"].items():
            args.append(key)
            spec = prop["type"] + " " + prop["description"]
            if "enum" in prop or "enum" in prop.get("items", {}):
                options = prop.get("enum") or prop["items"]["enum"]
                spec += "/".join(options)
            if "minimum" in prop and "maximum" in prop:
                spec += f"范围{prop['minimum']}~{prop['maximum']}。"
            if "default" in prop:
                spec += "默认" + json.dumps(prop["default"]) + "。"
            params.setdefault((key, spec), []).append(item["name"])
        description = "".join(
            item[k] for k in ("description", "when", "prerequisites", "returns", "limitations")
        )
        example = json.dumps(item["example"], ensure_ascii=False, separators=(",", ":"))
        lines.append(f"{item['name']}({','.join(args)}) {description} 示例 {example}")
    for (name, spec), owners in params.items():
        prefix = "/".join(owners) + "." if sum(key == name for key, _ in params) > 1 else ""
        lines.append(f"{prefix}{name} {spec}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(
        json.dumps(
            {**tools_list(), "vision": VISION, "screening": screening_bindings()},
            ensure_ascii=False,
            indent=2,
        )
    )
