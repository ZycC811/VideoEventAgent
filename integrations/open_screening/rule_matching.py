"""Deterministic event-card alignment: required OR groups, actor roles AND, optional ignored."""

from collections import Counter

from integrations.open_screening.capabilities import digest, load


def facet(tags, values, *, minimum=1):
    from integrations.open_screening.router_v2 import facet_gate

    gate = facet_gate(tags, values)
    gate.update(required_options=tags, minimum_count=minimum)
    if minimum <= 1 or not tags or gate["state"] == "absent":
        return gate
    entries = gate["evidence"]
    count = sum(e.get("count_upper_bound", 0) for e in entries)
    gate["observed_count_upper_bound"] = count
    # Fragmented track IDs only bound the possible count; they do not prove distinct people.
    visible = max([e.get("max_visible_count", 0) for e in entries], default=0)
    gate["observed_simultaneous_count"] = visible
    if visible >= minimum:
        gate["state"] = "present"
    elif count >= minimum:
        gate.update(
            state="unknown", reason="轨迹编号或跨帧计数足够，但没有同帧不同目标的证据，不能确认必要角色数量"
        )
    elif all(e.get("count_covered") for e in entries):
        gate.update(
            state="absent",
            reason=f"工具可用且该类型目标计数上界为{count}，不足必要角色所需的{minimum}个不同目标",
            evidence_refs=list(dict.fromkeys(r for e in entries for r in e.get("evidence_refs", []))),
        )
    else:
        gate.update(state="unknown", reason="必要角色数量尚无法确认")
    return gate


def objects_gate(spec, values):
    groups = {}
    for role in spec["required_roles"]:
        key = tuple(sorted(role["any_of"]))
        g = groups.setdefault(key, {"minimum": 0, "roles": []})
        g["minimum"] += role["min_count"]
        g["roles"].append(role["role"])
    evaluated = []
    for tags, g in groups.items():
        gate = facet(list(tags), values, minimum=g["minimum"])
        gate["roles"] = g["roles"]
        evaluated.append(gate)
    if not evaluated:
        return {"state": "unrestricted", "evidence": [], "required_roles": [], "score": 0}
    absent = [g for g in evaluated if g["state"] == "absent"]
    unknown = [g for g in evaluated if g["state"] == "unknown"]
    state = "absent" if absent else "unknown" if unknown else "present"
    result = {
        "state": state,
        "evidence": [e for g in evaluated for e in g["evidence"]],
        "required_roles": evaluated,
        "associated_options": spec["associated_any"],
        "score": max([g.get("score", 0) for g in evaluated], default=0),
        "missing_target": spec.get("missing_target", False),
    }
    if unknown and not absent:
        result["reason"] = "；".join(g.get("reason", "必要角色数量尚无法确认") for g in unknown)
    if absent:
        result.update(
            reason="；".join(g.get("reason", "必要对象不存在") for g in absent),
            evidence_refs=list(dict.fromkeys(r for g in absent for r in g.get("evidence_refs", []))),
        )
    return result


def validate_schema(card, registry):
    rule = card["content"]["screening_v3"]
    if rule["registry_ref"] != registry["reference"]:
        raise ValueError("事件卡的工具选项版本不匹配")
    checks = {
        "scenes": rule["scenes"]["required_any"] + rule["scenes"]["associated_any"],
        "objects": [t for r in rule["objects"]["required_roles"] for t in r["any_of"]]
        + rule["objects"]["associated_any"]
        + rule["objects"].get("target_types", []),
        "behaviors": rule["behaviors"]["required_any"] + rule["behaviors"]["associated_any"],
    }
    for dim, tags in checks.items():
        if any(t not in registry["content"]["dimensions"][dim] for t in tags):
            raise ValueError("事件卡包含未登记的工具选项")
    return rule


def route(cards, domain, observation, *, max_cards=30):
    from integrations.open_screening.router_v2 import POLICY_REF

    if domain not in ("公安", "城管"):
        raise ValueError("业务范围须由用户选择")
    if not 1 <= max_cards <= 30:
        raise ValueError("单次触发最多30张卡")
    registry = load()
    identities = [c["reference"]["id"] for c in cards]
    if len(identities) != len(set(identities)):
        raise ValueError("事件卡身份重复")
    if (
        observation.get("capability_registry_ref")
        and observation["capability_registry_ref"] != registry["reference"]
    ):
        raise ValueError("工具结果版本与规则选项不一致")
    values_by_dimension = {}
    for dim, options in registry["content"]["dimensions"].items():
        values_by_dimension[dim] = {}
        for tag, raw in observation.get(dim, {}).items():
            value = dict(raw)
            if value.get("state") == "absent" and (
                tag not in options or options[tag]["missing_mode"] != "label_miss"
            ):
                value.update(state="unknown", reason="该选项的算法未覆盖缺失判断，不能据此排除")
            values_by_dimension[dim][tag] = value
    decisions = []
    selected = []
    scoped = [c for c in cards if domain in c["content"]["business_domains"]]
    survivors = {d: [] for d in ["scenes", "objects", "behaviors"]}
    for card in cards:
        if card["reference"]["contentHash"] != digest(card["content"]):
            raise ValueError("事件卡内容摘要不一致")
        rule = validate_schema(card, registry)
        content = card["content"]
        ref = card["reference"]
        d = {
            "event_ref": ref,
            "name": content["name"],
            "key": content["key"],
            "business_domain": content["business_domains"],
            "status": "excluded_business",
            "screening_result": "excluded",
            "reasons": [],
            "gates": {},
            "score": 0.0,
            "context_requirements": rule["supplementary_conditions"],
        }
        if domain not in content["business_domains"]:
            d.update(exclusion_level="L1")
            d["reasons"].append("不属于所选业务范围")
            decisions.append(d)
            continue
        actors = set(rule["behaviors"]["subject_types"])
        behavior_values = {}
        for tag, raw in values_by_dimension["behaviors"].items():
            value = dict(raw)
            if value.get("by_subject") and actors:
                entries = [v for t, v in value["by_subject"].items() if t in actors]
                if any(v["state"] == "present" for v in entries):
                    value = next(v for v in entries if v["state"] == "present")
                elif entries and all(v["state"] == "absent" for v in entries):
                    value = {**entries[0], "state": "absent", "negative_coverage_validated": True}
                else:
                    value = {"state": "unknown", "reason": "必要主体的轨迹不足", "evidence_refs": []}
            subjects = set(value.get("subject_tags", []))
            if subjects and actors and not subjects.intersection(actors):
                value = {**value, "state": "unknown", "reason": "行为输出属于其他对象类型"}
            behavior_values[tag] = value
        d["gates"] = {
            "scenes": facet(rule["scenes"]["required_any"], values_by_dimension["scenes"]),
            "objects": objects_gate(rule["objects"], values_by_dimension["objects"]),
            "behaviors": facet(rule["behaviors"]["required_any"], behavior_values),
        }
        blocked = False
        for dim, level in [("scenes", "L2"), ("objects", "L3"), ("behaviors", "L4")]:
            g = d["gates"][dim]
            if g["state"] == "absent" and not blocked:
                blocked = True
                d.update(status="excluded_evidence", exclusion_level=level)
                d["reasons"] += [
                    level
                    + " "
                    + {"scenes": "必要场景", "objects": "必要对象／角色", "behaviors": "必要行为"}[dim]
                    + "未命中",
                    g.get("reason", "已支持工具正常完成，但所需标签没有命中"),
                ]
            if not blocked:
                survivors[dim].append(ref)
        if not blocked:
            d.update(
                status="candidate",
                screening_result="candidate",
                uncertain_dimensions=[dim for dim, g in d["gates"].items() if g["state"] == "unknown"],
            )
            d["reasons"].append("必要条件未被排除，保留候选项；可关联选项不参与排除")
            if d["uncertain_dimensions"]:
                d["reasons"].append("、".join(d["uncertain_dimensions"]) + "有工具未覆盖或观察不足的条件")
            if rule["supplementary_conditions"]:
                d["reasons"].append("身份、时段、区域规则或长时条件随卡保留，后续不得猜测补齐")
            d["score"] = sum(g.get("score", 0) for g in d["gates"].values())
            selected.append(card)
        d["recall_status"] = d["status"]
        decisions.append(d)
    refs = [c["reference"] for c in selected]
    excluded = [d["event_ref"] for d in decisions if d["screening_result"] == "excluded"]
    levels = Counter(d["exclusion_level"] for d in decisions if d.get("exclusion_level"))
    stages = (
        [{"level": "L1", "name": "业务范围", "count": len(scoped)}]
        + [
            {"level": level, "name": name, "count": len(survivors[dim]), "card_refs": survivors[dim]}
            for dim, level, name in [
                ("scenes", "L2", "必要场景"),
                ("objects", "L3", "必要对象"),
                ("behaviors", "L4", "必要行为"),
            ]
        ]
        + [{"level": "L5", "name": "初筛候选项", "count": len(refs), "card_refs": refs}]
    )
    report = {
        "policy_ref": POLICY_REF,
        "capability_registry_ref": registry["reference"],
        "schema_version": 3,
        "mode": "exclusion_only",
        "business_domain": domain,
        "input_count": len(cards),
        "business_count": len(scoped),
        "selected_count": len(refs),
        "retained_count": len(refs),
        "candidate_count": len(refs),
        "excluded_count": len(excluded),
        "excluded_card_refs": excluded,
        "excluded_business_count": len(cards) - len(scoped),
        "excluded_evidence_count": levels.get("L2", 0) + levels.get("L3", 0) + levels.get("L4", 0),
        "exclusion_counts_by_level": dict(levels),
        "decisions": decisions,
        "stages": stages,
        "selected_card_refs": refs,
        "candidate_context_required_count": sum(
            bool(d["context_requirements"]) for d in decisions if d["screening_result"] == "candidate"
        ),
        "context_required_count": 0,
        "context_required_refs": [],
        "needs_observation_count": 0,
        "needs_observation_refs": [],
        "not_recalled_count": 0,
        "not_recalled_refs": [],
        "retained_unknown_count": sum(bool(d.get("uncertain_dimensions")) for d in decisions),
        "recall_summary": dict(Counter(d["status"] for d in decisions)),
        "target_exceeded": len(refs) > max_cards,
        "max_cards_per_request": max_cards,
        "pending_card_count": len(refs),
        "discovery_batches": [
            {"index": i // max_cards + 1, "card_refs": refs[i : i + max_cards], "status": "pending"}
            for i in range(0, len(refs), max_cards)
        ],
        "status": "completed",
        "boundary": "按同一工具选项表对齐必要场景、必要角色、必要行为；未命中可用必要类别即排除，可关联选项及未覆盖条件不作否决。",
    }
    return report, selected
