"""Exclusion-only prescreen: unproven incompatibility always remains a candidate."""

import hashlib
import json


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


POLICY = {
    "id": "zhy.experiment.screening.coverage-aware",
    "version": 5,
    "mode": "exclusion_only",
    "max_cards_per_request": 30,
    "exclusion_rule": "outside selected business OR validated contradiction of a required scene/object/behavior",
    "unknown_policy": "unsupported, undetected, uncertain and missing context remain candidates",
    "missing_target_policy": "absence of the missing target never disproves a missing-target event; inspect structural anchors",
    "behavior_policy": "validated negative must refer to the required subject; a different observed behavior is not a veto",
    "overflow_policy": "all candidates enter discovery batches; no top-k elimination",
    "external_context_policy": "retain as candidate with explicit missing-context annotations; never infer private records",
}
POLICY_REF = {"id": POLICY["id"], "version": POLICY["version"], "contentHash": digest(POLICY)}


def facet_gate(tags, observations, *, allow_negative=True):
    if not tags:
        return {"state": "unrestricted", "evidence": [], "score": 0.0}
    entries = [
        {
            "tag": tag,
            **observations.get(
                tag, {"state": "unknown", "reason": "工具未给出足够证据", "score": None, "evidence_refs": []}
            ),
        }
        for tag in tags
    ]
    present = [e for e in entries if e["state"] == "present"]
    negatives = [
        e
        for e in entries
        if e["state"] == "absent"
        and e.get("negative_coverage_validated")
        and e.get("coverage") != "unsupported"
    ]
    state = (
        "present" if present else "absent" if allow_negative and len(negatives) == len(entries) else "unknown"
    )
    result = {
        "state": state,
        "evidence": entries,
        "score": max([float(e.get("score") or 0) for e in present], default=0.0),
    }
    if state == "absent":
        result["reason"] = "；".join(dict.fromkeys(e.get("reason", "明确不匹配") for e in negatives))
        result["evidence_refs"] = list(
            dict.fromkeys(r for e in negatives for r in e.get("evidence_refs", []))
        )
    return result
