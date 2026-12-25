"""Planner / grounding helpers for EmbodiedMemory-Bench.

When the upstream ``emem_bench`` package (Apache-2.0, ZJU-OmniAI/Embodied-Omni)
is installed, this module re-exports its functions so live evaluation uses the
official sanitizer, prompt builder, and action binder.

When it is not installed, a local compatibility subset implements the same
functions used by the LOCI v2 unit tests and the compact observation-note
prompt builder. Live simulator evaluation still requires the upstream package.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    from emem_bench.data import contained_path as _upstream_contained_path
    from emem_bench.evaluation import planner as _upstream_planner
    from emem_bench.evaluation.grounding import (
        bind_action_to_observation_space as _upstream_bind,
    )
    from emem_bench.evaluation.grounding import (
        repair_action_id_from_structured_prediction as _upstream_repair,
    )
    from emem_bench.evaluation.matchers import object_type as _upstream_object_type
    from emem_bench.evaluation.planner import (
        build_user_prompt as _upstream_build_user_prompt,
    )
    from emem_bench.evaluation.planner import (
        parse_model_action as _upstream_parse_model_action,
    )
    from emem_bench.evaluation.planner import (
        sanitize_context_description as _upstream_sanitize_context_description,
    )
    from emem_bench.evaluation.planner import (
        sanitize_context_feedback as _upstream_sanitize_context_feedback,
    )
    from emem_bench.evaluation.planner import strip_object_ids as _upstream_strip_object_ids

    USING_UPSTREAM = True
except ImportError:  # pragma: no cover - exercised when emem_bench is absent
    USING_UPSTREAM = False
    _upstream_planner = None


OBJECT_ID_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*)"
    r"(?:\|[+-]?\d+(?:\.\d+)?){1,3}"
    r"(?:___[A-Za-z0-9_]+)?"
    r"(?:\|[A-Za-z0-9_]+)?"
)
HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def object_type(object_id: str | None) -> str:
    if USING_UPSTREAM:
        return _upstream_object_type(object_id)
    if not object_id:
        return ""
    parts = str(object_id).split("|")
    if parts and parts[-1] in {"BathtubBasin", "SinkBasin"}:
        return parts[-1]
    return parts[0] if parts else ""


def strip_object_ids(value: Any) -> Any:
    if USING_UPSTREAM:
        return _upstream_strip_object_ids(value)
    if isinstance(value, str):
        return OBJECT_ID_RE.sub(r"\1", value)
    return value


def sanitize_context_description(value: Any) -> Any:
    if USING_UPSTREAM:
        return _upstream_sanitize_context_description(value)
    if not isinstance(value, str):
        return value
    text = strip_object_ids(value)
    if text.startswith("## embodied_memorizer Retrieved"):
        return text
    if "corrected by human intervention" in text or "homeowner-preferred" in text:
        return (
            "Executed household tasks; one placement failed and was corrected "
            "by human intervention."
        )
    return text


def sanitize_context_action_text(value: Any, action_type: str | None = None) -> Any:
    if USING_UPSTREAM:
        return _upstream_planner.sanitize_context_action_text(value, action_type)
    if not isinstance(value, str):
        return value
    text = strip_object_ids(value)
    if action_type == "HumanIntervention" or text.startswith("Human intervention:"):
        return "Human intervention: the failed placement was corrected."
    if HAN_RE.search(text):
        action_templates = {
            "Navigate": "Navigate to target.",
            "Open": "Open target.",
            "Close": "Close target.",
            "PickUp": "Pick up target object.",
            "PickupObject": "Pick up target object.",
            "PutObject": "Place the held object at target.",
            "ToggleOn": "Toggle target on.",
            "ToggleOff": "Toggle target off.",
            "Slice": "Slice target.",
            "Clean": "Clean target.",
        }
        return action_templates.get(str(action_type or ""), "Execute the context action.")
    text = text.replace(
        "the homeowner-preferred storage location", "the corrected storage location"
    )
    text = text.replace("homeowner-preferred", "corrected")
    text = text.replace(" (correct behavior)", "")
    return text


def sanitize_context_feedback(
    value: Any,
    success: Any = None,
    *,
    preserve_durable_failure: bool = False,
) -> Any:
    if USING_UPSTREAM:
        return _upstream_sanitize_context_feedback(
            value, success, preserve_durable_failure=preserve_durable_failure
        )
    if not isinstance(value, str):
        return value
    text = strip_object_ids(value)
    if success is False and text.startswith("Preference Violation:"):
        return "Preference violation: this placement did not match the household habit."
    if success is False and text.startswith("Action Failed:"):
        if preserve_durable_failure:
            lowered = text.lower()
            if "locked" in lowered or "cannot be opened" in lowered:
                return "Action failed: locked."
            if (
                "invalid placement" in lowered
                or "not a valid receptacle" in lowered
                or "cannot be placed" in lowered
            ):
                return "Action failed: invalid placement."
        return "Action failed: this interaction was not accepted."
    if text.startswith("Human intervention:"):
        return "Human intervention: the failed placement was corrected."
    if HAN_RE.search(text):
        if success is True:
            return "Action succeeded."
        if success is False:
            return "Action failed."
        return "Context feedback was observed."
    return text


def compact_context(
    contexts: list[dict],
    max_steps_per_session: int,
    object_labels: dict[str, str] | None = None,
) -> list[dict]:
    if USING_UPSTREAM:
        return _upstream_planner.compact_context(contexts, max_steps_per_session, object_labels)
    compact = []
    for ctx in contexts:
        steps = []
        for step in ctx.get("steps", [])[:max_steps_per_session]:
            action = step.get("action") or {}
            feedback = step.get("feedback") or {}
            target = action.get("target")
            step_record = {
                "step_id": step.get("step_id"),
                "action": {
                    "action_type": action.get("action_type"),
                    "target_label": (object_labels or {}).get(target)
                    or (object_type(target) if isinstance(target, str) else None),
                    "target_type": object_type(target) if isinstance(target, str) else None,
                    "natural_language": sanitize_context_action_text(
                        action.get("natural_language"),
                        action.get("action_type"),
                    ),
                },
                "success": feedback.get("success"),
                "feedback": sanitize_context_feedback(
                    feedback.get("message"),
                    feedback.get("success"),
                ),
            }
            memory_cue = step.get("memory_cue_exposed")
            if memory_cue:
                step_record["observation_note"] = sanitize_context_feedback(
                    memory_cue.get("description"),
                    True,
                )
            steps.append(step_record)
        compact.append(
            {
                "session_name": ctx.get("session_name"),
                "description": sanitize_context_description(ctx.get("description")),
                "total_steps": ctx.get("total_steps"),
                "steps": steps,
            }
        )
    return compact


def compact_held_object(obs: dict) -> str | None:
    if USING_UPSTREAM:
        return _upstream_planner.compact_held_object(obs)
    state = dict(obs.get("agent_state") or {})
    holding = state.get("holding")
    if not holding:
        return None
    return obs.get("object_labels", {}).get(holding) or str(holding).split("|")[0]


def compact_visible_objects(obs: dict, max_objects: int) -> list[dict]:
    if USING_UPSTREAM:
        return _upstream_planner.compact_visible_objects(obs, max_objects)
    objects = []
    for obj in obs.get("visible_objects", [])[:max_objects]:
        objects.append(
            {
                "object_label": obj.get("object_label"),
                "object_type": obj.get("object_type") or obj.get("objectType"),
                "distance": obj.get("distance"),
            }
        )
    return objects


def compact_available_actions(actions: list[dict]) -> list[dict]:
    if USING_UPSTREAM:
        return _upstream_planner.compact_available_actions(actions)
    compact = []
    for action in actions:
        compact.append(
            {
                "action_id": action.get("action_id"),
                "action_type": action.get("action_type"),
                "target_label": action.get("target_label"),
                "target_type": action.get("target_type"),
            }
        )
    return compact


def compact_history(history: list[dict], limit: int = 8) -> list[dict]:
    if USING_UPSTREAM:
        return _upstream_planner.compact_history(history, limit)
    return list(history[-limit:])


def build_user_prompt(
    *,
    obs: dict,
    history: list[dict],
    max_context_steps: int,
    max_visible_objects: int,
    compact_json: bool = False,
) -> str:
    if USING_UPSTREAM:
        return _upstream_build_user_prompt(
            obs=obs,
            history=history,
            max_context_steps=max_context_steps,
            max_visible_objects=max_visible_objects,
            compact_json=compact_json,
        )
    payload = {
        "instruction": obs.get("instruction"),
        "held_object": compact_held_object(obs),
        "memory_context": compact_context(
            obs.get("context", []),
            max_context_steps,
            obs.get("object_labels", {}),
        ),
        "current_visible_objects": compact_visible_objects(obs, max_visible_objects),
        "previous_model_steps": compact_history(history),
        "available_actions": compact_available_actions(obs.get("available_actions", [])),
    }
    return (
        "Select the next action. The action_id must be one of available_actions; "
        "this list is the full selectable action space for this step.\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def extract_json_object(text: str) -> dict[str, Any]:
    def loads_with_trailing_brace_repair(candidate: str) -> dict[str, Any]:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            candidate = re.sub(
                r"(?<!\\)((?:\\\\)*)\\([`*_{}\[\]()#+.!>|~-])",
                r"\1\2",
                candidate,
            )
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
            missing_closers = candidate.count("{") - candidate.count("}")
            if missing_closers > 0 and candidate.rstrip().endswith("}"):
                return json.loads(candidate + ("}" * missing_closers))
            raise

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return loads_with_trailing_brace_repair(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            raise
        return loads_with_trailing_brace_repair(match.group(0))


def parse_model_action(content: str) -> tuple[Any, str, dict]:
    if USING_UPSTREAM:
        return _upstream_parse_model_action(content)
    try:
        payload = extract_json_object(content)
    except json.JSONDecodeError:
        match = re.search(r'"action_id"\s*:\s*(-?\d+)', content)
        if not match:
            raise
        payload = {
            "action_id": int(match.group(1)),
            "reasoning": "",
            "recovered_from_partial_json": True,
        }
    reasoning = payload.get("reasoning") or payload.get("thought") or ""
    if "action_id" in payload:
        return int(payload["action_id"]), reasoning, payload
    if isinstance(payload.get("action"), dict):
        return payload["action"], reasoning, payload
    if isinstance(payload.get("actions"), list) and payload["actions"]:
        first = payload["actions"][0]
        if isinstance(first, int):
            return first, reasoning, payload
        if isinstance(first, dict) and "action_id" in first:
            return int(first["action_id"]), first.get("reasoning", reasoning), payload
        return first, reasoning, payload
    if payload.get("action_type"):
        return payload, reasoning, payload
    raise ValueError(f"No action found in model response: {content[:200]}")


def bind_action_to_observation_space(action: Any, obs: dict) -> tuple[object, dict | None]:
    if USING_UPSTREAM:
        return _upstream_bind(action, obs)
    actions = list(obs.get("available_actions") or [])
    if not actions:
        return action, None
    if isinstance(action, dict) and action.get("action_type"):
        return action, None
    try:
        action_id = int(action["action_id"] if isinstance(action, dict) else action)
    except (TypeError, ValueError, KeyError):
        return action, None
    for item in actions:
        if item.get("action_id") == action_id:
            return dict(item), None
    return -1, {
        "invalid_action_id": action_id,
        "reason": "action_id_not_in_current_observation_space",
    }


def repair_action_id_from_structured_prediction(
    action: Any,
    raw_payload: dict,
    obs: dict,
) -> tuple[object, dict | None]:
    if USING_UPSTREAM:
        return _upstream_repair(action, raw_payload, obs)
    # Offline tests inject already-parsed actions; keep the identity repair.
    return action, None


def contained_path(root: Path | str, relative: str) -> Path:
    if USING_UPSTREAM:
        return Path(_upstream_contained_path(root, relative))
    root_path = Path(root).resolve()
    candidate = (root_path / relative).resolve()
    if candidate != root_path and root_path not in candidate.parents:
        raise ValueError(f"Path {relative!r} escapes data root {root_path}")
    return candidate


class _PlannerShim:
    """Minimal planner module surface used by runner_v2."""

    compact_context = staticmethod(compact_context)
    sanitize_context_feedback = staticmethod(sanitize_context_feedback)
    sanitize_context_description = staticmethod(sanitize_context_description)
    strip_object_ids = staticmethod(strip_object_ids)
    parse_model_action = staticmethod(parse_model_action)
    build_user_prompt = staticmethod(build_user_prompt)

    @staticmethod
    def read_http_response_with_deadline(resp: Any, timeout: int) -> bytes:
        return resp.read()


planner = _upstream_planner if USING_UPSTREAM else _PlannerShim()
