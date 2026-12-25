"""Observation-time helpers for EmbodiedMemory-Bench evaluation.

Paths default to the current working directory and can be overridden with
``LOCI_EMEM_ROOT`` / ``LOCI_EMEM_PREP`` or CLI flags on the prep/runner scripts.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from examples.embodied_memory_bench.loci_eval.emem_compat import contained_path

ROOT = Path(os.environ.get("LOCI_EMEM_ROOT", "emem_root"))
PREP = Path(os.environ.get("LOCI_EMEM_PREP", "prep"))
ROOMS = ("LivingRoom", "Bathroom", "Kitchen", "Bedroom")


def load_rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def probe_of(row: dict):
    from emem_bench.evaluation.evaluator import EpisodeEvaluator

    ev = EpisodeEvaluator(str(contained_path(ROOT, row["source"]["episode_path"])))
    probe = next(p for p in ev.get_probes() if p["probe_id"] == row["source"]["probe_id"])
    return ev, probe


def observation_steps(row: dict):
    """ONLY observation-time inputs: RGB, own pose, own action, env feedback, room name.

    Never visible_objects (simulator ground truth), memory_cue_exposed (annotation),
    probes, expected_actions, hidden_rules or memory_cues.
    """
    from emem_bench.data import resolve_history_image

    ev, probe = probe_of(row)
    path = contained_path(ROOT, row["source"]["episode_path"])
    ctx = ev.get_context_for_model()
    out = []
    for si, session in enumerate(ctx):
        room = session.get("room_type") or session.get("scene") or "room"
        for st in session.get("steps") or []:
            action = st.get("action") or {}
            feedback = st.get("feedback") or {}
            agent = st.get("agent_state") or {}
            out.append(
                dict(
                    t=len(out),
                    session=si,
                    step=st.get("step_id"),
                    room=room,
                    scene=session.get("scene") or room,
                    image=resolve_history_image(
                        st.get("image_path"),
                        episode_path=path,
                        data_root=ROOT,
                        session_index=si,
                        num_sessions=len(ctx),
                    ),
                    pos=agent.get("position") or {},
                    rot=agent.get("rotation_y"),
                    action_type=action.get("action_type"),
                    target=action.get("target"),
                    nl=action.get("natural_language"),
                    success=feedback.get("success"),
                    message=feedback.get("message"),
                )
            )
    return out, probe


def query_terms(instruction: str) -> tuple[list[str], list[str]]:
    """Target object / room words taken from the instruction text only."""
    objs = [
        w
        for w in re.findall(r"\b(?:the|this|a|an) ([A-Z][A-Za-z]+)", instruction)
        if w not in ROOMS
    ]
    rooms = [r for r in ROOMS if r in instruction]
    return objs, rooms
