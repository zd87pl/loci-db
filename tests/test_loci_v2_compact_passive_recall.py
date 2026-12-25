"""Regression: loci_v2_compact must keep the passive sightings full_context can see."""

from __future__ import annotations

import unittest

import numpy as np

from examples.embodied_memory_bench.loci_eval import loci_memory_v2 as lm2
from examples.embodied_memory_bench.loci_eval import runner_v2


def _cue(room: str, text: str, n_filler: int = 0, extra: dict | None = None) -> dict:
    step = {
        "step_id": 0,
        "action": {"action_type": "Navigate", "target": "TVStand|1|0"},
        "feedback": {"success": True, "message": "ok"},
        "memory_cue_exposed": {"description": text},
        **(extra or {}),
    }
    filler = {"step_id": 1, "action": {"action_type": "MoveForward"}, "feedback": {"success": True}}
    return {
        "session_name": f"{room} session",
        "room_type": room,
        "description": "RAW_LOG_MARKER",
        "steps": [dict(filler) for _ in range(n_filler)] + [step],
    }


def _obs(*sessions: dict) -> dict:
    return {
        "instruction": "Go to LivingRoom and bring back the Vase.",
        "object_labels": {},
        "context": list(sessions),
        "available_actions": [],
    }


def _prep() -> tuple[dict, dict]:
    # The VLM note puts the Vase somewhere else and in another room, as seen on dev.
    steps = [
        {
            "t": 0,
            "session": 0,
            "step": 0,
            "image": "/fake/h.png",
            "room": "Bedroom",
            "scene": "s",
            "action_type": "Navigate",
            "target": "Dresser|1|0",
            "nl": "Navigate",
            "success": True,
            "message": "ok",
            "note": "Vase on Dresser",
        }
    ]
    prep = {"instruction": "Go to LivingRoom and bring back the Vase.", "steps": steps}
    z = {"img": np.zeros((1, 4), dtype=np.float32), "q": np.zeros(4, dtype=np.float32)}
    return prep, z


def _block(arm: str, obs: dict) -> str:
    prep, z = _prep()
    o, _ = runner_v2.build_arm_observation(arm, obs, prep, z)
    return o["context"][-1]["description"]


class CompactPassiveRecallTests(unittest.TestCase):
    def test_visible_sighting_keeps_room_and_receptacle(self) -> None:
        obs = _obs(_cue("LivingRoom", "The Vase on TVStand was visible in the field of view."))
        desc = _block("loci_v2_compact", obs)
        self.assertIn("- LivingRoom: Vase on TVStand (t=0)", desc)
        self.assertNotIn("RAW_LOG_MARKER", desc)

    def test_repeats_merge_and_target_survives_truncation(self) -> None:
        notes = [{"room": "Kitchen", "text": f"Thing{i} on CounterTop", "t": i} for i in range(80)]
        notes += [
            {
                "room": "LivingRoom",
                "text": "The Vase on TVStand was visible in the field of view.",
                "t": t,
            }
            for t in (90, 91)
        ]
        sec = lm2.render_observation_notes(notes, ["Vase"], max_chars=600)
        self.assertLessEqual(len(sec), 600)
        self.assertEqual(sec.splitlines()[1], "- LivingRoom: Vase on TVStand (t=91, x2)")

    def test_same_step_cap_as_full_context(self) -> None:
        obs = _obs(_cue("LivingRoom", "BEYOND_CAP on Sofa", n_filler=runner_v2.MAX_CONTEXT_STEPS))
        self.assertEqual(runner_v2.visible_observation_notes(obs), [])

    def test_hidden_fields_never_reach_compact(self) -> None:
        hidden = {
            "expected_actions": "HIDDEN_A",
            "visible_objects": ["HIDDEN_B"],
            "memory_cues": "HIDDEN_C",
        }
        obs = _obs(_cue("LivingRoom", "Vase on TVStand", extra=hidden))
        self.assertNotIn("HIDDEN_", _block("loci_v2_compact", obs))

    def test_object_ids_are_stripped(self) -> None:
        obs = _obs(_cue("LivingRoom", "Vase|1.0|2.0|3.0 on TVStand"))
        self.assertNotIn("|1.0|", _block("loci_v2_compact", obs))

    def test_full_memory_arm_is_unchanged_by_notes(self) -> None:
        with_note = _obs(_cue("LivingRoom", "Vase on TVStand"))
        self.assertNotIn("OBSERVATION NOTES", _block("loci_v2", with_note))

    def test_index_still_ignores_annotations(self) -> None:
        step = {
            "t": 0,
            "note": "x",
            "memory_cue_exposed": {"description": "SENTINEL"},
            "observation_note": "S2",
        }
        self.assertEqual(set(lm2.sanitize_steps([step])[0]) & lm2.FORBIDDEN_RUNTIME_KEYS, set())


if __name__ == "__main__":
    unittest.main()
