"""Unit and fake-env integration tests for loci_eval/runner_v2.py and loci_eval/prep_v2.py."""

from __future__ import annotations

import argparse
import asyncio
import copy
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from examples.embodied_memory_bench.loci_eval import prep_v2, runner_v2
from examples.embodied_memory_bench.loci_eval import runner as runner_v1
from examples.embodied_memory_bench.loci_eval.emem_compat import (
    bind_action_to_observation_space,
    parse_model_action,
)


def _make_prep_and_z(n: int = 16) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    steps = []
    for t in range(n):
        steps.append(
            {
                "t": t,
                "session": 0 if t < n // 2 else 1,
                "step": t % (n // 2),
                "room": "Kitchen",
                "scene": "scene_a",
                "image": f"/fake/frame_{t:03d}.png",
                "pos": {"x": float(t) * 0.2, "y": 1.0, "z": float(t) * 0.1},
                "rot": float((t * 90) % 360),
                "action_type": "Open"
                if t == 3
                else ("PickUp" if t == 5 else ("PutObject" if t == 6 else "Navigate")),
                "target": "Cabinet|1|0"
                if t == 3
                else ("Mug|2|0" if t == 5 else ("CounterTop|3|0" if t == 6 else f"Desk|{t}|0")),
                "nl": "Try to open Cabinet"
                if t == 3
                else (
                    "Pick up Mug"
                    if t == 5
                    else ("Put Mug on CounterTop" if t == 6 else f"Navigate to Desk {t}")
                ),
                "success": (t != 3),
                "message": "Action Failed: Locked" if t == 3 else "ok",
                "note": "Mug on CounterTop" if t == 6 else f"Desk view {t}",
            }
        )
    prep = {
        "steps": steps,
        "instruction": "Go to Kitchen and bring back the Mug.",
        "query_text": "a photo of a Mug",
        "ingest": {
            "vlm_calls": n,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "note_wall_s": 0.1,
        },
    }
    rng = np.random.default_rng(0)
    img = rng.normal(size=(n, 16)).astype(np.float32)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    q = img[6].copy()
    return prep, {"img": img, "q": q}


def _base_obs(instruction: str = "Go to Kitchen and bring back the Mug.") -> dict[str, Any]:
    return {
        "image_path": "/fake/current.png",
        "image_filename": "current.png",
        "episode_id": "fake_ep",
        "instruction": instruction,
        "scene": "scene_a",
        "visible_objects": [
            {
                "object_id": "Cabinet|1|0",
                "object_type": "Cabinet",
                "distance": 1.2,
                "object_label": "Cabinet_1",
            }
        ],
        "agent_state": {
            "position": {"x": 0.0, "y": 1.0, "z": 0.0},
            "rotation_y": 0.0,
            "camera_horizon": 0.0,
            "holding": None,
        },
        "object_labels": {"Cabinet|1|0": "Cabinet_1", "Cabinet|2|0": "Cabinet_2", "Mug|2|0": "Mug"},
        "context": [
            {
                "session_name": "s0",
                "scene": "scene_a",
                "room_type": "Kitchen",
                "description": "Session 0 history",
                "total_steps": 1,
                "steps": [
                    {
                        "step_id": 0,
                        "action": {"action_type": "Open", "target": "Cabinet|1|0"},
                        "feedback": {"success": False, "message": "Action Failed: Locked"},
                        "memory_cue_exposed": {"description": "UPSTREAM_ANNOTATION_SENTINEL"},
                    }
                ],
            }
        ],
        "available_actions": [
            {
                "action_id": 0,
                "action_type": "Open",
                "target": "Cabinet|1|0",
                "target_label": "Cabinet_1",
                "target_type": "Cabinet",
            },
            {
                "action_id": 1,
                "action_type": "Open",
                "target": "Cabinet|2|0",
                "target_label": "Cabinet_2",
                "target_type": "Cabinet",
            },
            {
                "action_id": 2,
                "action_type": "Navigate",
                "target": "CounterTop|3|0",
                "target_label": "CounterTop",
                "target_type": "CounterTop",
            },
            {
                "action_id": 3,
                "action_type": "PickUp",
                "target": "Mug|2|0",
                "target_label": "Mug",
                "target_type": "Mug",
            },
            {
                "action_id": 4,
                "action_type": "Done",
                "target": None,
                "target_label": "",
                "target_type": "",
            },
            {
                "action_id": 5,
                "action_type": "MoveForward",
                "target": None,
                "target_label": "",
                "target_type": "",
            },
        ],
    }


class _FakeEnv:
    def __init__(
        self,
        obs: dict[str, Any],
        *,
        step_feedback: str = "Action Failed: Locked",
        step_success: bool = False,
    ):
        self._obs = obs
        self._step_feedback = step_feedback
        self._step_success = step_success
        self.executed_actions: list[dict[str, Any]] = []

    def reset(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return copy.deepcopy(self._obs)

    def step(
        self, action: Any, reasoning: str = ""
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        act_dict = action if isinstance(action, dict) else {"action_id": action}
        self.executed_actions.append(copy.deepcopy(act_dict))
        info = {
            "action_description": f"{act_dict.get('action_type') or act_dict.get('action_id')} {act_dict.get('target') or ''}".strip(),
            "last_action_success": self._step_success,
            "env_feedback": self._step_feedback,
            # Deliberately inject scorer-only fields that runner_v2/guard MUST ignore.
            "task_success": True,
            "task_progress": 0.99,
            "subgoal_reward": 1.0,
        }
        return copy.deepcopy(self._obs), 0.0, False, info

    def current_result(self) -> dict[str, Any]:
        return {"success": False, "task_progress": 0.0, "err": 0.0}


class _FakePlanner:
    def __init__(self, responses: list[tuple[Any, str, dict[str, Any], str]]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.model_calls: list[dict[str, Any]] = []
        self.output_json_error: int = 0

    def reset(self) -> None:
        self.history = []
        self.model_calls = []
        self.output_json_error = 0

    def act(self, obs: dict[str, Any]) -> tuple[Any, str, dict[str, Any], str]:
        self.calls.append(copy.deepcopy(obs))
        self.model_calls.append({"prompt_tokens": 100, "completion_tokens": 10, "latency_s": 0.01})
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        act, reasoning, payload, raw = self._responses[idx]
        return copy.deepcopy(act), reasoning, copy.deepcopy(payload), raw

    def update_info(
        self, info: dict[str, Any], action: Any, payload: dict[str, Any], raw: str
    ) -> None:
        self.history.append({"info": info, "action": action, "payload": payload, "raw": raw})


class ActionSchemaAndGroundingTests(unittest.TestCase):
    def test_parse_model_action_and_grounding_roundtrip(self) -> None:
        obs = _base_obs()
        parsed_ok, reasoning_ok, payload_ok = parse_model_action(
            '```json\n{"action_id": 2, "reasoning": "go"}\n```'
        )
        self.assertEqual(parsed_ok, 2)
        self.assertEqual(reasoning_ok, "go")
        bound, _ = bind_action_to_observation_space(parsed_ok, obs)
        self.assertIsInstance(bound, dict)
        self.assertEqual(bound["action_id"], 2)
        self.assertEqual(bound["action_type"], "Navigate")
        self.assertEqual(bound["target"], "CounterTop|3|0")

        # Filtered-out integer action_id must be rejected as -1 by bind_action_to_observation_space.
        filtered_obs = copy.deepcopy(obs)
        filtered_obs["available_actions"] = [
            a for a in obs["available_actions"] if a["action_id"] != 0
        ]
        parsed_blocked, _, _ = parse_model_action('{"action_id": 0, "reasoning": "retry locked"}')
        bound_blocked, _ = bind_action_to_observation_space(parsed_blocked, filtered_obs)
        self.assertEqual(bound_blocked, -1)

        # Dict fallback parses cleanly.
        parsed_dict, _, _ = parse_model_action(
            '{"action": {"action_type": "Open", "target": "Cabinet|1|0"}}'
        )
        self.assertIsInstance(parsed_dict, dict)
        self.assertEqual(parsed_dict["action_type"], "Open")


class RunnerV2Tests(unittest.TestCase):
    def test_defaults_and_v1_render_parity(self) -> None:
        self.assertEqual(
            runner_v2.DEFAULT_ARMS, ("full_context", "loci_v1", "loci_v2", "loci_v2_compact")
        )
        prep, _ = _make_prep_and_z(10)
        labels = {"Cabinet|1|0": "Cabinet_1", "Mug|2|0": "Mug", "CounterTop|3|0": "CounterTop"}
        self.assertEqual(
            runner_v2._render_v1(prep["steps"], labels), runner_v1.render(prep["steps"], labels)
        )

    def test_all_arms_end_to_end_and_invariants(self) -> None:
        prep, z = _make_prep_and_z(16)
        row = {"id": "fake_0", "family": "l2_interaction"}
        required_v1_keys = {
            "id",
            "family",
            "arm",
            "instruction",
            "result",
            "trace",
            "calls",
            "parse_errors",
            "reset_s",
            "episode_s",
            "retrieved_t",
            "retrieval_s",
            "ingest",
            "n_history",
            "attempt",
        }
        required_v2_keys = {
            "guard_mode",
            "guard_events",
            "filtered_action_counts",
            "memory_tokens_est",
            "images_per_step",
            "prep_source",
            "compact_stats",
        }

        for arm in runner_v2.SUPPORTED_ARMS:
            obs = _base_obs()
            env = _FakeEnv(obs, step_feedback="ok", step_success=True)
            planner = _FakePlanner([(2, "go", {"action_id": 2}, '{"action_id": 2}')] * 10)
            out = runner_v2.run_episode_with_deps(
                row,
                arm,
                env,
                planner,
                prep,
                z,
                max_steps=8,
                k_full=20,
                k_compact=4,
            )
            self.assertTrue(required_v1_keys.issubset(out.keys()), f"{arm} missing v1 keys")
            self.assertTrue(required_v2_keys.issubset(out.keys()), f"{arm} missing v2 keys")
            self.assertEqual(len(planner.calls), 8, f"{arm} should honor max_steps=8")

            first_obs = planner.calls[0]
            hist_imgs = first_obs.get("historical_images") or []
            self.assertLessEqual(len(hist_imgs), 11, f"{arm} exceeded 11 historical images")

            if arm == "full_context":
                self.assertEqual(first_obs["context"], obs["context"])
                self.assertEqual(hist_imgs, [])
                self.assertEqual(out["guard_mode"], "off")
            elif arm == "full_context_guard":
                # Zero history index/images leaked; exact parity with full_context on step 0.
                self.assertEqual(first_obs["context"], obs["context"])
                self.assertEqual(hist_imgs, [])
                self.assertNotEqual(out["guard_mode"], "off")
            elif arm == "loci_v1":
                self.assertEqual(len(first_obs["context"]), len(obs["context"]) + 1)
                self.assertEqual(out["guard_mode"], "off")
                # loci_v1 must NOT use preserve_durable_failure=True ("locked" stripped by v1 sanitize_context_feedback).
                self.assertNotIn("locked", first_obs["context"][-1]["description"].lower())
            elif arm == "loci_v2_compact":
                # Raw step log is dropped; the planner-visible observation note survives.
                self.assertEqual(first_obs["context"][0]["steps"], [])
                self.assertNotIn("Session 0 history", str(first_obs["context"]))
                self.assertIn(
                    "UPSTREAM_ANNOTATION_SENTINEL", first_obs["context"][0]["description"]
                )
                self.assertLessEqual(len(hist_imgs), 4)
                self.assertNotEqual(out["guard_mode"], "off")
            elif arm == "loci_v2_no_guard":
                self.assertEqual(out["guard_mode"], "off")
                self.assertGreaterEqual(len(first_obs["context"]), len(obs["context"]) + 1)
            elif arm == "loci_v2":
                self.assertGreaterEqual(len(first_obs["context"]), len(obs["context"]) + 1)
                self.assertNotEqual(out["guard_mode"], "off")

    def test_guard_blocks_dict_fallback_and_does_not_mutate_caller_obs(self) -> None:
        prep, z = _make_prep_and_z(10)
        obs = _base_obs()
        obs_snapshot = copy.deepcopy(obs)
        # On step 0, planner tries dict fallback Open Cabinet|1|0 (seeded as locked in loci_v2).
        env = _FakeEnv(obs, step_feedback="ok", step_success=True)
        planner = _FakePlanner(
            [
                (
                    {"action_type": "Open", "target": "Cabinet|1|0"},
                    "try",
                    {"action": {"action_type": "Open", "target": "Cabinet|1|0"}},
                    '{"action": {"action_type": "Open", "target": "Cabinet|1|0"}}',
                ),
                (4, "done", {"action_id": 4}, '{"action_id": 4}'),
            ]
        )
        out = runner_v2.run_episode_with_deps(
            {"id": "fb_test", "family": "l2_interaction"},
            "loci_v2",
            env,
            planner,
            prep,
            z,
            max_steps=2,
            guard_mode="filter",
        )
        # Blocked dict-fallback must NOT execute Open Cabinet|1|0 on env!
        self.assertFalse(
            any(
                a.get("action_type") == "Open" and a.get("target") == "Cabinet|1|0"
                for a in env.executed_actions
            )
        )
        self.assertEqual(obs, obs_snapshot)
        self.assertGreaterEqual(sum(out["filtered_action_counts"]), 1)

        # Verify build_arm_observation does not mutate caller obs.
        obs2 = _base_obs()
        snap2 = copy.deepcopy(obs2)
        runner_v2.build_arm_observation("loci_v2_compact", obs2, prep, z)
        self.assertEqual(obs2, snap2)


class PrepV2Tests(unittest.TestCase):
    def test_defaults_and_refuses_overwrite_v1_prep(self) -> None:
        self.assertEqual(prep_v2.DEFAULT_OUT_DIR, Path("prep_v2"))
        args = argparse.Namespace(
            episodes="fake.jsonl",
            out="prep",
            data_root="emem_root",
            api_base="http://127.0.0.1:8000/v1",
            model="fake",
            embed_model="fake",
            shard=0,
            n_shards=1,
            concurrency=1,
            episode_concurrency=1,
            max_tokens=128,
            timeout=10,
        )
        with self.assertRaises((ValueError, SystemExit, RuntimeError)):
            asyncio.run(prep_v2._run_async(args))

    def test_build_note_messages_strips_coords_and_ignores_poison(self) -> None:
        step = {
            "room": "Kitchen",
            "scene": "scene_a",
            "action_type": "PutObject",
            "target": "CounterTop|+01.20|+00.90|-02.30",
            "nl": "Put Mug on CounterTop",
            "success": True,
            "message": "ok",
            "visible_objects": [{"object_id": "POISON_VIS"}],
            "memory_cue_exposed": {"description": "POISON_CUE"},
        }
        msgs = prep_v2.build_note_messages(step, "data:image/png;base64,AA==")
        blob = str(msgs)
        self.assertNotIn("POISON_VIS", blob)
        self.assertNotIn("POISON_CUE", blob)
        self.assertNotIn("+01.20", blob)
        self.assertIn("CounterTop", blob)

    def test_parse_note_response_formats_dedup_filler_and_canonicalization(self) -> None:
        # Fenced JSON with duplicate, color prefix, typo, filler
        note, facts = prep_v2.parse_note_response(
            '```json\n{"facts":['
            '{"object":"GreenCup","rel":"on","receptacle":"counter"},'
            '{"object":"Cup","rel":"on","receptacle":"CounterTop","state":"open"},'
            '{"object":"Wall","rel":"near","receptacle":"Floor"},'
            '{"object":"Book","rel":"in","receptacle":"draw"}'
            "]}\n```"
        )
        self.assertEqual(len(facts), 2)
        self.assertEqual(facts[0]["object"], "Cup")
        self.assertEqual(facts[0]["receptacle"], "CounterTop")
        self.assertEqual(facts[0].get("state"), "open")
        self.assertEqual(facts[1]["receptacle"], "Drawer")
        self.assertNotIn("Wall", note)
        self.assertNotIn("Floor", note)

        # Bare JSON list
        _, facts_list = prep_v2.parse_note_response(
            '[{"object":"Apple","rel":"on","receptacle":"desk"}]'
        )
        self.assertEqual(facts_list[0]["receptacle"], "Desk")

        # Line/semicolon fallback with dedup & filler
        note_line, facts_line = prep_v2.parse_note_response(
            "Apple on desk; Apple on desk; shadow on floor; BluePen in drawer"
        )
        self.assertEqual(len(facts_line), 2)
        self.assertEqual(facts_line[1]["object"], "Pen")
        self.assertNotIn("shadow", note_line.lower())

        # Query text convention
        self.assertEqual(
            prep_v2.build_query_text("Go to Kitchen and bring back the Apple."),
            "a photo of a Apple",
        )

        # Canonical synonym parity with loci_memory_v2.normalize_type
        from examples.embodied_memory_bench.loci_eval import loci_memory_v2 as lv2

        _, syn_facts = prep_v2.parse_note_response("teapot on oven")
        self.assertEqual(syn_facts[0]["object"], lv2.normalize_type("teapot"))
        self.assertEqual(syn_facts[0]["receptacle"], lv2.normalize_type("oven"))


if __name__ == "__main__":
    unittest.main()
