"""Unit tests for loci_eval/loci_memory_v2.py."""

from __future__ import annotations

import json
import unittest

import numpy as np

from examples.embodied_memory_bench.loci_eval import loci_memory_v2 as lv2
from examples.embodied_memory_bench.loci_eval.emem_compat import (
    sanitize_context_description,
    strip_object_ids,
)


def _make_step(
    t: int,
    *,
    session: int = 0,
    step: int | None = None,
    room: str = "Kitchen",
    scene: str = "scene_a",
    pos: dict[str, float] | None = None,
    rot: float = 0.0,
    action_type: str | None = "Navigate",
    target: str | None = None,
    nl: str | None = None,
    success: bool | None = True,
    message: str = "ok",
    note: str = "",
    note_facts: list[dict] | None = None,
) -> dict:
    rec = {
        "t": t,
        "session": session,
        "step": t if step is None else step,
        "room": room,
        "scene": scene,
        "image": f"/fake/obs_{t:03d}.png",
        "pos": pos or {"x": float(t) * 0.25, "y": 1.0, "z": float(t) * 0.1},
        "rot": rot,
        "action_type": action_type,
        "target": target,
        "nl": nl or f"{action_type} {target or ''}".strip(),
        "success": success,
        "message": message,
        "note": note,
    }
    if note_facts is not None:
        rec["note_facts"] = note_facts
    return rec


class LociIndexAndStateTests(unittest.TestCase):
    def test_upsert_overwrites_without_duplicates(self) -> None:
        idx = lv2.build_index(
            [_make_step(0, action_type="Navigate", target="Desk|1")],
            img=None,
            instruction="Get the Apple.",
        )
        base_count = idx.client.store.collection_count("loci_data")
        pid1 = idx.upsert_record(
            key="state::Apple|1",
            vector=[1.0] + [0.0] * (idx.vector_size - 1),
            x=0.1,
            y=0.2,
            z=0.3,
            timestamp_ms=1000,
            scene_id="scene_a",
            scale_level="patch",
            confidence=1.0,
            metadata={"object_key": "Apple|1", "current_location": "Drawer"},
            flat_payload={
                "record_kind": "state",
                "is_latest": True,
                "object_key": "Apple|1",
                "object_type": "Apple",
                "receptacle": "Drawer",
            },
        )
        self.assertEqual(idx.client.store.collection_count("loci_data"), base_count + 1)

        pid2 = idx.upsert_record(
            key="state::Apple|1",
            vector=[0.0, 1.0] + [0.0] * (idx.vector_size - 2),
            x=0.8,
            y=0.2,
            z=0.7,
            timestamp_ms=3000,
            scene_id="scene_a",
            scale_level="patch",
            confidence=1.0,
            metadata={"object_key": "Apple|1", "current_location": "Desk"},
            flat_payload={
                "record_kind": "state",
                "is_latest": True,
                "object_key": "Apple|1",
                "object_type": "Apple",
                "receptacle": "Desk",
            },
        )
        self.assertEqual(pid1, pid2)
        self.assertEqual(idx.client.store.collection_count("loci_data"), base_count + 1)
        rows = idx.client.store.scroll(
            "loci_data", payload_filter={"object_key": "Apple|1"}, limit=10
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["payload"]["receptacle"], "Desk")
        self.assertEqual(rows[0]["payload"]["metadata"]["current_location"], "Desk")

    def test_move_history_prior_stale_and_collection_count_exact(self) -> None:
        steps = [
            _make_step(0, action_type="PickUp", target="Apple|1|0", nl="Pick up Apple"),
            _make_step(
                1, action_type="PutObject", target="Dresser|2|1___0", nl="Put Apple in Drawer"
            ),
            _make_step(2, action_type="PickUp", target="Apple|1|0", nl="Pick up Apple"),
            _make_step(
                3, action_type="PutObject", target="Sink|3|0|0", nl="Put Apple in SinkBasin"
            ),
            # Subsequent contradicting VLM note must NOT overwrite action-confirmed state.
            _make_step(
                4,
                action_type="Navigate",
                target="CounterTop|4|0",
                nl="Navigate to CounterTop",
                note="Apple on CounterTop",
            ),
        ]
        img = np.eye(len(steps), 8, dtype=np.float32)
        idx = lv2.build_index(steps, img=img, instruction="Go to Kitchen and bring back the Apple.")
        expected_total = (
            len(steps)
            + len(idx.states)
            + len(idx.habits["verified"])
            + len(idx.habits["routine"])
            + len(idx.failures)
        )
        self.assertEqual(idx.client.store.collection_count("loci_data"), expected_total)

        st = idx.states["Apple|1|0"]
        self.assertEqual(st["current_location"], "SinkBasin")
        self.assertEqual(st["receptacle_id"], "Sink|3|0|0")
        self.assertEqual(st["receptacle_parent_type"], "Sink")
        self.assertGreaterEqual(st["evidence_rank"], 4)
        self.assertTrue(st["prior_locations"])
        self.assertIn("Drawer", json.dumps(st["prior_locations"]))

        rendered = lv2.render_state_table(idx.get_object_states(["Apple"]))
        self.assertIn("CURRENT", rendered)
        self.assertIn("SinkBasin", rendered)
        self.assertIn("Drawer", rendered)
        self.assertTrue("PRIOR" in rendered.upper() or "STALE" in rendered.upper())
        # Contradicting VLM note row should not override or contradict action-confirmed Apple.
        self.assertNotIn("[note] Apple", rendered)

    def test_nl_vs_target_mismatch_and_dual_instance_keys(self) -> None:
        cases = [
            ("Dresser|1|0___0", "Put Pen in Drawer", "Drawer", "Dresser"),
            ("Sink|2|0|0", "Put Mug in SinkBasin", "SinkBasin", "Sink"),
            ("TVStand|3|0___1", "Put Book on Shelf", "Shelf", "TVStand"),
        ]
        for tgt, nl, exp_rec, exp_parent in cases:
            parsed = lv2.parse_action_target("PutObject", tgt, nl)
            self.assertEqual(parsed["receptacle_type"], exp_rec)
            self.assertEqual(parsed["receptacle_parent_type"], exp_parent)
            self.assertEqual(parsed["receptacle_id"], tgt)

        steps = [
            _make_step(0, action_type="PickUp", target="Pen|surface|1|1", nl="Pick up Pen"),
            _make_step(
                1, action_type="PutObject", target="Dresser|1|0___0", nl="Put Pen in Drawer"
            ),
            _make_step(2, action_type="PickUp", target="Pen|surface|2|2", nl="Pick up Pen"),
            _make_step(3, action_type="PutObject", target="TVStand|3|0___1", nl="Put Pen on Shelf"),
        ]
        states, type_index, _ = lv2.extract_object_states(steps)
        self.assertIn("Pen|surface|1|1", states)
        self.assertIn("Pen|surface|2|2", states)
        self.assertEqual(states["Pen|surface|1|1"]["current_location"], "Drawer")
        self.assertEqual(states["Pen|surface|2|2"]["current_location"], "Shelf")
        self.assertEqual(set(type_index["Pen"]), {"Pen|surface|1|1", "Pen|surface|2|2"})

    def test_note_facts_supported_and_flat_payload_filter_works(self) -> None:
        steps = [
            _make_step(
                0,
                action_type="Navigate",
                target="Desk|1|0",
                nl="Navigate to Desk",
                note="",
                note_facts=[{"object": "Candle", "rel": "on", "receptacle": "SideTable"}],
            ),
            _make_step(
                1,
                action_type="Open",
                target="Cabinet|2|0",
                nl="Try to open Cabinet",
                success=False,
                message="Action Failed: Locked",
            ),
        ]
        idx = lv2.build_index(steps, img=None, instruction="Bring back the Candle.")
        candle_states = idx.get_object_states(["Candle"])
        self.assertTrue(
            any(
                s["object_type"] == "Candle" and s["current_location"] == "SideTable"
                for s in candle_states
            )
        )
        # Flat payload filter should return only Cabinet failure when queried via store.
        hits = idx.client.query_scored(
            [0.0] * idx.vector_size,
            limit=10,
            _extra_payload_filter={"record_kind": "failure", "receptacle": "Cabinet"},
        )
        self.assertEqual(len(hits), 1)
        non_hits = idx.client.query_scored(
            [0.0] * idx.vector_size,
            limit=10,
            _extra_payload_filter={"record_kind": "failure", "receptacle": "Fridge"},
        )
        self.assertEqual(len(non_hits), 0)

    def test_verified_habits_beat_noisy_routine_and_capture_physics_fail(self) -> None:
        steps: list[dict] = []
        t = 0
        # 5 noisy routine placements in Drawer
        for i in range(5):
            steps.append(
                _make_step(
                    t,
                    session=0,
                    action_type="PickUp",
                    target=f"Item{i}|1|0",
                    nl=f"Pick up Item{i}",
                )
            )
            t += 1
            steps.append(
                _make_step(
                    t,
                    session=0,
                    action_type="PutObject",
                    target=f"Dresser|1|0___{i}",
                    nl=f"Put Item{i} in Drawer",
                )
            )
            t += 1
        # 2 HumanIntervention correction chains -> Shelf (1 confirmed, 1 physics-failed)
        steps.extend(
            [
                _make_step(
                    t, session=1, action_type="PickUp", target="Bread|1|0", nl="Pick up Bread"
                ),
                _make_step(
                    t + 1,
                    session=1,
                    action_type="PutObject",
                    target="Dresser|2|0___0",
                    nl="Try placing Bread casually on Drawer",
                    success=False,
                    message="Preference Violation: this placement does not match the household habit.",
                ),
                _make_step(
                    t + 2,
                    session=1,
                    action_type="HumanIntervention",
                    target=None,
                    nl="Human intervenes",
                    success=True,
                    message="corrected",
                ),
                _make_step(
                    t + 3,
                    session=1,
                    action_type="Navigate",
                    target="TVStand|3|0___0",
                    nl="Navigate to Shelf",
                ),
                _make_step(
                    t + 4,
                    session=1,
                    action_type="PutObject",
                    target="TVStand|3|0___0",
                    nl="Place Bread on Shelf",
                    success=True,
                    message="Put object on Shelf",
                ),
                _make_step(
                    t + 5, session=2, action_type="PickUp", target="Apple|1|0", nl="Pick up Apple"
                ),
                _make_step(
                    t + 6,
                    session=2,
                    action_type="PutObject",
                    target="Bed|4|0",
                    nl="Try placing Apple casually on Bed",
                    success=False,
                    message="Preference Violation: this placement does not match the household habit.",
                ),
                _make_step(
                    t + 7,
                    session=2,
                    action_type="HumanIntervention",
                    target=None,
                    nl="Human intervenes",
                    success=True,
                    message="corrected",
                ),
                _make_step(
                    t + 8,
                    session=2,
                    action_type="Navigate",
                    target="Desk|5|0___1",
                    nl="Navigate to Shelf",
                ),
                _make_step(
                    t + 9,
                    session=2,
                    action_type="PutObject",
                    target="Desk|5|0___1",
                    nl="Place Apple on Shelf",
                    success=False,
                    message="No valid positions",
                ),
            ]
        )
        idx = lv2.build_index(
            steps, img=None, instruction="Store this Potato according to household habit."
        )
        verified = idx.habits["verified"]
        self.assertTrue(verified)
        self.assertEqual(verified[0]["receptacle"], "Shelf")
        self.assertEqual(verified[0]["frequency"], 2)
        self.assertEqual(verified[0]["physics_failed_count"], 1)
        self.assertIn("Drawer", verified[0]["rejected_receptacles"])
        self.assertIn("Bed", verified[0]["rejected_receptacles"])

        rendered = lv2.render_habit_rules(idx.habits)
        self.assertIn("Shelf", rendered)
        self.assertIn("Drawer", rendered)
        self.assertIn("Bed", rendered)
        self.assertLess(
            rendered.index("Shelf"),
            rendered.index("Routine") if "Routine" in rendered else len(rendered),
        )

    def test_sanitize_context_description_passthrough_and_image_cap(self) -> None:
        steps = [
            _make_step(
                i,
                action_type="Open" if i == 5 else "Navigate",
                target="Cabinet|1|0" if i == 5 else f"Desk|{i}",
                success=(i != 5),
                message="Action Failed: Locked" if i == 5 else "ok",
                note=f"Mug on SinkBasin step {i}",
            )
            for i in range(20)
        ]
        img = np.eye(20, 8, dtype=np.float32)
        idx = lv2.build_index(steps, img=img, instruction="Bring back the Mug.")
        blk = lv2.build_memory_block(
            "loci_v2", idx, steps, img, img[0], "Bring back the Mug.", k_full=25
        )
        desc = blk["context_block"]["description"]
        self.assertTrue(desc.startswith(lv2.RETRIEVED_HEADER))
        self.assertLessEqual(len(blk["keyframes"]), lv2.MAX_HISTORICAL_IMAGES)
        sanitized = sanitize_context_description(desc)
        self.assertEqual(sanitized, strip_object_ids(desc))
        self.assertTrue(sanitized.startswith(lv2.RETRIEVED_HEADER))
        self.assertIn("SinkBasin", sanitized)
        self.assertIn("locked", sanitized.lower())


class ProbeGuardTests(unittest.TestCase):
    def test_locked_instance_scoping_and_no_history_leak_mode(self) -> None:
        # Seeding Cabinet|1|0 as locked must NOT block Cabinet_2 / Cabinet|2|0.
        guard = lv2.ProbeGuard(
            enabled=True,
            action_filter=True,
            known_failures=[
                {
                    "action_type": "Open",
                    "target_id": "Cabinet|1|0",
                    "failure_kind": "locked",
                    "durable": True,
                }
            ],
        )
        actions = [
            {
                "action_id": 0,
                "action_type": "Open",
                "target": "Cabinet|1|0",
                "target_label": "Cabinet_1",
            },
            {
                "action_id": 1,
                "action_type": "Open",
                "target": "Cabinet|2|0",
                "target_label": "Cabinet_2",
            },
            {"action_id": 2, "action_type": "Done", "target": None, "target_label": ""},
            {"action_id": 3, "action_type": "MoveForward", "target": None, "target_label": ""},
            {"action_id": 4, "action_type": "RotateLeft", "target": None, "target_label": ""},
            {"action_id": 5, "action_type": "RotateRight", "target": None, "target_label": ""},
        ]
        filtered, n_filt = guard.filter_available_actions(actions)
        kept_ids = {a["action_id"] for a in filtered}
        self.assertNotIn(0, kept_ids)
        self.assertIn(1, kept_ids)
        self.assertTrue({2, 3, 4, 5}.issubset(kept_ids))
        self.assertEqual(n_filt, 1)
        blocked, reason = guard.is_action_blocked({"action_type": "Open", "target": "Cabinet|1|0"})
        self.assertTrue(blocked)
        self.assertTrue(reason)
        blocked_other, _ = guard.is_action_blocked({"action_type": "Open", "target": "Cabinet|2|0"})
        self.assertFalse(blocked_other)

        # Empty guard (used by full_context_guard) leaks nothing from history.
        clean_guard = lv2.ProbeGuard(
            enabled=True, action_filter=True, known_failures=None, seed_history_states=None
        )
        f2, n2 = clean_guard.filter_available_actions(actions)
        self.assertEqual(n2, 0)
        self.assertEqual(len(f2), len(actions))
        self.assertIsNone(clean_guard.render_guard_block())

    def test_open_close_held_critical_error_and_cycles(self) -> None:
        guard = lv2.ProbeGuard(enabled=True, action_filter=True)

        # Opened -> don't re-open; Closed -> allow Open again.
        guard.record_step(
            {"action_type": "Open", "target": "Drawer|1|0"},
            "Open Drawer_1",
            True,
            "Opened Drawer_1",
        )
        blocked, _ = guard.is_action_blocked({"action_type": "Open", "target": "Drawer|1|0"})
        self.assertTrue(blocked)
        guard.record_step(
            {"action_type": "Close", "target": "Drawer|1|0"},
            "Close Drawer_1",
            True,
            "Closed Drawer_1",
        )
        blocked_after_close, _ = guard.is_action_blocked(
            {"action_type": "Open", "target": "Drawer|1|0"}
        )
        self.assertFalse(blocked_after_close)

        # ToggleOn -> ToggleOff
        guard.record_step(
            {"action_type": "ToggleOn", "target": "Lamp|1|0"},
            "Turn on Lamp",
            True,
            "Turned on Lamp",
        )
        self.assertTrue(
            guard.is_action_blocked({"action_type": "ToggleOn", "target": "Lamp|1|0"})[0]
        )

        # Held object + premature Done warning + release on PutObject
        guard.record_step(
            {"action_type": "PickUp", "target": "Knife|1|0"},
            "Pick up Knife",
            True,
            "Picked up Knife|1|0",
        )
        gblk = guard.render_guard_block()
        self.assertIsNotNone(gblk)
        self.assertTrue(gblk["description"].startswith(lv2.RETRIEVED_HEADER))
        self.assertIn("Done", gblk["description"])
        guard.record_step(
            {"action_type": "PutObject", "target": "Drawer|2|0"},
            "Put Knife in Drawer_2",
            True,
            "Put object on Drawer_2",
        )
        self.assertFalse(
            guard.is_action_blocked({"action_type": "PickUp", "target": "Knife|1|0"})[0]
        )

        # Critical memory-dependent error blocks target
        guard.record_step(
            {"action_type": "Navigate", "target": "Toilet|9|0"},
            "Navigate to Toilet",
            True,
            "Navigated to Toilet. A critical memory-dependent error was triggered.",
        )
        self.assertTrue(
            guard.is_action_blocked({"action_type": "Navigate", "target": "Toilet|9|0"})[0]
        )

        # 2-cycle detection: Nav<->Open (and Nav<->Toggle / Pick<->Put)
        g2 = lv2.ProbeGuard(enabled=True, action_filter=True)
        g2.record_step(
            {"action_type": "Navigate", "target": "Cabinet|5|0"},
            "Navigate to Cabinet_5",
            True,
            "Navigated to Cabinet_5",
        )
        g2.record_step(
            {"action_type": "Open", "target": "Cabinet|5|0"},
            "Open Cabinet_5",
            False,
            "Action Failed: Blocked",
        )
        g2.record_step(
            {"action_type": "Navigate", "target": "Cabinet|5|0"},
            "Navigate to Cabinet_5",
            True,
            "Navigated to Cabinet_5",
        )
        events = g2.record_step(
            {"action_type": "Open", "target": "Cabinet|5|0"},
            "Open Cabinet_5",
            False,
            "Action Failed: Blocked",
        )
        self.assertTrue(events or g2.summary())
        # Verify 2-cycle appears in guard warning block
        blk2 = g2.render_guard_block()
        self.assertIsNotNone(blk2)
        self.assertTrue(blk2["description"].startswith(lv2.RETRIEVED_HEADER))

    def test_toggle_off_prompt_only_and_safety_valve(self) -> None:
        g_off = lv2.ProbeGuard(enabled=False, action_filter=True)
        g_off.record_step(
            {"action_type": "Open", "target": "Cabinet|1|0"},
            "Open Cabinet",
            False,
            "Action Failed: Locked",
        )
        self.assertIsNone(g_off.render_guard_block())
        actions = [{"action_id": 0, "action_type": "Open", "target": "Cabinet|1|0"}]
        self.assertEqual(g_off.filter_available_actions(actions)[1], 0)

        g_prompt = lv2.ProbeGuard(enabled=True, action_filter=False)
        g_prompt.record_step(
            {"action_type": "Open", "target": "Cabinet|1|0"},
            "Open Cabinet",
            False,
            "Action Failed: Locked",
        )
        self.assertIsNotNone(g_prompt.render_guard_block())
        self.assertEqual(g_prompt.filter_available_actions(actions)[1], 0)

        # Safety valve: when every action would be filtered out, keep fallback actions.
        g_valve = lv2.ProbeGuard(enabled=True, action_filter=True)
        g_valve.record_step(
            {"action_type": "Open", "target": "Cabinet|1|0"},
            "Open Cabinet",
            False,
            "Action Failed: Locked",
        )
        kept, n_filt = g_valve.filter_available_actions(actions)
        self.assertTrue(kept)
        self.assertEqual(n_filt, 0)

    def test_blocked_not_locked_put_scoped_by_held_and_dict_aliases(self) -> None:
        # "Blocked" must NOT be classified as "locked" in failure extraction or ProbeGuard.
        steps = [
            _make_step(0, action_type="MoveForward", target=None, success=False, message="Blocked"),
            _make_step(
                1,
                action_type="Open",
                target="Cabinet|1|0",
                success=False,
                message="Action Failed: Locked.",
            ),
        ]
        fails = lv2.extract_interaction_failures(steps)
        by_act = {f["action_type"]: f["failure_kind"] for f in fails}
        self.assertNotEqual(by_act.get("MoveForward"), "locked")
        self.assertEqual(by_act.get("Open"), "locked")

        g = lv2.ProbeGuard(enabled=True, action_filter=True)
        g.record_step(
            {"action_type": "Open", "target": "Drawer|9|0"}, "Open Drawer_9", False, "Blocked"
        )
        self.assertNotIn("locked", json.dumps(g.receptacle_states).lower())

        # PutObject type-mismatch failure while holding Bread_1 must NOT block Mug_1 on same target.
        g_put = lv2.ProbeGuard(enabled=True, action_filter=True)
        g_put.record_step(
            {"action_type": "PickUp", "target": "Bread|1|0"},
            "Pick up Bread_1",
            True,
            "Picked up Bread|1|0",
        )
        g_put.record_step(
            {"action_type": "PutObject", "target": "CoffeeMachine|1|0"},
            "Put Bread_1 on CoffeeMachine_1",
            False,
            "Bread is not a valid Object Type for CoffeeMachine",
        )
        self.assertTrue(
            g_put.is_action_blocked({"action_type": "PutObject", "target": "CoffeeMachine|1|0"})[0]
        )
        g_put.record_step(
            {"action_type": "PickUp", "target": "Mug|1|0"},
            "Pick up Mug_1",
            True,
            "Picked up Mug|1|0",
        )
        self.assertFalse(
            g_put.is_action_blocked({"action_type": "PutObject", "target": "CoffeeMachine|1|0"})[0]
        )

        # Dict-fallback aliases: "action" and "objectId"
        g_alias = lv2.ProbeGuard(
            enabled=True,
            action_filter=True,
            known_failures=[
                {
                    "action_type": "Open",
                    "target_id": "Cabinet|+1|0|0",
                    "failure_kind": "locked",
                    "durable": True,
                }
            ],
        )
        self.assertTrue(
            g_alias.is_action_blocked({"action": "Open", "target": "Cabinet|+1|0|0"})[0]
        )
        self.assertTrue(
            g_alias.is_action_blocked({"action_type": "Open", "objectId": "Cabinet|+1|0|0"})[0]
        )

        # Post-sanitize_context_description keeps distinguishing suffix without pipes or redundant [Cabinet]
        rendered_f = lv2.render_failures(
            [
                {
                    "action_type": "Open",
                    "target_id": "Cabinet|+00.06|+00.40|-01.35",
                    "receptacle_type": "Cabinet",
                    "failure_kind": "locked",
                    "durable": True,
                    "count": 1,
                    "first_t": 2,
                    "last_t": 2,
                    "session": 0,
                    "room": "Kitchen",
                    "message": "Locked",
                },
            ]
        )
        clean_f = sanitize_context_description(f"{lv2.RETRIEVED_HEADER}\n{rendered_f}")
        self.assertNotIn("Cabinet [Cabinet]", clean_f)
        self.assertIn("locked", clean_f.lower())


if __name__ == "__main__":
    unittest.main()
