"""Grader for the agent-build-loop pass: soft guard blocks must be released by progress."""

from __future__ import annotations

import unittest

from examples.embodied_memory_bench.loci_eval import loci_memory_v2 as lv2


def step(g, act, tgt, ok=True, fb="ok"):
    g.record_step({"action_type": act, "target": tgt}, f"{act} {tgt}", ok, fb)


def blocked(g, act, tgt):
    return g.is_action_blocked({"action_type": act, "target": tgt})[0]


class SoftFailureReleaseTests(unittest.TestCase):
    def test_soft_failure_released_after_navigating_to_target(self):
        g = lv2.ProbeGuard()
        step(g, "PickUp", "Apple_1", False, "Action failed: object is not visible")
        self.assertTrue(blocked(g, "PickUp", "Apple_1"))
        step(g, "Navigate", "Apple_1")
        self.assertFalse(blocked(g, "PickUp", "Apple_1"))

    def test_locked_stays_blocked_after_navigating(self):
        g = lv2.ProbeGuard()
        step(g, "Open", "Cabinet_1", False, "Cabinet_1 is locked")
        step(g, "Navigate", "Cabinet_1")
        self.assertTrue(blocked(g, "Open", "Cabinet_1"))


class CycleReleaseTests(unittest.TestCase):
    def test_cycle_block_released_after_pickup(self):
        g = lv2.ProbeGuard()
        for tgt in ("Table_1", "Drawer_1", "Table_1"):
            step(g, "Navigate", tgt)
        step(g, "Navigate", "Drawer_1")
        step(g, "PickUp", "Apple_1", True, "Picked up Apple_1")
        self.assertFalse(blocked(g, "Navigate", "Table_1"))

    def test_return_after_pickup_is_not_a_cycle(self):
        g = lv2.ProbeGuard()
        step(g, "Navigate", "Table_1")
        step(g, "PickUp", "Apple_1", True, "Picked up Apple_1")
        step(g, "Navigate", "Table_1")
        step(g, "Navigate", "Shelf_1")
        self.assertFalse(blocked(g, "Navigate", "Table_1"))

    def test_pure_navigation_loop_still_blocked(self):
        g = lv2.ProbeGuard()
        for tgt in ("Table_1", "Drawer_1", "Table_1", "Drawer_1"):
            step(g, "Navigate", tgt)
        self.assertTrue(blocked(g, "Navigate", "Table_1"))
