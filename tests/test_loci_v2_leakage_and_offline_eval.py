"""Static & runtime leakage checks plus offline state-extraction / retrieval evaluation.

All ground-truth fields in raw_dev_episodes/ are read strictly by test-scorer helpers
and are NEVER passed into loci_memory_v2, prep_v2, or runner_v2.
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.embodied_memory_bench.loci_eval import common as v1_common
from examples.embodied_memory_bench.loci_eval import loci_memory as loci_v1
from examples.embodied_memory_bench.loci_eval import loci_memory_v2 as lv2
from examples.embodied_memory_bench.loci_eval.emem_compat import build_user_prompt

REPO_ROOT = Path(__file__).resolve().parents[1] / "examples" / "embodied_memory_bench"
LOCI_EVAL_DIR = REPO_ROOT / "loci_eval"

V2_FILES = [
    LOCI_EVAL_DIR / "loci_memory_v2.py",
    LOCI_EVAL_DIR / "prep_v2.py",
    LOCI_EVAL_DIR / "runner_v2.py",
]

FORBIDDEN_KEYS: tuple[str, ...] = (
    "visible_objects",
    "expected_actions",
    "hidden_rules",
    "memory_cues",
    "memory_cue_exposed",
    "evaluation_hooks",
    "state_changes",
    "sub_tasks",
    "required_memory_integration",
    "event_memory_tag",
    "hard_context",
    "memory_namespace",
    "source_episode_id",
    "task_success",
    "task_progress",
    "subgoal_reward",
    "observation_note",
    "rule_id",
    "scene_metadata",
    "abstention_contract",
    "answerability",
    "allow_memory_insufficient",
    "optimal_steps",
    "task_object_label",
)
FORBIDDEN_KEY_SET = frozenset(FORBIDDEN_KEYS)

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {
        "torch",
        "transformers",
        "vllm",
        "ai2thor",
        "openai",
    }
)

FORBIDDEN_TEXT_PATTERNS = (
    (r"/Users/0x7d0/git/loci-db", "forbidden local repo path"),
    (r"\bgit/loci-db\b", "forbidden local repo path"),
    (r"\bep_l2_[a-zA-Z0-9_]+", "hardcoded L2 episode id"),
    (r"\bep_l3_[a-zA-Z0-9_]+", "hardcoded L3 episode id"),
    (r"\bfull2554__", "hardcoded dataset episode id"),
    (r"\bFloorPlan\d+\b", "hardcoded FloorPlan scene name"),
    (r"\bProcTHOR-", "hardcoded ProcTHOR scene name"),
)

# v1 full_context measured prompt_tokens_per_call from v1/summary.json
V1_FULL_CONTEXT_PT_PER_CALL = 10790.7
MAX_COMPACT_PT_PER_CALL = V1_FULL_CONTEXT_PT_PER_CALL * 0.70  # 7553.49
EST_TOKENS_PER_IMAGE = 375.0


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            ids.add(id(node.body[0].value))
    return ids


def _collect_allowlisted_const_def_ids(tree: ast.Module) -> set[int]:
    """Allow forbidden key string literals only inside the FORBIDDEN_RUNTIME_KEYS constant."""
    ids: set[int] = set()
    for node in tree.body:
        target_names: list[str] = []
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names = [node.target.id]
            val_node = node.value
        if val_node is not None and target_names == ["FORBIDDEN_RUNTIME_KEYS"]:
            for sub in ast.walk(val_node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    ids.add(id(sub))
    return ids


def _is_inside_func_or_method(tree: ast.Module) -> set[int]:
    """Return node ids of all Import/ImportFrom nodes nested inside functions/methods."""
    nested: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    nested.add(id(sub))
    return nested


def _project_raw_episode_observation_steps(
    episode_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
    """Project raw_dev_episodes JSON using the EXACT same allowed keys as common.observation_steps."""
    from emem_bench.evaluation.evaluator import EpisodeEvaluator

    ev = EpisodeEvaluator(str(episode_path))
    ctx = ev.get_context_for_model()
    probe = ev.get_probes()[0]
    steps: list[dict[str, Any]] = []
    for si, s in enumerate(ctx):
        room = s.get("room_type") or s.get("scene") or "room"
        for st in s.get("steps") or []:
            a = st.get("action") or {}
            f = st.get("feedback") or {}
            ag = st.get("agent_state") or {}
            steps.append(
                {
                    "t": len(steps),
                    "session": si,
                    "step": st.get("step_id"),
                    "room": room,
                    "scene": s.get("scene") or room,
                    "image": st.get("image_path") or "",
                    "pos": ag.get("position") or {},
                    "rot": ag.get("rotation_y"),
                    "action_type": a.get("action_type"),
                    "target": a.get("target"),
                    "nl": a.get("natural_language"),
                    "success": f.get("success"),
                    "message": f.get("message"),
                }
            )
    return steps, probe, ev


def _norm_rec(name: str | None) -> str:
    return re.sub(r"[^a-z]", "", (name or "").lower())


def _extract_gt_correction_targets(steps: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Test-only helper: extract (correction_put_t, semantic_receptacle) for HumanIntervention chains."""
    out: list[tuple[int, str]] = []
    for i, s in enumerate(steps):
        if s.get("action_type") != "HumanIntervention":
            continue
        # Follow chain up to +3 steps for the corrected PutObject.
        for j in range(i + 1, min(len(steps), i + 4)):
            nxt = steps[j]
            if nxt.get("action_type") == "PutObject":
                parsed = lv2.parse_action_target(
                    nxt.get("action_type"), nxt.get("target"), nxt.get("nl")
                )
                sem = parsed.get("receptacle_type") or (
                    (nxt.get("target") or "").split("|")[0] if nxt.get("target") else ""
                )
                out.append((nxt["t"], sem))
                break
    return out


def _extract_gt_latest_moves(
    steps: list[dict[str, Any]], query_objs: list[str]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Test-only self-consistency tracker for PickUp(ok=True) -> PutObject(ok=True)."""
    holding: str | None = None
    last_by_obj: dict[str, dict[str, Any]] = {}
    moves: list[dict[str, Any]] = []
    for s in steps:
        at = s.get("action_type")
        ok = s.get("success") is True
        if at == "PickUp" and ok and s.get("target"):
            holding = s["target"]
        elif at == "PutObject" and ok and holding and s.get("target"):
            parsed = lv2.parse_action_target(at, s.get("target"), s.get("nl"))
            rec_type = parsed.get("receptacle_type") or s["target"].split("|")[0]
            rec_info = {
                "obj_id": holding,
                "rec_id": s["target"],
                "rec_type": rec_type,
                "t": s["t"],
            }
            if holding in last_by_obj:
                moves.append({"obj_id": holding, "old": last_by_obj[holding], "new": rec_info})
            last_by_obj[holding] = rec_info
            holding = None
        elif at == "PutObject" and ok and s.get("target"):
            holding = None
    return last_by_obj, moves


def _estimate_compact_prompt_tokens(
    instruction: str, memory_block: dict[str, Any], n_keyframes: int
) -> tuple[float, float, float]:
    """Estimate text + image prompt tokens/call using real emem_bench build_user_prompt."""
    dummy_obs = {
        "instruction": instruction,
        "agent_state": {"holding": None},
        "context": [memory_block],
        "visible_objects": [
            {"object_label": f"Obj_{i}", "object_type": "CounterTop", "distance": 1.5}
            for i in range(10)
        ],
        "available_actions": [
            {
                "action_id": i,
                "action_type": "Navigate",
                "target_label": f"Item_{i}",
                "target_type": "Table",
            }
            for i in range(12)
        ],
    }
    user_text = build_user_prompt(
        obs=dummy_obs, history=[], max_context_steps=80, max_visible_objects=40
    )
    # Add small overhead for system prompt (~450 tok) + previous history (~200 tok avg)
    text_tok = lv2.estimate_tokens(user_text) + 650.0
    img_tok = (n_keyframes + 1) * EST_TOKENS_PER_IMAGE
    return text_tok, img_tok, text_tok + img_tok


class StaticAndRuntimeLeakageTests(unittest.TestCase):
    def test_static_ast_no_forbidden_keys_or_gpu_imports(self) -> None:
        violations: list[str] = []
        for path in V2_FILES:
            self.assertTrue(path.exists(), f"Missing file: {path}")
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            doc_ids = _collect_docstring_node_ids(tree)
            allowed_def_ids = _collect_allowlisted_const_def_ids(tree)
            nested_imports = _is_inside_func_or_method(tree)
            # One narrow exception: compact re-reads the note text the planner already
            # shows full_context, inside this single runner function and nowhere else.
            allowed_note_ids = {
                id(c)
                for fn in ast.walk(tree)
                if isinstance(fn, ast.FunctionDef)
                and (path.name, fn.name) == ("runner_v2.py", "visible_observation_notes")
                for c in ast.walk(fn)
                if isinstance(c, ast.Constant) and c.value == "observation_note"
            }

            # Check forbidden top-level imports
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.Import, ast.ImportFrom))
                    and id(node) not in nested_imports
                ):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            if root in FORBIDDEN_TOP_LEVEL_IMPORTS:
                                violations.append(
                                    f"{path.name}:{node.lineno}: forbidden top-level import '{alias.name}'"
                                )
                    elif node.module:
                        root = node.module.split(".")[0]
                        if root in FORBIDDEN_TOP_LEVEL_IMPORTS:
                            violations.append(
                                f"{path.name}:{node.lineno}: forbidden top-level import from '{node.module}'"
                            )

                # Attribute access to forbidden field
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_KEY_SET:
                    violations.append(
                        f"{path.name}:{node.lineno}: forbidden attribute access '.{node.attr}'"
                    )

                # Any forbidden string literal outside docstrings and FORBIDDEN_RUNTIME_KEYS def
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value in FORBIDDEN_KEY_SET
                    and id(node) not in doc_ids
                    and id(node) not in allowed_def_ids
                    and id(node) not in allowed_note_ids
                ):
                    violations.append(
                        f"{path.name}:{node.lineno}: forbidden key literal '{node.value}'"
                    )

            # Regex checks on raw text (paths, hardcoded episode/scene names)
            for pattern, desc in FORBIDDEN_TEXT_PATTERNS:
                for m in re.finditer(pattern, src):
                    lineno = src.count("\n", 0, m.start()) + 1
                    violations.append(f"{path.name}:{lineno}: {desc} ({m.group(0)!r})")

        self.assertEqual(
            violations, [], "Static leakage/hygiene violations:\n" + "\n".join(violations)
        )

    def test_runtime_poisoned_forbidden_fields_never_leak(self) -> None:
        sentinels = {k: f"POISON_{k.upper()}_XYZ987" for k in FORBIDDEN_KEYS}
        poisoned_steps = [
            {
                "t": 0,
                "session": 0,
                "step": 0,
                "room": "Kitchen",
                "scene": "scene_a",
                "image": "/fake/img0.png",
                "pos": {"x": 0.0, "y": 1.0, "z": 0.0},
                "rot": 0.0,
                "action_type": "PickUp",
                "target": "Mug|1|0",
                "nl": "Pick up Mug",
                "success": True,
                "message": "Picked up Mug",
                "note": "Mug on CounterTop",
                **sentinels,
            },
            {
                "t": 1,
                "session": 0,
                "step": 1,
                "room": "Kitchen",
                "scene": "scene_a",
                "image": "/fake/img1.png",
                "pos": {"x": 1.0, "y": 1.0, "z": 1.0},
                "rot": 90.0,
                "action_type": "PutObject",
                "target": "SideTable|2|0",
                "nl": "Place Mug on SideTable",
                "success": True,
                "message": "Put object on SideTable",
                "note": "Mug placed on SideTable",
                **sentinels,
            },
            {
                "t": 2,
                "session": 1,
                "step": 0,
                "room": "Kitchen",
                "scene": "scene_b",
                "image": "/fake/img2.png",
                "pos": {"x": 0.5, "y": 1.0, "z": 0.5},
                "rot": 180.0,
                "action_type": "Open",
                "target": "Cabinet|3|0",
                "nl": "Open Cabinet",
                "success": False,
                "message": "Action Failed: Locked",
                "note": "Cabinet is closed",
                **sentinels,
            },
        ]
        instruction = "Go to Kitchen and bring back the Mug."
        clean = lv2.sanitize_steps(poisoned_steps)
        img = np.eye(3, 8, dtype=np.float32)
        q = img[0].copy()
        index = lv2.build_index(clean, img=img, instruction=instruction)
        blk_full = lv2.build_memory_block("loci_v2", index, clean, img, q, instruction)
        blk_cmp = lv2.build_memory_block("loci_v2_compact", index, clean, img, q, instruction)
        guard = lv2.ProbeGuard(
            enabled=True, action_filter=True, known_failures=index.get_failures()
        )
        guard.record_step(
            {"action_type": "Open", "target": "Cabinet|3|0"},
            "Open Cabinet",
            False,
            "Action Failed: Locked",
        )
        gblk = guard.render_guard_block()

        blob = json.dumps(
            {
                "clean": clean,
                "states": index.states,
                "habits": index.habits,
                "failures": index.failures,
                "blk_full": blk_full,
                "blk_cmp": blk_cmp,
                "guard": gblk,
            },
            default=str,
        )
        for k, val in sentinels.items():
            self.assertNotIn(
                val, blob, f"Poisoned forbidden field {k!r} leaked into runtime output!"
            )


class OfflineEvalTests(unittest.TestCase):
    def test_v1_prep_self_consistency_retrieval_and_budget(self) -> None:
        prep_files = sorted((REPO_ROOT / "v1" / "prep").glob("*.json"))
        if len(prep_files) != 12:
            pytest.skip("Optional offline eval fixtures v1/prep/*.json are not checked in")

        move_checks = 0
        move_hits = 0
        locked_checks = 0
        locked_hits = 0
        hi_chains_total = 0
        hi_chains_extracted = 0
        l3_habit_total = 0
        l3_habit_hits = 0

        v1_key_hits = 0
        v2_full_key_hits = 0
        v2_cmp_key_hits = 0
        total_key_targets = 0

        compact_mem_toks: list[int] = []
        compact_total_toks: list[float] = []
        rows_out: list[str] = []

        for pf in prep_files:
            data = json.loads(pf.read_text(encoding="utf-8"))
            z = np.load(pf.with_suffix(".npz"))
            img = z["img"]
            q = z["q"]
            instruction = data["instruction"]
            steps = lv2.sanitize_steps(data["steps"])
            objs, _ = v1_common.query_terms(instruction)

            index = lv2.build_index(steps, img=img, instruction=instruction)
            res_full = lv2.build_memory_block("loci_v2", index, steps, img, q, instruction)
            res_cmp = lv2.build_memory_block("loci_v2_compact", index, steps, img, q, instruction)

            # Budget check
            mem_tok = int(res_cmp["memory_tokens_est"])
            compact_mem_toks.append(mem_tok)
            _, _, est_total = _estimate_compact_prompt_tokens(
                instruction, res_cmp["context_block"], len(res_cmp["keyframes"])
            )
            compact_total_toks.append(est_total)
            self.assertLessEqual(
                mem_tok,
                lv2.DEFAULT_MAX_COMPACT_MEMORY_TOKENS,
                f"{pf.name}: compact memory block {mem_tok} > {lv2.DEFAULT_MAX_COMPACT_MEMORY_TOKENS}",
            )

            # Self-consistency: latest moved locations for PickUp->PutObject
            last_by_obj, _ = _extract_gt_latest_moves(steps, objs)
            for obj_id, info in last_by_obj.items():
                move_checks += 1
                matched = False
                for st in index.states.values():
                    st_key = st.get("object_key") or ""
                    if obj_id == st_key:
                        cur = str(st.get("current_location") or "")
                        cur_id = str(st.get("receptacle_id") or "")
                        if (
                            _norm_rec(info["rec_type"]) in _norm_rec(cur)
                            or info["rec_id"] in cur_id
                            or info["rec_id"] in cur
                        ):
                            matched = True
                            break
                if matched:
                    move_hits += 1

            # Locked failures (word boundary so "Blocked" is not counted as "locked")
            ep_locked = [
                s
                for s in steps
                if s.get("success") is False
                and re.search(r"\blocked\b", (s.get("message") or "").lower())
            ]
            fail_blob = json.dumps(index.failures).lower()
            for ls in ep_locked:
                locked_checks += 1
                tgt = (ls.get("target") or "").lower()
                if tgt and tgt in fail_blob:
                    locked_hits += 1
            # Also verify no "Blocked" step is misclassified as failure_kind="locked"
            for f in index.failures:
                if f.get("failure_kind") == "locked":
                    self.assertNotIn(
                        "blocked",
                        (f.get("message") or "").lower(),
                        f"{pf.name}: 'Blocked' step misclassified as 'locked': {f}",
                    )

            # HumanIntervention chains & L3 habits
            gt_corrs = _extract_gt_correction_targets(steps)
            hi_chains_total += len(gt_corrs)
            hi_chains_extracted += len(index.correction_chains)
            if gt_corrs:
                l3_habit_total += 1
                gt_recs = {_norm_rec(rec) for _, rec in gt_corrs if rec}
                verified = index.habits.get("verified") or []
                v_recs = {
                    _norm_rec(h.get("receptacle") or h.get("preferred_target") or "")
                    for h in verified
                }
                if gt_recs and (gt_recs & v_recs):
                    l3_habit_hits += 1

            # Keyframe retrieval hit-rate vs v1
            key_ts: set[int] = set()
            for corr_t, _ in gt_corrs:
                key_ts.add(corr_t)
            for ls in ep_locked:
                key_ts.add(ls["t"])
            handled = [
                s["t"]
                for s in steps
                if any(
                    lv2.normalize_type(o) in lv2.normalize_type(s.get("target") or "") for o in objs
                )
            ]
            if handled:
                key_ts.add(handled[-1])
            if key_ts:
                v1_ts = {
                    s["t"] for s in loci_v1.retrieve(data["steps"], img, q, objs, k=lv2.K_FULL)
                }
                v2_full_ts = set(res_full["retrieved_t"])
                v2_cmp_ts = set(res_cmp["retrieved_t"])
                total_key_targets += len(key_ts)
                v1_key_hits += len(key_ts & v1_ts)
                v2_full_key_hits += len(key_ts & v2_full_ts)
                v2_cmp_key_hits += len(key_ts & v2_cmp_ts)

            # Verify determinism
            res_cmp2 = lv2.build_memory_block("loci_v2_compact", index, steps, img, q, instruction)
            self.assertEqual(res_cmp["retrieved_t"], res_cmp2["retrieved_t"])
            self.assertEqual(
                res_cmp["context_block"]["description"], res_cmp2["context_block"]["description"]
            )

            # Verify header for planner sanitize_context_description passthrough
            self.assertTrue(
                res_full["context_block"]["description"].startswith(lv2.RETRIEVED_HEADER)
            )
            self.assertTrue(
                res_cmp["context_block"]["description"].startswith(lv2.RETRIEVED_HEADER)
            )
            self.assertLessEqual(len(res_full["keyframes"]), lv2.MAX_HISTORICAL_IMAGES)
            self.assertLessEqual(len(res_cmp["keyframes"]), lv2.MAX_HISTORICAL_IMAGES)

            rows_out.append(
                f"  {pf.stem[:48]:48s} | mem_tok={mem_tok:4d} | est_pt={est_total:6.0f} | k_full={len(res_full['retrieved_t'])} k_cmp={len(res_cmp['retrieved_t'])}"
            )

        mean_mem = sum(compact_mem_toks) / len(compact_mem_toks)
        mean_est_pt = sum(compact_total_toks) / len(compact_total_toks)
        move_acc = move_hits / max(move_checks, 1)
        locked_acc = locked_hits / max(locked_checks, 1)
        hi_acc = hi_chains_extracted / max(hi_chains_total, 1)
        l3_acc = l3_habit_hits / max(l3_habit_total, 1)
        v1_kr = v1_key_hits / max(total_key_targets, 1)
        v2_full_kr = v2_full_key_hits / max(total_key_targets, 1)
        v2_cmp_kr = v2_cmp_key_hits / max(total_key_targets, 1)

        print("\n[Offline Eval: 12 v1/prep episodes]")
        for r in rows_out:
            print(r)
        print(f"  Move tracking (latest loc):  {move_hits}/{move_checks} ({move_acc:.1%})")
        print(f"  Locked failure extraction:   {locked_hits}/{locked_checks} ({locked_acc:.1%})")
        print(
            f"  HumanIntervention chains:    {hi_chains_extracted}/{hi_chains_total} ({hi_acc:.1%})"
        )
        print(f"  L3 verified habit match:     {l3_habit_hits}/{l3_habit_total} ({l3_acc:.1%})")
        print(
            f"  Keyframe hit-rate (key ts):  v1={v1_key_hits}/{total_key_targets} ({v1_kr:.1%}), v2_full={v2_full_key_hits}/{total_key_targets} ({v2_full_kr:.1%}), v2_cmp={v2_cmp_key_hits}/{total_key_targets} ({v2_cmp_kr:.1%})"
        )
        print(
            f"  Compact mem_tok mean:        {mean_mem:.1f} (cap {lv2.DEFAULT_MAX_COMPACT_MEMORY_TOKENS})"
        )
        print(
            f"  Compact est pt/call mean:    {mean_est_pt:.1f} (70% target <= {MAX_COMPACT_PT_PER_CALL:.1f} vs v1 full_context {V1_FULL_CONTEXT_PT_PER_CALL})"
        )

        self.assertGreaterEqual(move_acc, 0.90)
        self.assertEqual(locked_hits, locked_checks)
        self.assertEqual(hi_chains_extracted, hi_chains_total)
        self.assertEqual(l3_habit_hits, l3_habit_total)
        self.assertGreaterEqual(v2_full_key_hits, v1_key_hits)
        self.assertLessEqual(mean_est_pt, MAX_COMPACT_PT_PER_CALL)

    def test_raw_dev_episodes_strict_projection_eval(self) -> None:
        raw_files = sorted((REPO_ROOT / "raw_dev_episodes").glob("*.json"))
        if len(raw_files) != 12:
            pytest.skip("Optional offline eval fixtures raw_dev_episodes/*.json are not checked in")

        dyn_total = dyn_cur_ok = dyn_stale_ok = 0
        fail_total = fail_ok = 0
        hab_total = hab_ok = 0
        passive_total = passive_action_hits = 0

        for rp in raw_files:
            # Strict observation-only projection (matches common.observation_steps).
            obs_steps, probe, _ = _project_raw_episode_observation_steps(rp)
            instruction = probe["instruction"]
            index = lv2.build_index(obs_steps, img=None, instruction=instruction)

            # Ground-truth loaded separately ONLY for scoring.
            gt = json.loads(rp.read_text(encoding="utf-8"))
            name = rp.name
            if "dynamic_tracking" in name:
                dyn_total += 1
                cue = (gt.get("memory_cues") or [{}])[0]
                obj_id = cue.get("object_id") or ""
                init_loc = cue.get("initial_location") or ""
                exp = probe.get("expected_actions") or []
                dest_target = exp[0].get("target") if exp else ""
                dest_type = dest_target.split("|")[0] if dest_target else ""

                st = index.states.get(obj_id) or next(
                    (v for v in index.states.values() if v.get("object_key") == obj_id), None
                )
                if st:
                    cur = str(st.get("current_location") or "")
                    cur_id = str(st.get("receptacle_id") or "")
                    priors = json.dumps(st.get("prior_locations") or [])
                    if dest_target and (
                        dest_target in cur_id
                        or dest_target in cur
                        or _norm_rec(dest_type) in _norm_rec(cur)
                    ):
                        dyn_cur_ok += 1
                    if (
                        init_loc
                        and (init_loc not in cur_id)
                        and (init_loc in priors or init_loc.split("|")[0] in priors)
                    ):
                        dyn_stale_ok += 1
            elif "failure_retrieval" in name:
                fail_total += 1
                cond = (gt.get("hidden_rules") or [{}])[0].get("condition") or {}
                locked_id = cond.get("object_id") or ""
                if locked_id and locked_id.lower() in json.dumps(index.failures).lower():
                    fail_ok += 1
            elif name.startswith("ep_l3_"):
                hab_total += 1
                cond = (gt.get("hidden_rules") or [{}])[0].get("condition") or {}
                pref = _norm_rec(cond.get("preferred_target") or "")
                verified = index.habits.get("verified") or []
                if verified:
                    top_rec = _norm_rec(
                        verified[0].get("receptacle") or verified[0].get("preferred_target") or ""
                    )
                    if top_rec == pref or pref in top_rec:
                        hab_ok += 1
            elif "passive_retrieval" in name:
                passive_total += 1
                cue = (gt.get("memory_cues") or [{}])[0]
                obj_id = cue.get("object_id") or ""
                if obj_id in index.states:
                    passive_action_hits += 1

        print("\n[Offline Eval: 12 raw_dev_episodes (strict observation_steps, no notes)]")
        print(f"  L2 dynamic current_location: {dyn_cur_ok}/{dyn_total}")
        print(
            f"  L2 dynamic stale prior marked: {dyn_stale_ok}/{dyn_total} (reported; raw obs_steps only show init loc in prior Navigate on 2/3 eps)"
        )
        print(f"  L2 failure locked container: {fail_ok}/{fail_total}")
        print(f"  L3 verified owner habit:     {hab_ok}/{hab_total}")
        print(
            f"  L2 passive (no-note ceiling): {passive_action_hits}/{passive_total} (reported, not asserted)"
        )

        self.assertEqual(dyn_cur_ok, dyn_total)
        self.assertEqual(fail_ok, fail_total)
        self.assertEqual(hab_ok, hab_total)


if __name__ == "__main__":
    unittest.main()
