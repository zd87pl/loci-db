"""Paired v2 evaluation runner preserving exact emem_bench env, planner, grounding, and scorer.

Arms differ only in the observation-time memory handed to the planner and the
optional observable-only anti-loop / interaction-state guard. Never reads
ground-truth episode fields or evaluator-derived ``info`` progress fields.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import time
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from examples.embodied_memory_bench.loci_eval.emem_compat import (
    bind_action_to_observation_space,
    contained_path,
    object_type,
    repair_action_id_from_structured_prediction,
    sanitize_context_feedback,
)
from examples.embodied_memory_bench.loci_eval.emem_compat import planner as _planner

# Infra fix from v1 runner.py: release reader calls settimeout() on a socket vLLM closed (EBADF).
if hasattr(_planner, "read_http_response_with_deadline"):
    _planner.read_http_response_with_deadline = lambda resp, timeout: resp.read()

from examples.embodied_memory_bench.loci_eval import loci_memory

DEFAULT_ARMS = ("full_context", "loci_v1", "loci_v2", "loci_v2_compact")
SUPPORTED_ARMS = (
    "full_context",
    "full_context_guard",
    "uniform",
    "loci_v1",
    "loci_v2",
    "loci_v2_compact",
    "loci_v2_no_guard",
)
GUARD_MODES = ("auto", "off", "prompt", "filter")
ROOMS = ("LivingRoom", "Bathroom", "Kitchen", "Bedroom")
MAX_HISTORICAL_IMAGES = 11
DEFAULT_K_FULL = 6
DEFAULT_K_COMPACT = 4
DEFAULT_MAX_COMPACT_MEMORY_TOKENS = 2000
MAX_CONTEXT_STEPS = 80


def _import_loci_memory_v2() -> Any:
    from examples.embodied_memory_bench.loci_eval import loci_memory_v2

    return loci_memory_v2


def _query_terms(instruction: str) -> tuple[list[str], list[str]]:
    text = instruction or ""
    objs = [w for w in re.findall(r"\b(?:the|this|a|an) ([A-Z][A-Za-z]+)", text) if w not in ROOMS]
    rooms = [r for r in ROOMS if r in text]
    return objs, rooms


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4) if text else 0


def _render_v1(records: list[dict], labels: dict[str, str] | None) -> str:
    """Byte-for-byte match with v1 ``runner.render``."""
    lines = [
        "Retrieved past observation records (chronological; frame i matches Historical RGB frame i):"
    ]
    for i, s in enumerate(records, 1):
        tgt = s.get("target")
        lab = (labels or {}).get(tgt) or (object_type(tgt) if isinstance(tgt, str) else "")
        fb = sanitize_context_feedback(s.get("message"), s.get("success"))
        lines.append(
            f"[frame {i}] t={s['t']} room={s['room']} action={s.get('action_type')} {lab} "
            f"success={s.get('success')} feedback={fb} | seen: {s.get('note')}"
        )
    return "\n".join(lines)


def _resolve_guard_mode(arm: str, guard_mode: str, guard_action_filter: bool) -> str:
    if guard_mode not in GUARD_MODES:
        raise ValueError(f"Unsupported guard_mode: {guard_mode}; expected one of {GUARD_MODES}")
    if guard_mode == "auto":
        if arm in ("full_context", "uniform", "loci_v1", "loci_v2_no_guard"):
            return "off"
        return "filter" if guard_action_filter else "prompt"
    return guard_mode


def _historical_images(records: list[dict], max_images: int = MAX_HISTORICAL_IMAGES) -> list[dict]:
    cap = min(max_images, MAX_HISTORICAL_IMAGES)
    return [
        {"path": s["image"], "session_index": s["session"], "step_index": s["step"]}
        for s in records[:cap]
    ]


def _npz_array(z: Any, key: str) -> Any:
    if z is None:
        return None
    if isinstance(z, dict):
        return z.get(key)
    files = getattr(z, "files", None)
    if files is not None:
        return z[key] if key in files else None
    try:
        return z[key]
    except KeyError:
        return None


def apply_guard_to_obs(
    obs: dict,
    guard: Any,
    *,
    enable_filter: bool = True,
) -> tuple[dict, int]:
    """Attach optional guard prompt block and optional action filter to ``obs``."""
    if guard is None or not getattr(guard, "enabled", True):
        return obs, 0
    o = dict(obs)
    gblock = guard.render_guard_block()
    if gblock is not None:
        o["context"] = list(obs.get("context", [])) + [gblock]
    n_filtered = 0
    if enable_filter and getattr(guard, "action_filter", True):
        filtered, n_filtered = guard.filter_available_actions(
            list(obs.get("available_actions") or [])
        )
        o["available_actions"] = filtered
    return o, int(n_filtered)


def visible_observation_notes(obs: dict) -> list[dict]:
    """``observation_note`` lines exactly as the full_context planner prompt shows them.

    Goes through the planner's own ``compact_context`` (same sanitizer, same
    per-session step cap), so compact sees nothing full_context does not.
    """
    sessions = list(obs.get("context") or [])
    visible = _planner.compact_context(sessions, MAX_CONTEXT_STEPS, obs.get("object_labels", {}))
    notes: list[dict] = []
    t = 0
    for raw, shown in zip(sessions, visible, strict=True):
        room = raw.get("room_type") or raw.get("scene") or "room"
        for i, step in enumerate(shown["steps"]):
            if step.get("observation_note"):
                notes.append({"room": room, "text": step["observation_note"], "t": t + i})
        t += len(raw.get("steps") or [])
    return notes


def build_arm_observation(
    arm: str,
    obs: dict,
    prep: dict | None,
    z: Any,
    *,
    index_v2: Any = None,
    guard: Any = None,
    k_full: int = DEFAULT_K_FULL,
    k_compact: int = DEFAULT_K_COMPACT,
    max_compact_memory_tokens: int = DEFAULT_MAX_COMPACT_MEMORY_TOKENS,
    guard_action_filter: bool = True,
) -> tuple[dict, dict]:
    """Construct the observation dict for one probe step of ``arm``."""
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm: {arm}; expected one of {SUPPORTED_ARMS}")
    steps = list((prep or {}).get("steps") or [])
    instruction = (prep or {}).get("instruction") or obs.get("instruction") or ""
    img = _npz_array(z, "img")
    q = _npz_array(z, "q")

    retrieved_t: list[int] = []
    retrieval_s = 0.0
    memory_tokens_est = 0
    compact_stats: dict[str, Any] | None = None
    n_hist_images = 0

    if arm in ("full_context", "full_context_guard"):
        o = obs if guard is None else dict(obs)
    elif arm in ("loci_v1", "uniform"):
        t0 = time.time()
        if arm == "loci_v1":
            objs, _ = _query_terms(instruction)
            records = loci_memory.retrieve(
                steps, img, q, objs, k=min(k_full, MAX_HISTORICAL_IMAGES)
            )
        else:
            records = loci_memory.uniform(steps, k=min(k_full, MAX_HISTORICAL_IMAGES))
        retrieval_s = time.time() - t0 if arm == "loci_v1" else 0.0
        desc = _render_v1(records, obs.get("object_labels"))
        block = {
            "session_name": "Retrieved memory records",
            "description": desc,
            "total_steps": len(records),
            "steps": [],
        }
        o = dict(obs)
        o["context"] = list(obs.get("context", [])) + [block]
        hist = _historical_images(records)
        o["historical_images"] = hist
        retrieved_t = [s["t"] for s in records]
        memory_tokens_est = _estimate_tokens(desc)
        n_hist_images = len(hist)
    else:
        lm2 = _import_loci_memory_v2()
        t0 = time.time()
        clean_steps = lm2.sanitize_steps(steps)
        idx = (
            index_v2
            if index_v2 is not None
            else lm2.build_index(clean_steps, img=img, instruction=instruction)
        )
        mem_arm = "loci_v2" if arm == "loci_v2_no_guard" else arm
        mem = lm2.build_memory_block(
            mem_arm,
            idx,
            clean_steps,
            img,
            q,
            instruction,
            k_full=min(k_full, getattr(lm2, "MAX_HISTORICAL_IMAGES", MAX_HISTORICAL_IMAGES)),
            k_compact=min(k_compact, getattr(lm2, "MAX_HISTORICAL_IMAGES", MAX_HISTORICAL_IMAGES)),
            max_compact_memory_tokens=max_compact_memory_tokens,
            observation_notes=visible_observation_notes(obs) if arm == "loci_v2_compact" else None,
        )
        retrieval_s = time.time() - t0
        o = dict(obs)
        block = mem["context_block"]
        if arm == "loci_v2_compact":
            # Drop the raw session log; its observation notes are already in the block.
            o["context"] = [block]
        else:
            o["context"] = list(obs.get("context", [])) + [block]
        keyframes = list(mem.get("keyframes") or [])[:MAX_HISTORICAL_IMAGES]
        hist = _historical_images(keyframes)
        o["historical_images"] = hist
        retrieved_t = list(mem.get("retrieved_t") or [s["t"] for s in keyframes])[
            :MAX_HISTORICAL_IMAGES
        ]
        memory_tokens_est = int(
            mem.get("memory_tokens_est") or _estimate_tokens(block.get("description", ""))
        )
        compact_stats = mem.get("stats") if isinstance(mem.get("stats"), dict) else None
        n_hist_images = len(hist)

    o, n_filtered = apply_guard_to_obs(
        o,
        guard,
        enable_filter=guard_action_filter,
    )
    meta = {
        "retrieved_t": retrieved_t,
        "retrieval_s": retrieval_s,
        "memory_tokens_est": memory_tokens_est,
        "n_filtered": n_filtered,
        "compact_stats": compact_stats,
        "n_historical_images": n_hist_images,
    }
    return o, meta


def _as_dict_result(result: Any) -> dict:
    if is_dataclass(result) and not isinstance(result, type):
        return asdict(result)
    return dict(result) if isinstance(result, dict) else {}


def _is_action_success(info: dict) -> bool:
    try:
        return float(info.get("last_action_success") or 0.0) > 0.0
    except (TypeError, ValueError):
        return False


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_episode_with_deps(
    row: dict,
    arm: str,
    env: Any,
    planner: Any,
    prep: dict | None,
    z: Any,
    *,
    max_steps: int = 8,
    guard_mode: str = "auto",
    guard_action_filter: bool = True,
    k_full: int = DEFAULT_K_FULL,
    k_compact: int = DEFAULT_K_COMPACT,
    max_compact_memory_tokens: int = DEFAULT_MAX_COMPACT_MEMORY_TOKENS,
    prep_source: str = "v1",
) -> dict:
    """Run one probe episode with injected env/planner (used by both CLI and unit tests)."""
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm: {arm}; expected one of {SUPPORTED_ARMS}")
    effective_guard_mode = _resolve_guard_mode(arm, guard_mode, guard_action_filter)
    enable_filter = effective_guard_mode == "filter"
    steps = list((prep or {}).get("steps") or [])
    instruction = (prep or {}).get("instruction") or ""
    img = _npz_array(z, "img")
    q = _npz_array(z, "q")

    index_v2 = None
    build_retrieval_s = 0.0
    cached_v1_records: list[dict] | None = None
    cached_v1_prep: dict | None = prep

    if arm in ("loci_v2", "loci_v2_compact", "loci_v2_no_guard"):
        lm2 = _import_loci_memory_v2()
        t_idx = time.time()
        clean_steps = lm2.sanitize_steps(steps)
        index_v2 = lm2.build_index(clean_steps, img=img, instruction=instruction)
        build_retrieval_s = time.time() - t_idx
    elif arm == "loci_v1":
        t_idx = time.time()
        objs, _ = _query_terms(instruction)
        cached_v1_records = loci_memory.retrieve(
            steps, img, q, objs, k=min(k_full, MAX_HISTORICAL_IMAGES)
        )
        build_retrieval_s = time.time() - t_idx
    elif arm == "uniform":
        cached_v1_records = loci_memory.uniform(steps, k=min(k_full, MAX_HISTORICAL_IMAGES))

    guard = None
    if effective_guard_mode in ("prompt", "filter"):
        lm2 = _import_loci_memory_v2()
        if arm == "full_context_guard":
            # Strictly isolated from history index / keyframes.
            guard = lm2.ProbeGuard(
                enabled=True,
                action_filter=enable_filter,
                known_failures=None,
                seed_history_states=None,
            )
        else:
            raw_states = getattr(index_v2, "states", None) if index_v2 is not None else None
            seed_states = list(raw_states.values()) if isinstance(raw_states, dict) else raw_states
            guard = lm2.ProbeGuard(
                enabled=True,
                action_filter=enable_filter,
                known_failures=getattr(index_v2, "failures", None)
                if index_v2 is not None
                else None,
                seed_history_states=seed_states,
            )

    t0 = time.time()
    obs = env.reset()
    t_reset = time.time() - t0
    trace: list[dict[str, Any]] = []
    guard_events: list[dict[str, Any]] = []
    filtered_action_counts: list[int] = []
    retrieved_t: list[int] = []
    memory_tokens_est = 0
    compact_stats: dict[str, Any] | None = None
    hist_image_counts: list[int] = []
    t1 = time.time()

    for _ in range(max_steps):
        if arm in ("loci_v1", "uniform") and cached_v1_records is not None:
            desc = _render_v1(cached_v1_records, obs.get("object_labels"))
            block = {
                "session_name": "Retrieved memory records",
                "description": desc,
                "total_steps": len(cached_v1_records),
                "steps": [],
            }
            o = dict(obs)
            o["context"] = list(obs.get("context", [])) + [block]
            hist = _historical_images(cached_v1_records)
            o["historical_images"] = hist
            o, n_filtered = apply_guard_to_obs(o, guard, enable_filter=enable_filter)
            meta = {
                "retrieved_t": [s["t"] for s in cached_v1_records],
                "retrieval_s": build_retrieval_s if arm == "loci_v1" else 0.0,
                "memory_tokens_est": _estimate_tokens(desc),
                "n_filtered": n_filtered,
                "compact_stats": None,
                "n_historical_images": len(hist),
            }
        else:
            o, meta = build_arm_observation(
                arm,
                obs,
                cached_v1_prep,
                z,
                index_v2=index_v2,
                guard=guard,
                k_full=k_full,
                k_compact=k_compact,
                max_compact_memory_tokens=max_compact_memory_tokens,
                guard_action_filter=enable_filter,
            )
        retrieved_t = meta["retrieved_t"]
        memory_tokens_est = meta["memory_tokens_est"]
        compact_stats = meta["compact_stats"]
        hist_image_counts.append(meta["n_historical_images"])
        filtered_action_counts.append(meta["n_filtered"])

        action, reasoning, payload, raw = planner.act(o)
        action, _ = repair_action_id_from_structured_prediction(action, payload, o)
        action, _ = bind_action_to_observation_space(action, o)

        # Also block dict-fallback actions that bypass integer action_id binding.
        if guard is not None and enable_filter and isinstance(action, dict):
            blocked, reason = guard.is_action_blocked(action)
            if blocked:
                guard_events.append(
                    {
                        "kind": "blocked_dict_action",
                        "reason": reason,
                        "action_type": action.get("action_type"),
                    }
                )
                action = -1

        obs, _, done, info = env.step(action, reasoning=reasoning)
        planner.update_info(info, action, payload, raw)

        # Feed strictly observable step outcome to guard (never evaluator progress/success fields).
        if guard is not None:
            action_dict = action if isinstance(action, dict) else {}
            evts = guard.record_step(
                action_dict,
                info.get("action_description"),
                _is_action_success(info),
                info.get("env_feedback"),
            )
            if evts:
                guard_events.extend(evts)

        trace.append(
            {
                "raw": (raw or "")[:600],
                "action": info.get("action_description"),
                "feedback": info.get("env_feedback"),
            }
        )
        if done:
            break

    result = _as_dict_result(env.current_result())
    images_per_step = (
        1.0 + (sum(hist_image_counts) / len(hist_image_counts)) if hist_image_counts else 1.0
    )
    entry = {
        "id": row["id"],
        "family": row["family"],
        "arm": arm,
        "instruction": obs.get("instruction"),
        "result": result,
        "trace": trace,
        "calls": planner.model_calls,
        "parse_errors": planner.output_json_error,
        "reset_s": t_reset,
        "episode_s": time.time() - t1,
        "retrieved_t": retrieved_t,
        "retrieval_s": build_retrieval_s
        if arm in ("loci_v1", "loci_v2", "loci_v2_compact", "loci_v2_no_guard")
        else 0.0,
        "ingest": (prep or {}).get("ingest"),
        "n_history": len(steps),
        "attempt": 1,
        # Additive v2 telemetry.
        "guard_mode": effective_guard_mode,
        "guard_events": guard_events,
        "filtered_action_counts": filtered_action_counts,
        "memory_tokens_est": memory_tokens_est,
        "images_per_step": images_per_step,
        "prep_source": prep_source,
        "compact_stats": compact_stats,
    }
    return entry


def _run_one_env(
    row: dict,
    arm: str,
    prep: dict,
    z: Any,
    args: argparse.Namespace,
    sim: Any,
    outdir: Path,
    prep_source: str,
) -> tuple[dict, Any]:
    from emem_bench.evaluation.env import EmbodiedMemorizerEnv
    from emem_bench.evaluation.planner import APIPlanner

    path = contained_path(Path(args.data_root), row["source"]["episode_path"])
    env = EmbodiedMemorizerEnv(
        episode_path=str(path),
        log_path=str(outdir / "env" / row["id"] / arm),
        max_steps=args.max_steps,
        width=500,
        height=500,
        strict_actions=True,
        include_all_targets=True,
        expose_l2_task_object_label=False,
    )
    matches = [
        i
        for i, item in enumerate(env.eval_items)
        if item["probe"].get("probe_id") == row["source"]["probe_id"]
    ]
    assert len(matches) == 1, f"Probe match count {len(matches)} for {row['id']}"
    env._current_episode_num = matches[0]
    env.sim = sim
    try:
        planner = APIPlanner(
            model_name=args.model,
            base_url=args.api_base,
            api_key="EMPTY",
            max_tokens=1024,
            temperature=0,
            timeout=300,
            retries=2,
            retry_delay=2,
            text_only=False,
            max_context_steps=MAX_CONTEXT_STEPS,
            max_visible_objects=40,
        )
        entry = run_episode_with_deps(
            row,
            arm,
            env,
            planner,
            prep,
            z,
            max_steps=args.max_steps,
            guard_mode=args.guard_mode,
            guard_action_filter=args.guard_action_filter,
            k_full=args.k_full,
            k_compact=args.k_compact,
            max_compact_memory_tokens=args.max_compact_memory_tokens,
            prep_source=prep_source,
        )
        return entry, env.sim
    except BaseException:
        with contextlib.suppress(Exception):
            if env.sim:
                env.sim.controller.stop()
        raise
    finally:
        env.sim = None


def _load_prep_pair(prep_dir: Path, row_id: str, wait_timeout: float = 0.0) -> tuple[dict, Any]:
    import numpy as np

    pj = prep_dir / (row_id + ".json")
    pn = prep_dir / (row_id + ".npz")
    deadline = time.time() + wait_timeout if wait_timeout > 0 else None
    while not (pj.exists() and pn.exists()):
        if deadline is not None and time.time() >= deadline:
            raise FileNotFoundError(f"Prep files not found for {row_id} in {prep_dir}")
        time.sleep(5)
    time.sleep(0.5)
    prep = json.loads(pj.read_text(encoding="utf-8"))
    with np.load(pn) as nf:
        z = {k: nf[k] for k in nf.files}
    return prep, z


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paired v2 evaluator for EmbodiedMemoryBench + LOCI.")
    ap.add_argument("--episodes", required=True, help="Manifest JSONL path")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--prep-dir", default="prep", help="v1 prep cache dir")
    ap.add_argument("--prep-v2-dir", default=None, help="Optional v2 prep dir for loci_v2* arms")
    ap.add_argument("--data-root", default="emem_root", help="Dataset root directory")
    ap.add_argument(
        "--api-base", default="http://127.0.0.1:8000/v1", help="vLLM OpenAI-compatible base URL"
    )
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="Served VLM model name")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="Comma-separated arms")
    ap.add_argument("--guard-mode", choices=GUARD_MODES, default="auto")
    ap.add_argument("--guard-action-filter", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--k-full", type=int, default=DEFAULT_K_FULL)
    ap.add_argument("--k-compact", type=int, default=DEFAULT_K_COMPACT)
    ap.add_argument(
        "--max-compact-memory-tokens", type=int, default=DEFAULT_MAX_COMPACT_MEMORY_TOKENS
    )
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument(
        "--prep-wait-timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for prep files (0=forever)",
    )
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in SUPPORTED_ARMS]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}; supported: {SUPPORTED_ARMS}")

    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    prep_v1_dir = Path(args.prep_dir)
    prep_v2_dir = Path(args.prep_v2_dir) if args.prep_v2_dir else None

    with open(args.episodes, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows = rows[args.shard :: args.n_shards]

    sim = None
    for row in rows:
        cache: dict[str, tuple[dict, Any]] = {}
        for arm in arms:
            f = out / "episodes" / f"{row['id']}__{arm}.json"
            if f.exists():
                continue
            use_v2_prep = prep_v2_dir is not None and arm.startswith("loci_v2")
            prep_source = "v2" if use_v2_prep else "v1"
            if prep_source not in cache:
                target_dir = prep_v2_dir if use_v2_prep and prep_v2_dir is not None else prep_v1_dir
                cache[prep_source] = _load_prep_pair(target_dir, row["id"], args.prep_wait_timeout)
            prep, z = cache[prep_source]
            for attempt in (1, 2):
                try:
                    entry, sim = _run_one_env(row, arm, prep, z, args, sim, out, prep_source)
                    entry["attempt"] = attempt
                    _atomic_write_text(f, json.dumps(entry))
                    print(
                        row["family"],
                        arm,
                        int(bool(entry["result"].get("task_completed"))),
                        round(entry["episode_s"], 1),
                        entry["guard_mode"],
                        flush=True,
                    )
                    break
                except Exception as exc:
                    # Infrastructure errors are never scored as model failures.
                    print(
                        "INFRA",
                        row["id"],
                        arm,
                        attempt,
                        type(exc).__name__,
                        str(exc)[:300],
                        flush=True,
                    )
                    traceback.print_exc()
                    sim = None


if __name__ == "__main__":
    main()
